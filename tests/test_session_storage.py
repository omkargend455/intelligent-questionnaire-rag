"""Phase 13.2 tests: isolated session FAISS storage, limits, leases, rollback, and fail-closed."""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.rate_limit import ConcurrencyGuard, expensive_op_guard, run_with_concurrency_guard
from app.main import app
from app.services.embeddings import EmbeddingGenerationError, HuggingFaceEmbeddingProvider
from app.services.session_manager import SessionAuthError, SessionManager, session_manager
from app.services.storage_resolver import resolve_storage_target
from app.services.vector_store import INDEX_FILENAME, METADATA_FILENAME, FaissVectorStore

PDF_MIME = "application/pdf"


def _make_pdf(*pages: str) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _make_mock_hf_client() -> MagicMock:
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.side_effect = lambda texts: [vec for _ in texts]
    return mock_hf


def _enable_session_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides,
) -> tuple[Path, Path]:
    shared_dir = tmp_path / "shared_vector_store"
    session_dir = tmp_path / "session_store"
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(shared_dir))
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(session_dir))
    for k, v in overrides.items():
        monkeypatch.setattr(settings, k, v)
    return shared_dir, session_dir


def _session_headers(created: dict, api_key: str | None = None) -> dict[str, str]:
    headers = {
        "X-Session-ID": created["session_id"],
        "X-Session-Token": created["session_token"],
    }
    if api_key is not None:
        headers["X-API-Key"] = api_key
    return headers


def test_storage_resolver_separates_shared_and_session_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify resolver preserves VECTOR_STORE_DIR when off and never falls back when on."""
    shared_dir = tmp_path / "shared_vector_store"
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(shared_dir))
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", False)

    shared_target = resolve_storage_target()
    assert shared_target.store_dir == shared_dir
    assert shared_target.session_id is None

    _, session_root = _enable_session_mode(tmp_path, monkeypatch)
    with pytest.raises(SessionAuthError):
        resolve_storage_target()

    created = session_manager.create_session()
    session_target = resolve_storage_target(created.session_id, created.session_token)
    assert session_target.session_id == created.session_id
    assert session_target.store_dir == (session_root / created.session_id).resolve()
    assert session_target.store_dir != shared_dir.resolve()


def test_two_sessions_index_isolated_faiss_stores_and_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify two sessions get separate FAISS files, counts, and empty initial status."""
    shared_dir, session_root = _enable_session_mode(tmp_path, monkeypatch)
    mock_hf = _make_mock_hf_client()

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        TestClient(app) as client,
    ):
        s1 = client.post("/api/v1/sessions").json()
        s2 = client.post("/api/v1/sessions").json()
        h1 = _session_headers(s1)
        h2 = _session_headers(s2)

        # Empty initial knowledge base status (no raw path, no token)
        st1 = client.get("/api/v1/sessions/current", headers=h1)
        assert st1.status_code == status.HTTP_200_OK
        body1 = st1.json()
        assert body1["knowledge_base_initialized"] is False
        assert body1["document_count"] == 0
        assert body1["vector_count"] == 0
        assert "session_token" not in body1
        assert str(session_root) not in st1.text

        # Index distinct PDFs into each session
        up1 = client.post(
            "/api/v1/documents/upload",
            headers=h1,
            files=[("files", ("alpha.pdf", _make_pdf("Alpha secret policy."), PDF_MIME))],
        )
        up2 = client.post(
            "/api/v1/documents/upload",
            headers=h2,
            files=[
                (
                    "files",
                    ("beta.pdf", _make_pdf("Beta page 1.", "Beta page 2."), PDF_MIME),
                )
            ],
        )
        assert up1.status_code == status.HTTP_200_OK
        assert up2.status_code == status.HTTP_200_OK

        # Separate FAISS index & metadata files; shared VECTOR_STORE_DIR never created
        assert not shared_dir.exists()
        dir1 = session_root / s1["session_id"]
        dir2 = session_root / s2["session_id"]
        assert (dir1 / INDEX_FILENAME).is_file()
        assert (dir1 / METADATA_FILENAME).is_file()
        assert (dir2 / INDEX_FILENAME).is_file()
        assert (dir2 / METADATA_FILENAME).is_file()

        store1 = FaissVectorStore.load(dir1)
        store2 = FaissVectorStore.load(dir2)
        assert store1.total_vectors == 1
        assert store2.total_vectors == 2
        assert store1.indexed_document_ids.isdisjoint(store2.indexed_document_ids)

        # Status endpoints reflect only their own session
        info1 = client.get("/api/v1/sessions/current", headers=h1).json()
        info2 = client.get("/api/v1/sessions/current", headers=h2).json()
        assert info1["knowledge_base_initialized"] is True
        assert info1["document_count"] == 1
        assert info1["vector_count"] == 1
        assert info2["knowledge_base_initialized"] is True
        assert info2["document_count"] == 1
        assert info2["vector_count"] == 2


def test_session_upload_rejects_missing_invalid_cross_session_and_expired_creds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing/invalid/cross-session/expired credentials fail with 401 before indexing."""
    _enable_session_mode(
        tmp_path,
        monkeypatch,
        DEMO_MODE=True,
        ADMIN_API_KEY="admin-secret",
        API_AUTH_ENABLED=True,
        API_KEY="backend-key",
    )
    pdf = _make_pdf("Policy text.")
    api_headers = {"X-API-Key": "backend-key"}

    with TestClient(app) as client:
        s1 = client.post("/api/v1/sessions", headers=api_headers).json()
        s2 = client.post("/api/v1/sessions", headers=api_headers).json()

        # ADMIN_API_KEY must NOT bypass session credentials when SESSION_MODE_ENABLED=true
        r_admin_only = client.post(
            "/api/v1/documents/upload",
            headers={**api_headers, "X-Admin-API-Key": "admin-secret"},
            files=[("files", ("p.pdf", pdf, PDF_MIME))],
        )
        assert r_admin_only.status_code == status.HTTP_401_UNAUTHORIZED

        # Missing/wrong/cross-session credentials all fail with 401
        for bad_headers in (
            api_headers,
            {**api_headers, "X-Session-ID": s1["session_id"]},
            {
                **api_headers,
                "X-Session-ID": s1["session_id"],
                "X-Session-Token": s2["session_token"],
            },
            {**api_headers, "X-Session-ID": "../evil", "X-Session-Token": s1["session_token"]},
        ):
            r = client.post(
                "/api/v1/documents/upload",
                headers=bad_headers,
                files=[("files", ("p.pdf", pdf, PDF_MIME))],
            )
            assert r.status_code == status.HTTP_401_UNAUTHORIZED

        # Expired session rejected cleanly
        mgr = SessionManager(
            monotonic_clock=lambda: 100.0,
            wall_clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        )
        with patch("app.services.session_manager.session_manager", mgr):
            monkeypatch.setattr(settings, "SESSION_IDLE_TIMEOUT_SECONDS", 60)
            expired_s = mgr.create_session()
            mgr._mono = lambda: 200.0
            with pytest.raises(SessionAuthError):
                mgr.authenticate(expired_s.session_id, expired_s.session_token)


def test_session_mode_allows_uploads_under_demo_mode_and_fails_closed_on_shared_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DEMO_MODE permits session uploads while shared retrieval/generation fail closed."""
    shared_dir, _ = _enable_session_mode(
        tmp_path,
        monkeypatch,
        DEMO_MODE=True,
        API_AUTH_ENABLED=True,
        API_KEY="backend-key",
    )
    mock_hf = _make_mock_hf_client()
    api_headers = {"X-API-Key": "backend-key"}

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        TestClient(app) as client,
    ):
        # /health/ready must not require or expose shared VECTOR_STORE_DIR in session mode
        ready = client.get("/health/ready")
        assert ready.status_code == status.HTTP_200_OK
        assert ready.json()["vector_store"] == "session_isolated"
        assert "total_vectors" not in ready.json()

        # Session upload works even with DEMO_MODE=true when valid session creds supplied
        s = client.post("/api/v1/sessions", headers=api_headers).json()
        up = client.post(
            "/api/v1/documents/upload",
            headers=_session_headers(s, api_key="backend-key"),
            files=[("files", ("demo.pdf", _make_pdf("Isolated doc."), PDF_MIME))],
        )
        assert up.status_code == status.HTTP_200_OK
        assert not shared_dir.exists()

        # Missing session creds on RAG endpoints fail with 401 (no shared-corpus access)
        r_ans_unauth = client.post(
            "/api/v1/answers/generate",
            headers=api_headers,
            json={"question_text": "What is in the shared store?"},
        )
        assert r_ans_unauth.status_code == status.HTTP_401_UNAUTHORIZED

        r_pop_unauth = client.post(
            "/api/v1/questionnaires/populate",
            headers=api_headers,
            files={
                "file": (
                    "q.xlsx",
                    b"PK\x03\x04dummy",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert r_pop_unauth.status_code == status.HTTP_401_UNAUTHORIZED


def test_per_session_document_and_vector_limits_and_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify doc/vector limits check before embedding, keep index intact, allow duplicates."""
    _, session_root = _enable_session_mode(
        tmp_path,
        monkeypatch,
        MAX_DOCUMENTS_PER_SESSION=2,
        MAX_VECTORS_PER_SESSION=3,
    )
    mock_hf = _make_mock_hf_client()

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        patch.object(
            HuggingFaceEmbeddingProvider,
            "embed_chunks",
            wraps=HuggingFaceEmbeddingProvider().embed_chunks,
        ) as spy_embed,
        TestClient(app) as client,
    ):
        s = client.post("/api/v1/sessions").json()
        headers = _session_headers(s)

        pdf1 = _make_pdf("Doc 1 page 1.")
        pdf2 = _make_pdf("Doc 2 page 1.")
        pdf3 = _make_pdf("Doc 3 page 1.")
        pdf_big = _make_pdf("P1", "P2", "P3")

        assert (
            client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", ("d1.pdf", pdf1, PDF_MIME))],
            ).status_code
            == 200
        )

        # Duplicate upload succeeds without consuming doc/vector quota
        dup = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files=[("files", ("d1.pdf", pdf1, PDF_MIME))],
        )
        assert dup.status_code == 200
        assert dup.json()["indexing_status"] == "already_indexed"

        # Vector limit check (1 existing + 3 new = 4 > 3) rejects BEFORE embedding
        calls_before = spy_embed.call_count
        r_vec = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files=[("files", ("big.pdf", pdf_big, PDF_MIME))],
        )
        assert r_vec.status_code == status.HTTP_400_BAD_REQUEST
        assert "vector limit" in r_vec.json()["detail"].lower()
        assert spy_embed.call_count == calls_before

        # Second doc succeeds (2/2 docs, 2/3 vectors)
        assert (
            client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", ("d2.pdf", pdf2, PDF_MIME))],
            ).status_code
            == 200
        )

        # Third distinct doc rejected BEFORE embedding (3 > 2 docs)
        calls_before_doc = spy_embed.call_count
        r_doc = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files=[("files", ("d3.pdf", pdf3, PDF_MIME))],
        )
        assert r_doc.status_code == status.HTTP_400_BAD_REQUEST
        assert "document limit" in r_doc.json()["detail"].lower()
        assert spy_embed.call_count == calls_before_doc

        # Original session index remains completely intact (2 docs, 2 vectors)
        loaded = FaissVectorStore.load(session_root / s["session_id"])
        assert loaded.total_vectors == 2
        assert len(loaded.indexed_document_ids) == 2


def test_session_indexing_rollback_on_embedding_and_persistence_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed embedding or metadata replace leaves existing session FAISS store intact."""
    _, session_root = _enable_session_mode(tmp_path, monkeypatch)
    mock_hf = _make_mock_hf_client()

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        TestClient(app) as client,
    ):
        s = client.post("/api/v1/sessions").json()
        headers = _session_headers(s)

        ok = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files=[("files", ("base.pdf", _make_pdf("Original doc."), PDF_MIME))],
        )
        assert ok.status_code == 200

        # 1. Embedding failure
        with patch.object(
            HuggingFaceEmbeddingProvider,
            "embed_chunks",
            side_effect=EmbeddingGenerationError("boom"),
        ):
            r_emb = client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", ("bad_emb.pdf", _make_pdf("New doc."), PDF_MIME))],
            )
        assert r_emb.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert FaissVectorStore.load(session_root / s["session_id"]).total_vectors == 1

        # 2. Metadata replace failure triggers index backup rollback
        real_replace = os.replace

        def _fail_meta(src, dst):
            if Path(dst).name == METADATA_FILENAME:
                raise OSError("Simulated replace crash")
            return real_replace(src, dst)

        with patch("app.services.vector_store.os.replace", side_effect=_fail_meta):
            r_save = client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", ("bad_save.pdf", _make_pdf("Another doc."), PDF_MIME))],
            )
        assert r_save.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert FaissVectorStore.load(session_root / s["session_id"]).total_vectors == 1


def test_concurrent_session_indexing_blocks_delete_and_preserves_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-session lease blocks DELETE mid-indexing and concurrent writes lose no data."""
    _, session_root = _enable_session_mode(
        tmp_path,
        monkeypatch,
        MAX_CONCURRENT_OPS_PER_SESSION=2,
        MAX_CONCURRENT_EXPENSIVE_OPS=2,
    )
    mock_hf = _make_mock_hf_client()
    started = threading.Event()
    release = threading.Event()
    orig_embed = HuggingFaceEmbeddingProvider.embed_chunks

    def _paused_embed(self, chunks, batch_size=None):
        started.set()
        assert release.wait(timeout=5.0)
        return orig_embed(self, chunks, batch_size=batch_size)

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        patch.object(HuggingFaceEmbeddingProvider, "embed_chunks", _paused_embed),
        TestClient(app) as client,
    ):
        s = client.post("/api/v1/sessions").json()
        headers = _session_headers(s)

        def _upload(item: tuple[str, bytes]):
            name, payload = item
            return client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", (name, payload, PDF_MIME))],
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_upload, ("a.pdf", _make_pdf("Policy A.")))
            assert started.wait(timeout=3.0)

            # DELETE during active indexing MUST fail with 409 Conflict
            del_busy = client.delete("/api/v1/sessions/current", headers=headers)
            assert del_busy.status_code == status.HTTP_409_CONFLICT
            assert (session_root / s["session_id"]).exists()

            f2 = pool.submit(_upload, ("b.pdf", _make_pdf("Policy B.")))
            release.set()
            r1, r2 = f1.result(), f2.result()

        assert r1.status_code == 200
        assert r2.status_code == 200
        loaded = FaissVectorStore.load(session_root / s["session_id"])
        assert loaded.total_vectors == 2
        assert len(loaded.indexed_document_ids) == 2

        # Once leases are released, DELETE succeeds cleanly
        assert client.delete("/api/v1/sessions/current", headers=headers).status_code == 200
        assert not (session_root / s["session_id"]).exists()


def test_cancellation_holds_session_lease_and_global_permit_until_worker_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify coroutine cancellation releases neither global permit nor session lease early."""
    _enable_session_mode(tmp_path, monkeypatch, MAX_CONCURRENT_OPS_PER_SESSION=1)
    s = session_manager.create_session()
    session_manager.acquire_operation_lease(s.session_id, s.session_token)
    guard = ConcurrencyGuard()
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def _worker() -> str:
        started.set()
        try:
            assert release.wait(timeout=5.0)
            return "ok"
        finally:
            done.set()

    async def _exercise() -> None:
        task = asyncio.create_task(
            run_with_concurrency_guard(
                _worker,
                guard=guard,
                max_concurrent=1,
                on_release=lambda: session_manager.release_operation_lease(s.session_id),
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.01)

        task.cancel()
        await asyncio.sleep(0.05)
        assert not done.is_set()
        assert guard.active_count == 1
        assert session_manager.authenticate(s.session_id, s.session_token).active_operations == 1

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert done.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while (
            guard.active_count != 0
            or session_manager.authenticate(s.session_id, s.session_token).active_operations != 0
        ) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert guard.active_count == 0
        assert session_manager.authenticate(s.session_id, s.session_token).active_operations == 0

    asyncio.run(_exercise())

    # If global guard rejects immediately with 503, on_release still releases the session lease
    expensive_op_guard.acquire_or_reject(1)
    session_manager.acquire_operation_lease(s.session_id, s.session_token)
    try:
        with pytest.raises(Exception) as exc_info:
            asyncio.run(
                run_with_concurrency_guard(
                    lambda: "never",
                    max_concurrent=1,
                    on_release=lambda: session_manager.release_operation_lease(s.session_id),
                )
            )
        assert exc_info.value.status_code == 503
        assert session_manager.authenticate(s.session_id, s.session_token).active_operations == 0
    finally:
        expensive_op_guard.release()
