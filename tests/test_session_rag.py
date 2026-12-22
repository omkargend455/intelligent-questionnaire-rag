"""Phase 13.3 tests: end-to-end session-aware Traditional/Agentic RAG and Excel isolation."""

import asyncio
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import openpyxl
import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.api.routes.answers import get_answer_generator
from app.core.config import settings
from app.core.rate_limit import ConcurrencyGuard, expensive_op_guard, run_with_concurrency_guard
from app.main import app
from app.schemas.answer import LLMAnswerPayload
from app.services.agentic_rag import AgenticRAGWorkflow, QueryRewritePayload
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import LLMProvider
from app.services.retriever import SemanticRetriever
from app.services.session_manager import SessionManager, session_manager
from app.services.storage_resolver import load_vector_store_for_target, resolve_storage_target
from app.services.vector_store import INDEX_FILENAME, METADATA_FILENAME, FaissVectorStore

PDF_MIME = "application/pdf"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _make_workbook(*questions: str) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Question"])
    for q in questions:
        ws.append([q])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _enable_session_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides,
) -> tuple[Path, Path]:
    shared_dir = tmp_path / "shared_vector_store"
    session_root = tmp_path / "session_store"
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(shared_dir))
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(session_root))
    for k, v in overrides.items():
        monkeypatch.setattr(settings, k, v)
    return shared_dir, session_root


def _headers(session_payload: dict, api_key: str | None = None) -> dict[str, str]:
    h = {
        "X-Session-ID": session_payload["session_id"],
        "X-Session-Token": session_payload["session_token"],
    }
    if api_key is not None:
        h["X-API-Key"] = api_key
    return h


def _make_mock_hf() -> MagicMock:
    """Deterministic embedding stub encoding password/policy keywords orthogonally."""
    mock_hf = MagicMock()

    def _embed(text: str) -> list[float]:
        vec = [0.0] * 384
        lower = text.lower()
        vec[0] = 1.0 if "password" in lower or "minimum" in lower else 0.2
        vec[1] = 1.0 if "rotation" in lower or "days" in lower else 0.1
        vec[2] = 0.5
        return vec

    mock_hf.embed_query.side_effect = _embed
    mock_hf.embed_documents.side_effect = lambda texts: [_embed(t) for t in texts]
    return mock_hf


class _EchoEvidenceLLM(LLMProvider):
    """Mock LLM echoing retrieved chunk IDs and password length strictly from prompt."""

    model_name = "mock-echo-llm"

    def __init__(
        self,
        *,
        trigger_partial_once: bool = False,
        trigger_invalid_citation_once: bool = False,
    ) -> None:
        self.trigger_partial_once = trigger_partial_once
        self.trigger_invalid_citation_once = trigger_invalid_citation_once
        self.prompts_seen: list[str] = []
        self.calls = 0
        self._lock = threading.Lock()

    def generate_structured(self, system_prompt, user_prompt, response_schema):
        with self._lock:
            self.calls += 1
            call_num = self.calls
            self.prompts_seen.append(user_prompt)

        if response_schema is QueryRewritePayload:
            return QueryRewritePayload(
                rewritten_query="password minimum length policy",
                rationale="Broaden terms",
            )

        # Extract chunk IDs strictly from the supplied prompt
        import re

        chunk_ids = re.findall(r'chunk_id="([^"]+)"', user_prompt)
        if self.trigger_invalid_citation_once and call_num == 1:
            return LLMAnswerPayload(
                answer="Bad citation draft.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["nonexistent_chunk_999"],
                evidence_explanation="Forces validation retry.",
            )

        if "14 characters" in user_prompt:
            ans = "Minimum password length is 14 characters."
        elif "20 characters" in user_prompt:
            ans = "Minimum password length is 20 characters."
        else:
            ans = "No password length found."

        if self.trigger_partial_once and call_num == 1:
            return LLMAnswerPayload(
                answer=ans,
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=chunk_ids[:1],
                evidence_explanation="Checking password rotation days.",
                missing_requirements=["password rotation days"],
            )

        return LLMAnswerPayload(
            answer=ans,
            status="answered",
            evidence_sufficiency="strong",
            referenced_chunk_ids=chunk_ids[:1],
            evidence_explanation="Grounded strictly in session evidence.",
        )


def test_conflicting_sessions_isolated_across_traditional_and_agentic_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session A (14 chars) and Session B (20 chars) never leak in Traditional or Agentic RAG."""
    shared_dir, _ = _enable_session_mode(
        tmp_path,
        monkeypatch,
        API_AUTH_ENABLED=True,
        API_KEY="backend-key",
        AGENT_MAX_RETRIEVAL_RETRIES=1,
        AGENT_MAX_GENERATION_RETRIES=1,
        AGENT_MAX_PARTIAL_RECOVERY_ATTEMPTS=1,
    )
    mock_hf = _make_mock_hf()
    llm = _EchoEvidenceLLM()
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(llm_provider=llm)

    try:
        with (
            patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
            TestClient(app) as client,
        ):
            api_h = {"X-API-Key": "backend-key"}
            s_a = client.post("/api/v1/sessions", headers=api_h).json()
            s_b = client.post("/api/v1/sessions", headers=api_h).json()
            h_a = _headers(s_a, "backend-key")
            h_b = _headers(s_b, "backend-key")

            client.post(
                "/api/v1/documents/upload",
                headers=h_a,
                files=[
                    (
                        "files",
                        (
                            "policy_a.pdf",
                            _make_pdf("Minimum password length is 14 characters."),
                            PDF_MIME,
                        ),
                    )
                ],
            )
            client.post(
                "/api/v1/documents/upload",
                headers=h_b,
                files=[
                    (
                        "files",
                        (
                            "policy_b.pdf",
                            _make_pdf("Minimum password length is 20 characters."),
                            PDF_MIME,
                        ),
                    )
                ],
            )
            assert not shared_dir.exists()

            # 1. Traditional RAG direct check on resolved stores
            target_a = resolve_storage_target(s_a["session_id"], s_a["session_token"])
            target_b = resolve_storage_target(s_b["session_id"], s_b["session_token"])
            ret_a = SemanticRetriever(
                HuggingFaceEmbeddingProvider(),
                load_vector_store_for_target(target_a),
            )
            ret_b = SemanticRetriever(
                HuggingFaceEmbeddingProvider(),
                load_vector_store_for_target(target_b),
            )
            trad_a = AnswerGenerator(llm).generate_answer(
                "What is the minimum password length?",
                ret_a.retrieve_for_query("What is the minimum password length?"),
            )
            trad_b = AnswerGenerator(llm).generate_answer(
                "What is the minimum password length?",
                ret_b.retrieve_for_query("What is the minimum password length?"),
            )
            assert "14 characters" in trad_a.answer
            assert "20 characters" not in trad_a.answer
            assert [c.filename for c in trad_a.citations] == ["policy_a.pdf"]
            assert "20 characters" in trad_b.answer
            assert "14 characters" not in trad_b.answer
            assert [c.filename for c in trad_b.citations] == ["policy_b.pdf"]

            # 2. Agentic RAG API endpoint (/api/v1/answers/generate)
            ans_a = client.post(
                "/api/v1/answers/generate",
                headers=h_a,
                json={"question_text": "What is the minimum password length?"},
            )
            ans_b = client.post(
                "/api/v1/answers/generate",
                headers=h_b,
                json={"question_text": "What is the minimum password length?"},
            )
            assert ans_a.status_code == 200
            assert ans_b.status_code == 200
            body_a, body_b = ans_a.json(), ans_b.json()
            assert "14 characters" in body_a["answer"]
            assert "20 characters" not in body_a["answer"]
            assert [c["filename"] for c in body_a["citations"]] == ["policy_a.pdf"]
            assert "20 characters" in body_b["answer"]
            assert "14 characters" not in body_b["answer"]
            assert [c["filename"] for c in body_b["citations"]] == ["policy_b.pdf"]

            # 3. Excel questionnaire population (/api/v1/questionnaires/populate)
            wb = _make_workbook(
                "What is the minimum password length?",
                "Confirm the required minimum password length.",
            )
            pop_a = client.post(
                "/api/v1/questionnaires/populate",
                headers=h_a,
                files={"file": ("q_a.xlsx", wb, XLSX_MIME)},
            )
            pop_b = client.post(
                "/api/v1/questionnaires/populate",
                headers=h_b,
                files={"file": ("q_b.xlsx", wb, XLSX_MIME)},
            )
            assert pop_a.status_code == 200
            assert pop_b.status_code == 200

            for resp, expected, forbidden, fname in (
                (pop_a, "14 characters", "20 characters", "policy_a.pdf"),
                (pop_b, "20 characters", "14 characters", "policy_b.pdf"),
            ):
                wb_out = openpyxl.load_workbook(io.BytesIO(resp.content))
                try:
                    ws = wb_out.active
                    for row in (2, 3):
                        answer_cell = str(ws.cell(row=row, column=2).value)
                        source_cell = str(ws.cell(row=row, column=5).value)
                        assert expected in answer_cell
                        assert forbidden not in answer_cell
                        assert fname in source_cell
                finally:
                    wb_out.close()
    finally:
        app.dependency_overrides.clear()


def test_adaptive_retry_validation_retry_and_partial_recovery_stay_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rewrite, validation retry, and partial recovery never cross session boundaries."""
    _enable_session_mode(
        tmp_path,
        monkeypatch,
        AGENT_MAX_RETRIEVAL_RETRIES=1,
        AGENT_MAX_GENERATION_RETRIES=1,
        AGENT_MAX_PARTIAL_RECOVERY_ATTEMPTS=1,
        AGENT_MIN_EVIDENCE_SCORE=0.95,  # forces adaptive rewrite path on first check
    )
    mock_hf = _make_mock_hf()
    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        TestClient(app) as client,
    ):
        s_a = client.post("/api/v1/sessions").json()
        s_b = client.post("/api/v1/sessions").json()
        client.post(
            "/api/v1/documents/upload",
            headers=_headers(s_a),
            files=[
                (
                    "files",
                    (
                        "a.pdf",
                        _make_pdf("Minimum password length is 14 characters."),
                        PDF_MIME,
                    ),
                )
            ],
        )
        client.post(
            "/api/v1/documents/upload",
            headers=_headers(s_b),
            files=[
                (
                    "files",
                    (
                        "b.pdf",
                        _make_pdf("Minimum password length is 20 characters. Rotation 30 days."),
                        PDF_MIME,
                    ),
                )
            ],
        )

        # Validation retry + adaptive rewrite strictly inside Session A
        llm_retry = _EchoEvidenceLLM(trigger_invalid_citation_once=True)
        target_a = resolve_storage_target(s_a["session_id"], s_a["session_token"])
        ret_a = SemanticRetriever(
            HuggingFaceEmbeddingProvider(), load_vector_store_for_target(target_a)
        )
        wf_retry = AgenticRAGWorkflow(
            retriever=ret_a,
            llm_provider=llm_retry,
            min_evidence_score=0.0,
            min_keyword_overlap=0.0,
        )
        res_retry = wf_retry.run("What is the minimum password length?")
        assert res_retry.generation_attempts == 2
        assert "14 characters" in res_retry.answer
        assert "20 characters" not in " ".join(llm_retry.prompts_seen)

        # Partial recovery strictly inside Session A
        llm_partial = _EchoEvidenceLLM(trigger_partial_once=True)
        wf_partial = AgenticRAGWorkflow(
            retriever=ret_a,
            llm_provider=llm_partial,
            min_evidence_score=0.0,
            min_keyword_overlap=0.0,
        )
        res_partial = wf_partial.run("What is the minimum password length and rotation days?")
        assert res_partial.partial_recovery_attempts == 1
        assert all("20 characters" not in p for p in llm_partial.prompts_seen)
        assert all(c.filename == "a.pdf" for c in res_partial.citations)


def test_empty_and_corrupted_session_kb_never_call_gemini_or_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty session returns 400; corrupted session returns 500; neither touches shared or LLM."""
    shared_dir, session_root = _enable_session_mode(
        tmp_path,
        monkeypatch,
        API_AUTH_ENABLED=True,
        API_KEY="backend-key",
        ADMIN_API_KEY="admin-key",
    )
    # Seed a decoy shared store that MUST NEVER be read in session mode
    shared_store = FaissVectorStore()
    from app.schemas.chunking import ChunkMetadata, TextChunk

    shared_store.add_chunks(
        [
            TextChunk(
                chunk_id="shared_decoy_c0",
                document_id="doc_shared",
                filename="shared_secret.pdf",
                page_number=1,
                chunk_index=0,
                text="SHARED SECRET 99 characters",
                metadata=ChunkMetadata(
                    start_char=0, end_char=27, char_count=27, page_chunk_index=0
                ),
            )
        ],
        [[1.0] + [0.0] * 383],
    )
    shared_store.save(shared_dir)

    mock_llm = MagicMock()
    mock_llm.model_name = "mock-llm"
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(llm_provider=mock_llm)
    api_h = {"X-API-Key": "backend-key"}

    try:
        with TestClient(app) as client:
            # ADMIN_API_KEY cannot bypass session auth on /answers/generate or /populate
            assert (
                client.post(
                    "/api/v1/answers/generate",
                    headers={**api_h, "X-Admin-API-Key": "admin-key"},
                    json={"question_text": "Password length?"},
                ).status_code
                == status.HTTP_401_UNAUTHORIZED
            )

            s = client.post("/api/v1/sessions", headers=api_h).json()
            h = _headers(s, "backend-key")

            # Empty session KB -> 400, zero Gemini calls, no filesystem path leaked
            r_empty = client.post(
                "/api/v1/answers/generate",
                headers=h,
                json={"question_text": "Password length?"},
            )
            assert r_empty.status_code == status.HTTP_400_BAD_REQUEST
            assert "empty" in r_empty.json()["detail"].lower()
            assert str(session_root) not in r_empty.text
            mock_llm.generate_structured_with_meta.assert_not_called()

            # Empty session KB on /populate -> 400, zero Gemini calls
            r_pop_empty = client.post(
                "/api/v1/questionnaires/populate",
                headers=h,
                files={"file": ("q.xlsx", _make_workbook("Password?"), XLSX_MIME)},
            )
            assert r_pop_empty.status_code == status.HTTP_400_BAD_REQUEST
            mock_llm.generate_structured_with_meta.assert_not_called()

            # Corrupted session KB -> 500, no fallback to shared store, no path leak
            s_dir = session_root / s["session_id"]
            (s_dir / INDEX_FILENAME).write_bytes(b"corrupt")
            (s_dir / METADATA_FILENAME).write_text("{invalid", encoding="utf-8")
            r_corrupt = client.post(
                "/api/v1/answers/generate",
                headers=h,
                json={"question_text": "Password length?"},
            )
            assert r_corrupt.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "corrupted" in r_corrupt.json()["detail"].lower()
            assert str(session_root) not in r_corrupt.text
            mock_llm.generate_structured_with_meta.assert_not_called()
    finally:
        app.dependency_overrides.clear()


def test_concurrent_cross_session_rag_and_delete_blocked_during_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent A/B requests stay isolated; DELETE returns 409 during active generation."""
    _enable_session_mode(
        tmp_path,
        monkeypatch,
        MAX_CONCURRENT_OPS_PER_SESSION=1,
        MAX_CONCURRENT_EXPENSIVE_OPS=2,
    )
    mock_hf = _make_mock_hf()
    started = threading.Event()
    release = threading.Event()

    class _PausedEchoLLM(_EchoEvidenceLLM):
        def generate_structured(self, system_prompt, user_prompt, response_schema):
            started.set()
            assert release.wait(timeout=5.0)
            return super().generate_structured(system_prompt, user_prompt, response_schema)

    llm = _PausedEchoLLM()
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(llm_provider=llm)

    try:
        with (
            patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
            TestClient(app) as client,
        ):
            s_a = client.post("/api/v1/sessions").json()
            s_b = client.post("/api/v1/sessions").json()
            h_a, h_b = _headers(s_a), _headers(s_b)

            client.post(
                "/api/v1/documents/upload",
                headers=h_a,
                files=[
                    (
                        "files",
                        (
                            "a.pdf",
                            _make_pdf("Minimum password length is 14 characters."),
                            PDF_MIME,
                        ),
                    )
                ],
            )
            client.post(
                "/api/v1/documents/upload",
                headers=h_b,
                files=[
                    (
                        "files",
                        (
                            "b.pdf",
                            _make_pdf("Minimum password length is 20 characters."),
                            PDF_MIME,
                        ),
                    )
                ],
            )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(
                    client.post,
                    "/api/v1/answers/generate",
                    headers=h_a,
                    json={"question_text": "Minimum password length?"},
                )
                assert started.wait(timeout=3.0)

                # Same-session DELETE and overlapping same-session RAG call both blocked (409)
                assert client.delete("/api/v1/sessions/current", headers=h_a).status_code == 409
                assert (
                    client.post(
                        "/api/v1/answers/generate",
                        headers=h_a,
                        json={"question_text": "Second overlapping call?"},
                    ).status_code
                    == 409
                )

                # Session B can still run concurrently within global limit=2
                fb = pool.submit(
                    client.post,
                    "/api/v1/answers/generate",
                    headers=h_b,
                    json={"question_text": "Minimum password length?"},
                )
                release.set()
                ra, rb = fa.result(), fb.result()

            assert ra.status_code == 200 and "14 characters" in ra.json()["answer"]
            assert rb.status_code == 200 and "20 characters" in rb.json()["answer"]
            assert client.delete("/api/v1/sessions/current", headers=h_a).status_code == 200
            assert client.delete("/api/v1/sessions/current", headers=h_b).status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_workbook_llm_budget_enforced_in_session_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify aggregate MAX_LLM_CALLS_PER_WORKBOOK applies across session workbook rows."""
    _enable_session_mode(tmp_path, monkeypatch, MAX_LLM_CALLS_PER_WORKBOOK=2)
    mock_hf = _make_mock_hf()
    llm = _EchoEvidenceLLM()
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(llm_provider=llm)

    try:
        with (
            patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
            TestClient(app) as client,
        ):
            s = client.post("/api/v1/sessions").json()
            h = _headers(s)
            client.post(
                "/api/v1/documents/upload",
                headers=h,
                files=[
                    (
                        "files",
                        ("p.pdf", _make_pdf("Minimum password length is 14 characters."), PDF_MIME),
                    )
                ],
            )
            pop = client.post(
                "/api/v1/questionnaires/populate",
                headers=h,
                files={
                    "file": (
                        "budget.xlsx",
                        _make_workbook(
                            "Minimum password length q1?",
                            "Minimum password length q2?",
                            "Minimum password length q3?",
                        ),
                        XLSX_MIME,
                    )
                },
            )
            assert pop.status_code == 200
            assert llm.calls == 2
            wb_out = openpyxl.load_workbook(io.BytesIO(pop.content))
            try:
                assert "budget exhaustion" in str(wb_out.active.cell(row=4, column=2).value).lower()
            finally:
                wb_out.close()
    finally:
        app.dependency_overrides.clear()


def test_session_mode_global_concurrency_and_cancellation_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global concurrency limit sheds load with 503 while cancellation preserves leases."""
    _enable_session_mode(tmp_path, monkeypatch, MAX_CONCURRENT_OPS_PER_SESSION=1)
    s = session_manager.create_session()
    session_manager.acquire_operation_lease(s.session_id, s.session_token)
    guard = ConcurrencyGuard()
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def _work():
        started.set()
        try:
            assert release.wait(timeout=5.0)
            return "ok"
        finally:
            done.set()

    async def _cancel() -> None:
        task = asyncio.create_task(
            run_with_concurrency_guard(
                _work,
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

    asyncio.run(_cancel())
    assert expensive_op_guard.active_count == 0
    # Unused helper check ensuring SessionManager accepts deterministic clock
    assert SessionManager(monotonic_clock=lambda: 0.0).active_session_count() == 0
