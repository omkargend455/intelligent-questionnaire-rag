"""Phase 13.4 tests: cleanup scheduler, orphan cleanup, storage quotas, reservations, and leaks."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.main import _session_cleanup_loop, app, create_application
from app.services.embeddings import EmbeddingGenerationError
from app.services.session_manager import (
    SessionAuthError,
    SessionManager,
    SessionStorageError,
    SessionStorageLimitError,
    measure_dir_bytes,
    session_manager,
)
from app.services.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FaissVectorStore,
    VectorStoreError,
    acquire_dir_lock,
    dir_lock_registry_size,
)

PDF_MIME = "application/pdf"


def _make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _make_mock_hf() -> MagicMock:
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.side_effect = lambda texts: [vec for _ in texts]
    return mock_hf


def _enable_sessions(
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


def test_storage_settings_defaults_and_validation() -> None:
    """Verify Phase 13.4 defaults and per-session <= total storage validation."""
    defaults = Settings(_env_file=None)
    assert defaults.MAX_SESSION_STORAGE_BYTES == 104857600
    assert defaults.MAX_TOTAL_SESSION_STORAGE_BYTES == 1073741824
    assert defaults.MIN_FREE_DISK_BYTES == 536870912

    with pytest.raises(ValidationError, match="MAX_SESSION_STORAGE_BYTES"):
        Settings(
            _env_file=None,
            MAX_SESSION_STORAGE_BYTES=200_000,
            MAX_TOTAL_SESSION_STORAGE_BYTES=100_000,
        )


def test_cleanup_scheduler_starts_only_in_session_mode_and_shuts_down_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduler is absent when disabled and starts/stops cleanly when enabled."""
    dev_cfg = Settings(_env_file=None, SESSION_MODE_ENABLED=False)
    dev_app = create_application(dev_cfg)
    with TestClient(dev_app):
        assert dev_app.state.session_cleanup_task is None
        assert not session_manager.has_process_lock()

    _enable_sessions(tmp_path, monkeypatch, SESSION_CLEANUP_INTERVAL_SECONDS=300)
    sess_cfg = Settings(
        _env_file=None,
        SESSION_MODE_ENABLED=True,
        SESSION_STORAGE_DIR=str(tmp_path / "session_store"),
        VECTOR_STORE_DIR=str(tmp_path / "shared_vector_store"),
        SESSION_CLEANUP_INTERVAL_SECONDS=300,
    )
    sess_app = create_application(sess_cfg)
    with TestClient(sess_app):
        task = sess_app.state.session_cleanup_task
        assert task is not None
        assert not task.done()
        assert session_manager.has_process_lock()

    assert task.done()
    assert not session_manager.has_process_lock()


def test_cleanup_scheduler_survives_errors_and_exits_on_stop_event() -> None:
    """A transient exception during cleanup never terminates the periodic loop."""
    calls = [0]
    two_runs = asyncio.Event()

    mgr = MagicMock()

    def _flaky_purge():
        calls[0] += 1
        if calls[0] == 1:
            raise OSError("Simulated transient cleanup error")
        two_runs.set()
        return ([], 0)

    mgr.purge_expired_sessions.side_effect = _flaky_purge

    async def _run_loop() -> None:
        stop_event = asyncio.Event()
        task = asyncio.create_task(_session_cleanup_loop(stop_event, 0.02, mgr))
        await asyncio.wait_for(two_runs.wait(), timeout=2.0)
        stop_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert task.done()

    asyncio.run(_run_loop())
    assert calls[0] >= 2


def test_expiry_active_lease_deferral_and_failed_deletion_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idle/abs expiry, lease deferral, invalidation on error, and retry queue."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        SESSION_IDLE_TIMEOUT_SECONDS=60,
        SESSION_MAX_LIFETIME_SECONDS=120,
    )
    mono = [100.0]
    mgr = SessionManager(monotonic_clock=lambda: mono[0])

    s_idle = mgr.create_session()
    s_leased = mgr.create_session()
    s_fail = mgr.create_session()

    # Keep s_leased active while s_idle and s_fail expire
    mgr.acquire_operation_lease(s_leased.session_id, s_leased.session_token)
    mono[0] += 65.0

    # Expired sessions cannot start new operations
    with pytest.raises(SessionAuthError):
        mgr.acquire_operation_lease(s_idle.session_id, s_idle.session_token)

    real_rmtree = __import__("shutil").rmtree

    def _fail_once_for_s_fail(path):
        if Path(path).name == s_fail.session_id:
            raise OSError("Simulated busy file lock")
        return real_rmtree(path)

    with patch("app.services.session_manager.shutil.rmtree", side_effect=_fail_once_for_s_fail):
        cleaned, deferred = mgr.purge_expired_sessions()

    assert s_idle.session_id in cleaned
    assert deferred == 1
    assert mgr.pending_cleanup_count() == 1
    # Failed deletion MUST NOT make invalidated session reusable
    with pytest.raises(SessionAuthError):
        mgr.authenticate(s_fail.session_id, s_fail.session_token)
    assert mgr.resolve_session_dir(s_fail.session_id).exists()

    # Release lease and allow retry -> both s_leased and s_fail cleaned cleanly
    mgr.release_operation_lease(s_leased.session_id)
    cleaned_retry, deferred_retry = mgr.purge_expired_sessions()
    assert s_fail.session_id in cleaned_retry
    assert s_leased.session_id in cleaned_retry
    assert deferred_retry == 0
    assert mgr.pending_cleanup_count() == 0
    assert not mgr.resolve_session_dir(s_fail.session_id).exists()
    assert not mgr.resolve_session_dir(s_leased.session_id).exists()


def test_orphan_cleanup_respects_lock_preserves_unrelated_and_vector_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup orphan cleanup removes only valid orphans when holding the exclusive OS lock."""
    shared_dir, session_root = _enable_sessions(tmp_path, monkeypatch)
    shared_dir.mkdir(parents=True)
    shared_marker = shared_dir / "index.faiss"
    shared_marker.write_bytes(b"shared-index-bytes")

    session_root.mkdir(parents=True)
    orphan_id = "sess_" + "a" * 32
    orphan_dir = session_root / orphan_id
    orphan_dir.mkdir()
    (orphan_dir / "index.faiss").write_bytes(b"orphan")

    unrelated_dir = session_root / "notes_keep_me"
    unrelated_dir.mkdir()
    unrelated_file = session_root / "keep.txt"
    unrelated_file.write_text("keep", encoding="utf-8")

    # Without process ownership lock -> NO destructive cleanup
    mgr_other = SessionManager()
    assert mgr_other.cleanup_orphaned_sessions() == []
    assert orphan_dir.exists()

    # First manager holds lock; second manager MUST fail to acquire and skip cleanup
    mgr_owner = SessionManager()
    assert mgr_owner.acquire_process_lock() is True
    try:
        assert mgr_other.acquire_process_lock() is False
        assert mgr_other.cleanup_orphaned_sessions() == []
        assert orphan_dir.exists()

        # Live session must never be treated as orphan
        live = mgr_owner.create_session()
        removed = mgr_owner.cleanup_orphaned_sessions()
        assert removed == [orphan_id]
        assert not orphan_dir.exists()
        assert mgr_owner.resolve_session_dir(live.session_id).exists()
        assert unrelated_dir.exists()
        assert unrelated_file.exists()
        assert shared_marker.read_bytes() == b"shared-index-bytes"
    finally:
        mgr_owner.release_process_lock()


def test_storage_limits_low_disk_and_concurrent_reservations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-session (413), aggregate (507), low disk (507), and concurrent reservation cap."""
    _, session_root = _enable_sessions(
        tmp_path,
        monkeypatch,
        MAX_SESSION_STORAGE_BYTES=10_000,
        MAX_TOTAL_SESSION_STORAGE_BYTES=15_000,
        MIN_FREE_DISK_BYTES=5_000,
    )
    free_bytes = [100_000]
    mgr = SessionManager(disk_free_bytes_fn=lambda _: free_bytes[0])

    s1 = mgr.create_session()
    s2 = mgr.create_session()

    # Include orphaned directory bytes in aggregate storage accounting
    orphan = session_root / ("sess_" + "b" * 32)
    orphan.mkdir()
    (orphan / "stale.bin").write_bytes(b"x" * 2000)

    # Low free disk rejected
    free_bytes[0] = 6_000
    with pytest.raises(SessionStorageLimitError) as exc_disk:
        mgr.reserve_storage(s1.session_id, 2_000)
    assert exc_disk.value.status_code == 507

    # Per-session limit rejected (413)
    free_bytes[0] = 100_000
    with pytest.raises(SessionStorageLimitError) as exc_sess:
        mgr.reserve_storage(s1.session_id, 11_000)
    assert exc_sess.value.status_code == 413

    # Concurrent reservations cannot bypass aggregate cap (2000 orphan + 2*8000 = 18000 > 15000)
    def _try_reserve(sid: str) -> int:
        try:
            return mgr.reserve_storage(sid, 8_000)
        except SessionStorageLimitError:
            return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_try_reserve, [s1.session_id, s2.session_id]))

    assert sorted(results) == [0, 8_000]
    assert mgr.reserved_storage_bytes() == 8_000

    # Release restores full bookkeeping to zero
    winner = s1.session_id if results[0] == 8_000 else s2.session_id
    mgr.release_storage_reservation(winner, 8_000)
    assert mgr.reserved_storage_bytes() == 0


def test_measure_dir_bytes_ignores_symlinks_and_includes_temp_files(tmp_path: Path) -> None:
    """Storage measurement counts regular/tmp/bak files and ignores symlinks safely."""
    target = tmp_path / "sess_dir"
    target.mkdir()
    (target / INDEX_FILENAME).write_bytes(b"a" * 100)
    (target / f"{METADATA_FILENAME}.tmp").write_bytes(b"b" * 50)
    (target / f"{INDEX_FILENAME}.bak").write_bytes(b"c" * 25)
    assert measure_dir_bytes(target) == 175

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"z" * 10_000)
    link = target / "escape.link"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation not permitted on this Windows environment")
    assert measure_dir_bytes(target) == 175


def test_upload_enforces_storage_limit_and_releases_reservation_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload rejects over-limit before embedding and releases reservations on error."""
    _, session_root = _enable_sessions(
        tmp_path,
        monkeypatch,
        MAX_SESSION_STORAGE_BYTES=2000,
        MAX_TOTAL_SESSION_STORAGE_BYTES=100_000,
        MIN_FREE_DISK_BYTES=1024,
    )
    mock_hf = _make_mock_hf()
    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        patch.object(session_manager, "_disk_free", return_value=10**9),
        TestClient(app) as client,
    ):
        s = client.post("/api/v1/sessions").json()
        headers = {
            "X-Session-ID": s["session_id"],
            "X-Session-Token": s["session_token"],
        }

        # First upload exceeds 2000-byte per-session limit before embedding
        r_over = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files=[("files", ("doc.pdf", _make_pdf("Too large for tiny quota."), PDF_MIME))],
        )
        assert r_over.status_code == status.HTTP_413_CONTENT_TOO_LARGE
        assert session_manager.reserved_storage_bytes() == 0
        mock_hf.embed_documents.assert_not_called()

        # Increase limit, fail embedding, ensure reservation released & index untouched
        monkeypatch.setattr(settings, "MAX_SESSION_STORAGE_BYTES", 100_000)
        with patch(
            "app.services.embeddings.HuggingFaceEmbeddingProvider.embed_chunks",
            side_effect=EmbeddingGenerationError("boom"),
        ):
            r_err = client.post(
                "/api/v1/documents/upload",
                headers=headers,
                files=[("files", ("doc.pdf", _make_pdf("Valid text."), PDF_MIME))],
            )
        assert r_err.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert session_manager.reserved_storage_bytes() == 0
        assert not (session_root / s["session_id"] / INDEX_FILENAME).exists()


def test_faiss_save_enforces_staged_size_limit_without_corrupting_existing(tmp_path: Path) -> None:
    """FaissVectorStore.save aborts before os.replace if staged files exceed max_dir_bytes."""
    store = FaissVectorStore()
    from app.schemas.chunking import ChunkMetadata, TextChunk

    chunk = TextChunk(
        chunk_id="c1",
        document_id="d1",
        filename="p.pdf",
        page_number=1,
        chunk_index=0,
        text="hello",
        metadata=ChunkMetadata(start_char=0, end_char=5, char_count=5, page_chunk_index=0),
    )
    store.add_chunks([chunk], [[1.0] + [0.0] * 383])
    store.save(tmp_path)

    chunk2 = TextChunk(
        chunk_id="c2",
        document_id="d2",
        filename="p2.pdf",
        page_number=1,
        chunk_index=0,
        text="world",
        metadata=ChunkMetadata(start_char=0, end_char=5, char_count=5, page_chunk_index=0),
    )
    store.add_chunks([chunk2], [[0.0, 1.0] + [0.0] * 382])
    with pytest.raises(VectorStoreError):
        store.save(tmp_path, max_dir_bytes=100)

    # Original persisted store remains valid with 1 vector and no leftover .tmp/.bak files
    reloaded = FaissVectorStore.load(tmp_path)
    assert reloaded.total_vectors == 1
    assert not (tmp_path / f"{INDEX_FILENAME}.tmp").exists()
    assert not (tmp_path / f"{INDEX_FILENAME}.bak").exists()


def test_repeated_session_churn_does_not_leak_dir_locks(tmp_path: Path) -> None:
    """Ref-counted acquire_dir_lock reclaims unused entries across repeated create/delete."""
    base_count = dir_lock_registry_size()
    for i in range(25):
        d = tmp_path / f"sess_{i:032x}"
        with acquire_dir_lock(d):
            pass
    assert dir_lock_registry_size() == base_count


def test_path_traversal_cannot_escape_session_storage_during_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed session IDs and non-matching directory names are never deleted."""
    _, session_root = _enable_sessions(tmp_path, monkeypatch)
    session_root.mkdir(parents=True)
    mgr = SessionManager()
    assert mgr.acquire_process_lock() is True
    try:
        with pytest.raises(SessionStorageError):
            mgr.resolve_session_dir("../shared_vector_store")

        safe_dir = session_root / "sess_not_hex_keep"
        safe_dir.mkdir()
        assert mgr.cleanup_orphaned_sessions() == []
        assert safe_dir.exists()
    finally:
        mgr.release_process_lock()


def test_reservation_released_even_when_worker_cancelled_mid_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reservation release happens cleanly when worker finishes after cancellation."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        MAX_SESSION_STORAGE_BYTES=100_000,
        MAX_TOTAL_SESSION_STORAGE_BYTES=200_000,
        MIN_FREE_DISK_BYTES=1024,
    )
    mgr = SessionManager(disk_free_bytes_fn=lambda _: 10**9)
    s = mgr.create_session()
    reserved = mgr.reserve_storage(s.session_id, 5_000)
    assert mgr.reserved_storage_bytes() == 5_000

    started = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def _worker() -> None:
        started.set()
        try:
            assert release.wait(timeout=5.0)
        finally:
            mgr.release_storage_reservation(s.session_id, reserved)
            done.set()

    async def _run() -> None:
        task = asyncio.create_task(asyncio.to_thread(_worker))
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        assert mgr.reserved_storage_bytes() == 5_000
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert done.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while mgr.reserved_storage_bytes() != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert mgr.reserved_storage_bytes() == 0

    asyncio.run(_run())


def test_lifespan_refuses_session_mode_startup_when_process_lock_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session-mode backend must fail fast if another process holds the ownership lock."""
    _enable_sessions(tmp_path, monkeypatch)
    other_mgr = SessionManager()
    assert other_mgr.acquire_process_lock() is True
    try:
        sess_cfg = Settings(
            _env_file=None,
            SESSION_MODE_ENABLED=True,
            SESSION_STORAGE_DIR=str(tmp_path / "session_store"),
            VECTOR_STORE_DIR=str(tmp_path / "shared_vector_store"),
            SESSION_CLEANUP_INTERVAL_SECONDS=300,
        )
        sess_app = create_application(sess_cfg)
        with pytest.raises(RuntimeError, match="ownership lock"):
            with TestClient(sess_app):
                pass
    finally:
        other_mgr.release_process_lock()


def test_staged_write_exceeding_aggregate_storage_rejected_before_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aggregate storage pre-commit check rejects oversized staged writes and cleans tmp files."""
    _, session_root = _enable_sessions(
        tmp_path,
        monkeypatch,
        MAX_SESSION_STORAGE_BYTES=2_000_000,
        MAX_TOTAL_SESSION_STORAGE_BYTES=10_000,
        MIN_FREE_DISK_BYTES=1024,
    )
    created = session_manager.create_session()
    store_dir = session_manager.resolve_session_dir(created.session_id)
    # Seed unrelated existing session usage near the aggregate cap.
    (session_root / "existing_usage.bin").write_bytes(b"x" * 9_000)

    mock_hf = _make_mock_hf()
    with patch("app.services.embeddings._get_cached_hf_embeddings", return_value=mock_hf):
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/documents/upload",
                headers={
                    "X-Session-ID": created.session_id,
                    "X-Session-Token": created.session_token,
                },
                files=[("files", ("big.pdf", _make_pdf("Some policy content."), PDF_MIME))],
            )

    assert resp.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
    assert not (store_dir / INDEX_FILENAME).exists()
    assert not (store_dir / METADATA_FILENAME).exists()
    assert not (store_dir / f"{INDEX_FILENAME}.tmp").exists()
    assert not (store_dir / f"{METADATA_FILENAME}.tmp").exists()
    assert not (store_dir / f"{INDEX_FILENAME}.bak").exists()
    assert session_manager.reserved_storage_bytes() == 0

    # Also verify FaissVectorStore.save() rejects via pre_commit_check when staging pushes
    # actual on-disk usage over MAX_TOTAL_SESSION_STORAGE_BYTES (even without reservation).
    from app.schemas.chunking import ChunkMetadata, TextChunk

    store = FaissVectorStore()
    chunk = TextChunk(
        chunk_id="c_precommit",
        document_id="doc_precommit",
        filename="p.pdf",
        page_number=1,
        chunk_index=0,
        text="A" * 500,
        metadata=ChunkMetadata(
            start_char=0,
            end_char=500,
            char_count=500,
            page_chunk_index=0,
        ),
    )
    store.add_chunks([chunk], [[1.0] + [0.0] * 383])
    with pytest.raises(VectorStoreError) as exc_info:
        store.save(
            store_dir,
            max_dir_bytes=2_000_000,
            pre_commit_check=session_manager.verify_total_storage_within_limit,
        )
    assert isinstance(exc_info.value.__cause__, SessionStorageLimitError)
    assert exc_info.value.__cause__.status_code == 507
    assert not (store_dir / INDEX_FILENAME).exists()
    assert not (store_dir / f"{INDEX_FILENAME}.tmp").exists()
    assert not (store_dir / f"{METADATA_FILENAME}.tmp").exists()
    assert not (store_dir / f"{INDEX_FILENAME}.bak").exists()
