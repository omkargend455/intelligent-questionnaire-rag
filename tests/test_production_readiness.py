"""Production-readiness regression tests for event loop, concurrency, limits, config, and demo."""

import asyncio
import io
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openpyxl
import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient

import app as app_package
from app.api.routes.answers import get_agentic_rag_workflow
from app.core.config import Settings, settings
from app.core.rate_limit import (
    ConcurrencyGuard,
    SlidingWindowRateLimiter,
    expensive_op_guard,
    run_with_concurrency_guard,
)
from app.main import app, create_application
from app.schemas.answer import AnswerGenerationResponse
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.vector_store import FaissVectorStore
from frontend import config as frontend_config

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


def _make_workbook(question_count: int) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Question"])
    for i in range(1, question_count + 1):
        ws.append([f"Security control question #{i}?"])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _make_answer(question_text: str, question_id: str | None = None) -> AnswerGenerationResponse:
    return AnswerGenerationResponse(
        question_id=question_id,
        question_text=question_text,
        answer="Yes, enforced.",
        status="answered",
        evidence_sufficiency="strong",
        evidence_explanation="Verified in test policy.",
        citations=[],
        model_name="test-model",
        retrieved_chunk_count=1,
        retrieval_attempts=1,
        generation_attempts=1,
        partial_recovery_attempts=0,
        llm_calls_used=1,
        validation_passed=True,
        workflow_outcome="answered",
    )


def _make_mock_hf_client() -> MagicMock:
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.side_effect = lambda texts: [vec for _ in texts]
    return mock_hf


def test_health_endpoints_stay_responsive_during_slow_answer_and_populate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm /health, /health/live, and /health/ready respond while sync RAG work blocks."""
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "vector_store"))
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", False)

    started = threading.Event()
    release = threading.Event()

    workflow = MagicMock()

    def _blocking_run(**kwargs):
        started.set()
        assert release.wait(timeout=5.0), "Test gate was not released in time"
        return _make_answer(kwargs["question_text"], kwargs.get("question_id"))

    workflow.run.side_effect = _blocking_run
    workflow.retriever.retrieve_for_questions.side_effect = (
        lambda questions, **_: [SimpleNamespace(retrieved_chunks=[]) for _ in questions]
    )
    app.dependency_overrides[get_agentic_rag_workflow] = lambda: workflow

    async def _exercise_generate_and_populate() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            # 1. Slow /api/v1/answers/generate
            gen_task = asyncio.create_task(
                ac.post(
                    "/api/v1/answers/generate",
                    headers={"X-Request-ID": "gen_corr_1"},
                    json={"question_text": "Is MFA enforced?"},
                )
            )
            while not started.is_set():
                await asyncio.sleep(0.01)

            for probe_path in ("/health", "/health/live", "/health/ready"):
                probe = await ac.get(probe_path, timeout=2.0)
                assert probe.status_code == status.HTTP_200_OK
                assert "X-Request-ID" in probe.headers

            release.set()
            gen_resp = await gen_task
            assert gen_resp.status_code == status.HTTP_200_OK
            assert gen_resp.headers["X-Request-ID"] == "gen_corr_1"
            assert gen_resp.json()["status"] == "answered"

            # 2. Slow /api/v1/questionnaires/populate
            started.clear()
            release.clear()
            xlsx_bytes = _make_workbook(1)
            pop_task = asyncio.create_task(
                ac.post(
                    "/api/v1/questionnaires/populate",
                    headers={"X-Request-ID": "pop_corr_1"},
                    files={"file": ("q.xlsx", xlsx_bytes, XLSX_MIME)},
                )
            )
            while not started.is_set():
                await asyncio.sleep(0.01)

            probe_live = await ac.get("/health/live", timeout=2.0)
            probe_ready = await ac.get("/health/ready", timeout=2.0)
            assert probe_live.status_code == status.HTTP_200_OK
            assert probe_ready.status_code == status.HTTP_200_OK

            release.set()
            pop_resp = await pop_task
            assert pop_resp.status_code == status.HTTP_200_OK
            assert pop_resp.headers["X-Request-ID"] == "pop_corr_1"
            assert pop_resp.content.startswith(b"PK\x03\x04")

    try:
        asyncio.run(_exercise_generate_and_populate())
    finally:
        app.dependency_overrides.clear()


def test_concurrent_document_uploads_do_not_lose_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm serialized read-modify-write preserves both documents uploaded concurrently."""
    store_dir = tmp_path / "vector_store"
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(store_dir))
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DEMO_MODE", False)

    mock_hf = _make_mock_hf_client()
    original_embed_chunks = HuggingFaceEmbeddingProvider.embed_chunks

    def _delayed_embed(self, chunks, batch_size=None):
        # Artificial delay widens the race window that would drop updates without the dir lock.
        time.sleep(0.08)
        return original_embed_chunks(self, chunks, batch_size=batch_size)

    pdf_a = _make_pdf("Concurrent policy Alpha content.")
    pdf_b = _make_pdf("Concurrent policy Beta content.")

    with (
        patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
        patch.object(HuggingFaceEmbeddingProvider, "embed_chunks", _delayed_embed),
    ):
        with TestClient(app) as client:

            def _upload(item: tuple[str, bytes]):
                name, payload = item
                return client.post(
                    "/api/v1/documents/upload",
                    files=[("files", (name, payload, PDF_MIME))],
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(_upload, [("alpha.pdf", pdf_a), ("beta.pdf", pdf_b)]))

    assert all(r.status_code == status.HTTP_200_OK for r in responses)
    loaded = FaissVectorStore.load(store_dir)
    assert loaded.total_vectors == 2
    assert len(loaded.indexed_document_ids) == 2


def test_max_questions_per_workbook_boundaries_and_blocks_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MAX_QUESTIONS_PER_WORKBOOK defaults to 25 and rejects before retrieval/LLM."""
    monkeypatch.delenv("MAX_QUESTIONS_PER_WORKBOOK", raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.MAX_QUESTIONS_PER_WORKBOOK == 25
    monkeypatch.setattr(settings, "MAX_QUESTIONS_PER_WORKBOOK", 25)
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", False)

    workflow = MagicMock()
    workflow.retriever.retrieve_for_questions.side_effect = (
        lambda questions, **_: [SimpleNamespace(retrieved_chunks=[]) for _ in questions]
    )
    workflow.run.side_effect = lambda **kw: _make_answer(
        kw["question_text"], kw.get("question_id")
    )
    app.dependency_overrides[get_agentic_rag_workflow] = lambda: workflow

    try:
        with TestClient(app) as client:
            wb_25 = _make_workbook(25)
            up_ok = client.post(
                "/api/v1/questionnaires/upload",
                files={"file": ("ok_25.xlsx", wb_25, XLSX_MIME)},
            )
            assert up_ok.status_code == status.HTTP_200_OK
            assert up_ok.json()["metadata"]["total_questions"] == 25

            pop_ok = client.post(
                "/api/v1/questionnaires/populate",
                files={"file": ("ok_25.xlsx", wb_25, XLSX_MIME)},
            )
            assert pop_ok.status_code == status.HTTP_200_OK
            assert workflow.run.call_count == 25

            workflow.reset_mock()
            wb_26 = _make_workbook(26)
            up_err = client.post(
                "/api/v1/questionnaires/upload",
                files={"file": ("too_many_26.xlsx", wb_26, XLSX_MIME)},
            )
            assert up_err.status_code == status.HTTP_400_BAD_REQUEST
            assert "25 questions" in up_err.json()["detail"]

            pop_err = client.post(
                "/api/v1/questionnaires/populate",
                files={"file": ("too_many_26.xlsx", wb_26, XLSX_MIME)},
            )
            assert pop_err.status_code == status.HTTP_400_BAD_REQUEST
            assert "25 questions" in pop_err.json()["detail"]
            workflow.retriever.retrieve_for_questions.assert_not_called()
            workflow.run.assert_not_called()

            # Custom configurable limit
            monkeypatch.setattr(settings, "MAX_QUESTIONS_PER_WORKBOOK", 2)
            custom_err = client.post(
                "/api/v1/questionnaires/upload",
                files={"file": ("three.xlsx", _make_workbook(3), XLSX_MIME)},
            )
            assert custom_err.status_code == status.HTTP_400_BAD_REQUEST
            assert "2 questions" in custom_err.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_production_vs_development_docs_and_version_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify docs are disabled in production, enabled in dev, overridable, and VERSION matches."""
    monkeypatch.delenv("API_DOCS_ENABLED", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("VERSION", raising=False)

    dev_cfg = Settings(_env_file=None, ENVIRONMENT="development")
    prod_cfg = Settings(_env_file=None, ENVIRONMENT="production")
    prod_override_cfg = Settings(_env_file=None, ENVIRONMENT="production", API_DOCS_ENABLED=True)
    dev_override_cfg = Settings(_env_file=None, ENVIRONMENT="development", API_DOCS_ENABLED=False)
    blank_docs_cfg = Settings(_env_file=None, ENVIRONMENT="production", API_DOCS_ENABLED="")

    assert dev_cfg.docs_enabled is True
    assert prod_cfg.docs_enabled is False
    assert prod_override_cfg.docs_enabled is True
    assert dev_override_cfg.docs_enabled is False
    assert blank_docs_cfg.API_DOCS_ENABLED is None
    assert blank_docs_cfg.docs_enabled is False
    assert app_package.__version__ == dev_cfg.VERSION == "0.7.0"

    prod_client = TestClient(create_application(prod_cfg))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert prod_client.get(path).status_code == status.HTTP_404_NOT_FOUND
    assert prod_client.get("/health").status_code == status.HTTP_200_OK

    dev_client = TestClient(create_application(dev_cfg))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert dev_client.get(path).status_code == status.HTTP_200_OK

    prod_override_client = TestClient(create_application(prod_override_cfg))
    assert prod_override_client.get("/docs").status_code == status.HTTP_200_OK


def test_demo_mode_blocks_public_uploads_without_weakening_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DEMO_MODE blocks uploads even with valid API key unless valid admin key supplied."""
    store_dir = tmp_path / "vector_store"
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(store_dir))
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "API_KEY", "public-api-key")
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "")

    pdf_bytes = _make_pdf("Admin uploaded policy content.")
    mock_hf = _make_mock_hf_client()

    with patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf):
        with TestClient(app) as client:
            # Missing API key -> 401 (auth never weakened)
            r_no_key = client.post(
                "/api/v1/documents/upload",
                files=[("files", ("doc.pdf", pdf_bytes, PDF_MIME))],
            )
            assert r_no_key.status_code == status.HTTP_401_UNAUTHORIZED

            # Valid API key, DEMO_MODE=true, no ADMIN_API_KEY -> 403
            with patch(
                "app.api.routes.documents.read_and_validate_upload"
            ) as mock_read_upload:
                r_blocked = client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": "public-api-key"},
                    files=[("files", ("doc.pdf", pdf_bytes, PDF_MIME))],
                )
            assert r_blocked.status_code == status.HTTP_403_FORBIDDEN
            assert "demo mode" in r_blocked.json()["detail"].lower()
            mock_read_upload.assert_not_called()

            # Enable explicit admin indexing with a separate key
            monkeypatch.setattr(settings, "ADMIN_API_KEY", "separate-admin-key")

            # Valid admin key WITHOUT API key -> still 401
            r_admin_only = client.post(
                "/api/v1/documents/upload",
                headers={"X-Admin-API-Key": "separate-admin-key"},
                files=[("files", ("doc.pdf", pdf_bytes, PDF_MIME))],
            )
            assert r_admin_only.status_code == status.HTTP_401_UNAUTHORIZED

            # Valid API key with WRONG admin key -> 403
            r_wrong_admin = client.post(
                "/api/v1/documents/upload",
                headers={
                    "X-API-Key": "public-api-key",
                    "X-Admin-API-Key": "wrong-admin-key",
                },
                files=[("files", ("doc.pdf", pdf_bytes, PDF_MIME))],
            )
            assert r_wrong_admin.status_code == status.HTTP_403_FORBIDDEN

            # Both valid keys -> 200 and indexed
            r_admin_ok = client.post(
                "/api/v1/documents/upload",
                headers={
                    "X-API-Key": "public-api-key",
                    "X-Admin-API-Key": "separate-admin-key",
                },
                files=[("files", ("doc.pdf", pdf_bytes, PDF_MIME))],
            )
            assert r_admin_ok.status_code == status.HTTP_200_OK
            assert r_admin_ok.json()["indexing_status"] == "indexed"


def test_resource_protection_defaults_and_early_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify local dev vs production env limits, overrides, and early file-count rejection."""
    for env_key in (
        "MAX_UPLOAD_SIZE_BYTES",
        "MAX_UPLOAD_FILES_PER_REQUEST",
        "MAX_PDF_PAGES",
        "MAX_QUESTIONS_PER_WORKBOOK",
        "MAX_LLM_CALLS_PER_WORKBOOK",
    ):
        monkeypatch.delenv(env_key, raising=False)

    dev_defaults = Settings(_env_file=None)
    assert dev_defaults.MAX_UPLOAD_SIZE_BYTES == 52428800
    assert dev_defaults.MAX_UPLOAD_FILES_PER_REQUEST == 10
    assert dev_defaults.MAX_PDF_PAGES == 1000
    assert dev_defaults.MAX_QUESTIONS_PER_WORKBOOK == 25
    assert dev_defaults.MAX_LLM_CALLS_PER_WORKBOOK == 60

    # Production template carries hardened values without secrets
    repo_root = Path(__file__).resolve().parent.parent
    prod_env = Settings(_env_file=repo_root / ".env.production.example")
    assert prod_env.ENVIRONMENT == "production"
    assert prod_env.API_AUTH_ENABLED is True
    assert prod_env.API_KEY == ""
    assert prod_env.GEMINI_API_KEY == ""
    assert prod_env.API_DOCS_ENABLED is False
    assert prod_env.docs_enabled is False
    assert prod_env.DEMO_MODE is True
    assert prod_env.RATE_LIMIT_ENABLED is True
    assert prod_env.RATE_LIMIT_ANSWERS_PER_MINUTE == 5
    assert prod_env.RATE_LIMIT_POPULATE_PER_MINUTE == 2
    assert prod_env.RATE_LIMIT_UPLOAD_PER_MINUTE == 2
    assert prod_env.MAX_CONCURRENT_EXPENSIVE_OPS == 2
    assert prod_env.MAX_UPLOAD_SIZE_BYTES == 15728640
    assert prod_env.MAX_UPLOAD_FILES_PER_REQUEST == 3
    assert prod_env.MAX_PDF_PAGES == 200
    assert prod_env.MAX_QUESTIONS_PER_WORKBOOK == 25
    assert prod_env.MAX_LLM_CALLS_PER_WORKBOOK == 60

    # Explicit environment overrides take precedence over template values
    monkeypatch.setenv("MAX_PDF_PAGES", "42")
    assert Settings(_env_file=repo_root / ".env.production.example").MAX_PDF_PAGES == 42

    monkeypatch.setattr(settings, "MAX_UPLOAD_FILES_PER_REQUEST", 3)
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DEMO_MODE", False)

    with (
        patch("app.api.routes.documents.read_and_validate_upload") as mock_read,
        patch("app.api.routes.documents.parse_pdf_bytes") as mock_parse,
    ):
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/documents/upload",
                files=[
                    ("files", (f"f{i}.pdf", b"%PDF-1.4", PDF_MIME))
                    for i in range(4)
                ],
            )
    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert "Maximum allowed per request is 3" in resp.json()["detail"]
    mock_read.assert_not_called()
    mock_parse.assert_not_called()


def test_rate_limiting_enforced_globally_with_retry_after_and_auth_ordering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 429 + Retry-After, spoofed X-Forwarded-For ignored, and 401/403 run first."""
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "vector_store"))
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "API_KEY", "shared-key")
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "admin-key")
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_ANSWERS_PER_MINUTE", 5)
    monkeypatch.setattr(settings, "RATE_LIMIT_POPULATE_PER_MINUTE", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD_PER_MINUTE", 2)

    workflow = MagicMock()
    workflow.run.side_effect = lambda **kw: _make_answer(
        kw["question_text"], kw.get("question_id")
    )
    workflow.retriever.retrieve_for_questions.side_effect = (
        lambda questions, **_: [SimpleNamespace(retrieved_chunks=[]) for _ in questions]
    )
    app.dependency_overrides[get_agentic_rag_workflow] = lambda: workflow
    mock_hf = _make_mock_hf_client()

    try:
        with (
            patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf),
            TestClient(app) as client,
        ):
            # Unauthenticated 401 must not consume rate-limit quota
            r_unauth = client.post("/api/v1/answers/generate", json={"question_text": "Test?"})
            assert r_unauth.status_code == status.HTTP_401_UNAUTHORIZED

            # Vary spoofable X-Forwarded-For across 5 allowed calls; 6th MUST hit 429
            for i in range(5):
                ok = client.post(
                    "/api/v1/answers/generate",
                    headers={
                        "X-API-Key": "shared-key",
                        "X-Forwarded-For": f"203.0.113.{i + 1}",
                        "X-Request-ID": f"rl_ans_{i}",
                    },
                    json={"question_text": f"Question {i}?"},
                )
                assert ok.status_code == status.HTTP_200_OK

            limited = client.post(
                "/api/v1/answers/generate",
                headers={
                    "X-API-Key": "shared-key",
                    "X-Forwarded-For": "198.51.100.99",
                    "X-Request-ID": "rl_ans_blocked",
                },
                json={"question_text": "Question 6?"},
            )
            assert limited.status_code == status.HTTP_429_TOO_MANY_REQUESTS
            assert int(limited.headers["Retry-After"]) >= 1
            body = limited.json()
            assert body["error_code"] == "http_429"
            assert body["request_id"] == "rl_ans_blocked"
            assert "rate limit" in body["detail"].lower()

            # Questionnaire populate limit (2/min)
            wb = _make_workbook(1)
            for _ in range(2):
                ok_pop = client.post(
                    "/api/v1/questionnaires/populate",
                    headers={"X-API-Key": "shared-key"},
                    files={"file": ("q.xlsx", wb, XLSX_MIME)},
                )
                assert ok_pop.status_code == status.HTTP_200_OK
            lim_pop = client.post(
                "/api/v1/questionnaires/populate",
                headers={"X-API-Key": "shared-key"},
                files={"file": ("q.xlsx", wb, XLSX_MIME)},
            )
            assert lim_pop.status_code == status.HTTP_429_TOO_MANY_REQUESTS
            assert int(lim_pop.headers["Retry-After"]) >= 1

            # DEMO_MODE 403 must not consume upload rate-limit quota
            pdf_bytes = _make_pdf("Admin policy.")
            for _ in range(3):
                denied = client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": "shared-key"},
                    files=[("files", ("p.pdf", pdf_bytes, PDF_MIME))],
                )
                assert denied.status_code == status.HTTP_403_FORBIDDEN

            # Upload limit (2/min) still allows 2 valid admin uploads then returns 429
            for _ in range(2):
                ok_up = client.post(
                    "/api/v1/documents/upload",
                    headers={
                        "X-API-Key": "shared-key",
                        "X-Admin-API-Key": "admin-key",
                    },
                    files=[("files", ("p.pdf", pdf_bytes, PDF_MIME))],
                )
                assert ok_up.status_code == status.HTTP_200_OK
            lim_up = client.post(
                "/api/v1/documents/upload",
                headers={
                    "X-API-Key": "shared-key",
                    "X-Admin-API-Key": "admin-key",
                },
                files=[("files", ("p.pdf", pdf_bytes, PDF_MIME))],
            )
            assert lim_up.status_code == status.HTTP_429_TOO_MANY_REQUESTS
            assert int(lim_up.headers["Retry-After"]) >= 1
    finally:
        app.dependency_overrides.clear()


def test_rate_limiter_sliding_window_recovery() -> None:
    """Verify sliding-window limiter recovers capacity once the window elapses."""
    now = [100.0]
    limiter = SlidingWindowRateLimiter(clock=lambda: now[0])
    limiter.check("bucket", max_requests=2, window_seconds=60)
    now[0] = 110.0
    limiter.check("bucket", max_requests=2, window_seconds=60)

    with pytest.raises(Exception) as exc_info:
        limiter.check("bucket", max_requests=2, window_seconds=60)
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["Retry-After"] == "50"

    # Once first timestamp expires at t=160, one slot opens again
    now[0] = 160.1
    limiter.check("bucket", max_requests=2, window_seconds=60)


def test_concurrency_limit_rejects_excess_and_releases_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify max 2 concurrent ops, immediate 503 overload shedding, health OK, safe release."""
    monkeypatch.setattr(settings, "MAX_CONCURRENT_EXPENSIVE_OPS", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)

    both_entered = threading.Event()
    release = threading.Event()
    counter_lock = threading.Lock()
    entered = [0]

    workflow = MagicMock()

    def _slow_run(**kw):
        with counter_lock:
            entered[0] += 1
            if entered[0] == 2:
                both_entered.set()
        assert release.wait(timeout=5.0)
        if kw["question_text"] == "boom":
            raise RuntimeError("Simulated worker failure")
        return _make_answer(kw["question_text"], kw.get("question_id"))

    workflow.run.side_effect = _slow_run
    app.dependency_overrides[get_agentic_rag_workflow] = lambda: workflow

    async def _run_check() -> None:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            t1 = asyncio.create_task(
                ac.post("/api/v1/answers/generate", json={"question_text": "q1"})
            )
            t2 = asyncio.create_task(
                ac.post("/api/v1/answers/generate", json={"question_text": "boom"})
            )
            while not both_entered.is_set():
                await asyncio.sleep(0.01)

            # 3rd request immediately rejected with 503 (no queue)
            r3 = await ac.post("/api/v1/answers/generate", json={"question_text": "q3"})
            assert r3.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            assert r3.headers["Retry-After"] == "5"
            assert r3.json()["error_code"] == "http_503"

            # Health remains responsive while both slots are busy
            assert (await ac.get("/health/live")).status_code == status.HTTP_200_OK

            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == status.HTTP_200_OK
            assert r2.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            # Permits released after both normal return and exception
            assert expensive_op_guard.active_count == 0

            # Subsequent call succeeds cleanly
            entered[0] = 0
            r4 = await ac.post("/api/v1/answers/generate", json={"question_text": "q4"})
            assert r4.status_code == status.HTTP_200_OK

    try:
        asyncio.run(_run_check())
    finally:
        app.dependency_overrides.clear()


def test_concurrency_guard_does_not_release_prematurely_on_cancellation() -> None:
    """Verify worker thread keeps holding permit until completion even if caller cancels."""
    guard = ConcurrencyGuard()
    worker_started = threading.Event()
    worker_release = threading.Event()
    worker_done = threading.Event()

    def _blocking_worker() -> str:
        worker_started.set()
        try:
            assert worker_release.wait(timeout=5.0)
            return "done"
        finally:
            worker_done.set()

    async def _cancel_mid_flight() -> None:
        task = asyncio.create_task(
            run_with_concurrency_guard(_blocking_worker, guard=guard, max_concurrent=1)
        )
        while not worker_started.is_set():
            await asyncio.sleep(0.01)

        assert guard.active_count == 1
        task.cancel()
        await asyncio.sleep(0.05)

        # While the thread is still blocked, the permit MUST still be held!
        assert not worker_done.is_set()
        assert guard.active_count == 1

        worker_release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker_done.wait(timeout=2.0)
        # Wait briefly for the worker thread's outer finally: to finish releasing the permit.
        deadline = time.monotonic() + 2.0
        while guard.active_count != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert guard.active_count == 0

    asyncio.run(_cancel_mid_flight())


def test_workbook_aggregate_llm_call_budget_caps_total_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MAX_LLM_CALLS_PER_WORKBOOK stops invoking LLM once aggregate budget runs out."""
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_WORKBOOK", 3)
    monkeypatch.setattr(settings, "MAX_QUESTIONS_PER_WORKBOOK", 10)

    seen_budgets: list[int | None] = []
    workflow = MagicMock()
    workflow.llm_provider.model_name = "test-model"
    workflow.retriever.retrieve_for_questions.side_effect = (
        lambda questions, **_: [SimpleNamespace(retrieved_chunks=[]) for _ in questions]
    )

    def _run_with_budget(**kw):
        seen_budgets.append(kw.get("max_llm_calls"))
        ans = _make_answer(kw["question_text"], kw.get("question_id"))
        ans.llm_calls_used = 2
        return ans

    workflow.run.side_effect = _run_with_budget
    app.dependency_overrides[get_agentic_rag_workflow] = lambda: workflow

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/questionnaires/populate",
                files={"file": ("budget.xlsx", _make_workbook(4), XLSX_MIME)},
            )
        assert resp.status_code == status.HTTP_200_OK
        assert resp.content.startswith(b"PK\x03\x04")
        # Q1 gets budget 3 (uses 2), Q2 gets budget 1 (uses 2), Q3 & Q4 skipped (0 budget left)
        assert seen_budgets == [3, 1]
        assert workflow.run.call_count == 2

        wb_out = openpyxl.load_workbook(io.BytesIO(resp.content))
        try:
            ws = wb_out.active
            assert "budget exhaustion" in str(ws.cell(row=4, column=2).value).lower()
            assert "budget exhaustion" in str(ws.cell(row=5, column=2).value).lower()
        finally:
            wb_out.close()
    finally:
        app.dependency_overrides.clear()


def test_streamlit_deployment_files_and_secrets_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dual-mode theme configs, security flags, isolated deps, and st.secrets."""
    repo_root = Path(__file__).resolve().parent.parent
    root_cfg_path = repo_root / ".streamlit" / "config.toml"
    frontend_cfg_path = repo_root / "frontend" / ".streamlit" / "config.toml"
    assert root_cfg_path.is_file()
    assert frontend_cfg_path.is_file()

    root_raw = root_cfg_path.read_bytes()
    frontend_raw = frontend_cfg_path.read_bytes()
    assert root_raw == frontend_raw

    parsed = tomllib.loads(root_raw.decode("utf-8"))
    # Security & privacy settings preserved
    assert parsed["client"]["showErrorDetails"] is False
    assert parsed["client"]["toolbarMode"] == "minimal"
    assert parsed["browser"]["gatherUsageStats"] is False
    assert parsed["server"]["headless"] is True
    assert parsed["server"]["enableCORS"] is True
    assert parsed["server"]["enableXsrfProtection"] is True

    # Native dual-mode theme sections (enables System / Light / Dark without locking appearance)
    theme = parsed["theme"]
    assert "base" not in theme
    assert theme["font"] == "sans serif"
    assert theme["showWidgetBorder"] is True
    assert theme["showSidebarBorder"] is True

    required_color_keys = (
        "primaryColor",
        "backgroundColor",
        "secondaryBackgroundColor",
        "textColor",
        "linkColor",
        "borderColor",
        "codeBackgroundColor",
        "codeTextColor",
    )
    for mode in ("light", "dark"):
        section = theme[mode]
        for key in required_color_keys:
            assert section.get(key), f"Missing theme.{mode}.{key}"
        assert section.get("dataframeBorderColor")
        assert section.get("dataframeHeaderBackgroundColor")
        assert section.get("dataframeHeaderTextColor")
        # Streamlit's Plotly template replaces 10 placeholders (#000001..#000010) by index;
        # fewer than 10 colors yields "undefined" entries and triggers Plotly's default palette.
        assert len(section.get("chartCategoricalColors", [])) == 10

        sidebar = section["sidebar"]
        for key in required_color_keys:
            assert sidebar.get(key), f"Missing theme.{mode}.sidebar.{key}"

    # Native About menu entry present in entrypoint so minimal toolbar exposes theme switcher
    app_source = (repo_root / "frontend" / "app.py").read_text(encoding="utf-8")
    assert "menu_items=" in app_source
    assert '"About":' in app_source

    # Evaluation charts avoid hardcoded dark-unfriendly marker_color values
    eval_source = (repo_root / "frontend" / "app_pages" / "evaluation.py").read_text(
        encoding="utf-8"
    )
    assert "marker_color=" not in eval_source
    assert "_SYSTEM_COLORS" not in eval_source
    assert "_SYSTEM_ORDER" in eval_source

    frontend_reqs = (
        (repo_root / "frontend" / "requirements.txt").read_text(encoding="utf-8").lower()
    )
    for forbidden in ("torch", "faiss", "sentence-transformers", "pymupdf", "langgraph", "fastapi"):
        assert forbidden not in frontend_reqs

    for env_key in ("BACKEND_URL", "API_BASE_URL", "BACKEND_API_KEY", "API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    fake_secrets = {
        "BACKEND_URL": "https://rag-backend.example.com/",
        "BACKEND_API_KEY": "cloud-secret-value",
    }
    with patch.object(
        frontend_config,
        "_read_secret",
        side_effect=lambda key: fake_secrets.get(key),
    ):
        cfg = frontend_config.load_config()

    assert cfg.backend_url == "https://rag-backend.example.com"
    assert cfg.backend_url_source == "secrets:BACKEND_URL"
    assert cfg.is_api_key_configured is True
    assert cfg.api_key_source == "secrets:BACKEND_API_KEY"
    assert "cloud-secret-value" not in str(cfg.public_summary())


def test_evaluation_dashboard_charts_remain_theme_aware_and_distinguishable(
    tmp_path: Path,
) -> None:
    """Verify Evaluation Dashboard keeps both systems separate with no hardcoded bar colors."""
    import json

    from streamlit.testing.v1 import AppTest

    eval_page = Path(__file__).resolve().parent.parent / "frontend" / "app_pages" / "evaluation.py"
    csv_report = tmp_path / "eval_mocked_llm_test.csv"
    csv_report.write_text(
        "question_id,system,mode,latency_ms\n"
        "q1,agentic_rag,mocked_llm,120.0\n"
        "q1,traditional_rag,mocked_llm,95.0\n",
        encoding="utf-8",
    )
    json_report = tmp_path / "eval_retrieval_only_test.json"
    json_report.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-28T00:00:00+00:00",
                "dataset_version": "1.0.0",
                "mode": "retrieval_only",
                "top_k": 5,
                "min_score": 0.0,
                "question_count": 2,
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_warmup_ms": 100.0,
                "llm_model": None,
                "aggregates": {
                    "agentic_rag": {
                        "mean_precision_at_k": 0.6,
                        "mean_recall_at_k": 0.8,
                        "mrr": 0.9,
                        "relevant_evidence_rate": 1.0,
                        "mean_cumulative_recall": 0.9,
                        "mean_latency_ms": 12.0,
                    },
                    "traditional_rag": {
                        "mean_precision_at_k": 0.5,
                        "mean_recall_at_k": 0.7,
                        "mrr": 0.8,
                        "relevant_evidence_rate": 1.0,
                        "mean_cumulative_recall": 0.7,
                        "mean_latency_ms": 10.0,
                    },
                },
                "results": [],
                "methodology_notes": ["Offline test report."],
            }
        ),
        encoding="utf-8",
    )

    cfg = frontend_config.FrontendConfig(reports_dir=tmp_path, session_mode_enabled=False)
    with patch("frontend.ui.get_runtime_config", return_value=cfg):
        at = AppTest.from_file(str(eval_page), default_timeout=10).run()
        assert not at.exception
        # Exercise JSON report selection
        at.selectbox[0].set_value(json_report.name).run()
        assert not at.exception
        charts_json = [c.proto.spec for c in at.get("plotly_chart")]
        assert len(charts_json) >= 2
        for raw_spec in charts_json:
            spec = json.loads(raw_spec)
            names = [trace.get("name") for trace in spec["data"]]
            assert names == ["Traditional RAG", "Agentic RAG"]
            for trace in spec["data"]:
                assert "color" not in trace.get("marker", {})

        # Exercise CSV report selection
        at.selectbox[0].set_value(csv_report.name).run()
        assert not at.exception
        charts_csv = [c.proto.spec for c in at.get("plotly_chart")]
        assert len(charts_csv) == 1
        csv_spec = json.loads(charts_csv[0])
        assert [t.get("name") for t in csv_spec["data"]] == ["Traditional RAG", "Agentic RAG"]
        for trace in csv_spec["data"]:
            assert "color" not in trace.get("marker", {})
