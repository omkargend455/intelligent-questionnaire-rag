"""Phase 13.7 regression tests: preview protection, lease ordering, and SDK retry config."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import openpyxl
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from google.genai import errors

from app.core.config import settings
from app.core.rate_limit import expensive_op_guard
from app.main import app
from app.schemas.answer import LLMAnswerPayload
from app.services.llm_provider import GeminiLLMProvider, LLMProviderError
from app.services.session_manager import session_manager
from frontend.api_client import BackendAPIClient

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _make_xlsx(*questions: str) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Question"])
    for q in questions:
        ws.append([q])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _enable_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides,
) -> None:
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "shared_store"))
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(tmp_path / "session_store"))
    for k, v in overrides.items():
        monkeypatch.setattr(settings, k, v)


def test_questionnaire_preview_requires_session_in_session_mode_even_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In session mode, preview requires valid session auth, not indexed PDFs."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_PREVIEW_PER_MINUTE=1,
    )
    xlsx = _make_xlsx("What is the minimum password length?")

    with TestClient(app) as client:
        # Missing session creds -> 401
        r_no_sess = client.post(
            "/api/v1/questionnaires/upload",
            files={"file": ("q.xlsx", xlsx, XLSX_MIME)},
        )
        assert r_no_sess.status_code == status.HTTP_401_UNAUTHORIZED

        # Valid session with EMPTY KB -> 200
        sess = client.post("/api/v1/sessions").json()
        headers = {
            "X-Session-ID": sess["session_id"],
            "X-Session-Token": sess["session_token"],
        }
        r_ok = client.post(
            "/api/v1/questionnaires/upload",
            headers=headers,
            files={"file": ("q.xlsx", xlsx, XLSX_MIME)},
        )
        assert r_ok.status_code == status.HTTP_200_OK
        assert r_ok.json()["metadata"]["total_questions"] == 1

        # Second request hits dedicated preview rate limit -> 429 with Retry-After
        r_rl = client.post(
            "/api/v1/questionnaires/upload",
            headers=headers,
            files={"file": ("q.xlsx", xlsx, XLSX_MIME)},
        )
        assert r_rl.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert r_rl.headers.get("Retry-After")


def test_questionnaire_preview_respects_concurrency_guard_and_legacy_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview rejects with 503 when global concurrency guard is full; legacy mode preserved."""
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", False)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_EXPENSIVE_OPS", 1)
    xlsx = _make_xlsx("Is MFA required?")

    with TestClient(app) as client:
        # Legacy non-session mode requires no session headers
        r_ok = client.post(
            "/api/v1/questionnaires/upload",
            files={"file": ("q.xlsx", xlsx, XLSX_MIME)},
        )
        assert r_ok.status_code == status.HTTP_200_OK

        expensive_op_guard.acquire_or_reject(1)
        try:
            r_busy = client.post(
                "/api/v1/questionnaires/upload",
                files={"file": ("q.xlsx", xlsx, XLSX_MIME)},
            )
        finally:
            expensive_op_guard.release()

        assert r_busy.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert r_busy.headers.get("Retry-After") == "5"


def test_busy_session_rejects_before_faiss_load_and_xlsx_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Busy sessions return 409 before loading FAISS or parsing uploaded workbooks."""
    _enable_sessions(tmp_path, monkeypatch, MAX_CONCURRENT_OPS_PER_SESSION=1)
    created = session_manager.create_session()
    headers = {
        "X-Session-ID": created.session_id,
        "X-Session-Token": created.session_token,
    }
    session_manager.acquire_operation_lease(created.session_id, created.session_token)
    try:
        with (
            patch("app.api.routes.answers.load_vector_store_for_target") as spy_load,
            patch("app.api.routes.questionnaires.read_and_validate_upload") as spy_read,
            TestClient(app) as client,
        ):
            r_ans = client.post(
                "/api/v1/answers/generate",
                headers=headers,
                json={"question_text": "What is the minimum password length?"},
            )
            assert r_ans.status_code == status.HTTP_409_CONFLICT
            spy_load.assert_not_called()

            r_pop = client.post(
                "/api/v1/questionnaires/populate",
                headers=headers,
                files={"file": ("q.xlsx", _make_xlsx("Password?"), XLSX_MIME)},
            )
            assert r_pop.status_code == status.HTTP_409_CONFLICT
            spy_read.assert_not_called()
            spy_load.assert_not_called()
    finally:
        session_manager.release_operation_lease(created.session_id)


def test_faiss_load_executes_inside_lease_and_concurrency_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FAISS loading happens only after acquiring both lease and global permit."""
    _enable_sessions(tmp_path, monkeypatch, MAX_CONCURRENT_OPS_PER_SESSION=1)
    created = session_manager.create_session()
    headers = {
        "X-Session-ID": created.session_id,
        "X-Session-Token": created.session_token,
    }
    observed: dict[str, int] = {}

    def _spy_load(target):
        observed["global_active"] = expensive_op_guard.active_count
        observed["session_active"] = session_manager.authenticate(
            created.session_id,
            created.session_token,
            touch=False,
        ).active_operations
        from app.services.storage_resolver import EmptyKnowledgeBaseError

        raise EmptyKnowledgeBaseError("Session knowledge base is empty.")

    with (
        patch("app.api.routes.answers.load_vector_store_for_target", side_effect=_spy_load),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/api/v1/answers/generate",
            headers=headers,
            json={"question_text": "Minimum password length?"},
        )

    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert observed["global_active"] == 1
    assert observed["session_active"] == 1
    assert expensive_op_guard.active_count == 0
    assert (
        session_manager.authenticate(created.session_id, created.session_token).active_operations
        == 0
    )


def test_frontend_preview_attaches_session_headers() -> None:
    """Frontend upload_questionnaire attaches X-Session-ID and X-Session-Token."""
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={"metadata": {"total_questions": 1}, "questions": []})

    client = BackendAPIClient(
        "http://mock.local",
        api_key="api-k",
        session_id="sess_preview",
        session_token="tok_preview",
        transport=httpx.MockTransport(handler),
    )
    client.upload_questionnaire("q.xlsx", b"PK\x03\x04")
    assert captured["x-api-key"] == "api-k"
    assert captured["x-session-id"] == "sess_preview"
    assert captured["x-session-token"] == "tok_preview"


def test_gemini_client_disables_sdk_retries_and_preserves_app_backoff() -> None:
    """SDK HttpRetryOptions(attempts=1) keeps app-level retry/budget accounting authoritative."""
    captured_kwargs: dict = {}

    def fake_client(**kwargs):
        captured_kwargs.update(kwargs)
        return MagicMock()

    provider = GeminiLLMProvider(
        api_key="test-key",
        timeout_seconds=12.5,
        max_retries=2,
        retry_base_delay=0.5,
    )
    with patch("app.services.llm_provider.genai.Client", side_effect=fake_client):
        provider._get_client()

    opts = captured_kwargs["http_options"]
    assert opts.timeout == 12500
    assert opts.retry_options is not None
    assert opts.retry_options.attempts == 1

    # App-level retry loop remains authoritative for 429/503 with exponential backoff
    fake_sdk = MagicMock()
    err_429 = errors.APIError(429, {"error": {"message": "rate limit"}})
    ok_resp = MagicMock()
    ok_resp.text = LLMAnswerPayload(
        answer="Yes.",
        status="answered",
        evidence_sufficiency="strong",
        referenced_chunk_ids=["c1"],
        evidence_explanation="Supported.",
    ).model_dump_json()
    fake_sdk.models.generate_content.side_effect = [err_429, ok_resp]

    provider_retry = GeminiLLMProvider(
        api_key="test-key",
        max_retries=2,
        retry_base_delay=0.25,
        client=fake_sdk,
    )
    sleeps: list[float] = []
    with patch("app.services.llm_provider.time.sleep", side_effect=sleeps.append):
        payload, attempts = provider_retry.generate_structured_with_meta(
            "sys", "user", LLMAnswerPayload, max_attempts=2
        )
    assert payload.answer == "Yes."
    assert attempts == 2
    assert sleeps == [0.25]

    # Budget exhaustion stops immediately at max_attempts=1
    fake_sdk.models.generate_content.side_effect = [err_429, ok_resp]
    with pytest.raises(LLMProviderError) as exc_info:
        provider_retry.generate_structured_with_meta(
            "sys", "user", LLMAnswerPayload, max_attempts=1
        )
    assert exc_info.value.error_code == "rate_limit"
    assert exc_info.value.attempts_used == 1
