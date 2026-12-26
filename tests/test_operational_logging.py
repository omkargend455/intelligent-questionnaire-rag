"""Regression tests for scoped operational logging, deduplication, and privacy."""

import asyncio
import io
import logging
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.config import Settings, settings
from app.main import _OPERATIONAL_LOGGERS, _session_cleanup_loop, create_application
from app.services.session_manager import SessionManager


def _capture_ops_logs():
    """Attach a temporary in-memory handler to all operational leaf loggers."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    loggers = [logging.getLogger(name) for name in _OPERATIONAL_LOGGERS]
    for lg in loggers:
        lg.addHandler(handler)
    return stream, handler, loggers


def _detach_ops_logs(handler: logging.Handler, loggers: list[logging.Logger]) -> None:
    for lg in loggers:
        lg.removeHandler(handler)


def test_only_exact_operational_loggers_are_info_enabled():
    create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))
    for name in _OPERATIONAL_LOGGERS:
        lg = logging.getLogger(name)
        assert lg.level == logging.INFO
        assert lg.propagate is False

    # Parent 'app' and content/filename-bearing service loggers must NOT inherit INFO.
    for quiet_name in (
        "app",
        "app.api.routes.documents",
        "app.services.pdf_parser",
        "app.services.text_chunker",
        "app.services.questionnaire_parser",
        "app.services.excel_populator",
        "app.services.agentic_rag",
    ):
        assert logging.getLogger(quiet_name).getEffectiveLevel() > logging.INFO


def test_repeated_create_application_does_not_duplicate_handlers():
    create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))
    create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))
    create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))
    for name in _OPERATIONAL_LOGGERS:
        ops_handlers = [
            h for h in logging.getLogger(name).handlers if getattr(h, "_app_ops_handler", False)
        ]
        assert len(ops_handlers) == 1


def test_request_logging_emits_correlation_id_suppresses_health_and_hides_secrets(
    tmp_path, monkeypatch
):
    secret_api_key = "super-secret-api-key-12345"
    secret_question = "CONFIDENTIAL_QUESTION_TEXT_XYZ"
    cfg = Settings(
        ENVIRONMENT="production",
        API_AUTH_ENABLED=True,
        API_KEY=secret_api_key,
        SESSION_MODE_ENABLED=True,
        SESSION_STORAGE_DIR=str(tmp_path / "sessions"),
        VECTOR_STORE_DIR=str(tmp_path / "vectors"),
    )
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", True)
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(tmp_path / "sessions"))
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "vectors"))
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "API_KEY", secret_api_key)

    app_instance = create_application(cfg)
    stream, handler, loggers = _capture_ops_logs()
    try:
        client = TestClient(app_instance)
        # Health checks must be suppressed.
        for path in ("/health", "/health/live", "/health/ready"):
            assert client.get(path).status_code == 200
        assert "/health" not in stream.getvalue()

        # Session creation logs session_id + request_id, NEVER API key or session_token.
        resp = client.post(
            "/api/v1/sessions",
            headers={"X-API-Key": secret_api_key, "X-Request-ID": "req_log_create_1"},
        )
        assert resp.status_code == 201
        session_id = resp.json()["session_id"]
        session_token = resp.json()["session_token"]

        # Request with confidential body/headers must NOT leak them into logs.
        client.post(
            "/api/v1/answers/generate",
            headers={
                "X-API-Key": secret_api_key,
                "X-Session-ID": session_id,
                "X-Session-Token": session_token,
                "X-Request-ID": "req_log_ans_1",
            },
            json={"question_text": secret_question},
        )

        # Lower-level INFO logs carrying filenames must not reach operational loggers.
        logging.getLogger("app.services.pdf_parser").info(
            "Processed PDF 'confidential_vendor_contract.pdf'"
        )

        # Session deletion logs session_id, NEVER token.
        del_resp = client.delete(
            "/api/v1/sessions/current",
            headers={
                "X-API-Key": secret_api_key,
                "X-Session-ID": session_id,
                "X-Session-Token": session_token,
                "X-Request-ID": "req_log_del_1",
            },
        )
        assert del_resp.status_code == 200

        output = stream.getvalue()
        # Client-supplied X-Request-ID is preserved on responses, never emitted in logs.
        assert resp.headers.get("X-Request-ID") == "req_log_create_1"
        assert del_resp.headers.get("X-Request-ID") == "req_log_del_1"
        assert "req_log_create_1" not in output
        assert "req_log_ans_1" not in output
        assert "req_log_del_1" not in output
        assert "log_id=" in output
        assert "route=/sessions" in output
        assert f"Created session session_id={session_id}" in output
        assert f"Deleted session session_id={session_id}" in output
        assert secret_api_key not in output
        assert session_token not in output
        assert secret_question not in output
        assert "confidential_vendor_contract.pdf" not in output
    finally:
        _detach_ops_logs(handler, loggers)


def test_cleanup_loop_logs_counts_only():
    mgr = SessionManager()
    stop_event = asyncio.Event()
    stream, handler, loggers = _capture_ops_logs()

    async def _run():
        with patch.object(mgr, "purge_expired_sessions", return_value=(["sess_a", "sess_b"], 1)):
            task = asyncio.create_task(_session_cleanup_loop(stop_event, 0.01, mgr))
            await asyncio.sleep(0.05)
            stop_event.set()
            await task

    try:
        asyncio.run(_run())
        output = stream.getvalue()
        assert "Session cleanup pass complete (cleaned=2, deferred_busy=1)." in output
        assert "sess_a" not in output
        assert "sess_b" not in output
    finally:
        _detach_ops_logs(handler, loggers)
