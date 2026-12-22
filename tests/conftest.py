"""Shared pytest fixtures isolating tests from local .env and process-local runtime state."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.core.config import Settings, settings
from app.core.rate_limit import reset_protection_state
from app.services.session_manager import reset_session_manager, session_manager


@pytest.fixture(autouse=True)
def isolate_test_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Reset runtime settings and limiter state so tests never depend on local .env."""
    baseline = Settings(
        _env_file=None,
        ENVIRONMENT="development",
        DEBUG=False,
        API_AUTH_ENABLED=False,
        API_KEY="",
        API_DOCS_ENABLED=None,
        DEMO_MODE=False,
        ADMIN_API_KEY="",
        GEMINI_API_KEY="",
        VECTOR_STORE_DIR=str(tmp_path / "isolated_vector_store"),
        RATE_LIMIT_ENABLED=False,
        RATE_LIMIT_WINDOW_SECONDS=60,
        RATE_LIMIT_ANSWERS_PER_MINUTE=5,
        RATE_LIMIT_POPULATE_PER_MINUTE=2,
        RATE_LIMIT_UPLOAD_PER_MINUTE=2,
        RATE_LIMIT_SESSION_CREATE_PER_MINUTE=10,
        MAX_CONCURRENT_EXPENSIVE_OPS=2,
        MAX_UPLOAD_SIZE_BYTES=52428800,
        MAX_UPLOAD_FILES_PER_REQUEST=10,
        MAX_PDF_PAGES=1000,
        MAX_QUESTIONS_PER_WORKBOOK=25,
        MAX_LLM_CALLS_PER_WORKBOOK=60,
        SESSION_MODE_ENABLED=False,
        SESSION_STORAGE_DIR=str(tmp_path / "isolated_session_store"),
        SESSION_IDLE_TIMEOUT_SECONDS=3600,
        SESSION_MAX_LIFETIME_SECONDS=14400,
        MAX_ACTIVE_SESSIONS=10,
        SESSION_CLEANUP_INTERVAL_SECONDS=300,
        MAX_DOCUMENTS_PER_SESSION=5,
        MAX_VECTORS_PER_SESSION=5000,
        MAX_CONCURRENT_OPS_PER_SESSION=1,
        MAX_SESSION_STORAGE_BYTES=104857600,
        MAX_TOTAL_SESSION_STORAGE_BYTES=1073741824,
        MIN_FREE_DISK_BYTES=1024,
    )
    for field_name in Settings.model_fields:
        monkeypatch.setattr(settings, field_name, getattr(baseline, field_name))

    reset_protection_state()
    reset_session_manager()
    yield
    reset_protection_state()
    reset_session_manager()
    session_manager.release_process_lock()
