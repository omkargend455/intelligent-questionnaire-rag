"""Shared pytest fixtures isolating tests from local .env and process-local runtime state."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.core.config import Settings, settings
from app.core.rate_limit import reset_protection_state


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
        MAX_CONCURRENT_EXPENSIVE_OPS=2,
        MAX_UPLOAD_SIZE_BYTES=52428800,
        MAX_UPLOAD_FILES_PER_REQUEST=10,
        MAX_PDF_PAGES=1000,
        MAX_QUESTIONS_PER_WORKBOOK=25,
        MAX_LLM_CALLS_PER_WORKBOOK=60,
    )
    for field_name in Settings.model_fields:
        monkeypatch.setattr(settings, field_name, getattr(baseline, field_name))

    reset_protection_state()
    yield
    reset_protection_state()
