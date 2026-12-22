"""Server-side configuration loader for the Streamlit frontend.

Reads non-sensitive settings and optional API key from environment variables
or Streamlit secrets without ever exposing secret values to the UI or logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_UPLOAD_TIMEOUT_SECONDS = 600.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 10.0
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_DIR = REPO_ROOT / "evaluation" / "reports"


def _read_secret(key: str) -> str | None:
    """Safely read a key from Streamlit secrets if available."""
    try:
        import streamlit as st

        if key in st.secrets:
            value = st.secrets[key]
            return None if value is None else str(value)
    except Exception:
        # No secrets.toml configured or running outside Streamlit runtime.
        return None
    return None


def _get_setting(keys: tuple[str, ...]) -> str | None:
    """Resolve the first non-empty value across env vars, then Streamlit secrets."""
    for key in keys:
        env_val = os.getenv(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
    for key in keys:
        secret_val = _read_secret(key)
        if secret_val is not None and secret_val.strip():
            return secret_val.strip()
    return None


def _parse_float(raw: str | None, default: float, *, minimum: float = 1.0) -> float:
    """Parse a positive float setting, falling back safely to default."""
    if raw is None:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return parsed if parsed >= minimum else default


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    """Parse a boolean environment/secret string safely."""
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_backend_url(raw: str | None) -> str:
    """Normalize and validate the configured FastAPI backend URL."""
    url = (raw or DEFAULT_BACKEND_URL).strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return DEFAULT_BACKEND_URL
    return url


def _resolve_reports_dir(raw: str | None) -> Path:
    """Resolve the controlled server-side directory for evaluation reports."""
    if not raw:
        return DEFAULT_REPORTS_DIR.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class FrontendConfig:
    """Runtime configuration for the Streamlit frontend application."""

    backend_url: str = DEFAULT_BACKEND_URL
    api_key: str = field(default="", repr=False)
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    upload_timeout_seconds: float = DEFAULT_UPLOAD_TIMEOUT_SECONDS
    health_timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS
    reports_dir: Path = DEFAULT_REPORTS_DIR
    session_mode_enabled: bool = False
    backend_url_source: str = "default"
    api_key_source: str = "not_configured"
    session_mode_source: str = "default"

    @property
    def is_api_key_configured(self) -> bool:
        """Return True if a backend API key is present server-side (never exposes value)."""
        return bool(self.api_key)

    def public_summary(self) -> dict[str, Any]:
        """Return strictly non-sensitive configuration values safe for UI display."""
        return {
            "backend_url": self.backend_url,
            "backend_url_source": self.backend_url_source,
            "auth_header": "X-API-Key",
            "api_key_configured": self.is_api_key_configured,
            "api_key_source": self.api_key_source,
            "session_mode_enabled": self.session_mode_enabled,
            "session_mode_source": self.session_mode_source,
            "timeout_seconds": self.timeout_seconds,
            "upload_timeout_seconds": self.upload_timeout_seconds,
            "health_timeout_seconds": self.health_timeout_seconds,
            "reports_dir": str(self.reports_dir),
        }


def _detect_source(keys: tuple[str, ...], default_label: str) -> str:
    for key in keys:
        val = os.getenv(key)
        if val is not None and val.strip():
            return f"env:{key}"
    for key in keys:
        val = _read_secret(key)
        if val is not None and val.strip():
            return f"secrets:{key}"
    return default_label


def load_config() -> FrontendConfig:
    """Load frontend configuration from environment variables and Streamlit secrets."""
    url_keys = ("BACKEND_URL", "API_BASE_URL")
    key_keys = ("BACKEND_API_KEY", "API_KEY")

    raw_url = _get_setting(url_keys)
    raw_key = _get_setting(key_keys) or ""
    raw_timeout = _get_setting(("BACKEND_TIMEOUT_SECONDS",))
    raw_upload_timeout = _get_setting(("BACKEND_UPLOAD_TIMEOUT_SECONDS",))
    raw_health_timeout = _get_setting(("BACKEND_HEALTH_TIMEOUT_SECONDS",))
    raw_reports_dir = _get_setting(("EVALUATION_REPORTS_DIR",))
    session_mode_keys = ("SESSION_MODE_ENABLED",)
    raw_session_mode = _get_setting(session_mode_keys)

    return FrontendConfig(
        backend_url=_normalize_backend_url(raw_url),
        api_key=raw_key,
        timeout_seconds=_parse_float(raw_timeout, DEFAULT_TIMEOUT_SECONDS, minimum=1.0),
        upload_timeout_seconds=_parse_float(
            raw_upload_timeout, DEFAULT_UPLOAD_TIMEOUT_SECONDS, minimum=1.0
        ),
        health_timeout_seconds=_parse_float(
            raw_health_timeout, DEFAULT_HEALTH_TIMEOUT_SECONDS, minimum=1.0
        ),
        reports_dir=_resolve_reports_dir(raw_reports_dir),
        session_mode_enabled=_parse_bool(raw_session_mode, False),
        backend_url_source=_detect_source(url_keys, "default"),
        api_key_source=_detect_source(key_keys, "not_configured"),
        session_mode_source=_detect_source(session_mode_keys, "default"),
    )
