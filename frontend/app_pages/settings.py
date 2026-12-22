"""Settings page: backend connection status and non-sensitive configuration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIError
from frontend.session import check_session_mode_compatibility
from frontend.ui import (
    get_configured_client,
    get_runtime_config,
    render_api_error,
    render_correlation_id,
    render_status_badge,
)

config = get_runtime_config()
client = get_configured_client(config)

st.title("Settings")
st.caption(
    "Inspect backend connectivity and non-sensitive runtime configuration. "
    "API keys and secrets are never displayed in the UI."
)

st.subheader("Backend connection check")
if st.button("Test backend connection", icon=":material/network_check:", key="btn_test_conn"):
    st.session_state["settings_probe_nonce"] = (
        st.session_state.get("settings_probe_nonce", 0) + 1
    )

try:
    health = client.get_health()
    ready = client.get_readiness()
except BackendAPIError as exc:
    render_api_error(exc, context="Connection check failed")
else:
    compat_ok, compat_msg = check_session_mode_compatibility(config, ready.data)
    if not compat_ok:
        st.error(compat_msg)

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.caption("Liveness / health")
            render_status_badge(str(health.data.get("status", "unknown")))
            st.caption(f"Version: `{health.data.get('version', '—')}`")
            render_correlation_id(health.request_id)
    with c2:
        with st.container(border=True):
            st.caption("Readiness")
            render_status_badge(str(ready.data.get("status", "unknown")))
            st.caption(f"HTTP status: `{ready.status_code}`")
            render_correlation_id(ready.request_id)
    with c3:
        with st.container(border=True):
            st.caption("Vector store")
            render_status_badge(str(ready.data.get("vector_store", "unknown")))
            vectors = ready.data.get("total_vectors")
            st.caption(f"Vectors: `{vectors:,}`" if isinstance(vectors, int) else "Vectors: `N/A`")

st.divider()
st.subheader("Frontend configuration (non-sensitive)")
summary = config.public_summary()
rows = []
if not config.session_mode_enabled:
    rows.append(
        {
            "Setting": "Backend URL",
            "Value": summary["backend_url"],
            "Source": summary["backend_url_source"],
        }
    )
rows.extend(
    [
        {"Setting": "Auth header", "Value": summary["auth_header"], "Source": "fixed"},
        {
            "Setting": "API key configured",
            "Value": "Yes (hidden)" if summary["api_key_configured"] else "No",
            "Source": summary["api_key_source"],
        },
        {
            "Setting": "Session mode enabled",
            "Value": "Yes" if summary["session_mode_enabled"] else "No",
            "Source": summary["session_mode_source"],
        },
        {
            "Setting": "Request timeout (s)",
            "Value": str(summary["timeout_seconds"]),
            "Source": "env/secrets/default",
        },
        {
            "Setting": "Document upload timeout (s)",
            "Value": str(summary["upload_timeout_seconds"]),
            "Source": "env/secrets/default",
        },
        {
            "Setting": "Health probe timeout (s)",
            "Value": str(summary["health_timeout_seconds"]),
            "Source": "env/secrets/default",
        },
    ]
)
if not config.session_mode_enabled:
    rows.append(
        {
            "Setting": "Evaluation reports directory",
            "Value": summary["reports_dir"],
            "Source": "env/secrets/default",
        }
    )
st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    width="stretch",
    alt="Non-sensitive frontend runtime configuration table",
)

st.subheader("Configuration guide")
st.markdown(
    """
    Configure the frontend using server-side environment variables or
    `frontend/.streamlit/secrets.toml` (gitignored):

    - `BACKEND_URL` — FastAPI base URL (default: `http://127.0.0.1:8000`)
    - `BACKEND_API_KEY` — Secret key sent in the `X-API-Key` header (never shown here)
    - `SESSION_MODE_ENABLED` — Enable isolated per-user workspace sessions
      (default: `false`; must match backend)
    - `BACKEND_TIMEOUT_SECONDS` — Timeout for LLM generation requests (default: `180`)
    - `BACKEND_UPLOAD_TIMEOUT_SECONDS` — Timeout for PDF upload and indexing (default: `600`)
    - `BACKEND_HEALTH_TIMEOUT_SECONDS` — Timeout for health probes (default: `10`)
    - `EVALUATION_REPORTS_DIR` — Local directory for existing JSON/CSV benchmark reports

    *Note: Backend-internal settings (e.g., upload limits, Gemini model name, chunk size)
    are not exposed by the FastAPI API and therefore are not displayed here.*
    """
)
