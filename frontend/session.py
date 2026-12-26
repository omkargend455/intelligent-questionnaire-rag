"""Centralized per-user Streamlit session lifecycle helpers (st.session_state only).

Credentials (session ID and token) are stored strictly in the active browser user's
server-side ``st.session_state`` — never in module globals, shared Streamlit caches,
query parameters, URLs, logs, or persistent files.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api_client import BackendAPIClient, BackendAPIError
from frontend.config import FrontendConfig

SESSION_PRIVATE_KEYS: tuple[str, ...] = (
    "document_history",
    "known_documents",
    "questionnaire_preview",
    "questionnaire_preview_sig",
    "populated_runs",
    "active_populated_sig",
    "ask_ai_result",
    "ask_ai_history",
    "just_populated_msg",
)


def has_active_session_credentials() -> bool:
    """Return True if the current user's session_state holds a session ID and token."""
    return bool(
        st.session_state.get("workspace_session_id")
        and st.session_state.get("workspace_session_token")
    )


def get_session_credentials() -> tuple[str, str]:
    """Return ``(session_id, session_token)`` strictly from the current user's session_state."""
    sid = str(st.session_state.get("workspace_session_id") or "")
    tok = str(st.session_state.get("workspace_session_token") or "")
    return sid, tok


def clear_private_workspace_state(*, mark_expired: bool = False) -> None:
    """Clear all session credentials and private document/answer/workbook state."""
    st.session_state["workspace_session_id"] = None
    st.session_state["workspace_session_token"] = None
    st.session_state["workspace_session_info"] = None
    st.session_state["workspace_last_upload_sig"] = None
    st.session_state["workspace_status"] = "expired" if mark_expired else "none"
    st.session_state["workspace_uploader_nonce"] = (
        int(st.session_state.get("workspace_uploader_nonce", 0)) + 1
    )
    st.session_state["document_history"] = []
    st.session_state["known_documents"] = {}
    st.session_state["questionnaire_preview"] = None
    st.session_state["questionnaire_preview_sig"] = None
    st.session_state["populated_runs"] = {}
    st.session_state["active_populated_sig"] = None
    st.session_state["ask_ai_result"] = None
    st.session_state["ask_ai_history"] = []
    st.session_state.pop("just_populated_msg", None)


def check_session_mode_compatibility(
    config: FrontendConfig,
    ready_payload: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    """Verify frontend SESSION_MODE_ENABLED matches backend /health/ready capability.

    Fails closed when configurations disagree — never silently downgrades to shared mode.
    """
    if ready_payload is None:
        return False, "Backend readiness status could not be determined."

    backend_session_mode = bool(
        ready_payload.get("session_mode") is True
        or ready_payload.get("vector_store") == "session_isolated"
    )
    if ready_payload.get("limits") and isinstance(ready_payload["limits"], dict):
        st.session_state["backend_public_limits"] = ready_payload["limits"]
        st.session_state["backend_public_limits_unavailable"] = False

    if config.session_mode_enabled != backend_session_mode:
        st.session_state["workspace_status"] = "mismatch"
        expected = "enabled" if config.session_mode_enabled else "disabled"
        actual = "enabled" if backend_session_mode else "disabled"
        return (
            False,
            f"Configuration mismatch: frontend SESSION_MODE_ENABLED is {expected}, "
            f"but backend session mode is {actual}. Refusing to proceed.",
        )
    return True, None


def load_backend_public_limits(
    config: FrontendConfig,
    client_factory: Any,
) -> dict[str, Any] | None:
    """Lazily fetch and cache backend public limits from /health/ready in session mode.

    Avoids repeated probes on reruns when cached or when a prior probe failed.
    Never invents default limits on failure.
    """
    if not config.session_mode_enabled:
        return None
    cached = st.session_state.get("backend_public_limits")
    if isinstance(cached, dict) and cached:
        return cached
    if st.session_state.get("workspace_status") == "mismatch":
        return None
    if st.session_state.get("backend_public_limits_unavailable"):
        return None

    try:
        ready_resp = client_factory().get_readiness()
    except BackendAPIError:
        st.session_state["backend_public_limits_unavailable"] = True
        return None

    compat_ok, _compat_msg = check_session_mode_compatibility(config, ready_resp.data)
    if not compat_ok:
        return None

    limits = st.session_state.get("backend_public_limits")
    if isinstance(limits, dict) and limits:
        return limits
    st.session_state["backend_public_limits_unavailable"] = True
    return None


def create_workspace_session(client: BackendAPIClient) -> dict[str, Any]:
    """Explicitly create a single new workspace session (zero automatic retries)."""
    resp = client.create_session()
    data = resp.data
    sid = str(data.get("session_id") or "")
    tok = str(data.get("session_token") or "")
    if not sid or not tok:
        raise BackendAPIError(
            "Backend returned an incomplete session creation response.",
            kind="bad_response",
            status_code=resp.status_code,
            request_id=resp.request_id,
        )

    # Clear any stale private state before binding a brand-new session.
    clear_private_workspace_state(mark_expired=False)
    st.session_state["workspace_session_id"] = sid
    st.session_state["workspace_session_token"] = tok
    info = {k: v for k, v in data.items() if k != "session_token"}
    st.session_state["workspace_session_info"] = info
    st.session_state["workspace_status"] = "active"
    return info


def ensure_workspace_session(
    config: FrontendConfig,
    client_factory: Any,
    *,
    create_if_missing: bool = False,
) -> tuple[bool, BackendAPIError | None]:
    """Ensure credentials exist when session mode is enabled without duplicating on reruns."""
    if not config.session_mode_enabled:
        return True, None
    if has_active_session_credentials():
        return True, None
    if not create_if_missing:
        return False, None

    try:
        create_workspace_session(client_factory())
    except BackendAPIError as exc:
        if exc.kind not in {"connection", "timeout", "unavailable"}:
            st.session_state["workspace_status"] = "error"
        return False, exc
    return True, None


def refresh_workspace_status(client: BackendAPIClient) -> dict[str, Any]:
    """On-demand status refresh (never called as a background polling loop)."""
    resp = client.get_current_session()
    st.session_state["workspace_session_info"] = resp.data
    st.session_state["workspace_status"] = "active"
    return resp.data


def delete_workspace_session(client: BackendAPIClient) -> tuple[str, str]:
    """Delete the current workspace session cleanly.

    Returns ``(outcome, user_message)`` where outcome is one of
    ``"deleted" | "expired" | "busy" | "unavailable" | "error"``.
    """
    if not has_active_session_credentials():
        clear_private_workspace_state(mark_expired=False)
        return "deleted", "Workspace cleared."

    try:
        client.delete_current_session()
    except BackendAPIError as exc:
        if exc.kind == "conflict":
            return (
                "busy",
                "Cannot clear workspace while an operation is active on the backend. "
                "Wait for it to finish and try again. No backend data was deleted.",
            )
        if exc.kind == "session_auth":
            clear_private_workspace_state(mark_expired=True)
            return (
                "expired",
                "Your previous session had already expired or been removed. "
                "Local workspace state has been cleared.",
            )
        if exc.kind in {"connection", "timeout", "unavailable"}:
            return (
                "unavailable",
                "Backend is temporarily unavailable. Your session credentials were kept "
                "so you can retry later.",
            )
        return "error", exc.message

    clear_private_workspace_state(mark_expired=False)
    return "deleted", "Workspace deleted and cleared."


def handle_workspace_api_error(exc: BackendAPIError) -> None:
    """Handle session expiry vs transient/API errors consistently across all pages."""
    if exc.kind == "session_auth":
        clear_private_workspace_state(mark_expired=True)
    # Never clear credentials on backend API auth failure, rate limit, conflict, or outage.


def is_session_kb_empty(config: FrontendConfig) -> bool:
    """Return True when session mode is active and current workspace has no indexed vectors."""
    if not config.session_mode_enabled:
        return False
    info = st.session_state.get("workspace_session_info")
    if not isinstance(info, dict):
        return True
    if not info.get("knowledge_base_initialized", False):
        return True
    return int(info.get("vector_count", 0)) <= 0


def sync_session_info_after_upload(upload_response: dict[str, Any]) -> None:
    """Update cached non-sensitive counts immediately after successful indexing."""
    info = st.session_state.get("workspace_session_info")
    if isinstance(info, dict):
        updated = dict(info)
        updated["document_count"] = int(
            upload_response.get("indexed_document_count", updated.get("document_count", 0))
        )
        updated["vector_count"] = int(
            upload_response.get("indexed_chunk_count", updated.get("vector_count", 0))
        )
        updated["knowledge_base_initialized"] = updated["vector_count"] > 0
        st.session_state["workspace_session_info"] = updated
