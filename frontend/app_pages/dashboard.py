"""Dashboard page: backend health, readiness, API version, vectors, and workflow guide."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import BackendAPIError
from frontend.session import (
    check_session_mode_compatibility,
    has_active_session_credentials,
)
from frontend.ui import (
    format_mib,
    get_configured_client,
    get_runtime_config,
    render_api_error,
    render_correlation_id,
    render_public_demo_notice,
    render_status_badge,
)

config = get_runtime_config()
client = get_configured_client(config)

header_col, action_col = st.columns([4, 1], vertical_alignment="center")
with header_col:
    st.title("Intelligent Questionnaire RAG")
    st.caption(
        "Enterprise document intelligence dashboard for automated, citation-grounded "
        "questionnaire prepopulation."
    )
with action_col:
    if st.button("Refresh status", icon=":material/refresh:", width="stretch", key="dash_refresh"):
        st.session_state["dashboard_probe_nonce"] = (
            st.session_state.get("dashboard_probe_nonce", 0) + 1
        )

if config.session_mode_enabled:
    render_public_demo_notice()

health_data: dict | None = None
health_req_id: str | None = None
ready_data: dict | None = None
ready_req_id: str | None = None
ready_http_status: int | None = None
probe_error: BackendAPIError | None = None

with st.spinner("Checking backend health and readiness..."):
    try:
        health_resp = client.get_health()
        health_data = health_resp.data
        health_req_id = health_resp.request_id
        ready_resp = client.get_readiness()
        ready_data = ready_resp.data
        ready_req_id = ready_resp.request_id
        ready_http_status = ready_resp.status_code
    except BackendAPIError as exc:
        probe_error = exc

if probe_error is not None:
    render_api_error(probe_error, context="Backend unreachable")
    if not config.session_mode_enabled:
        st.info(f"Configured backend URL: `{config.backend_url}`")
else:
    compat_ok, compat_msg = check_session_mode_compatibility(config, ready_data)
    if not compat_ok:
        st.error(compat_msg)
        st.stop()

    api_status = str(health_data.get("status", "unknown")) if health_data else "unknown"
    api_version = str(
        (health_data or {}).get("version") or (ready_data or {}).get("version") or "—"
    )
    environment = str((health_data or {}).get("environment") or "—")
    ready_status = str((ready_data or {}).get("status", "unknown")) if ready_data else "unknown"
    vector_store_state = (
        str((ready_data or {}).get("vector_store", "unknown")) if ready_data else "unknown"
    )
    raw_total_vectors = (ready_data or {}).get("total_vectors")
    ws_info = st.session_state.get("workspace_session_info")
    if config.session_mode_enabled:
        if has_active_session_credentials() and isinstance(ws_info, dict):
            session_vectors = int(ws_info.get("vector_count", 0))
            total_vectors_display = f"{session_vectors:,}"
            kb_caption = (
                f"Docs: **{ws_info.get('document_count', 0)}** · "
                f"KB: **{'Initialized' if ws_info.get('knowledge_base_initialized') else 'Empty'}**"
            )
        else:
            total_vectors_display = "0"
            kb_caption = "No active workspace"
    else:
        total_vectors_display = (
            f"{int(raw_total_vectors):,}" if isinstance(raw_total_vectors, int) else "N/A"
        )
        kb_caption = ""

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.caption("Backend health")
            st.metric("API status", api_status.upper())
            render_status_badge(api_status)
    with col2:
        with st.container(border=True):
            st.caption("Readiness probe")
            st.metric("Readiness", "READY" if ready_status == "ready" else "NOT READY")
            render_status_badge(ready_status)
    with col3:
        with st.container(border=True):
            st.caption("API version")
            st.metric("Version", api_version)
            st.caption(f"Env: `{environment}`")
    with col4:
        with st.container(border=True):
            st.caption(
                "Workspace vectors (isolated)"
                if config.session_mode_enabled
                else "Indexed vectors (FAISS)"
            )
            st.metric("Total vectors", total_vectors_display)
            render_status_badge(vector_store_state)
            if kb_caption:
                st.caption(kb_caption)

    if ready_http_status == 503 or ready_status != "ready":
        st.warning(
            "The backend reported the vector store as **not ready**. "
            "Inspect the server logs before running queries or uploading documents."
        )
    elif config.session_mode_enabled:
        st.info(
            "Session mode is active: each browser user works inside an isolated, temporary "
            "workspace. Upload PDFs on **Document Management** to initialize your workspace."
        )
        public_limits = st.session_state.get("backend_public_limits")
        if isinstance(public_limits, dict) and public_limits:
            with st.expander("Configured workspace & upload limits"):
                st.caption(
                    f"Max file size: "
                    f"**{format_mib(public_limits.get('max_upload_size_bytes'))}** · "
                    f"Max files/request: "
                    f"**{public_limits.get('max_upload_files_per_request', '—')}** · "
                    f"Max PDF pages: **{public_limits.get('max_pdf_pages', '—')}** · "
                    f"Max docs/workspace: "
                    f"**{public_limits.get('max_documents_per_session', '—')}** · "
                    f"Max vectors/workspace: "
                    f"**{public_limits.get('max_vectors_per_session', '—')}** · "
                    f"Max storage/workspace: "
                    f"**{format_mib(public_limits.get('max_session_storage_bytes'))}** · "
                    f"Max questions/workbook: "
                    f"**{public_limits.get('max_questions_per_workbook', '—')}**"
                )
    elif vector_store_state == "uninitialized":
        st.info(
            "The vector store is currently empty/uninitialized. "
            "Upload PDF policy documents on **Document Management** to build the index."
        )

    id_col1, id_col2 = st.columns(2)
    with id_col1:
        render_correlation_id(health_req_id, label="Health Request ID")
    with id_col2:
        render_correlation_id(ready_req_id, label="Readiness Request ID")

st.divider()
st.subheader("Questionnaire workflow")

step1, step2, step3 = st.columns(3)
with step1:
    with st.container(border=True):
        st.markdown("#### 1. Index evidence PDFs")
        st.write(
            "Upload security policies, SOC reports, or compliance PDFs. "
            "The backend extracts, chunks, embeds, and indexes them into FAISS "
            "with automatic duplicate chunk skipping."
        )
        if st.button(
            "Open document management",
            icon=":material/upload_file:",
            width="stretch",
            key="nav_docs",
        ):
            st.switch_page("app_pages/documents.py")

with step2:
    with st.container(border=True):
        st.markdown("#### 2. Prepopulate questionnaire")
        st.write(
            "Upload an `.xlsx` questionnaire, preview extracted questions with zero "
            "LLM cost, confirm Gemini quota usage, and download the populated workbook."
        )
        if st.button(
            "Open questionnaire prepopulation",
            icon=":material/table_view:",
            width="stretch",
            key="nav_questionnaires",
        ):
            st.switch_page("app_pages/questionnaires.py")

with step3:
    with st.container(border=True):
        st.markdown(
            "#### 3. Ask AI"
            if config.session_mode_enabled
            else "#### 3. Ask AI & evaluate"
        )
        st.write(
            "Ask individual questions with optional document ID filtering and inspect "
            "Agentic RAG telemetry."
            if config.session_mode_enabled
            else "Ask individual questions with optional document ID filtering, inspect "
            "Agentic RAG telemetry, and compare benchmark reports."
        )
        if config.session_mode_enabled:
            if st.button("Ask AI", icon=":material/chat:", width="stretch", key="nav_ask"):
                st.switch_page("app_pages/ask_ai.py")
        else:
            sub_a, sub_b = st.columns(2)
            with sub_a:
                if st.button("Ask AI", icon=":material/chat:", width="stretch", key="nav_ask"):
                    st.switch_page("app_pages/ask_ai.py")
            with sub_b:
                if st.button(
                    "Evaluation",
                    icon=":material/analytics:",
                    width="stretch",
                    key="nav_eval",
                ):
                    st.switch_page("app_pages/evaluation.py")

st.divider()
st.subheader("Session activity")
session_docs = len(st.session_state.get("known_documents", {}))
session_populated = len(st.session_state.get("populated_runs", {}))
session_questions = len(st.session_state.get("ask_ai_history", []))
s1, s2, s3 = st.columns(3)
s1.metric("Documents uploaded (session)", session_docs)
s2.metric("Workbooks populated (session)", session_populated)
s3.metric("Ask AI queries (session)", session_questions)
st.caption(
    "Session counters reflect activity performed in this browser session only. "
    "The backend does not expose historical document-list or job-history endpoints."
)
