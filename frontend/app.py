"""Streamlit multipage entrypoint for Intelligent Questionnaire RAG."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repo root is importable when launched via `streamlit run frontend/app.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.ui import (  # noqa: E402
    get_runtime_config,
    init_session_state,
    render_workspace_sidebar,
)

st.set_page_config(
    page_title="Intelligent Questionnaire RAG",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Intelligent Questionnaire RAG — evidence-grounded questionnaire prepopulation."
    },
)

init_session_state()
config = get_runtime_config()

pages = [
    st.Page(
        "app_pages/dashboard.py",
        title="Dashboard",
        icon=":material/dashboard:",
        url_path="dashboard",
        default=True,
        help="Backend health, readiness, API version, indexed vector count, and workflow overview.",
    ),
    st.Page(
        "app_pages/documents.py",
        title="Document Management",
        icon=":material/upload_file:",
        url_path="documents",
        help="Upload multiple PDFs and inspect page counts, indexing status, and chunk counts.",
    ),
    st.Page(
        "app_pages/questionnaires.py",
        title="Questionnaire Prepopulation",
        icon=":material/table_view:",
        url_path="questionnaires",
        help=(
            "Upload XLSX questionnaires, preview parsed questions, confirm Gemini usage, "
            "and download the original populated workbook."
        ),
    ),
    st.Page(
        "app_pages/ask_ai.py",
        title="Ask AI",
        icon=":material/chat:",
        url_path="ask-ai",
        help="Ask individual questions with document filtering, citations, and workflow telemetry.",
    ),
]
if not config.session_mode_enabled:
    pages.append(
        st.Page(
            "app_pages/evaluation.py",
            title="Evaluation Dashboard",
            icon=":material/analytics:",
            url_path="evaluation",
            help="Compare Traditional vs Agentic RAG from existing JSON/CSV benchmark reports.",
        )
    )
pages.append(
    st.Page(
        "app_pages/settings.py",
        title="Settings",
        icon=":material/settings:",
        url_path="settings",
        help="Check backend connectivity and review non-sensitive frontend configuration.",
    )
)

with st.sidebar:
    st.markdown("### Questionnaire RAG")
    st.caption("Enterprise evidence-grounded AI")
    st.divider()
    auth_label = "API key: configured" if config.is_api_key_configured else "API key: not set"
    mode_label = "Mode: isolated session" if config.session_mode_enabled else "Mode: shared local"
    if not config.session_mode_enabled:
        st.caption(f"Backend: `{config.backend_url}`")
    st.caption(auth_label)
    st.caption(mode_label)
    render_workspace_sidebar(config)

navigation = st.navigation(pages)
navigation.run()
