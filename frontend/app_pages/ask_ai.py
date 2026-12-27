"""Ask AI page: single-question Agentic RAG query, citations, and workflow telemetry."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIError
from frontend.session import (
    handle_workspace_api_error,
    has_active_session_credentials,
    is_session_kb_empty,
)
from frontend.ui import (
    classify_answer_outcome,
    get_configured_client,
    get_runtime_config,
    render_api_error,
    render_correlation_id,
    render_public_demo_notice,
    render_status_badge,
)

config = get_runtime_config()
client = get_configured_client(config)

st.title("Ask AI")
st.caption(
    "Ask an individual questionnaire question against indexed PDF evidence and inspect "
    "citations, validation status, and Agentic RAG workflow telemetry."
)

if config.session_mode_enabled:
    render_public_demo_notice()

if config.session_mode_enabled and st.session_state.get("workspace_status") == "mismatch":
    st.error(
        "Frontend and backend session-mode configurations do not match. "
        "Refusing to run queries."
    )
    st.stop()

kb_blocked = config.session_mode_enabled and (
    not has_active_session_credentials() or is_session_kb_empty(config)
)
if kb_blocked:
    if st.session_state.get("workspace_status") == "expired":
        st.warning(
            "Your workspace session expired. Start a new workspace and upload your PDF "
            "documents on **Document Management** before asking questions."
        )
    else:
        st.info(
            "Your isolated workspace has no indexed documents yet. "
            "Upload PDF documents on **Document Management** first."
        )

known_docs: dict[str, str] = st.session_state.get("known_documents", {})

with st.form("ask_ai_form", border=True):
    question_text = st.text_area(
        "Question",
        placeholder=(
            "e.g., Do you enforce multi-factor authentication (MFA) for administrative access?"
        ),
        height=110,
        max_chars=2000,
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        selected_doc_ids = st.multiselect(
            "Filter by uploaded documents (this session)",
            options=list(known_docs.keys()),
            format_func=lambda doc_id: f"{known_docs.get(doc_id, doc_id)} ({doc_id})",
            help=(
                "The backend has no document-list endpoint, so this picker displays "
                "document IDs uploaded during the current session."
            ),
        )
        manual_doc_ids = st.text_input(
            "Additional document IDs (comma-separated, optional)",
            placeholder="doc_a1b2c3d4e5f6, doc_9876543210ab",
            help="Optional override to filter by previously indexed document IDs.",
        )
    with col2:
        use_top_k = st.checkbox("Override Top-K", value=False)
        top_k = st.number_input("Top-K chunks", min_value=1, max_value=50, value=5)
    with col3:
        use_min_score = st.checkbox("Override min similarity", value=False)
        min_score = st.slider(
            "Min similarity", min_value=-1.0, max_value=1.0, value=0.0, step=0.05
        )

    submitted = st.form_submit_button(
        "Generate answer",
        type="primary",
        icon=":material/send:",
        disabled=kb_blocked,
    )

if submitted and not kb_blocked:
    cleaned_question = question_text.strip()
    if not cleaned_question:
        st.warning("Please enter a question before submitting.")
    else:
        doc_ids = list(selected_doc_ids)
        if manual_doc_ids.strip():
            doc_ids.extend(item.strip() for item in manual_doc_ids.split(",") if item.strip())
        deduped_doc_ids = list(dict.fromkeys(doc_ids)) or None

        with st.spinner("Running Agentic RAG workflow (no automatic retries)..."):
            try:
                resp = client.generate_answer(
                    cleaned_question,
                    top_k=int(top_k) if use_top_k else None,
                    min_score=float(min_score) if use_min_score else None,
                    document_ids=deduped_doc_ids,
                )
            except BackendAPIError as exc:
                handle_workspace_api_error(exc)
                render_api_error(exc, context="Answer generation failed")
            else:
                record = {
                    "request_id": resp.request_id,
                    "data": resp.data,
                    "document_ids": deduped_doc_ids,
                }
                st.session_state["ask_ai_result"] = record
                st.session_state["ask_ai_history"].insert(0, record)

result = st.session_state.get("ask_ai_result")
if not result:
    st.info("Submit a question above to inspect grounded answers and workflow telemetry.")
else:
    data = result["data"]
    outcome = classify_answer_outcome(
        data.get("status"),
        data.get("workflow_outcome"),
        data.get("error"),
    )

    st.divider()
    with st.container(border=True):
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.subheader("Generated answer")
            st.caption(f"Question: {data.get('question_text', '')}")
        with top_right:
            render_status_badge(outcome)
            render_status_badge(data.get("evidence_sufficiency"))

        if outcome == "provider_error":
            st.error(data.get("answer", "Provider error occurred."))
        elif outcome == "insufficient_evidence":
            st.warning(data.get("answer", "Insufficient evidence."))
        elif outcome == "partially_answered":
            st.info(data.get("answer", ""))
        else:
            st.markdown(data.get("answer", ""))

        st.markdown("**Evidence explanation**")
        st.write(data.get("evidence_explanation", "—"))

        if data.get("error"):
            st.error(f"Sanitized error: {data['error']}")

        render_correlation_id(result.get("request_id"))

    st.subheader("Workflow telemetry")
    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("Retrieval attempts", data.get("retrieval_attempts", 0))
    t2.metric("Generation attempts", data.get("generation_attempts", 0))
    t3.metric("Partial recovery", data.get("partial_recovery_attempts", 0))
    t4.metric("LLM calls used", data.get("llm_calls_used", 0))
    t5.metric("Retrieved chunks", data.get("retrieved_chunk_count", 0))
    t6.metric("Validation", "PASSED" if data.get("validation_passed", True) else "FAILED")

    meta_a, meta_b, meta_c = st.columns(3)
    meta_a.caption(f"Status: `{data.get('status', '—')}`")
    meta_b.caption(f"Workflow outcome: `{data.get('workflow_outcome') or '—'}`")
    meta_c.caption(f"Model: `{data.get('model_name', '—')}`")

    citations = data.get("citations", [])
    st.subheader(f"Source citations ({len(citations)})")
    if citations:
        cit_df = pd.DataFrame(
            [
                {
                    "Filename": c.get("filename", "—"),
                    "Page": c.get("page_number", "—"),
                    "Similarity score": round(float(c.get("similarity_score", 0.0)), 4),
                    "Document ID": c.get("document_id", "—"),
                    "Chunk ID": c.get("chunk_id", "—"),
                }
                for c in citations
            ]
        )
        st.dataframe(
            cit_df,
            hide_index=True,
            width="stretch",
            alt="Source citations supporting the generated answer",
        )
    else:
        st.caption("No source citations were returned for this answer.")

    history = st.session_state.get("ask_ai_history", [])
    if len(history) > 1:
        with st.expander(f"Recent Ask AI queries ({len(history)})"):
            rows = []
            for entry in history:
                item = entry["data"]
                rows.append(
                    {
                        "Question": str(item.get("question_text", ""))[:100],
                        "Status": item.get("status", "—"),
                        "Outcome": item.get("workflow_outcome") or "—",
                        "Sufficiency": item.get("evidence_sufficiency", "—"),
                        "LLM calls": item.get("llm_calls_used", 0),
                        "Citations": len(item.get("citations", [])),
                        "Validation": "Pass" if item.get("validation_passed", True) else "Fail",
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt="History of Ask AI queries in this session",
            )
