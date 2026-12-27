"""Questionnaire Prepopulation page: parse preview, quota gate, populate, and download."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import XLSX_MEDIA_TYPE, BackendAPIError
from frontend.session import (
    ensure_workspace_session,
    handle_workspace_api_error,
    has_active_session_credentials,
    is_session_kb_empty,
    load_backend_public_limits,
)
from frontend.ui import (
    compute_sha256_bytes,
    format_mib,
    get_configured_client,
    get_runtime_config,
    read_populated_workbook_preview,
    render_api_error,
    render_correlation_id,
    render_public_demo_notice,
    render_status_badge,
)

config = get_runtime_config()
client = get_configured_client(config)

st.title("Questionnaire prepopulation")
st.caption(
    "Upload an `.xlsx` security or compliance questionnaire, preview parsed questions "
    "without consuming LLM quota, then explicitly confirm before generating answers."
)

if config.session_mode_enabled:
    render_public_demo_notice()

if config.session_mode_enabled:
    if st.session_state.get("workspace_status") == "mismatch":
        st.error(
            "Frontend and backend session-mode configurations do not match. "
            "Refusing to populate questionnaires."
        )
        st.stop()
    public_limits = load_backend_public_limits(
        config, lambda: get_configured_client(config, include_session=False)
    )
    if st.session_state.get("workspace_status") == "mismatch":
        st.error(
            "Frontend and backend session-mode configurations do not match. "
            "Refusing to populate questionnaires."
        )
        st.stop()
    if isinstance(public_limits, dict) and public_limits:
        st.caption(
            f"Backend limits — Max file size: "
            f"**{format_mib(public_limits.get('max_upload_size_bytes'))}** · "
            f"Questions/workbook: **{public_limits.get('max_questions_per_workbook', '—')}**"
        )
    else:
        st.caption(
            "Backend limits are currently unavailable; upload and question limits "
            "are still enforced by the backend."
        )

kb_blocked = config.session_mode_enabled and (
    not has_active_session_credentials() or is_session_kb_empty(config)
)
if kb_blocked:
    if st.session_state.get("workspace_status") == "expired":
        st.warning(
            "Your workspace session expired. Upload your PDF documents on "
            "**Document Management** again before populating a questionnaire."
        )
    else:
        st.info(
            "Your isolated workspace has no indexed documents yet. "
            "You can still preview parsed questions below, but you must upload PDFs on "
            "**Document Management** before generating answers."
        )

uploader_nonce = int(st.session_state.get("workspace_uploader_nonce", 0))
xlsx_uploader_key = "xlsx_uploader" if uploader_nonce == 0 else f"xlsx_uploader_{uploader_nonce}"

with st.container(border=True):
    uploaded_xlsx = st.file_uploader(
        "Upload Excel questionnaire (.xlsx)",
        type=["xlsx"],
        accept_multiple_files=False,
        key=xlsx_uploader_key,
    )

    opt_col1, opt_col2, opt_col3 = st.columns(3)
    with opt_col1:
        sheet_name = st.text_input(
            "Worksheet name (optional)",
            value="",
            placeholder="Active/first sheet",
            key="q_sheet_name",
        )
    with opt_col2:
        question_column = st.text_input(
            "Question column (optional)",
            value="",
            placeholder="Question (or column letter, e.g. B)",
            key="q_question_column",
        )
    with opt_col3:
        answer_column = st.text_input(
            "Target answer column (optional)",
            value="",
            placeholder="Auto-detect or append",
            key="q_answer_column",
        )

    adv_col1, adv_col2, adv_col3 = st.columns(3, vertical_alignment="bottom")
    with adv_col1:
        has_header = st.checkbox("First row is header", value=True, key="q_has_header")
    with adv_col2:
        use_custom_top_k = st.checkbox("Override Top-K", value=False, key="q_override_top_k")
        top_k = (
            st.number_input("Top-K chunks", min_value=1, max_value=50, value=5, key="q_top_k")
            if use_custom_top_k
            else None
        )
    with adv_col3:
        use_custom_min_score = st.checkbox(
            "Override min similarity", value=False, key="q_override_min_score"
        )
        min_score = (
            st.slider(
                "Min similarity score",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="q_min_score",
            )
            if use_custom_min_score
            else None
        )

    preview_clicked = st.button(
        "Preview parsed questions (no LLM quota)",
        icon=":material/preview:",
        disabled=uploaded_xlsx is None,
        key="btn_preview_questionnaire",
    )

if uploaded_xlsx is not None:
    file_bytes = uploaded_xlsx.getvalue()
    filename = uploaded_xlsx.name
    parse_sig = compute_sha256_bytes(
        file_bytes,
        filename,
        sheet_name.strip(),
        question_column.strip(),
        str(has_header),
    )

    if preview_clicked:
        preview_ready = True
        if config.session_mode_enabled:
            ws_ok, ws_exc = ensure_workspace_session(
                config,
                lambda: get_configured_client(config, include_session=False),
                create_if_missing=True,
            )
            if not ws_ok:
                if ws_exc is not None:
                    render_api_error(ws_exc, context="Could not create workspace session")
                else:
                    st.error("Could not establish an isolated workspace session.")
                preview_ready = False
        if preview_ready:
            preview_client = get_configured_client(config)
            with st.spinner("Uploading and parsing questionnaire (zero Gemini calls)..."):
                try:
                    resp = preview_client.upload_questionnaire(
                        filename,
                        file_bytes,
                        sheet_name=sheet_name or None,
                        question_column=question_column or None,
                        has_header=has_header,
                    )
                except BackendAPIError as exc:
                    handle_workspace_api_error(exc)
                    render_api_error(exc, context="Questionnaire preview failed")
                else:
                    st.session_state["questionnaire_preview"] = {
                        "signature": parse_sig,
                        "request_id": resp.request_id,
                        "data": resp.data,
                    }

    preview_state = st.session_state.get("questionnaire_preview")
    question_count: int | None = None

    if preview_state and preview_state.get("signature") == parse_sig:
        pdata = preview_state["data"]
        pmeta = pdata.get("metadata", {})
        questions = pdata.get("questions", [])
        question_count = pmeta.get("total_questions", len(questions))

        st.divider()
        st.subheader("Parsed question preview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Worksheet", pmeta.get("worksheet_name", "—"))
        m2.metric("Question column", pmeta.get("question_column", "—"))
        m3.metric("Total questions", question_count)
        m4.metric("File size", f"{pmeta.get('file_size_bytes', len(file_bytes)) / 1024:.1f} KB")
        render_correlation_id(preview_state.get("request_id"), label="Preview Request ID")

        if questions:
            q_df = pd.DataFrame(
                [
                    {
                        "Question ID": q.get("question_id", ""),
                        "Row": q.get("row_number", ""),
                        "Worksheet": q.get("worksheet_name", ""),
                        "Question text": q.get("question_text", ""),
                    }
                    for q in questions
                ]
            )
            st.dataframe(
                q_df,
                hide_index=True,
                width="stretch",
                alt="Parsed questionnaire questions preview",
            )
    else:
        st.info(
            "Click **Preview parsed questions** first to inspect extracted rows and "
            "estimate Gemini API usage before generating answers."
        )

    st.divider()
    st.subheader("Generate answers & populate workbook")

    populate_sig = compute_sha256_bytes(
        file_bytes,
        filename,
        sheet_name.strip(),
        question_column.strip(),
        answer_column.strip(),
        str(has_header),
        str(top_k),
        str(min_score),
    )
    populated_runs: dict = st.session_state["populated_runs"]
    already_run = populate_sig in populated_runs

    if question_count is not None:
        st.warning(
            f"Generating answers will invoke the backend Agentic RAG workflow for "
            f"**{question_count} question(s)** and consume live **Google Gemini API quota**. "
            "The backend returns the completed workbook only when all questions finish "
            "(no live progress percentage is exposed by the API)."
        )
    else:
        st.warning(
            "Generating answers consumes live **Google Gemini API quota**. "
            "Preview the questionnaire first to verify question count."
        )

    confirm_label = (
        f"I confirm I want to run live answer generation for {question_count} question(s) "
        "and consume Gemini API quota."
        if question_count is not None
        else "I confirm I want to run live answer generation and consume Gemini API quota."
    )
    confirmed = st.checkbox(confirm_label, value=False, key=f"confirm_quota_{populate_sig[:12]}")

    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col1:
        populate_clicked = st.button(
            "Generate answers & populate workbook",
            type="primary",
            icon=":material/auto_awesome:",
            disabled=(not confirmed) or already_run or kb_blocked,
            key=f"btn_populate_{populate_sig[:12]}",
        )
    with btn_col2:
        if already_run and st.button(
            "Allow new generation run",
            icon=":material/restart_alt:",
            width="stretch",
            key=f"btn_reset_pop_{populate_sig[:12]}",
        ):
            populated_runs.pop(populate_sig, None)
            st.rerun()

    if already_run:
        st.caption(
            "This exact workbook and configuration has already been populated in this session. "
            "Duplicate submission on rerun is blocked. Click **Allow new generation run** "
            "to explicitly invoke the backend again."
        )

    if populate_clicked and confirmed and not already_run and not kb_blocked:
        with st.spinner(
            "Generating evidence-grounded answers and populating workbook. "
            "This may take time depending on question count and Gemini latency..."
        ):
            try:
                pop_resp = client.populate_questionnaire(
                    filename,
                    file_bytes,
                    sheet_name=sheet_name or None,
                    question_column=question_column or None,
                    answer_column=answer_column or None,
                    has_header=has_header,
                    top_k=int(top_k) if top_k is not None else None,
                    min_score=float(min_score) if min_score is not None else None,
                )
            except BackendAPIError as exc:
                handle_workspace_api_error(exc)
                render_api_error(exc, context="Questionnaire population failed")
            else:
                preview_df, sheet_used, outcome_counts = read_populated_workbook_preview(
                    pop_resp.data
                )
                populated_runs[populate_sig] = {
                    "bytes": pop_resp.data,  # Exact untouched bytes from backend
                    "filename": pop_resp.filename or "questionnaire_populated.xlsx",
                    "request_id": pop_resp.request_id,
                    "preview_df": preview_df,
                    "sheet_used": sheet_used,
                    "counts": outcome_counts,
                }
                st.session_state["active_populated_sig"] = populate_sig
                st.session_state["just_populated_msg"] = (
                    f"Workbook populated successfully: `{pop_resp.filename}`"
                )
                st.rerun()

    active_sig = (
        populate_sig
        if populate_sig in populated_runs
        else st.session_state.get("active_populated_sig")
    )
else:
    populated_runs = st.session_state["populated_runs"]
    active_sig = st.session_state.get("active_populated_sig")

if active_sig and active_sig in populated_runs:
    run_data = populated_runs[active_sig]
    flash_msg = st.session_state.pop("just_populated_msg", None)
    if flash_msg:
        st.success(flash_msg)
    st.divider()
    st.subheader("Populated workbook result")

    dl_col, info_col = st.columns([1.5, 2.5], vertical_alignment="center")
    with dl_col:
        st.download_button(
            label=f"Download {run_data['filename']}",
            data=run_data["bytes"],
            file_name=run_data["filename"],
            mime=XLSX_MEDIA_TYPE,
            type="primary",
            icon=":material/download:",
            width="stretch",
            key=f"dl_{active_sig[:12]}",
        )
    with info_col:
        st.caption(
            f"Worksheet previewed: `{run_data['sheet_used']}` · "
            f"Size: **{len(run_data['bytes']) / 1024:.1f} KB** "
            "(original backend bytes preserved unmodified)"
        )
        render_correlation_id(run_data.get("request_id"), label="Populate Request ID")

    counts = run_data.get("counts", {})
    if counts:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Total rows", counts.get("total", 0))
        s2.metric("Answered", counts.get("answered", 0))
        s3.metric("Partially answered", counts.get("partially_answered", 0))
        s4.metric("Insufficient evidence", counts.get("insufficient_evidence", 0))
        s5.metric("Provider error*", counts.get("provider_error_inferred", 0))
        st.caption(
            "*The `/api/v1/questionnaires/populate` endpoint returns raw `.xlsx` bytes "
            "without per-question `workflow_outcome` JSON; provider-error rows are "
            "inferred read-only from backend error messages in Answer / Evidence Notes."
        )

    preview_df: pd.DataFrame = run_data.get("preview_df", pd.DataFrame())
    if not preview_df.empty:
        st.markdown("##### Answer preview (read-only)")
        st.dataframe(
            preview_df,
            hide_index=True,
            width="stretch",
            alt="Read-only preview of populated questionnaire answers and citations",
        )

        if "Outcome" in preview_df.columns:
            outcomes_present = sorted(set(preview_df["Outcome"].dropna().tolist()))
            if outcomes_present:
                bcols = st.columns(len(outcomes_present))
                for col, outcome in zip(bcols, outcomes_present, strict=True):
                    with col:
                        render_status_badge(outcome)
                        count = int((preview_df["Outcome"] == outcome).sum())
                        st.caption(f"{count} row(s)")
