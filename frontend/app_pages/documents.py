"""Document Management page: multi-PDF upload and FAISS indexing metadata."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIError
from frontend.session import (
    check_session_mode_compatibility,
    ensure_workspace_session,
    handle_workspace_api_error,
    load_backend_public_limits,
    refresh_workspace_status,
    sync_session_info_after_upload,
)
from frontend.ui import (
    compute_sha256_bytes,
    format_mib,
    get_configured_client,
    get_runtime_config,
    render_api_error,
    render_correlation_id,
    render_privacy_notice,
    render_status_badge,
)

config = get_runtime_config()

st.title("Document management")
st.caption(
    "Upload one or more PDF reference documents to extract text and automatically "
    "index chunks into the backend FAISS vector store."
)

if config.session_mode_enabled:
    if st.session_state.get("workspace_status") == "mismatch":
        st.error(
            "Frontend and backend session-mode configurations do not match. "
            "Refusing to upload documents."
        )
        st.stop()
    public_limits = load_backend_public_limits(
        config, lambda: get_configured_client(config, include_session=False)
    )
    if st.session_state.get("workspace_status") == "mismatch":
        st.error(
            "Frontend and backend session-mode configurations do not match. "
            "Refusing to upload documents."
        )
        st.stop()
    if st.session_state.get("workspace_status") == "expired":
        st.warning(
            "Your previous workspace session expired. Upload your PDF documents again "
            "to start a new temporary workspace."
        )
    render_privacy_notice()
    if isinstance(public_limits, dict) and public_limits:
        st.caption(
            f"Backend limits — Max file size: "
            f"**{format_mib(public_limits.get('max_upload_size_bytes'))}** · "
            f"Files/request: **{public_limits.get('max_upload_files_per_request', '—')}** · "
            f"PDF pages: **{public_limits.get('max_pdf_pages', '—')}** · "
            f"Docs/workspace: **{public_limits.get('max_documents_per_session', '—')}** · "
            f"Vectors/workspace: **{public_limits.get('max_vectors_per_session', '—')}** · "
            f"Storage/workspace: **{format_mib(public_limits.get('max_session_storage_bytes'))}**"
        )
    else:
        st.caption(
            "Backend limits are currently unavailable; upload and workspace limits "
            "are still enforced by the backend."
        )

uploader_nonce = int(st.session_state.get("workspace_uploader_nonce", 0))
uploader_key = "pdf_uploader" if uploader_nonce == 0 else f"pdf_uploader_{uploader_nonce}"

with st.container(border=True):
    uploaded_files = st.file_uploader(
        "Select PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            "Files are sent to POST /api/v1/documents/upload. "
            "Size, page count, and per-request file count limits are enforced by the backend."
        ),
        key=uploader_key,
    )

    if uploaded_files:
        file_rows = [
            {"Filename": f.name, "Size (KB)": round(len(f.getvalue()) / 1024, 1)}
            for f in uploaded_files
        ]
        st.dataframe(
            pd.DataFrame(file_rows),
            hide_index=True,
            width="stretch",
            alt="Selected PDF files queued for upload",
        )

    upload_clicked = st.button(
        "Upload & index documents",
        type="primary",
        icon=":material/cloud_upload:",
        disabled=not uploaded_files,
        key="btn_upload_pdfs",
    )

if upload_clicked and uploaded_files:
    payload_files = [(f.name, f.getvalue()) for f in uploaded_files]
    batch_sig = compute_sha256_bytes(
        *[f"{name}:{len(data)}".encode() + data for name, data in payload_files]
    )

    if st.session_state.get("workspace_last_upload_sig") == batch_sig:
        st.info(
            "This exact batch of PDF files was already uploaded in the current workspace. "
            "Duplicate submission was skipped."
        )
    else:
        ready_ok = True
        if config.session_mode_enabled:
            probe_client = get_configured_client(config, include_session=False)
            try:
                ready_resp = probe_client.get_readiness()
            except BackendAPIError as exc:
                render_api_error(exc, context="Backend readiness check failed")
                ready_ok = False
            else:
                compat_ok, compat_msg = check_session_mode_compatibility(config, ready_resp.data)
                if not compat_ok:
                    st.error(compat_msg)
                    ready_ok = False

        if ready_ok and config.session_mode_enabled:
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
                ready_ok = False

        if ready_ok:
            client = get_configured_client(config)
            with st.spinner(f"Uploading and indexing {len(payload_files)} PDF file(s)..."):
                try:
                    response = client.upload_documents(payload_files)
                except BackendAPIError as exc:
                    handle_workspace_api_error(exc)
                    render_api_error(exc, context="Document upload failed")
                else:
                    data = response.data
                    record = {
                        "signature": batch_sig,
                        "request_id": response.request_id,
                        "response": data,
                    }
                    st.session_state["document_history"].insert(0, record)
                    st.session_state["workspace_last_upload_sig"] = batch_sig
                    for doc in data.get("documents", []):
                        meta = doc.get("metadata", {})
                        doc_id = meta.get("document_id")
                        filename = meta.get("filename", "document.pdf")
                        if doc_id:
                            st.session_state["known_documents"][doc_id] = filename
                    if config.session_mode_enabled:
                        sync_session_info_after_upload(data)
                        try:
                            refresh_workspace_status(client)
                        except BackendAPIError:
                            # Keep upload success visible; counts were synced from upload response.
                            pass
                    st.success(
                        f"Processed {data.get('total_documents', len(payload_files))} document(s). "
                        f"Status: **{data.get('indexing_status', 'indexed')}** "
                        f"(+{data.get('added_chunk_count', 0)} chunks added, "
                        f"{data.get('skipped_duplicate_count', 0)} duplicates skipped)."
                    )

history: list[dict] = st.session_state.get("document_history", [])
if not history:
    st.info("No documents uploaded in this session yet.")
else:
    st.divider()
    st.subheader("Latest indexing result")
    latest = history[0]
    latest_data = latest["response"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents processed", latest_data.get("total_documents", 0))
    m2.metric("Added chunks", latest_data.get("added_chunk_count", 0))
    m3.metric("Skipped duplicates", latest_data.get("skipped_duplicate_count", 0))
    m4.metric("Total indexed chunks", latest_data.get("indexed_chunk_count", 0))

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    with meta_col1:
        st.caption("Indexing status")
        render_status_badge(latest_data.get("indexing_status"))
    with meta_col2:
        st.caption(
            f"Distinct indexed documents in store: "
            f"**{latest_data.get('indexed_document_count', 0)}**"
        )
    with meta_col3:
        render_correlation_id(latest.get("request_id"))

    docs = latest_data.get("documents", [])
    if docs:
        doc_rows = []
        for doc in docs:
            meta = doc.get("metadata", {})
            doc_rows.append(
                {
                    "Document ID": meta.get("document_id", "—"),
                    "Filename": meta.get("filename", "—"),
                    "Total pages": meta.get("total_pages", 0),
                    "Pages w/ text": meta.get("pages_with_text", 0),
                    "Requires OCR": "Yes" if meta.get("requires_ocr") else "No",
                    "Status": meta.get("status", "—"),
                }
            )
        st.dataframe(
            pd.DataFrame(doc_rows),
            hide_index=True,
            width="stretch",
            alt="Metadata and indexing status for uploaded PDF documents",
        )

        ocr_docs = [r["Filename"] for r in doc_rows if r["Requires OCR"] == "Yes"]
        if ocr_docs:
            st.warning(
                "No extractable text was found in: "
                + ", ".join(f"`{name}`" for name in ocr_docs)
                + ". These PDFs may require OCR before indexing."
            )

        preview_exp = st.expander(
            "View extracted page text preview (collapsed by default)",
            expanded=False,
            on_change="rerun",
        )
        with preview_exp:
            if preview_exp.open:
                st.caption(
                    "Complete extracted text is hidden by default to avoid cluttering the view."
                )
                for doc in docs:
                    meta = doc.get("metadata", {})
                    pages = doc.get("pages", [])
                    doc_id = meta.get("document_id", "doc")
                    fname = meta.get("filename", "document.pdf")
                    st.markdown(f"**{fname}** (`{doc_id}`)")
                    if not pages:
                        st.caption("No pages returned.")
                    else:
                        page_options = [p.get("page_number", i + 1) for i, p in enumerate(pages)]
                        selected_page = st.selectbox(
                            f"Page to inspect ({fname})",
                            options=page_options,
                            key=f"page_preview_{latest['request_id']}_{doc_id}",
                        )
                        matching = next(
                            (p for p in pages if p.get("page_number") == selected_page),
                            None,
                        )
                        if matching is not None:
                            text = matching.get("text", "")
                            if text.strip():
                                preview_len = 2000
                                snippet = text[:preview_len] + (
                                    "\n\n…[truncated]" if len(text) > preview_len else ""
                                )
                                st.text_area(
                                    f"Page {selected_page} (up to {preview_len} chars)",
                                    value=snippet,
                                    height=180,
                                    disabled=True,
                                    key=f"ta_{latest['request_id']}_{doc_id}_{selected_page}",
                                )
                            else:
                                st.caption(f"Page {selected_page} has no extractable text.")

    if len(history) > 1:
        st.divider()
        with st.expander(f"Earlier uploads in this session ({len(history) - 1})"):
            summary_rows = []
            for entry in history[1:]:
                resp = entry["response"]
                summary_rows.append(
                    {
                        "Request ID": entry.get("request_id") or "—",
                        "Docs": resp.get("total_documents", 0),
                        "Status": resp.get("indexing_status", "—"),
                        "Added chunks": resp.get("added_chunk_count", 0),
                        "Skipped duplicates": resp.get("skipped_duplicate_count", 0),
                        "Total store chunks": resp.get("indexed_chunk_count", 0),
                    }
                )
            st.dataframe(
                pd.DataFrame(summary_rows),
                hide_index=True,
                width="stretch",
                alt="History of earlier PDF upload batches in this session",
            )
