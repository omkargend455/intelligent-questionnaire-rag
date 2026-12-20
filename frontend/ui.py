"""Shared UI helpers for consistent styling, status badges, errors, and XLSX previews."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import openpyxl
import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIClient, BackendAPIError
from frontend.config import FrontendConfig, load_config


def get_runtime_config() -> FrontendConfig:
    """Return the active frontend configuration (freshly resolved from env/secrets)."""
    return load_config()


def get_configured_client(config: FrontendConfig | None = None) -> BackendAPIClient:
    """Construct a reusable BackendAPIClient from server-side configuration."""
    cfg = config or get_runtime_config()
    return BackendAPIClient(
        base_url=cfg.backend_url,
        api_key=cfg.api_key,
        timeout_seconds=cfg.timeout_seconds,
        upload_timeout_seconds=cfg.upload_timeout_seconds,
        health_timeout_seconds=cfg.health_timeout_seconds,
    )

# Consistent status metadata: (display label, st.badge color, hex color)
OUTCOME_META: dict[str, tuple[str, str, str]] = {
    "answered": ("Answered", "green", "#16A34A"),
    "partially_answered": ("Partially Answered", "orange", "#D97706"),
    "insufficient_evidence": ("Insufficient Evidence", "gray", "#64748B"),
    "provider_error": ("Provider Error", "red", "#DC2626"),
    "validation_failed": ("Validation Failed", "red", "#DC2626"),
    "retrieval_only": ("Retrieval Only", "blue", "#2563EB"),
    "indexed": ("Indexed", "green", "#16A34A"),
    "already_indexed": ("Already Indexed", "blue", "#2563EB"),
    "skipped_no_text": ("Skipped (No Text)", "orange", "#D97706"),
    "processed": ("Processed", "green", "#16A34A"),
    "ocr_required": ("OCR Required", "orange", "#D97706"),
    "strong": ("Strong Evidence", "green", "#16A34A"),
    "partial": ("Partial Evidence", "orange", "#D97706"),
    "none": ("No Evidence", "gray", "#64748B"),
    "ok": ("Healthy", "green", "#16A34A"),
    "ready": ("Ready", "green", "#16A34A"),
    "not_ready": ("Not Ready", "red", "#DC2626"),
    "loaded": ("Loaded", "green", "#16A34A"),
    "uninitialized": ("Uninitialized", "orange", "#D97706"),
    "corrupted_or_inconsistent": ("Corrupted / Inconsistent", "red", "#DC2626"),
}

_PROVIDER_ERROR_MARKERS = (
    "due to an llm provider error",
    "gemini api key is not configured",
    "gemini authentication failed",
    "gemini api rate limit",
    "gemini api request timed out",
    "gemini api request failed",
    "gemini returned an empty response",
    "gemini returned malformed json",
    "gemini response did not match",
    "llm call budget exhausted",
    "network error while communicating with gemini",
    "unexpected error while calling gemini",
)


def classify_answer_outcome(
    status: str | None,
    workflow_outcome: str | None = None,
    error: str | None = None,
) -> str:
    """Normalize backend answer fields into a primary visual outcome category."""
    outcome = (workflow_outcome or "").strip().lower()
    if outcome.startswith("provider_error") or (error and "provider" in outcome):
        return "provider_error"
    if outcome == "validation_failed":
        return "validation_failed"
    if status in {"answered", "partially_answered", "insufficient_evidence"}:
        return status
    return outcome or (status or "insufficient_evidence")


def is_inferred_provider_error_row(answer_text: Any, evidence_notes: Any) -> bool:
    """Heuristically detect provider-error rows in a populated XLSX (no workflow_outcome col)."""
    combined = f"{answer_text or ''} {evidence_notes or ''}".lower()
    return any(marker in combined for marker in _PROVIDER_ERROR_MARKERS)


def render_status_badge(value: str | None) -> None:
    """Render a consistent color-coded status badge."""
    key = (value or "unknown").strip().lower()
    if key.startswith("provider_error"):
        label = (
            f"Provider Error ({key.split(':', 1)[1]})" if ":" in key else "Provider Error"
        )
        color = "red"
    else:
        label, color, _ = OUTCOME_META.get(key, (value or "Unknown", "gray", "#64748B"))
    st.badge(label, color=color)


def render_correlation_id(request_id: str | None, label: str = "Request ID") -> None:
    """Render a subtle correlation ID caption when available."""
    if request_id:
        st.caption(f"{label}: `{request_id}`")


def render_api_error(exc: BackendAPIError, *, context: str = "Request failed") -> None:
    """Display a clear, sanitized error panel for any BackendAPIError."""
    title_parts = [context]
    if exc.status_code is not None:
        title_parts.append(f"HTTP {exc.status_code}")
    if exc.error_code:
        title_parts.append(f"`{exc.error_code}`")

    with st.container(border=True):
        st.error(f"**{' · '.join(title_parts)}**\n\n{exc.message}")
        if exc.kind == "auth":
            st.info(
                "Configure `BACKEND_API_KEY` as a server-side environment variable or in "
                "`frontend/.streamlit/secrets.toml` (never commit secrets)."
            )
        elif exc.kind == "rate_limit":
            st.info(
                "Automatic retries are disabled to protect API quota. "
                "Wait before submitting again."
            )
        elif exc.kind == "connection":
            st.info("Ensure the FastAPI server is running and check the Settings page.")
        if exc.validation_errors:
            with st.expander("Validation details"):
                for err in exc.validation_errors:
                    loc = ".".join(str(part) for part in err.get("loc", []))
                    msg = err.get("msg", "")
                    st.write(f"- `{loc}`: {msg}" if loc else f"- {msg}")
        render_correlation_id(exc.request_id)


def compute_sha256_bytes(*parts: bytes | str | None) -> str:
    """Compute a deterministic SHA-256 fingerprint for deduplicating rerun actions."""
    hasher = hashlib.sha256()
    for part in parts:
        if part is None:
            hasher.update(b"<NONE>\x00")
        elif isinstance(part, bytes):
            hasher.update(part)
            hasher.update(b"\x00")
        else:
            hasher.update(part.encode("utf-8"))
            hasher.update(b"\x00")
    return hasher.hexdigest()


def read_populated_workbook_preview(
    xlsx_bytes: bytes,
) -> tuple[pd.DataFrame, str, dict[str, int]]:
    """Read-only preview and outcome tally from raw populated XLSX bytes.

    Never modifies the original workbook bytes returned by the backend.
    """
    workbook = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    try:
        selected_sheet = workbook.sheetnames[0]
        for sheet_name in workbook.sheetnames:
            ws_candidate = workbook[sheet_name]
            for row in ws_candidate.iter_rows(min_row=1, max_row=5, values_only=True):
                lower_cells = {str(v).strip().lower() for v in row if v is not None}
                if "answer status" in lower_cells:
                    selected_sheet = sheet_name
                    break

        ws = workbook[selected_sheet]
        raw_rows = list(ws.iter_rows(values_only=True))
    finally:
        workbook.close()

    if not raw_rows:
        return pd.DataFrame(), selected_sheet, {}

    header_row_idx = 0
    for idx, row in enumerate(raw_rows[:10]):
        if any(cell is not None and str(cell).strip() for cell in row):
            header_row_idx = idx
            break

    raw_headers = raw_rows[header_row_idx]
    headers: list[str] = []
    seen: dict[str, int] = {}
    for col_idx, cell in enumerate(raw_headers, start=1):
        base_name = (
            str(cell).strip() if cell is not None and str(cell).strip() else f"Col {col_idx}"
        )
        count = seen.get(base_name, 0)
        seen[base_name] = count + 1
        headers.append(base_name if count == 0 else f"{base_name} ({count + 1})")

    data_rows = [
        [("" if val is None else str(val)) for val in row]
        for row in raw_rows[header_row_idx + 1 :]
        if any(val is not None and str(val).strip() for val in row)
    ]
    df = pd.DataFrame(data_rows, columns=headers)

    counts = {
        "total": len(df),
        "answered": 0,
        "partially_answered": 0,
        "insufficient_evidence": 0,
        "provider_error_inferred": 0,
    }
    lower_map = {col.lower(): col for col in df.columns}
    status_col = lower_map.get("answer status")
    answer_col = lower_map.get("answer")
    notes_col = lower_map.get("evidence notes")

    if status_col is not None:
        inferred_flags: list[bool] = []
        for _, row in df.iterrows():
            raw_status = str(row.get(status_col, "")).strip().lower()
            is_err = is_inferred_provider_error_row(
                row.get(answer_col, "") if answer_col else "",
                row.get(notes_col, "") if notes_col else "",
            )
            inferred_flags.append(is_err)
            if is_err:
                counts["provider_error_inferred"] += 1
            elif raw_status == "answered":
                counts["answered"] += 1
            elif raw_status == "partially_answered":
                counts["partially_answered"] += 1
            elif raw_status == "insufficient_evidence":
                counts["insufficient_evidence"] += 1
        df["Outcome"] = [
            "provider_error" if is_err else (str(st_val).strip().lower() or "insufficient_evidence")
            for is_err, st_val in zip(inferred_flags, df[status_col], strict=True)
        ]

    return df, selected_sheet, counts


def init_session_state() -> None:
    """Initialize expected session-state containers once per browser session."""
    defaults: dict[str, Any] = {
        "document_history": [],
        "known_documents": {},  # document_id -> filename
        "questionnaire_preview": None,
        "questionnaire_preview_sig": None,
        "populated_runs": {},  # signature -> {bytes, filename, request_id, preview_df, ...}
        "active_populated_sig": None,
        "ask_ai_result": None,
        "ask_ai_history": [],
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val
