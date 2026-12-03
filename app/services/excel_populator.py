"""Service for populating generated answers and citations into Excel workbooks in memory."""

import io
import logging
from collections.abc import Sequence

import openpyxl
from openpyxl.cell.cell import MergedCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import column_index_from_string, get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.schemas.answer import AnswerCitation, AnswerGenerationResponse
from app.schemas.questionnaire import ExtractedQuestion

logger = logging.getLogger("app.services.excel_populator")

ANSWER_COLUMN_SYNONYMS: set[str] = {
    "answer",
    "answers",
    "response",
    "responses",
    "vendor response",
}

HEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
HEADER_FONT = Font(bold=True)
WRAP_TOP_ALIGNMENT = Alignment(wrap_text=True, vertical="top")


def _format_citations(citations: Sequence[AnswerCitation]) -> str:
    """Format backend-resolved citations into a concise human-readable string."""
    if not citations:
        return "None"

    seen: set[tuple[str, int]] = set()
    parts: list[str] = []
    for citation in citations:
        key = (citation.filename, citation.page_number)
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{citation.filename} (p. {citation.page_number})")
    return "; ".join(parts)


def _find_header_row(ws: Worksheet, questions: Sequence[ExtractedQuestion]) -> int:
    """Infer the header row index above the first extracted question."""
    if not questions:
        return 1
    first_row = min(q.row_number for q in questions)
    return max(1, first_row - 1)


def _resolve_existing_column(
    ws: Worksheet,
    header_row: int,
    target_names: set[str],
) -> int | None:
    """Find an existing 1-based column index matching any header name on header_row."""
    for col_idx in range(1, (ws.max_column or 1) + 1):
        val = ws.cell(row=header_row, column=col_idx).value
        if val is not None and str(val).strip().lower() in target_names:
            return col_idx
    return None


def _resolve_or_append_column(
    ws: Worksheet,
    header_row: int,
    header_label: str,
    next_col: int,
    synonyms: set[str] | None = None,
    explicit_column: str | None = None,
    has_header: bool = True,
) -> tuple[int, bool, int]:
    """Resolve an existing column or allocate next_col; returns (col_idx, is_new, next_col)."""
    if explicit_column:
        cleaned = explicit_column.strip()
        if has_header:
            matched = _resolve_existing_column(ws, header_row, {cleaned.lower()})
            if matched is not None:
                return matched, False, next_col
        upper = cleaned.upper()
        if upper.isalpha() and len(upper) <= 3:
            col_idx = column_index_from_string(upper)
            return col_idx, False, max(next_col, col_idx + 1)
        if cleaned.isdigit() and int(cleaned) >= 1:
            col_idx = int(cleaned)
            return col_idx, False, max(next_col, col_idx + 1)

    if has_header:
        search_names = {header_label.lower()}
        if synonyms:
            search_names.update(synonyms)
        matched = _resolve_existing_column(ws, header_row, search_names)
        if matched is not None:
            return matched, False, next_col

    return next_col, True, next_col + 1


def _write_cell_safe(
    ws: Worksheet,
    row: int,
    column: int,
    value: str,
    alignment: Alignment | None = None,
) -> None:
    """Write a cell value safely, avoiding read-only MergedCell errors."""
    cell = ws.cell(row=row, column=column)
    if isinstance(cell, MergedCell):
        for merged_range in ws.merged_cells.ranges:
            if (
                merged_range.min_row <= row <= merged_range.max_row
                and merged_range.min_col <= column <= merged_range.max_col
            ):
                anchor = ws.cell(row=merged_range.min_row, column=merged_range.min_col)
                anchor.value = value
                if alignment is not None:
                    anchor.alignment = alignment
                return
        return

    cell.value = value
    if alignment is not None:
        cell.alignment = alignment


def _ensure_column_width(ws: Worksheet, col_idx: int, min_width: int) -> None:
    """Set a minimum column width without shrinking any existing wider column."""
    col_letter = get_column_letter(col_idx)
    existing = ws.column_dimensions[col_letter].width
    if existing is None or existing < min_width:
        ws.column_dimensions[col_letter].width = min_width


def populate_questionnaire_workbook(
    file_bytes: bytes,
    worksheet_name: str,
    questions: Sequence[ExtractedQuestion],
    answers: Sequence[AnswerGenerationResponse],
    answer_column: str | None = None,
    has_header: bool = True,
) -> bytes:
    """Populate generated answers, status, sufficiency, and citations into a copy of the workbook.

    Preserves existing worksheets, formatting, column widths, merged cells, and question text.
    """
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=False)
    try:
        if worksheet_name not in wb.sheetnames:
            raise ValueError(f"Worksheet '{worksheet_name}' not found in workbook.")

        ws = wb[worksheet_name]
        header_row = _find_header_row(ws, questions)

        answer_by_id: dict[str, AnswerGenerationResponse] = {
            ans.question_id: ans for ans in answers if ans.question_id is not None
        }

        next_col = (ws.max_column or 0) + 1

        answer_col, is_new_ans, next_col = _resolve_or_append_column(
            ws=ws,
            header_row=header_row,
            header_label="Answer",
            next_col=next_col,
            synonyms=ANSWER_COLUMN_SYNONYMS,
            explicit_column=answer_column,
            has_header=has_header,
        )
        status_col, is_new_status, next_col = _resolve_or_append_column(
            ws=ws,
            header_row=header_row,
            header_label="Answer Status",
            next_col=next_col,
            has_header=has_header,
        )
        sufficiency_col, is_new_suff, next_col = _resolve_or_append_column(
            ws=ws,
            header_row=header_row,
            header_label="Evidence Sufficiency",
            next_col=next_col,
            has_header=has_header,
        )
        citations_col, is_new_cit, next_col = _resolve_or_append_column(
            ws=ws,
            header_row=header_row,
            header_label="Source Citations",
            next_col=next_col,
            has_header=has_header,
        )
        notes_col, is_new_notes, next_col = _resolve_or_append_column(
            ws=ws,
            header_row=header_row,
            header_label="Evidence Notes",
            next_col=next_col,
            has_header=has_header,
        )

        header_specs = [
            (answer_col, is_new_ans, "Answer", 50),
            (status_col, is_new_status, "Answer Status", 22),
            (sufficiency_col, is_new_suff, "Evidence Sufficiency", 22),
            (citations_col, is_new_cit, "Source Citations", 36),
            (notes_col, is_new_notes, "Evidence Notes", 45),
        ]

        for col_idx, is_new, label, min_width in header_specs:
            if has_header and is_new:
                cell = ws.cell(row=header_row, column=col_idx)
                if not isinstance(cell, MergedCell):
                    cell.value = label
                    cell.font = HEADER_FONT
                    cell.fill = HEADER_FILL
                    cell.alignment = WRAP_TOP_ALIGNMENT
            _ensure_column_width(ws, col_idx, min_width)

        for idx, question in enumerate(questions):
            ans = answer_by_id.get(question.question_id)
            if ans is None and idx < len(answers):
                ans = answers[idx]

            row_num = question.row_number
            if ans is None:
                _write_cell_safe(
                    ws,
                    row_num,
                    answer_col,
                    "No answer generated — manual review required.",
                    WRAP_TOP_ALIGNMENT,
                )
                _write_cell_safe(
                    ws, row_num, status_col, "insufficient_evidence", WRAP_TOP_ALIGNMENT
                )
                _write_cell_safe(ws, row_num, sufficiency_col, "none", WRAP_TOP_ALIGNMENT)
                _write_cell_safe(ws, row_num, citations_col, "None", WRAP_TOP_ALIGNMENT)
                _write_cell_safe(
                    ws,
                    row_num,
                    notes_col,
                    "Answer generation did not return a result for this row.",
                    WRAP_TOP_ALIGNMENT,
                )
                continue

            if ans.status == "insufficient_evidence" or ans.evidence_sufficiency == "none":
                answer_text = ans.answer
                citations_text = "None"
            else:
                answer_text = ans.answer
                citations_text = _format_citations(ans.citations)

            notes_text = ans.evidence_explanation
            if ans.error and ans.error not in notes_text:
                notes_text = f"{notes_text} ({ans.error})" if notes_text else ans.error

            _write_cell_safe(ws, row_num, answer_col, answer_text, WRAP_TOP_ALIGNMENT)
            _write_cell_safe(ws, row_num, status_col, ans.status, WRAP_TOP_ALIGNMENT)
            _write_cell_safe(
                ws, row_num, sufficiency_col, ans.evidence_sufficiency, WRAP_TOP_ALIGNMENT
            )
            _write_cell_safe(ws, row_num, citations_col, citations_text, WRAP_TOP_ALIGNMENT)
            _write_cell_safe(ws, row_num, notes_col, notes_text, WRAP_TOP_ALIGNMENT)

        output_buffer = io.BytesIO()
        wb.save(output_buffer)
        logger.info(
            "Populated %d question rows in worksheet '%s'.",
            len(questions),
            worksheet_name,
        )
        return output_buffer.getvalue()
    finally:
        wb.close()
