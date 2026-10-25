"""Service for validating, parsing, and extracting questions from Excel workbooks."""

import io
import logging
from collections.abc import Sequence
from zipfile import BadZipFile

import openpyxl
from fastapi import HTTPException, UploadFile, status
from openpyxl.utils import column_index_from_string
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.worksheet.worksheet import Worksheet

from app.core.config import settings
from app.schemas.questionnaire import (
    ExtractedQuestion,
    QuestionnaireMetadata,
    QuestionnaireUploadResponse,
)

logger = logging.getLogger("app.services.questionnaire_parser")

COMMON_QUESTION_SYNONYMS: set[str] = {
    "question",
    "questions",
    "question text",
    "question description",
    "inquiry",
    "prompt",
    "requirement",
    "requirements",
    "item description",
}


async def read_and_validate_upload(file: UploadFile, max_size_bytes: int) -> bytes:
    """Read an uploaded file in chunks, validating extension and file size constraints."""
    filename = file.filename or "unknown.xlsx"

    if not filename.lower().endswith(".xlsx"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only '.xlsx' Excel workbooks are supported.",
        )

    contents = bytearray()
    chunk_size = 64 * 1024  # 64 KB chunks
    total_bytes = 0

    while chunk := await file.read(chunk_size):
        total_bytes += len(chunk)
        if total_bytes > max_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Uploaded file exceeds maximum allowed size of "
                    f"{max_size_bytes} bytes ({max_size_bytes // (1024 * 1024)} MB)."
                ),
            )
        contents.extend(chunk)

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    return bytes(contents)


def _resolve_column_and_header_row(
    ws: Worksheet,
    target_column: str,
    max_scan_rows: int = 10,
) -> tuple[int, int, str]:
    """Locate the 1-based column index, header row number, and display label for questions."""
    normalized_target = target_column.strip().lower()
    scan_limit = min(max_scan_rows, ws.max_row or 1)

    # 1. Direct header matching within top rows
    for row_idx in range(1, scan_limit + 1):
        for col_idx in range(1, (ws.max_column or 1) + 1):
            cell_val = ws.cell(row=row_idx, column=col_idx).value
            if cell_val is not None:
                cell_text = str(cell_val).strip()
                if cell_text.lower() == normalized_target:
                    return col_idx, row_idx, cell_text

    # 2. Synonym matching if searching for default "Question"
    if normalized_target == "question":
        for row_idx in range(1, scan_limit + 1):
            for col_idx in range(1, (ws.max_column or 1) + 1):
                cell_val = ws.cell(row=row_idx, column=col_idx).value
                if cell_val is not None:
                    cell_text = str(cell_val).strip()
                    if cell_text.lower() in COMMON_QUESTION_SYNONYMS:
                        return col_idx, row_idx, cell_text

    # 3. Column letter match (e.g. "A", "B", "C")
    target_upper = target_column.strip().upper()
    if target_upper.isalpha() and len(target_upper) <= 3:
        try:
            col_idx = column_index_from_string(target_upper)
            if col_idx <= (ws.max_column or 1):
                return col_idx, 1, f"Column {target_upper}"
        except ValueError:
            pass

    # 4. 1-based integer column index (e.g. "1", "2")
    if target_column.strip().isdigit():
        col_idx = int(target_column.strip())
        if 1 <= col_idx <= (ws.max_column or 1):
            return col_idx, 1, f"Column {col_idx}"

    # Gather available candidate headers from row 1 to provide a clear error message
    available_headers: list[str] = [
        str(ws.cell(row=1, column=c).value).strip()
        for c in range(1, (ws.max_column or 1) + 1)
        if ws.cell(row=1, column=c).value is not None
    ]

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Could not locate question column matching '{target_column}' in worksheet "
            f"'{ws.title}'. Available header columns: {available_headers}"
        ),
    )


def parse_questionnaire_bytes(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
    question_column: str | None = None,
    has_header: bool = True,
) -> QuestionnaireUploadResponse:
    """Parse Excel workbook in memory, extract questions, and construct structured response."""
    try:
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=False)
    except (BadZipFile, InvalidFileException, KeyError, ValueError) as exc:
        logger.warning("Failed to open workbook '%s' due to format corruption: %s", filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Unable to open Excel workbook. The file may be corrupt, "
                "password-protected, or not a valid .xlsx file."
            ),
        ) from exc
    except Exception as exc:
        logger.warning("Unexpected error reading workbook '%s': %s", filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed Excel workbook could not be processed.",
        ) from exc

    try:
        sheetnames: Sequence[str] = wb.sheetnames
        if not sheetnames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The Excel workbook contains no worksheets.",
            )

        # Resolve target worksheet
        if sheet_name:
            if sheet_name not in sheetnames:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Worksheet '{sheet_name}' not found. "
                        f"Available sheets: {', '.join(sheetnames)}"
                    ),
                )
            ws = wb[sheet_name]
        else:
            ws = wb.active if wb.active is not None else wb[sheetnames[0]]

        # Verify worksheet is not empty
        if ws.max_row is None or ws.max_column is None or ws.max_row < 1 or ws.max_column < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Worksheet '{ws.title}' is empty.",
            )

        has_any_content = any(
            cell.value is not None
            for row in ws.iter_rows(max_row=min(ws.max_row, 20))
            for cell in row
        )
        if not has_any_content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Worksheet '{ws.title}' contains no data.",
            )

        # Resolve question column and header row
        target_col = question_column or settings.DEFAULT_QUESTION_COLUMN
        col_idx, header_row, resolved_col_label = _resolve_column_and_header_row(ws, target_col)

        start_row = header_row + 1 if has_header else header_row

        extracted_questions: list[ExtractedQuestion] = []
        for row_idx in range(start_row, ws.max_row + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if cell.value is None:
                continue
            question_text = str(cell.value).strip()
            if not question_text:
                continue

            extracted_questions.append(
                ExtractedQuestion(
                    question_id=f"q_row_{row_idx}",
                    row_number=row_idx,
                    worksheet_name=ws.title,
                    question_text=question_text,
                )
            )

        if not extracted_questions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"No valid questions found in worksheet '{ws.title}' under column "
                    f"'{resolved_col_label}'. All rows were blank or empty."
                ),
            )

        logger.info(
            "Successfully extracted %d questions from '%s' (sheet: '%s', col: '%s')",
            len(extracted_questions),
            filename,
            ws.title,
            resolved_col_label,
        )

        return QuestionnaireUploadResponse(
            metadata=QuestionnaireMetadata(
                filename=filename,
                file_size_bytes=len(file_bytes),
                worksheet_name=ws.title,
                question_column=resolved_col_label,
                total_questions=len(extracted_questions),
            ),
            questions=extracted_questions,
        )
    finally:
        wb.close()
