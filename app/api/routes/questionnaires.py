"""API routes for questionnaire upload and processing."""

from typing import Annotated

from fastapi import APIRouter, File, Query, UploadFile, status

from app.core.config import settings
from app.schemas.questionnaire import QuestionnaireUploadResponse
from app.services.questionnaire_parser import (
    parse_questionnaire_bytes,
    read_and_validate_upload,
)

router = APIRouter(prefix="/questionnaires", tags=["Questionnaires"])


@router.post(
    "/upload",
    response_model=QuestionnaireUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and parse Excel questionnaire",
    description=(
        "Accepts an .xlsx workbook, validates file size and format, and extracts questions "
        "from a specified or default column into structured JSON."
    ),
)
async def upload_questionnaire(
    file: Annotated[UploadFile, File(description="Excel questionnaire (.xlsx)")],
    sheet_name: Annotated[
        str | None,
        Query(description="Optional worksheet name to target. Defaults to active or first sheet."),
    ] = None,
    question_column: Annotated[
        str | None,
        Query(
            description=(
                "Optional question column header or letter (e.g. 'Question', 'B'). "
                "Defaults to 'Question'."
            )
        ),
    ] = None,
    has_header: Annotated[
        bool,
        Query(description="Whether the first row of the questionnaire is a header row."),
    ] = True,
) -> QuestionnaireUploadResponse:
    """Handle Excel questionnaire upload, validation, and question extraction."""
    file_bytes = await read_and_validate_upload(
        file=file,
        max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
    )

    filename = file.filename or "questionnaire.xlsx"

    return parse_questionnaire_bytes(
        file_bytes=file_bytes,
        filename=filename,
        sheet_name=sheet_name,
        question_column=question_column,
        has_header=has_header,
    )
