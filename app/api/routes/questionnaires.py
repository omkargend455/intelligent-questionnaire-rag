"""API routes for questionnaire upload, parsing, and automated Excel population."""

from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.responses import Response

from app.api.routes.answers import get_answer_generator, get_semantic_retriever
from app.core.config import settings
from app.schemas.answer import AnswerGenerationResponse
from app.schemas.questionnaire import QuestionnaireUploadResponse
from app.services.answer_generator import AnswerGenerator
from app.services.excel_populator import populate_questionnaire_workbook
from app.services.file_validation import sanitize_filename
from app.services.questionnaire_parser import (
    parse_questionnaire_bytes,
    read_and_validate_upload,
)
from app.services.retriever import SemanticRetriever

router = APIRouter(prefix="/questionnaires", tags=["Questionnaires"])

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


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

    filename = sanitize_filename(file.filename, fallback="questionnaire.xlsx")

    return parse_questionnaire_bytes(
        file_bytes=file_bytes,
        filename=filename,
        sheet_name=sheet_name,
        question_column=question_column,
        has_header=has_header,
    )


@router.post(
    "/populate",
    status_code=status.HTTP_200_OK,
    summary="Populate Excel questionnaire using indexed PDF evidence and Gemini",
    description=(
        "Accepts an .xlsx questionnaire, extracts questions, retrieves relevant PDF chunks "
        "from FAISS, generates evidence-grounded answers via Gemini, and returns a new "
        "completed .xlsx workbook for download."
    ),
    responses={
        200: {
            "content": {XLSX_MEDIA_TYPE: {}},
            "description": "Completed Excel questionnaire workbook (.xlsx)",
        }
    },
)
async def populate_questionnaire(
    file: Annotated[UploadFile, File(description="Excel questionnaire (.xlsx)")],
    retriever: Annotated[SemanticRetriever, Depends(get_semantic_retriever)],
    answer_generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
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
    answer_column: Annotated[
        str | None,
        Query(
            description=(
                "Optional target answer column header or letter (e.g. 'Answer', 'D'). "
                "Reuses an existing 'Answer' column if present, or appends a new column."
            )
        ),
    ] = None,
    has_header: Annotated[
        bool,
        Query(description="Whether the first row of the questionnaire is a header row."),
    ] = True,
    top_k: Annotated[
        int | None,
        Query(ge=1, le=50, description="Optional override for number of retrieved chunks."),
    ] = None,
    min_score: Annotated[
        float | None,
        Query(ge=-1.0, le=1.0, description="Optional override for minimum similarity score."),
    ] = None,
) -> Response:
    """Populate an uploaded Excel questionnaire end-to-end and return it as a download."""
    file_bytes = await read_and_validate_upload(
        file=file,
        max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
    )
    original_filename = sanitize_filename(file.filename, fallback="questionnaire.xlsx")

    parsed_questionnaire = parse_questionnaire_bytes(
        file_bytes=file_bytes,
        filename=original_filename,
        sheet_name=sheet_name,
        question_column=question_column,
        has_header=has_header,
    )

    retrieval_results = retriever.retrieve_for_questions(
        questions=parsed_questionnaire.questions,
        top_k=top_k,
        min_score=min_score,
    )

    generated_answers: list[AnswerGenerationResponse] = []
    for question, retrieval in zip(
        parsed_questionnaire.questions,
        retrieval_results,
        strict=True,
    ):
        generated_answers.append(
            answer_generator.generate_answer(
                question_text=question.question_text,
                retrieved_chunks=retrieval.retrieved_chunks,
                question_id=question.question_id,
            )
        )

    populated_bytes = populate_questionnaire_workbook(
        file_bytes=file_bytes,
        worksheet_name=parsed_questionnaire.metadata.worksheet_name,
        questions=parsed_questionnaire.questions,
        answers=generated_answers,
        answer_column=answer_column,
        has_header=has_header,
    )

    stem = PurePosixPath(original_filename).stem or "questionnaire"
    output_filename = f"{stem}_populated.xlsx"

    return Response(
        content=populated_bytes,
        media_type=XLSX_MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{output_filename}"'},
    )
