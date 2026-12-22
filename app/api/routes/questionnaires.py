"""API routes for questionnaire upload, parsing, and automated Excel population."""

from pathlib import PurePosixPath
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Security,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.api.routes.answers import build_workflow_for_request
from app.core.config import settings
from app.core.rate_limit import require_rate_limit, run_with_concurrency_guard
from app.core.security import (
    AuthenticatedSession,
    authorize_rag_request,
    session_id_header,
    session_token_header,
)
from app.schemas.answer import AnswerGenerationResponse
from app.schemas.questionnaire import QuestionnaireUploadResponse
from app.services.excel_populator import populate_questionnaire_workbook
from app.services.file_validation import sanitize_filename
from app.services.questionnaire_parser import (
    parse_questionnaire_bytes,
    read_and_validate_upload,
)
from app.services.session_manager import SessionAuthError, SessionBusyError, session_manager

router = APIRouter(prefix="/questionnaires", tags=["Questionnaires"])

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _acquire_lease_or_http_error(
    auth_session: AuthenticatedSession | None,
    provided_session_token: str | None,
):
    """Acquire a session operation lease when in session mode and return its release callback."""
    if auth_session is None:
        return None
    try:
        session_manager.acquire_operation_lease(
            auth_session.session_id,
            provided_session_token or "",
        )
    except SessionAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    leased_session_id = auth_session.session_id
    return lambda: session_manager.release_operation_lease(leased_session_id)


@router.post(
    "/upload",
    response_model=QuestionnaireUploadResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(authorize_rag_request),
        Depends(require_rate_limit("questionnaires_preview", "RATE_LIMIT_PREVIEW_PER_MINUTE")),
    ],
    summary="Upload and parse Excel questionnaire",
    description=(
        "Accepts an .xlsx workbook, validates file size and format, and extracts questions "
        "from a specified or default column into structured JSON. In session mode, requires "
        "valid session credentials (even when no PDFs have been indexed yet)."
    ),
)
async def upload_questionnaire(
    file: Annotated[UploadFile, File(description="Excel questionnaire (.xlsx)")],
    auth_session: Annotated[AuthenticatedSession | None, Depends(authorize_rag_request)],
    provided_session_token: str | None = Security(session_token_header),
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
    on_release = _acquire_lease_or_http_error(auth_session, provided_session_token)
    try:
        file_bytes = await read_and_validate_upload(
            file=file,
            max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )
    except BaseException:
        if on_release is not None:
            on_release()
        raise

    filename = sanitize_filename(file.filename, fallback="questionnaire.xlsx")
    return await run_with_concurrency_guard(
        lambda: parse_questionnaire_bytes(
            file_bytes=file_bytes,
            filename=filename,
            sheet_name=sheet_name,
            question_column=question_column,
            has_header=has_header,
        ),
        on_release=on_release,
    )


@router.post(
    "/populate",
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(authorize_rag_request),
        Depends(require_rate_limit("questionnaires_populate", "RATE_LIMIT_POPULATE_PER_MINUTE")),
    ],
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
    http_request: Request,
    file: Annotated[UploadFile, File(description="Excel questionnaire (.xlsx)")],
    auth_session: Annotated[AuthenticatedSession | None, Depends(authorize_rag_request)],
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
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
    on_release = _acquire_lease_or_http_error(auth_session, provided_session_token)
    try:
        file_bytes = await read_and_validate_upload(
            file=file,
            max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )
    except BaseException:
        if on_release is not None:
            on_release()
        raise
    original_filename = sanitize_filename(file.filename, fallback="questionnaire.xlsx")

    def _run_population() -> tuple[str, bytes]:
        workflow = build_workflow_for_request(
            http_request=http_request,
            provided_session_id=provided_session_id,
            provided_session_token=provided_session_token,
            touch=False,
        )
        parsed_questionnaire = parse_questionnaire_bytes(
            file_bytes=file_bytes,
            filename=original_filename,
            sheet_name=sheet_name,
            question_column=question_column,
            has_header=has_header,
        )

        retrieval_results = workflow.retriever.retrieve_for_questions(
            questions=parsed_questionnaire.questions,
            top_k=top_k,
            min_score=min_score,
        )

        remaining_llm_budget = settings.MAX_LLM_CALLS_PER_WORKBOOK
        generated_answers: list[AnswerGenerationResponse] = []
        for question, retrieval in zip(
            parsed_questionnaire.questions,
            retrieval_results,
            strict=True,
        ):
            if remaining_llm_budget <= 0:
                generated_answers.append(
                    AnswerGenerationResponse(
                        question_id=question.question_id,
                        question_text=question.question_text,
                        answer=(
                            "Insufficient evidence to answer this question due to "
                            "workbook LLM call budget exhaustion."
                        ),
                        status="insufficient_evidence",
                        evidence_sufficiency="none",
                        citations=[],
                        evidence_explanation=(
                            "Aggregate workbook LLM call budget "
                            f"({settings.MAX_LLM_CALLS_PER_WORKBOOK}) was exhausted."
                        ),
                        retrieved_chunk_count=len(retrieval.retrieved_chunks),
                        model_name=workflow.llm_provider.model_name,
                        error="Workbook LLM call budget exhausted.",
                        llm_calls_used=0,
                        validation_passed=False,
                        workflow_outcome="provider_error:budget_exhausted",
                    )
                )
                continue

            answer = workflow.run(
                question_text=question.question_text,
                question_id=question.question_id,
                top_k=top_k,
                min_score=min_score,
                initial_chunks=retrieval.retrieved_chunks,
                max_llm_calls=remaining_llm_budget,
            )
            remaining_llm_budget -= max(0, answer.llm_calls_used)
            generated_answers.append(answer)

        populated = populate_questionnaire_workbook(
            file_bytes=file_bytes,
            worksheet_name=parsed_questionnaire.metadata.worksheet_name,
            questions=parsed_questionnaire.questions,
            answers=generated_answers,
            answer_column=answer_column,
            has_header=has_header,
        )
        stem = PurePosixPath(original_filename).stem or "questionnaire"
        return f"{stem}_populated.xlsx", populated

    output_filename, populated_bytes = await run_with_concurrency_guard(
        _run_population,
        on_release=on_release,
    )

    return Response(
        content=populated_bytes,
        media_type=XLSX_MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{output_filename}"'},
    )
