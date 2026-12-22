"""API routes for evidence-grounded questionnaire answer generation."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Security, status

from app.core.config import settings
from app.core.rate_limit import require_rate_limit, run_with_concurrency_guard
from app.core.security import (
    AuthenticatedSession,
    authorize_rag_request,
    session_id_header,
    session_token_header,
)
from app.schemas.answer import AnswerGenerationRequest, AnswerGenerationResponse
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import GeminiLLMProvider
from app.services.retriever import SemanticRetriever
from app.services.session_manager import (
    SessionAuthError,
    SessionBusyError,
    SessionStorageError,
    session_manager,
)
from app.services.storage_resolver import (
    CorruptedKnowledgeBaseError,
    EmptyKnowledgeBaseError,
    load_vector_store_for_target,
    resolve_storage_target,
)

router = APIRouter(prefix="/answers", tags=["Answers"])


def get_semantic_retriever(
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
    *,
    touch: bool | None = None,
) -> SemanticRetriever:
    """Load the session-isolated (or shared) FAISS vector store into a fresh SemanticRetriever."""
    should_touch = settings.SESSION_MODE_ENABLED if touch is None else touch
    try:
        target = resolve_storage_target(
            session_id=provided_session_id,
            session_token=provided_session_token,
            touch=should_touch,
        )
        vector_store = load_vector_store_for_target(target)
    except SessionAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc
    except SessionStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Session knowledge base storage could not be resolved.",
        ) from exc
    except EmptyKnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except CorruptedKnowledgeBaseError as exc:
        # Preserve HTTP 400 in non-session mode; report HTTP 500 for corrupted session stores.
        code = (
            status.HTTP_500_INTERNAL_SERVER_ERROR
            if settings.SESSION_MODE_ENABLED
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=str(exc)) from exc

    return SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(),
        vector_store=vector_store,
    )


def get_answer_generator() -> AnswerGenerator:
    """Construct an AnswerGenerator backed by the configured Gemini provider."""
    return AnswerGenerator(llm_provider=GeminiLLMProvider())


def get_agentic_rag_workflow(
    retriever: Annotated[SemanticRetriever, Depends(get_semantic_retriever)],
    answer_generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
) -> AgenticRAGWorkflow:
    """Construct the single-agent adaptive RAG workflow."""
    return AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=answer_generator.llm_provider,
    )


def build_workflow_for_request(
    http_request: Request,
    provided_session_id: str | None,
    provided_session_token: str | None,
    *,
    touch: bool = False,
) -> AgenticRAGWorkflow:
    """Resolve workflow lazily (inside operation lease + concurrency guard).

    Honors FastAPI ``dependency_overrides`` for backward compatibility with tests.
    """
    overrides = http_request.app.dependency_overrides
    wf_override = overrides.get(get_agentic_rag_workflow)
    if wf_override is not None:
        return wf_override()

    ret_override = overrides.get(get_semantic_retriever)
    retriever = (
        ret_override()
        if ret_override is not None
        else get_semantic_retriever(
            provided_session_id=provided_session_id,
            provided_session_token=provided_session_token,
            touch=touch,
        )
    )
    gen_override = overrides.get(get_answer_generator)
    answer_generator = gen_override() if gen_override is not None else get_answer_generator()
    return AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=answer_generator.llm_provider,
    )


@router.post(
    "/generate",
    response_model=AnswerGenerationResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(authorize_rag_request),
        Depends(require_rate_limit("answers_generate", "RATE_LIMIT_ANSWERS_PER_MINUTE")),
    ],
    summary="Generate an evidence-grounded answer for a questionnaire question",
    description=(
        "Executes the single-agent LangGraph adaptive RAG workflow: analyzes the question, "
        "retrieves top-K relevant PDF chunks from FAISS, evaluates evidence sufficiency with "
        "optional bounded query rewriting, generates a grounded answer via Google Gemini, "
        "and validates citations."
    ),
)
async def generate_answer(
    request: AnswerGenerationRequest,
    http_request: Request,
    auth_session: Annotated[AuthenticatedSession | None, Depends(authorize_rag_request)],
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
) -> AnswerGenerationResponse:
    """Execute the adaptive RAG workflow and return a citation-grounded answer."""
    if len(request.question_text) > settings.MAX_QUESTION_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Question length exceeds maximum allowed limit of "
                f"{settings.MAX_QUESTION_LENGTH} characters."
            ),
        )

    on_release = None
    if auth_session is not None:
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
        on_release = lambda: session_manager.release_operation_lease(leased_session_id)  # noqa: E731

    def _run_answer() -> AnswerGenerationResponse:
        workflow = build_workflow_for_request(
            http_request=http_request,
            provided_session_id=provided_session_id,
            provided_session_token=provided_session_token,
            touch=False,
        )
        return workflow.run(
            question_text=request.question_text,
            question_id=request.question_id,
            top_k=request.top_k,
            min_score=request.min_score,
            document_ids=request.document_ids,
        )

    return await run_with_concurrency_guard(_run_answer, on_release=on_release)
