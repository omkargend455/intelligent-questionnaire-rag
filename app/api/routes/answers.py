"""API routes for evidence-grounded questionnaire answer generation."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import settings
from app.core.rate_limit import require_rate_limit, run_with_concurrency_guard
from app.schemas.answer import AnswerGenerationRequest, AnswerGenerationResponse
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import GeminiLLMProvider
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore, VectorStoreError

router = APIRouter(prefix="/answers", tags=["Answers"])


def get_semantic_retriever() -> SemanticRetriever:
    """Load the persisted FAISS vector store and construct a SemanticRetriever."""
    try:
        vector_store = FaissVectorStore.load(settings.VECTOR_STORE_DIR)
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Vector store is not initialized or could not be loaded. "
                "Index PDF documents before generating answers."
            ),
        ) from exc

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


@router.post(
    "/generate",
    response_model=AnswerGenerationResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_rate_limit("answers_generate", "RATE_LIMIT_ANSWERS_PER_MINUTE"))],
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
    workflow: Annotated[AgenticRAGWorkflow, Depends(get_agentic_rag_workflow)],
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
    return await run_with_concurrency_guard(
        lambda: workflow.run(
            question_text=request.question_text,
            question_id=request.question_id,
            top_k=request.top_k,
            min_score=request.min_score,
            document_ids=request.document_ids,
        )
    )
