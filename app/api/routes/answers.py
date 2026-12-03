"""API routes for evidence-grounded questionnaire answer generation."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import settings
from app.schemas.answer import AnswerGenerationRequest, AnswerGenerationResponse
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


@router.post(
    "/generate",
    response_model=AnswerGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate an evidence-grounded answer for a questionnaire question",
    description=(
        "Retrieves top-K relevant PDF chunks from the FAISS vector store and generates a "
        "validated, citation-grounded answer using Google Gemini."
    ),
)
async def generate_answer(
    request: AnswerGenerationRequest,
    retriever: Annotated[SemanticRetriever, Depends(get_semantic_retriever)],
    answer_generator: Annotated[AnswerGenerator, Depends(get_answer_generator)],
) -> AnswerGenerationResponse:
    """Retrieve evidence from FAISS and generate a citation-grounded answer."""
    doc_filter = set(request.document_ids) if request.document_ids else None
    retrieved_chunks = retriever.retrieve_for_query(
        query_text=request.question_text,
        top_k=request.top_k,
        min_score=request.min_score,
        document_ids=doc_filter,
    )

    return answer_generator.generate_answer(
        question_text=request.question_text,
        retrieved_chunks=retrieved_chunks,
        question_id=request.question_id,
    )
