"""Semantic retrieval service connecting embeddings, FAISS indexing, and questions."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from app.core.config import settings
from app.schemas.chunking import TextChunk
from app.schemas.document import ParsedDocument
from app.schemas.questionnaire import ExtractedQuestion
from app.schemas.retrieval import IndexSummary, QuestionRetrievalResult, RetrievedChunk
from app.services.embeddings import EmbeddingProvider
from app.services.text_chunker import chunk_documents
from app.services.vector_store import FaissVectorStore

logger = logging.getLogger("app.services.retriever")


class SemanticRetriever:
    """Coordinates PDF chunk indexing and semantic similarity retrieval for questions."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store if vector_store is not None else FaissVectorStore()

    def index_chunks(
        self,
        chunks: Sequence[TextChunk],
        persist: bool = False,
        persist_dir: str | Path | None = None,
        *,
        max_dir_bytes: int | None = None,
        min_free_disk_bytes: int | None = None,
        pre_commit_check: Callable[[], None] | None = None,
    ) -> IndexSummary:
        """Embed and index new TextChunks, skipping chunks already present in the store."""
        if not chunks:
            return IndexSummary(
                total_vectors=self.vector_store.total_vectors,
                indexed_documents=len(self.vector_store.indexed_document_ids),
                dimensions=self.vector_store.dimensions,
                added_chunks=0,
                skipped_duplicates=0,
            )

        new_chunks: list[TextChunk] = []
        seen_in_batch: set[str] = set()
        skipped_duplicates = 0

        for chunk in chunks:
            if self.vector_store.has_chunk(chunk.chunk_id) or chunk.chunk_id in seen_in_batch:
                skipped_duplicates += 1
                continue
            seen_in_batch.add(chunk.chunk_id)
            new_chunks.append(chunk)

        if not new_chunks:
            return IndexSummary(
                total_vectors=self.vector_store.total_vectors,
                indexed_documents=len(self.vector_store.indexed_document_ids),
                dimensions=self.vector_store.dimensions,
                added_chunks=0,
                skipped_duplicates=skipped_duplicates,
            )

        embedding_response = self.embedding_provider.embed_chunks(new_chunks)
        vectors = [item.embedding for item in embedding_response.results]
        summary = self.vector_store.add_chunks(new_chunks, vectors)
        summary.skipped_duplicates += skipped_duplicates

        if persist and summary.total_vectors > 0:
            self.vector_store.save(
                directory=persist_dir,
                max_dir_bytes=max_dir_bytes,
                min_free_disk_bytes=min_free_disk_bytes,
                pre_commit_check=pre_commit_check,
            )

        return summary

    def index_documents(
        self,
        documents: Sequence[ParsedDocument],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = False,
        persist_dir: str | Path | None = None,
    ) -> IndexSummary:
        """Chunk parsed PDF documents, generate embeddings, and store them in FAISS."""
        chunks = chunk_documents(
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self.index_chunks(chunks=chunks, persist=persist, persist_dir=persist_dir)

    def retrieve_for_query(
        self,
        query_text: str,
        top_k: int | None = None,
        min_score: float | None = None,
        document_ids: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-K relevant document chunks for a single query string."""
        if not query_text or not query_text.strip():
            return []

        query_vector = self.embedding_provider.embed_text(query_text)
        return self.vector_store.search_by_vector(
            query_vector=query_vector,
            top_k=top_k if top_k is not None else settings.RETRIEVAL_TOP_K,
            min_score=min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE,
            document_ids=document_ids,
        )

    def retrieve_for_questions(
        self,
        questions: Sequence[ExtractedQuestion],
        top_k: int | None = None,
        min_score: float | None = None,
        document_ids: set[str] | None = None,
    ) -> list[QuestionRetrievalResult]:
        """Retrieve top-K relevant chunks with citations for each Excel questionnaire question."""
        if not questions:
            return []

        resolved_top_k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        resolved_min_score = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE

        query_vectors = self.embedding_provider.embed_batch(
            [question.question_text for question in questions]
        )

        results: list[QuestionRetrievalResult] = []
        for question, query_vector in zip(questions, query_vectors, strict=True):
            matches = self.vector_store.search_by_vector(
                query_vector=query_vector,
                top_k=resolved_top_k,
                min_score=resolved_min_score,
                document_ids=document_ids,
            )
            results.append(
                QuestionRetrievalResult(
                    question_id=question.question_id,
                    row_number=question.row_number,
                    worksheet_name=question.worksheet_name,
                    question_text=question.question_text,
                    retrieved_chunks=matches,
                )
            )

        logger.info(
            "Retrieved evidence for %d questionnaire questions (top_k=%d).",
            len(results),
            resolved_top_k,
        )
        return results
