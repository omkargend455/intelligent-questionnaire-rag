"""Embedding generation service using LangChain HuggingFaceEmbeddings."""

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.schemas.chunking import TextChunk
from app.schemas.embedding import (
    EmbeddingBatchMetadata,
    EmbeddingBatchResponse,
    EmbeddingResult,
)

logger = logging.getLogger("app.services.embeddings")

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], HuggingFaceEmbeddings] = {}


def _get_cached_hf_embeddings(
    model_name: str,
    device: str,
    batch_size: int,
) -> HuggingFaceEmbeddings:
    """Return a process-wide cached HuggingFaceEmbeddings instance keyed by (model, device)."""
    key = (model_name, device)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is None:
            cached = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
            )
            _MODEL_CACHE[key] = cached
        return cached


def clear_embedding_model_cache() -> None:
    """Clear the process-wide HuggingFaceEmbeddings cache (useful for tests)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


class EmbeddingGenerationError(Exception):
    """Raised when embedding generation fails or returns an invalid vector."""


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    provider_name: str
    model_name: str
    device: str

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text string."""

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of text strings."""

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
        batch_size: int | None = None,
    ) -> EmbeddingBatchResponse:
        """Generate embeddings for TextChunks while preserving chunk provenance."""
        if not chunks:
            return EmbeddingBatchResponse(
                metadata=EmbeddingBatchMetadata(
                    provider=self.provider_name,
                    model_name=self.model_name,
                    device=self.device,
                    total_chunks=0,
                    dimensions=0,
                ),
                results=[],
            )

        effective_batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        if effective_batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {effective_batch_size}.")

        results: list[EmbeddingResult] = []
        expected_dims: int | None = None

        for start in range(0, len(chunks), effective_batch_size):
            batch_chunks = chunks[start : start + effective_batch_size]
            vectors = self.embed_batch([chunk.text for chunk in batch_chunks])

            if len(vectors) != len(batch_chunks):
                raise EmbeddingGenerationError(
                    f"Embedding count mismatch: expected {len(batch_chunks)}, got {len(vectors)}."
                )

            for chunk, vector in zip(batch_chunks, vectors, strict=True):
                dims = len(vector)
                if expected_dims is None:
                    expected_dims = dims
                elif dims != expected_dims:
                    raise EmbeddingGenerationError(
                        f"Inconsistent embedding dimensions: expected {expected_dims}, got {dims}."
                    )

                results.append(
                    EmbeddingResult(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        embedding=vector,
                        dimensions=dims,
                    )
                )

        logger.info(
            "Generated %d embeddings via provider=%s model=%s (dims=%d).",
            len(results),
            self.provider_name,
            self.model_name,
            expected_dims or 0,
        )

        return EmbeddingBatchResponse(
            metadata=EmbeddingBatchMetadata(
                provider=self.provider_name,
                model_name=self.model_name,
                device=self.device,
                total_chunks=len(results),
                dimensions=expected_dims or 0,
            ),
            results=results,
        )


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """Local/self-hosted embedding provider backed by HuggingFaceEmbeddings."""

    provider_name = "huggingface"

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        embeddings_client: Any | None = None,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.device = device or settings.EMBEDDING_DEVICE
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        self._client = embeddings_client

    def _get_client(self) -> Any:
        """Return injected or process-cached HuggingFaceEmbeddings instance."""
        if self._client is None:
            self._client = _get_cached_hf_embeddings(
                model_name=self.model_name,
                device=self.device,
                batch_size=self.batch_size,
            )
        return self._client

    @staticmethod
    def _validate_vector(raw_vector: Any) -> list[float]:
        """Validate that an embedding vector is a non-empty list of numbers."""
        if not isinstance(raw_vector, list) or not raw_vector:
            raise EmbeddingGenerationError(
                "Invalid embedding response: vector must be a non-empty list."
            )

        validated: list[float] = []
        for value in raw_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingGenerationError(
                    "Invalid embedding response: vector contains non-numeric values."
                )
            validated.append(float(value))

        return validated

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text string."""
        if not text or not text.strip():
            raise EmbeddingGenerationError("Cannot generate embedding for empty text.")

        client = self._get_client()
        try:
            raw_vector = client.embed_query(text)
        except EmbeddingGenerationError:
            raise
        except Exception as exc:
            logger.error(
                "HuggingFace embedding error (%s) for model=%s.",
                type(exc).__name__,
                self.model_name,
            )
            raise EmbeddingGenerationError(
                f"Failed to generate embedding with model '{self.model_name}'."
            ) from exc

        return self._validate_vector(raw_vector)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of text strings."""
        if not texts:
            return []

        for text in texts:
            if not text or not text.strip():
                raise EmbeddingGenerationError("Cannot generate embedding for empty text.")

        client = self._get_client()
        try:
            raw_vectors = client.embed_documents(list(texts))
        except EmbeddingGenerationError:
            raise
        except Exception as exc:
            logger.error(
                "HuggingFace batch embedding error (%s) for model=%s.",
                type(exc).__name__,
                self.model_name,
            )
            raise EmbeddingGenerationError(
                f"Failed to generate batch embeddings with model '{self.model_name}'."
            ) from exc

        if not isinstance(raw_vectors, list):
            raise EmbeddingGenerationError(
                "Invalid embedding response: expected a list of embedding vectors."
            )

        return [self._validate_vector(vec) for vec in raw_vectors]
