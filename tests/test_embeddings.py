"""Automated tests for HuggingFace embedding generation with mocked clients."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.schemas.chunking import ChunkMetadata, TextChunk
from app.services.embeddings import EmbeddingGenerationError, HuggingFaceEmbeddingProvider

EMBEDDING_DIMS = 384


def _make_vector(seed: float = 0.1, dims: int = EMBEDDING_DIMS) -> list[float]:
    """Build a deterministic dummy vector of the expected dimensionality."""
    return [seed] * dims


def _make_chunks(count: int = 3) -> list[TextChunk]:
    """Create sample TextChunk objects for embedding tests."""
    return [
        TextChunk(
            chunk_id=f"doc_abc_p1_c{i}",
            document_id="doc_abc",
            filename="policy.pdf",
            page_number=1,
            chunk_index=i,
            text=f"Security control statement number {i}.",
            metadata=ChunkMetadata(
                start_char=0,
                end_char=35,
                char_count=35,
                page_chunk_index=i,
            ),
        )
        for i in range(count)
    ]


def test_huggingface_embed_text_success() -> None:
    """Verify single-text embedding generation with a mocked HuggingFaceEmbeddings client."""
    mock_client = MagicMock()
    expected = _make_vector(0.25)
    mock_client.embed_query.return_value = expected

    provider = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        embeddings_client=mock_client,
    )
    vector = provider.embed_text("MFA is enforced for all users.")

    assert len(vector) == EMBEDDING_DIMS
    assert vector == expected
    mock_client.embed_query.assert_called_once_with("MFA is enforced for all users.")


def test_huggingface_embed_chunks_batching_preserves_provenance() -> None:
    """Verify batched chunk embedding preserves chunk_id, document_id, and page_number."""
    mock_client = MagicMock()
    mock_client.embed_documents.side_effect = [
        [_make_vector(0.1), _make_vector(0.2)],
        [_make_vector(0.3), _make_vector(0.4)],
        [_make_vector(0.5)],
    ]

    provider = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        embeddings_client=mock_client,
    )
    chunks = _make_chunks(5)
    response = provider.embed_chunks(chunks, batch_size=2)

    assert response.metadata.provider == "huggingface"
    assert response.metadata.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert response.metadata.device == "cpu"
    assert response.metadata.total_chunks == 5
    assert response.metadata.dimensions == EMBEDDING_DIMS
    assert len(response.results) == 5
    assert mock_client.embed_documents.call_count == 3

    for idx, result in enumerate(response.results):
        assert result.chunk_id == f"doc_abc_p1_c{idx}"
        assert result.document_id == "doc_abc"
        assert result.page_number == 1
        assert result.chunk_index == idx
        assert result.dimensions == EMBEDDING_DIMS


def test_huggingface_embed_empty_chunks_returns_empty_response() -> None:
    """Verify embedding an empty chunk sequence returns zero results without model calls."""
    mock_client = MagicMock()
    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)

    response = provider.embed_chunks([])

    assert response.metadata.total_chunks == 0
    assert response.metadata.dimensions == 0
    assert response.results == []
    mock_client.embed_documents.assert_not_called()


def test_huggingface_embed_empty_text_rejected() -> None:
    """Verify empty or whitespace-only text raises EmbeddingGenerationError."""
    mock_client = MagicMock()
    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)

    with pytest.raises(EmbeddingGenerationError, match="empty text"):
        provider.embed_text("   ")

    with pytest.raises(EmbeddingGenerationError, match="empty text"):
        provider.embed_batch(["Valid text", "   "])

    mock_client.embed_query.assert_not_called()
    mock_client.embed_documents.assert_not_called()


@pytest.mark.parametrize(
    "bad_vector",
    [
        [],
        "not-a-list",
        [0.1, "invalid", 0.3],
        [True, False],
    ],
)
def test_huggingface_invalid_vector_rejected(bad_vector: Any) -> None:
    """Verify invalid vectors returned by the client raise EmbeddingGenerationError."""
    mock_client = MagicMock()
    mock_client.embed_query.return_value = bad_vector

    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)
    with pytest.raises(EmbeddingGenerationError, match="Invalid embedding response"):
        provider.embed_text("Valid input text")


def test_huggingface_count_mismatch_rejected() -> None:
    """Verify mismatched batch vector count raises EmbeddingGenerationError."""
    mock_client = MagicMock()
    mock_client.embed_documents.return_value = [_make_vector(0.1)]

    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)
    with pytest.raises(EmbeddingGenerationError, match="Embedding count mismatch"):
        provider.embed_chunks(_make_chunks(2))


def test_huggingface_inconsistent_dimensions_rejected() -> None:
    """Verify inconsistent embedding dimensions within a batch raise EmbeddingGenerationError."""
    mock_client = MagicMock()
    mock_client.embed_documents.return_value = [
        _make_vector(0.1, dims=384),
        _make_vector(0.2, dims=256),
    ]

    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)
    with pytest.raises(EmbeddingGenerationError, match="Inconsistent embedding dimensions"):
        provider.embed_chunks(_make_chunks(2))


def test_huggingface_runtime_error_handled() -> None:
    """Verify exceptions from HuggingFaceEmbeddings are wrapped in EmbeddingGenerationError."""
    mock_client = MagicMock()
    mock_client.embed_query.side_effect = RuntimeError("Model load failed")
    mock_client.embed_documents.side_effect = RuntimeError("Batch inference failed")

    provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_client)

    with pytest.raises(EmbeddingGenerationError, match="Failed to generate embedding"):
        provider.embed_text("Valid input text")

    with pytest.raises(EmbeddingGenerationError, match="Failed to generate batch embeddings"):
        provider.embed_batch(["Valid input text"])


def test_huggingface_lazy_client_initializes_with_configured_model() -> None:
    """Verify HuggingFaceEmbeddingProvider caches HuggingFaceEmbeddings across instances."""
    from app.core.config import Settings
    from app.services.embeddings import clear_embedding_model_cache

    assert Settings(_env_file=None).EMBEDDING_BATCH_SIZE == 64
    clear_embedding_model_cache()
    mock_hf_instance = MagicMock()
    mock_hf_instance.embed_query.return_value = _make_vector(0.5)

    try:
        with patch(
            "app.services.embeddings.HuggingFaceEmbeddings",
            return_value=mock_hf_instance,
        ) as mock_ctor:
            provider_a = HuggingFaceEmbeddingProvider()
            provider_b = HuggingFaceEmbeddingProvider()
            result_a = provider_a.embed_text("Test text A")
            result_b = provider_b.embed_text("Test text B")

        assert len(result_a) == EMBEDDING_DIMS
        assert len(result_b) == EMBEDDING_DIMS
        mock_ctor.assert_called_once_with(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": provider_a.batch_size},
        )
    finally:
        clear_embedding_model_cache()
