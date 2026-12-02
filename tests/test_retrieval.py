"""Automated tests for FAISS vector storage, persistence, and semantic retrieval."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.document import DocumentMetadata, ExtractedPage, ParsedDocument
from app.schemas.questionnaire import ExtractedQuestion
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore, VectorStoreError

DIMS = 384


def _topic_vector(topic_index: int, dims: int = DIMS) -> list[float]:
    """Create a deterministic unit-like vector pointing primarily along topic_index."""
    vec = [0.0] * dims
    vec[topic_index % dims] = 1.0
    return vec


def _make_chunk(
    chunk_id: str,
    document_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> TextChunk:
    """Build a TextChunk fixture."""
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        metadata=ChunkMetadata(
            start_char=0,
            end_char=len(text),
            char_count=len(text),
            page_chunk_index=0,
        ),
    )


def _mock_provider_by_keywords() -> HuggingFaceEmbeddingProvider:
    """Create a HuggingFaceEmbeddingProvider backed by deterministic keyword-mapped vectors."""

    def _encode(text: str) -> list[float]:
        lower = text.lower()
        if "mfa" in lower or "authentication" in lower:
            return _topic_vector(0)
        if "encrypt" in lower or "aes-256" in lower:
            return _topic_vector(1)
        if "backup" in lower or "recovery" in lower:
            return _topic_vector(2)
        return _topic_vector(3)

    mock_client = MagicMock()
    mock_client.embed_query.side_effect = _encode
    mock_client.embed_documents.side_effect = lambda texts: [_encode(t) for t in texts]
    return HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        embeddings_client=mock_client,
    )


def test_faiss_add_search_and_metadata_preservation() -> None:
    """Verify FAISS indexes chunks and returns top-K matches with full citation metadata."""
    store = FaissVectorStore()
    chunks = [
        _make_chunk("doc1_p1_c0", "doc1", "security.pdf", 1, 0, "MFA is required for all logins."),
        _make_chunk("doc1_p2_c0", "doc1", "security.pdf", 2, 1, "Data is encrypted with AES-256."),
        _make_chunk("doc2_p1_c0", "doc2", "dr.pdf", 1, 0, "Daily backups are stored off-site."),
    ]
    vectors = [_topic_vector(0), _topic_vector(1), _topic_vector(2)]

    summary = store.add_chunks(chunks, vectors)
    assert summary.total_vectors == 3
    assert summary.indexed_documents == 2
    assert summary.dimensions == DIMS
    assert summary.added_chunks == 3
    assert summary.skipped_duplicates == 0

    results = store.search_by_vector(_topic_vector(1), top_k=2)
    assert len(results) == 2
    top = results[0]
    assert top.chunk_id == "doc1_p2_c0"
    assert top.document_id == "doc1"
    assert top.filename == "security.pdf"
    assert top.page_number == 2
    assert top.chunk_index == 1
    assert top.chunk_text == "Data is encrypted with AES-256."
    assert top.similarity_score == pytest.approx(1.0, abs=1e-5)
    assert top.citation.document_id == "doc1"
    assert top.citation.filename == "security.pdf"
    assert top.citation.page_number == 2
    assert top.citation.chunk_id == "doc1_p2_c0"


def test_faiss_persist_and_load_roundtrip(tmp_path: Path) -> None:
    """Verify FAISS index and metadata persist to disk and reload identically."""
    store = FaissVectorStore()
    chunks = [
        _make_chunk("doc1_p1_c0", "doc1", "policy.pdf", 1, 0, "MFA policy details."),
        _make_chunk("doc1_p3_c0", "doc1", "policy.pdf", 3, 1, "Backup retention is 30 days."),
    ]
    store.add_chunks(chunks, [_topic_vector(0), _topic_vector(2)])

    saved_dir = store.save(tmp_path / "faiss_store")
    assert (saved_dir / "index.faiss").exists()
    assert (saved_dir / "metadata.json").exists()

    reloaded = FaissVectorStore.load(saved_dir)
    assert reloaded.total_vectors == 2
    assert reloaded.dimensions == DIMS
    assert reloaded.indexed_document_ids == {"doc1"}
    assert reloaded.has_chunk("doc1_p1_c0")

    matches = reloaded.search_by_vector(_topic_vector(2), top_k=1)
    assert len(matches) == 1
    assert matches[0].chunk_id == "doc1_p3_c0"
    assert matches[0].page_number == 3
    assert matches[0].chunk_text == "Backup retention is 30 days."


def test_duplicate_chunks_skipped_during_indexing(tmp_path: Path) -> None:
    """Verify duplicate chunks and re-indexed documents are skipped without re-embedding."""
    provider = _mock_provider_by_keywords()
    retriever = SemanticRetriever(embedding_provider=provider)

    doc = ParsedDocument(
        metadata=DocumentMetadata(
            document_id="doc_sec",
            filename="security_controls.pdf",
            total_pages=2,
            pages_with_text=2,
            requires_ocr=False,
            status="processed",
        ),
        pages=[
            ExtractedPage(page_number=1, text="MFA is enforced for all administrators."),
            ExtractedPage(page_number=2, text="All databases use AES-256 encryption."),
        ],
    )

    first_summary = retriever.index_documents([doc], persist=True, persist_dir=tmp_path)
    assert first_summary.added_chunks == 2
    assert first_summary.skipped_duplicates == 0
    assert first_summary.total_vectors == 2
    assert provider._client.embed_documents.call_count == 1

    # Re-index the same document: should skip all chunks and avoid embedding calls
    second_summary = retriever.index_documents([doc], persist=True, persist_dir=tmp_path)
    assert second_summary.added_chunks == 0
    assert second_summary.skipped_duplicates == 2
    assert second_summary.total_vectors == 2
    assert provider._client.embed_documents.call_count == 1


def test_retrieve_for_excel_questions_across_multiple_pdfs() -> None:
    """Verify semantic retrieval matches Excel questions to the right PDF pages and citations."""
    provider = _mock_provider_by_keywords()
    retriever = SemanticRetriever(embedding_provider=provider)

    doc_security = ParsedDocument(
        metadata=DocumentMetadata(
            document_id="doc_sec",
            filename="infosec_policy.pdf",
            total_pages=2,
            pages_with_text=2,
            requires_ocr=False,
            status="processed",
        ),
        pages=[
            ExtractedPage(page_number=1, text="MFA is mandatory for all user accounts."),
            ExtractedPage(page_number=2, text="Customer data is encrypted at rest with AES-256."),
        ],
    )
    doc_dr = ParsedDocument(
        metadata=DocumentMetadata(
            document_id="doc_dr",
            filename="business_continuity.pdf",
            total_pages=1,
            pages_with_text=1,
            requires_ocr=False,
            status="processed",
        ),
        pages=[
            ExtractedPage(page_number=1, text="Automated backup and disaster recovery runs daily."),
        ],
    )

    summary = retriever.index_documents([doc_security, doc_dr])
    assert summary.total_vectors == 3
    assert summary.indexed_documents == 2

    questions = [
        ExtractedQuestion(
            question_id="q_row_2",
            row_number=2,
            worksheet_name="Vendor Assessment",
            question_text="Do you enforce MFA for user authentication?",
        ),
        ExtractedQuestion(
            question_id="q_row_4",
            row_number=4,
            worksheet_name="Vendor Assessment",
            question_text="What encryption standard is used at rest?",
        ),
        ExtractedQuestion(
            question_id="q_row_5",
            row_number=5,
            worksheet_name="Vendor Assessment",
            question_text="How often are backup and recovery jobs executed?",
        ),
    ]

    results = retriever.retrieve_for_questions(questions, top_k=2)
    assert len(results) == 3

    # Question 1 -> infosec_policy.pdf page 1
    assert results[0].question_id == "q_row_2"
    assert results[0].row_number == 2
    assert results[0].retrieved_chunks[0].filename == "infosec_policy.pdf"
    assert results[0].retrieved_chunks[0].page_number == 1
    assert "MFA" in results[0].retrieved_chunks[0].chunk_text

    # Question 2 -> infosec_policy.pdf page 2
    assert results[1].retrieved_chunks[0].filename == "infosec_policy.pdf"
    assert results[1].retrieved_chunks[0].page_number == 2
    assert "AES-256" in results[1].retrieved_chunks[0].chunk_text

    # Question 3 -> business_continuity.pdf page 1
    assert results[2].retrieved_chunks[0].filename == "business_continuity.pdf"
    assert results[2].retrieved_chunks[0].page_number == 1
    assert "backup" in results[2].retrieved_chunks[0].chunk_text.lower()


def test_retrieve_with_document_filter_and_min_score() -> None:
    """Verify document_ids filtering and min_score threshold work as expected."""
    provider = _mock_provider_by_keywords()
    retriever = SemanticRetriever(embedding_provider=provider)
    chunks = [
        _make_chunk("d1_p1_c0", "doc_1", "a.pdf", 1, 0, "MFA enabled."),
        _make_chunk("d2_p1_c0", "doc_2", "b.pdf", 1, 0, "AES-256 encryption."),
    ]
    retriever.index_chunks(chunks)

    filtered = retriever.retrieve_for_query(
        "Do you enforce MFA?",
        top_k=5,
        min_score=0.5,
        document_ids={"doc_1"},
    )
    assert len(filtered) == 1
    assert filtered[0].document_id == "doc_1"

    no_high_score = retriever.retrieve_for_query(
        "Do you enforce MFA?",
        top_k=5,
        min_score=0.9,
        document_ids={"doc_2"},
    )
    assert no_high_score == []


def test_vector_store_edge_cases_and_errors(tmp_path: Path) -> None:
    """Verify error handling for empty stores, dimension mismatches, and corrupted files."""
    empty_store = FaissVectorStore()
    assert empty_store.search_by_vector(_topic_vector(0)) == []

    with pytest.raises(VectorStoreError, match="Cannot persist an empty"):
        empty_store.save(tmp_path / "empty")

    with pytest.raises(VectorStoreError, match="not found"):
        FaissVectorStore.load(tmp_path / "missing")

    # Zero-norm vector rejection
    chunk = _make_chunk("c1", "d1", "f.pdf", 1, 0, "text")
    with pytest.raises(VectorStoreError, match="Zero-norm"):
        empty_store.add_chunks([chunk], [[0.0] * DIMS])

    # Dimension mismatch on add and search
    empty_store.add_chunks([chunk], [_topic_vector(0)])
    chunk2 = _make_chunk("c2", "d1", "f.pdf", 2, 1, "text 2")
    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        empty_store.add_chunks([chunk2], [[1.0, 0.0]])

    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        empty_store.search_by_vector([1.0, 0.0])

    # Corrupted metadata detection on load
    save_dir = empty_store.save(tmp_path / "corrupt")
    (save_dir / "metadata.json").write_text(json.dumps({"records": []}), encoding="utf-8")
    with pytest.raises(VectorStoreError, match="Corrupted FAISS vector store"):
        FaissVectorStore.load(save_dir)
