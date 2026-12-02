"""Automated tests for PDF text chunking and chunking configuration validation."""

import pymupdf
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.document import DocumentMetadata, ExtractedPage, ParsedDocument
from app.services.pdf_parser import parse_pdf_bytes
from app.services.text_chunker import chunk_document, chunk_documents


def _make_parsed_doc(
    pages: list[tuple[int, str]],
    document_id: str = "doc_test123456",
    filename: str = "sample_policy.pdf",
) -> ParsedDocument:
    """Build a ParsedDocument test object without touching disk."""
    extracted_pages = [ExtractedPage(page_number=num, text=txt) for num, txt in pages]
    pages_with_text = sum(1 for _, txt in pages if txt.strip())
    return ParsedDocument(
        metadata=DocumentMetadata(
            document_id=document_id,
            filename=filename,
            total_pages=len(pages),
            pages_with_text=pages_with_text,
            requires_ocr=pages_with_text == 0,
            status="ocr_required" if pages_with_text == 0 else "processed",
        ),
        pages=extracted_pages,
    )


def test_chunk_short_page_single_chunk() -> None:
    """Verify a short page produces a single chunk preserving document and page metadata."""
    doc = _make_parsed_doc([(1, "All administrative users must enable MFA.")])
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=50)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "doc_test123456_p1_c0"
    assert chunk.document_id == "doc_test123456"
    assert chunk.filename == "sample_policy.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.text == "All administrative users must enable MFA."
    assert chunk.metadata.char_count == len(chunk.text)
    assert chunk.metadata.page_chunk_index == 0


def test_chunk_long_page_splits_within_limit() -> None:
    """Verify a long page is split into multiple chunks respecting chunk_size."""
    sentence = "Enterprise data is encrypted at rest using AES-256 and rotated keys. "
    long_text = sentence * 10  # ~690 chars
    doc = _make_parsed_doc([(1, long_text)])

    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= 200
        assert chunk.page_number == 1
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"doc_test123456_p1_c{idx}"
        assert chunk.metadata.page_chunk_index == idx


def test_chunk_overlap_preserves_context() -> None:
    """Verify consecutive chunks from a long page share overlapping text."""
    words = [f"word{i:03d}" for i in range(60)]
    long_text = " ".join(words)
    doc = _make_parsed_doc([(1, long_text)])

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=30)

    assert len(chunks) >= 3
    first_tail = chunks[0].text[-15:]
    assert first_tail in chunks[1].text


def test_chunk_multiple_pages_preserves_page_boundaries() -> None:
    """Verify chunks never cross page boundaries and preserve original 1-based page numbers."""
    doc = _make_parsed_doc(
        [
            (1, "Page one security policy. " * 10),
            (2, "Page two disaster recovery."),
            (3, "Page three compliance audit. " * 10),
        ]
    )

    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20)

    page_numbers = [c.page_number for c in chunks]
    assert 1 in page_numbers
    assert 2 in page_numbers
    assert 3 in page_numbers
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    page_2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(page_2_chunks) == 1
    assert page_2_chunks[0].text == "Page two disaster recovery."
    assert "Page one" not in page_2_chunks[0].text
    assert "Page three" not in page_2_chunks[0].text


def test_chunk_empty_and_whitespace_pages_ignored() -> None:
    """Verify empty and whitespace-only pages produce zero chunks."""
    doc = _make_parsed_doc(
        [
            (1, ""),
            (2, "   \n\t   "),
            (3, "Only valid page text."),
            (4, "  "),
        ]
    )

    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)

    assert len(chunks) == 1
    assert chunks[0].page_number == 3
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Only valid page text."


def test_chunk_documents_preserves_distinct_document_ids() -> None:
    """Verify chunk_documents handles multiple documents and preserves each document_id."""
    doc_a = _make_parsed_doc([(1, "Document A text.")], document_id="doc_aaa", filename="a.pdf")
    doc_b = _make_parsed_doc([(1, "Document B text.")], document_id="doc_bbb", filename="b.pdf")

    chunks = chunk_documents([doc_a, doc_b], chunk_size=200, chunk_overlap=20)

    assert len(chunks) == 2
    assert chunks[0].document_id == "doc_aaa"
    assert chunks[0].filename == "a.pdf"
    assert chunks[1].document_id == "doc_bbb"
    assert chunks[1].filename == "b.pdf"
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_chunk_from_pymupdf_parsed_document() -> None:
    """Verify end-to-end compatibility between parse_pdf_bytes and chunk_document."""
    pdf = pymupdf.open()
    try:
        pdf.new_page().insert_text((72, 72), "SOC 2 Type II report covers annual audits.")
        pdf.new_page().insert_text((72, 72), "Backups are replicated across regions daily.")
        pdf_bytes = pdf.tobytes()
    finally:
        pdf.close()

    parsed = parse_pdf_bytes(pdf_bytes, filename="soc2.pdf")
    chunks = chunk_document(parsed, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].document_id == parsed.metadata.document_id
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert "SOC 2 Type II" in chunks[0].text
    assert "Backups are replicated" in chunks[1].text


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunk_params_raise_value_error(chunk_size: int, chunk_overlap: int) -> None:
    """Verify invalid chunk_size or chunk_overlap raises ValueError."""
    doc = _make_parsed_doc([(1, "Sample text")])
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_settings_validation_rejects_overlap_gte_chunk_size() -> None:
    """Verify Pydantic Settings rejects CHUNK_OVERLAP >= CHUNK_SIZE."""
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(CHUNK_SIZE=100, CHUNK_OVERLAP=100)

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(CHUNK_SIZE=100, CHUNK_OVERLAP=120)
