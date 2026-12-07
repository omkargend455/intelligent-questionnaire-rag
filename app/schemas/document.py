"""Pydantic schemas for PDF document ingestion, page-level extraction, and indexing."""

from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """Represents text extracted from a single PDF page."""

    page_number: int = Field(
        ...,
        ge=1,
        description="1-based original page number in the PDF document",
        examples=[1],
    )
    text: str = Field(
        ...,
        description="Extracted text content from the page (empty string if none found)",
        examples=["Section 1: Information Security Policy..."],
    )


class DocumentMetadata(BaseModel):
    """Metadata describing a processed PDF document."""

    document_id: str = Field(
        ...,
        description="Deterministic, stable document identifier",
        examples=["doc_a1b2c3d4e5f6"],
    )
    filename: str = Field(
        ...,
        description="Sanitized original filename of the uploaded PDF",
        examples=["security_policy.pdf"],
    )
    total_pages: int = Field(
        ...,
        ge=0,
        description="Total number of pages in the PDF document",
        examples=[12],
    )
    pages_with_text: int = Field(
        ...,
        ge=0,
        description="Number of pages containing extractable text",
        examples=[12],
    )
    requires_ocr: bool = Field(
        ...,
        description="True if the document has no extractable text and requires OCR",
        examples=[False],
    )
    status: str = Field(
        ...,
        description="Processing status of the document (e.g., 'processed', 'ocr_required')",
        examples=["processed"],
    )


class ParsedDocument(BaseModel):
    """A processed PDF document with metadata and page-by-page extracted text."""

    metadata: DocumentMetadata
    pages: list[ExtractedPage]


class DocumentUploadResponse(BaseModel):
    """Response payload returned after ingesting and indexing one or more PDF documents."""

    total_documents: int = Field(
        ...,
        ge=1,
        description="Total number of PDF documents processed in this request",
        examples=[1],
    )
    indexing_status: str = Field(
        default="indexed",
        description=("Vector indexing status ('indexed', 'already_indexed', or 'skipped_no_text')"),
        examples=["indexed"],
    )
    indexed_document_count: int = Field(
        default=0,
        ge=0,
        description="Total distinct documents currently persisted in the FAISS vector store",
        examples=[1],
    )
    indexed_chunk_count: int = Field(
        default=0,
        ge=0,
        description="Total chunks currently persisted in the FAISS vector store",
        examples=[40],
    )
    added_chunk_count: int = Field(
        default=0,
        ge=0,
        description="Number of new chunks added to the vector store in this request",
        examples=[40],
    )
    skipped_duplicate_count: int = Field(
        default=0,
        ge=0,
        description="Number of duplicate chunks skipped because they were already indexed",
        examples=[0],
    )
    documents: list[ParsedDocument]
