"""Pydantic schemas for PDF document ingestion and page-level text extraction."""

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
    """Response payload returned after ingesting one or more PDF documents."""

    total_documents: int = Field(
        ...,
        ge=1,
        description="Total number of PDF documents processed in this request",
        examples=[1],
    )
    documents: list[ParsedDocument]
