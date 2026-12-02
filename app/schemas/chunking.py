"""Pydantic schemas for page-aware PDF text chunking."""

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Provenance and structural metadata for a text chunk."""

    start_char: int = Field(..., ge=0, description="0-based start character offset on the page")
    end_char: int = Field(..., ge=1, description="0-based exclusive end character offset on page")
    char_count: int = Field(..., ge=1, description="Length of the chunk text in characters")
    page_chunk_index: int = Field(
        ...,
        ge=0,
        description="0-based index of this chunk within its source page",
    )


class TextChunk(BaseModel):
    """A meaningful text chunk extracted from a PDF page with full source provenance."""

    chunk_id: str = Field(
        ...,
        description="Deterministic, unique identifier for this chunk",
        examples=["doc_a1b2c3d4e5f6_p1_c0"],
    )
    document_id: str = Field(..., description="Identifier of the source PDF document")
    filename: str = Field(..., description="Original sanitized filename of the source PDF")
    page_number: int = Field(..., ge=1, description="1-based original PDF page number")
    chunk_index: int = Field(..., ge=0, description="0-based sequential chunk index in document")
    text: str = Field(..., min_length=1, description="Non-empty chunk text content")
    metadata: ChunkMetadata
