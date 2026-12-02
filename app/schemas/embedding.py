"""Pydantic schemas for text chunk embedding generation."""

from pydantic import BaseModel, Field


class EmbeddingResult(BaseModel):
    """Embedding vector and source provenance for a single text chunk."""

    chunk_id: str = Field(..., description="Identifier of the embedded text chunk")
    document_id: str = Field(..., description="Identifier of the source PDF document")
    page_number: int = Field(..., ge=1, description="1-based original PDF page number")
    chunk_index: int = Field(..., ge=0, description="0-based chunk index within the document")
    embedding: list[float] = Field(..., min_length=1, description="Dense embedding vector")
    dimensions: int = Field(..., ge=1, description="Dimensionality of the embedding vector")


class EmbeddingBatchMetadata(BaseModel):
    """Metadata describing an embedding generation run."""

    provider: str = Field(
        ...,
        description="Embedding provider identifier",
        examples=["huggingface"],
    )
    model_name: str = Field(
        ...,
        description="Embedding model name used",
        examples=["sentence-transformers/all-MiniLM-L6-v2"],
    )
    device: str = Field(..., description="Compute device used for embedding generation")
    total_chunks: int = Field(..., ge=0, description="Total number of chunks embedded")
    dimensions: int = Field(..., ge=0, description="Embedding vector dimensionality")


class EmbeddingBatchResponse(BaseModel):
    """Structured output containing embedding metadata and per-chunk embedding vectors."""

    metadata: EmbeddingBatchMetadata
    results: list[EmbeddingResult]
