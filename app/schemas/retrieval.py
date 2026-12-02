"""Pydantic schemas for FAISS vector indexing and semantic retrieval."""

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """Source citation identifying the exact PDF document and page for a retrieved chunk."""

    document_id: str = Field(..., description="Source PDF document identifier")
    filename: str = Field(..., description="Original sanitized PDF filename")
    page_number: int = Field(..., ge=1, description="1-based original PDF page number")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    chunk_index: int = Field(..., ge=0, description="0-based chunk index within the document")


class RetrievedChunk(BaseModel):
    """A retrieved PDF text chunk with similarity score and source citation."""

    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Source PDF document identifier")
    filename: str = Field(..., description="Original sanitized PDF filename")
    page_number: int = Field(..., ge=1, description="1-based original PDF page number")
    chunk_index: int = Field(..., ge=0, description="0-based chunk index within the document")
    chunk_text: str = Field(..., description="Text content of the retrieved chunk")
    similarity_score: float = Field(..., description="Cosine similarity score for this match")
    citation: SourceCitation


class QuestionRetrievalResult(BaseModel):
    """Semantic retrieval results for a single extracted Excel questionnaire question."""

    question_id: str = Field(..., description="Stable question identifier (e.g., q_row_2)")
    row_number: int = Field(..., ge=1, description="1-based original Excel row number")
    worksheet_name: str = Field(..., description="Source Excel worksheet name")
    question_text: str = Field(..., description="Text of the questionnaire question")
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Top-K relevant document chunks ordered by descending similarity",
    )


class IndexSummary(BaseModel):
    """Summary returned after adding chunks/embeddings to the FAISS vector store."""

    total_vectors: int = Field(..., ge=0, description="Total vectors currently stored in index")
    indexed_documents: int = Field(..., ge=0, description="Distinct documents in the index")
    dimensions: int = Field(..., ge=0, description="Vector dimensionality of the index")
    added_chunks: int = Field(..., ge=0, description="Number of new chunks added in this operation")
    skipped_duplicates: int = Field(
        ...,
        ge=0,
        description="Number of chunks skipped because their chunk_id was already indexed",
    )
