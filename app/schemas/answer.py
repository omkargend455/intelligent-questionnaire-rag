"""Pydantic schemas for evidence-grounded LLM answer generation and citation resolution."""

from typing import Literal

from pydantic import BaseModel, Field

AnswerStatus = Literal["answered", "partially_answered", "insufficient_evidence"]
EvidenceSufficiency = Literal["strong", "partial", "none"]


class LLMAnswerPayload(BaseModel):
    """Structured JSON payload expected directly from the LLM provider."""

    answer: str = Field(
        ...,
        description="Grounded answer derived strictly from supplied PDF evidence",
    )
    status: AnswerStatus = Field(
        ...,
        description="Whether the question was answered, partially answered, or lacked evidence",
    )
    evidence_sufficiency: EvidenceSufficiency = Field(
        ...,
        description="Assessment of how strongly the supplied evidence supports the answer",
    )
    referenced_chunk_ids: list[str] = Field(
        default_factory=list,
        description="List of chunk IDs from the supplied context that support the answer",
    )
    evidence_explanation: str = Field(
        ...,
        description="Concise explanation of what the evidence supports or why it is insufficient",
    )
    missing_requirements: list[str] = Field(
        default_factory=list,
        description="Question parts or requirements not yet supported by supplied evidence",
    )


class AnswerCitation(BaseModel):
    """Backend-resolved source citation derived from original retrieved chunk metadata."""

    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Source PDF document identifier")
    filename: str = Field(..., description="Original sanitized PDF filename")
    page_number: int = Field(..., ge=1, description="1-based original PDF page number")
    similarity_score: float = Field(..., description="Retrieval similarity score for this chunk")


class AnswerGenerationRequest(BaseModel):
    """Request payload for generating an evidence-grounded answer for a question."""

    question_text: str = Field(
        ...,
        min_length=1,
        description="Questionnaire question text to answer using indexed PDF evidence",
        examples=["Do you enforce multi-factor authentication (MFA) for administrative access?"],
    )
    question_id: str | None = Field(
        default=None,
        description="Optional extracted questionnaire question identifier (e.g., q_row_2)",
        examples=["q_row_2"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional override for number of chunks to retrieve from FAISS",
        examples=[5],
    )
    min_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional override for minimum cosine similarity score threshold",
        examples=[0.0],
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval scope",
        examples=[None],
    )


class AnswerGenerationResponse(BaseModel):
    """Validated, citation-grounded answer response returned by the backend."""

    question_id: str | None = Field(
        default=None,
        description="Optional questionnaire question identifier",
    )
    question_text: str = Field(..., description="The question that was evaluated")
    answer: str = Field(
        ...,
        description="Evidence-grounded answer or abstention message",
    )
    status: AnswerStatus = Field(..., description="Answer completion status")
    evidence_sufficiency: EvidenceSufficiency = Field(
        ...,
        description="Strength of supporting evidence",
    )
    citations: list[AnswerCitation] = Field(
        default_factory=list,
        description="Backend-resolved source citations from original retrieved chunks",
    )
    evidence_explanation: str = Field(
        ...,
        description="Explanation of supporting evidence or abstention reason",
    )
    retrieved_chunk_count: int = Field(
        ...,
        ge=0,
        description="Number of chunks retrieved and supplied as context",
    )
    model_name: str = Field(..., description="LLM model identifier used for generation")
    error: str | None = Field(
        default=None,
        description="Sanitized error message if LLM generation failed",
    )
    retrieval_attempts: int = Field(
        default=1,
        ge=0,
        description="Number of retrieval attempts executed by the workflow",
    )
    generation_attempts: int = Field(
        default=0,
        ge=0,
        description="Number of answer generation/correction attempts executed",
    )
    partial_recovery_attempts: int = Field(
        default=0,
        ge=0,
        description="Number of targeted partial-answer recovery attempts executed",
    )
    llm_calls_used: int = Field(
        default=0,
        ge=0,
        description="Total LLM calls consumed for this question, including provider retries",
    )
    validation_passed: bool = Field(
        default=True,
        description="Whether deterministic answer and citation validation passed",
    )
    workflow_outcome: str | None = Field(
        default=None,
        description=(
            "Terminal workflow outcome "
            "(e.g., answered, insufficient_evidence, validation_failed, provider_error)"
        ),
    )
