"""Pydantic schemas for RAG evaluation datasets, metrics, and comparative reports."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

BenchmarkCategory = Literal[
    "direct",
    "numerical",
    "multi_part",
    "cross_document",
    "partial_recovery",
    "unanswerable",
]
EvaluationMode = Literal["retrieval_only", "mocked_llm", "live_gemini"]
SystemName = Literal["traditional_rag", "agentic_rag"]
VerificationStatus = Literal["measured", "mocked", "unverified"]


class ExpectedSource(BaseModel):
    """Verified ground-truth source reference for a benchmark question."""

    filename: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    document_id: str | None = Field(default=None)
    chunk_id: str | None = Field(default=None)


class BenchmarkQuestion(BaseModel):
    """Single evaluated question with verified ground truth and category."""

    id: str = Field(..., min_length=1)
    category: BenchmarkCategory
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    answerable: bool = Field(default=True)
    notes: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_ground_truth(self) -> "BenchmarkQuestion":
        """Enforce consistency between answerable flag, category, and expected sources."""
        if self.category == "unanswerable" and self.answerable:
            raise ValueError(
                f"Question '{self.id}' has category 'unanswerable' but answerable=True"
            )
        if self.answerable and not self.expected_sources:
            raise ValueError(
                f"Answerable question '{self.id}' must list at least one expected source"
            )
        if not self.answerable and self.expected_sources:
            raise ValueError(f"Unanswerable question '{self.id}' must not list expected sources")
        return self


class BenchmarkDataset(BaseModel):
    """Validated collection of benchmark questions."""

    version: str = Field(..., min_length=1)
    description: str = Field(default="")
    questions: list[BenchmarkQuestion] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "BenchmarkDataset":
        """Reject duplicate question IDs in a dataset."""
        seen: set[str] = set()
        for q in self.questions:
            if q.id in seen:
                raise ValueError(f"Duplicate benchmark question ID: '{q.id}'")
            seen.add(q.id)
        return self


class RetrievalMetrics(BaseModel):
    """Per-question retrieval metrics (None for unanswerable questions).

    ``precision_at_k``, ``recall_at_k``, ``mrr``, and ``relevant_evidence_retrieved``
    are computed strictly on the **initial** retrieval pass (bounded to ``top_k``).
    Cumulative metrics reflect all unique chunks gathered across adaptive retries
    without distorting ``precision_at_k``.
    """

    retrieved_count: int = Field(..., ge=0)
    precision_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    mrr: float | None = Field(default=None, ge=0.0, le=1.0)
    relevant_evidence_retrieved: bool | None = Field(default=None)

    # Cumulative adaptive retrieval metrics (never used to compute Precision@K)
    cumulative_chunk_count: int | None = Field(default=None, ge=0)
    cumulative_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    cumulative_relevant_evidence_retrieved: bool | None = Field(default=None)


class AnswerMetrics(BaseModel):
    """Per-question answer evaluation metrics.

    All fact-matching, completeness, faithfulness, and unsupported-claim fields are
    deterministic heuristics, NOT verified semantic accuracy or hallucination rates
    (``semantic_faithfulness_verified=False``).
    """

    actual_status: str
    fact_coverage_heuristic: float | None = Field(default=None, ge=0.0, le=1.0)
    completeness_heuristic: bool
    citation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_count: int = Field(..., ge=0)
    expected_source_count: int = Field(..., ge=0)
    insufficient_evidence_correct: bool | None = Field(default=None)
    unsupported_claim_heuristic: bool = Field(default=False)
    evidence_faithfulness_heuristic: float | None = Field(default=None, ge=0.0, le=1.0)
    partial_recovery_triggered: bool = Field(default=False)
    partial_recovery_succeeded: bool = Field(default=False)
    semantic_faithfulness_verified: bool = Field(default=False)


class PerformanceMetrics(BaseModel):
    """Per-question execution latency and resource usage metrics."""

    latency_ms: float = Field(..., ge=0.0)
    llm_calls_used: int = Field(..., ge=0)
    retrieval_attempts: int = Field(..., ge=0)
    generation_attempts: int = Field(..., ge=0)
    partial_recovery_attempts: int = Field(..., ge=0)
    provider_error: str | None = Field(default=None)


class QuestionEvaluationResult(BaseModel):
    """Evaluation output for a single (system, question) pair."""

    question_id: str
    category: BenchmarkCategory
    answerable: bool
    system: SystemName
    mode: EvaluationMode
    verification_status: VerificationStatus
    retrieval: RetrievalMetrics
    answer: AnswerMetrics | None = Field(default=None)
    performance: PerformanceMetrics
    workflow_outcome: str | None = Field(default=None)


class AggregateMetrics(BaseModel):
    """Aggregate benchmark metrics for a single system."""

    system: SystemName
    mode: EvaluationMode
    verification_status: VerificationStatus
    question_count: int = Field(..., ge=0)
    answerable_count: int = Field(..., ge=0)
    unanswerable_count: int = Field(..., ge=0)

    # Initial retrieval aggregates (computed strictly on first-pass top-K, answerable only)
    mean_precision_at_k: float | None = None
    mean_recall_at_k: float | None = None
    mrr: float | None = None
    relevant_evidence_rate: float | None = None

    # Cumulative adaptive retrieval aggregates (does not alter Precision@K)
    mean_cumulative_recall: float | None = None
    cumulative_relevant_evidence_rate: float | None = None

    # Answer aggregates (None in retrieval_only mode; heuristic unless semantically verified)
    mean_fact_coverage_heuristic: float | None = None
    completeness_heuristic_rate: float | None = None
    mean_citation_accuracy: float | None = None
    mean_evidence_faithfulness_heuristic: float | None = None
    unsupported_claim_heuristic_rate: float | None = None
    insufficient_evidence_detection_rate: float | None = None

    # Performance aggregates (warm-query latency; cold-start tracked separately on report)
    mean_latency_ms: float = 0.0
    mean_llm_calls: float = 0.0
    mean_retrieval_attempts: float = 0.0
    mean_generation_attempts: float = 0.0
    provider_failure_rate: float = 0.0
    partial_recovery_trigger_count: int = 0
    partial_recovery_success_rate: float | None = None


class EvaluationReport(BaseModel):
    """Top-level JSON/CSV evaluation report comparing RAG systems."""

    generated_at: str
    dataset_version: str
    mode: EvaluationMode
    top_k: int
    min_score: float
    question_count: int
    embedding_model: str
    embedding_warmup_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="One-time embedding model cold-start warmup latency recorded before queries",
    )
    llm_model: str | None = None
    aggregates: dict[str, AggregateMetrics]
    results: list[QuestionEvaluationResult]
    methodology_notes: list[str] = Field(default_factory=list)
