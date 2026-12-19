"""Phase 9 RAG evaluation and benchmarking framework."""

from app.evaluation.metrics import (
    aggregate_results,
    compute_answer_metrics,
    compute_retrieval_metrics,
    is_relevant_chunk,
)
from app.evaluation.runner import load_benchmark_dataset, run_evaluation, write_reports
from app.evaluation.schemas import (
    AggregateMetrics,
    AnswerMetrics,
    BenchmarkDataset,
    BenchmarkQuestion,
    EvaluationMode,
    EvaluationReport,
    ExpectedSource,
    PerformanceMetrics,
    QuestionEvaluationResult,
    RetrievalMetrics,
)

__all__ = [
    "AggregateMetrics",
    "AnswerMetrics",
    "BenchmarkDataset",
    "BenchmarkQuestion",
    "EvaluationMode",
    "EvaluationReport",
    "ExpectedSource",
    "PerformanceMetrics",
    "QuestionEvaluationResult",
    "RetrievalMetrics",
    "aggregate_results",
    "compute_answer_metrics",
    "compute_retrieval_metrics",
    "is_relevant_chunk",
    "load_benchmark_dataset",
    "run_evaluation",
    "write_reports",
]
