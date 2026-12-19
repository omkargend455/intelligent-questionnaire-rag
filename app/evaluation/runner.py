"""Reproducible evaluation runner comparing Traditional RAG and Agentic RAG."""

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import settings
from app.evaluation.metrics import (
    aggregate_results,
    compute_answer_metrics,
    compute_retrieval_metrics,
)
from app.evaluation.schemas import (
    BenchmarkDataset,
    EvaluationMode,
    EvaluationReport,
    PerformanceMetrics,
    QuestionEvaluationResult,
    VerificationStatus,
)
from app.schemas.answer import AnswerGenerationResponse
from app.schemas.retrieval import RetrievedChunk
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.retriever import SemanticRetriever


def load_benchmark_dataset(path: str | Path) -> BenchmarkDataset:
    """Load and validate a JSON benchmark dataset."""
    dataset_path = Path(path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(raw)


def _eval_traditional(
    question_idx: int,
    question,
    retriever: SemanticRetriever,
    generator: AnswerGenerator | None,
    mode: EvaluationMode,
    verification_status: VerificationStatus,
    top_k: int,
    min_score: float,
) -> QuestionEvaluationResult:
    """Evaluate baseline Traditional RAG (single retrieval + single generation)."""
    start = time.perf_counter()
    chunks: list[RetrievedChunk] = retriever.retrieve_for_query(
        query_text=question.question,
        top_k=top_k,
        min_score=min_score,
    )
    retrieval_metrics = compute_retrieval_metrics(
        chunks=chunks,
        expected_sources=question.expected_sources,
        k=top_k,
        answerable=question.answerable,
    )

    answer_metrics = None
    workflow_outcome: str | None = "retrieval_only"
    llm_calls = 0
    gen_attempts = 0
    provider_error: str | None = None

    if mode != "retrieval_only" and generator is not None:
        if hasattr(generator.llm_provider, "last_call_attempts"):
            generator.llm_provider.last_call_attempts = 0
        gen_attempts = 1 if chunks else 0
        try:
            response = generator.generate_answer(
                question_text=question.question,
                retrieved_chunks=chunks,
                question_id=question.id,
            )
            recorded = getattr(generator.llm_provider, "last_call_attempts", 0)
            llm_calls = recorded if recorded > 0 else (1 if chunks else 0)
            provider_error = response.error
            workflow_outcome = response.workflow_outcome or response.status
            answer_metrics = compute_answer_metrics(question, response, chunks)
        except Exception as exc:
            provider_error = f"{type(exc).__name__}: {exc}"
            workflow_outcome = "provider_error"
            fallback = AnswerGenerationResponse(
                question_id=question.id,
                question_text=question.question,
                answer="Insufficient evidence due to provider error.",
                status="insufficient_evidence",
                evidence_sufficiency="none",
                citations=[],
                evidence_explanation=provider_error,
                retrieved_chunk_count=len(chunks),
                model_name=generator.llm_provider.model_name,
                error=provider_error,
            )
            answer_metrics = compute_answer_metrics(question, fallback, chunks)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return QuestionEvaluationResult(
        question_id=question.id,
        category=question.category,
        answerable=question.answerable,
        system="traditional_rag",
        mode=mode,
        verification_status=verification_status,
        retrieval=retrieval_metrics,
        answer=answer_metrics,
        performance=PerformanceMetrics(
            latency_ms=latency_ms,
            llm_calls_used=llm_calls,
            retrieval_attempts=1,
            generation_attempts=gen_attempts,
            partial_recovery_attempts=0,
            provider_error=provider_error,
        ),
        workflow_outcome=workflow_outcome,
    )


def _eval_agentic(
    question,
    retriever: SemanticRetriever,
    workflow: AgenticRAGWorkflow | None,
    mode: EvaluationMode,
    verification_status: VerificationStatus,
    top_k: int,
    min_score: float,
) -> QuestionEvaluationResult:
    """Evaluate single-agent LangGraph Agentic RAG workflow."""
    if mode == "retrieval_only" or workflow is None:
        start = time.perf_counter()
        chunks = retriever.retrieve_for_query(
            query_text=question.question,
            top_k=top_k,
            min_score=min_score,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return QuestionEvaluationResult(
            question_id=question.id,
            category=question.category,
            answerable=question.answerable,
            system="agentic_rag",
            mode=mode,
            verification_status=verification_status,
            retrieval=compute_retrieval_metrics(
                chunks=chunks,
                expected_sources=question.expected_sources,
                k=top_k,
                answerable=question.answerable,
            ),
            answer=None,
            performance=PerformanceMetrics(
                latency_ms=latency_ms,
                llm_calls_used=0,
                retrieval_attempts=1,
                generation_attempts=0,
                partial_recovery_attempts=0,
                provider_error=None,
            ),
            workflow_outcome="retrieval_only",
        )

    # Capture first-pass chunks separately from cumulative chunks across adaptive retries.
    initial_chunks: list[RetrievedChunk] | None = None
    captured_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    original_retrieve = retriever.retrieve_for_query

    def _spy_retrieve(*args, **kwargs):
        nonlocal initial_chunks
        result = original_retrieve(*args, **kwargs)
        if initial_chunks is None:
            initial_chunks = list(result)
        for ch in result:
            if ch.chunk_id not in seen_ids:
                seen_ids.add(ch.chunk_id)
                captured_chunks.append(ch)
        return result

    start = time.perf_counter()
    provider_error: str | None = None
    retriever.retrieve_for_query = _spy_retrieve  # type: ignore[method-assign]
    try:
        response = workflow.run(
            question_text=question.question,
            question_id=question.id,
            top_k=top_k,
            min_score=min_score,
        )
        provider_error = response.error
    except Exception as exc:
        provider_error = f"{type(exc).__name__}: {exc}"
        response = AnswerGenerationResponse(
            question_id=question.id,
            question_text=question.question,
            answer="Insufficient evidence due to provider error.",
            status="insufficient_evidence",
            evidence_sufficiency="none",
            citations=[],
            evidence_explanation=provider_error,
            retrieved_chunk_count=len(captured_chunks),
            model_name=workflow.llm_provider.model_name,
            error=provider_error,
            validation_passed=False,
            workflow_outcome="provider_error",
        )
    finally:
        retriever.retrieve_for_query = original_retrieve  # type: ignore[method-assign]

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    # Initial Precision@K, Recall@K, and MRR use strictly first-pass chunks bounded to top_k.
    # Cumulative recall tracks extra evidence gathered across adaptive retries separately.
    first_pass = initial_chunks if initial_chunks is not None else []
    retrieval_metrics = compute_retrieval_metrics(
        chunks=first_pass,
        expected_sources=question.expected_sources,
        k=top_k,
        answerable=question.answerable,
        cumulative_chunks=captured_chunks,
    )
    answer_metrics = compute_answer_metrics(question, response, captured_chunks)

    return QuestionEvaluationResult(
        question_id=question.id,
        category=question.category,
        answerable=question.answerable,
        system="agentic_rag",
        mode=mode,
        verification_status=verification_status,
        retrieval=retrieval_metrics,
        answer=answer_metrics,
        performance=PerformanceMetrics(
            latency_ms=latency_ms,
            llm_calls_used=response.llm_calls_used,
            retrieval_attempts=response.retrieval_attempts,
            generation_attempts=response.generation_attempts,
            partial_recovery_attempts=response.partial_recovery_attempts,
            provider_error=provider_error,
        ),
        workflow_outcome=response.workflow_outcome or response.status,
    )


def run_evaluation(
    dataset: BenchmarkDataset,
    retriever: SemanticRetriever,
    mode: EvaluationMode = "retrieval_only",
    traditional_generator: AnswerGenerator | None = None,
    agentic_workflow: AgenticRAGWorkflow | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    limit: int | None = None,
    question_ids: list[str] | None = None,
) -> EvaluationReport:
    """Run comparative evaluation of Traditional RAG vs Agentic RAG."""
    k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
    score_threshold = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE

    if question_ids is not None:
        by_id = {q.id: q for q in dataset.questions}
        missing = [qid for qid in question_ids if qid not in by_id]
        if missing:
            raise ValueError(f"Unknown benchmark question ID(s): {missing}")
        questions = [by_id[qid] for qid in question_ids]
    else:
        questions = list(dataset.questions)

    if limit is not None:
        questions = questions[:limit]

    verification_status: VerificationStatus = "mocked" if mode == "mocked_llm" else "measured"

    if mode != "retrieval_only" and (traditional_generator is None or agentic_workflow is None):
        raise ValueError(
            "Both traditional_generator and agentic_workflow are required for LLM evaluation modes."
        )

    trad_results: list[QuestionEvaluationResult] = []
    agent_results: list[QuestionEvaluationResult] = []

    # Warm up embedding model once before timing either architecture so cold-start latency
    # is reported separately from warm-query latency.
    warmup_ms: float | None = None
    embedding_provider = getattr(retriever, "embedding_provider", None)
    if embedding_provider is not None and hasattr(embedding_provider, "embed_text"):
        w_start = time.perf_counter()
        embedding_provider.embed_text("warmup")
        warmup_ms = round((time.perf_counter() - w_start) * 1000.0, 2)

    for idx, question in enumerate(questions):
        trad_results.append(
            _eval_traditional(
                question_idx=idx,
                question=question,
                retriever=retriever,
                generator=traditional_generator,
                mode=mode,
                verification_status=verification_status,
                top_k=k,
                min_score=score_threshold,
            )
        )
        agent_results.append(
            _eval_agentic(
                question=question,
                retriever=retriever,
                workflow=agentic_workflow,
                mode=mode,
                verification_status=verification_status,
                top_k=k,
                min_score=score_threshold,
            )
        )

    aggregates = {
        "traditional_rag": aggregate_results("traditional_rag", mode, trad_results),
        "agentic_rag": aggregate_results("agentic_rag", mode, agent_results),
    }

    llm_model: str | None = None
    if agentic_workflow is not None:
        llm_model = agentic_workflow.llm_provider.model_name
    elif traditional_generator is not None:
        llm_model = traditional_generator.llm_provider.model_name

    notes = [
        f"Mode: {mode} (verification_status={verification_status}).",
        "Embedding model was warmed up before timing; embedding_warmup_ms is reported "
        "separately from warm-query mean_latency_ms.",
        "Initial Precision@K, Recall@K, and MRR are computed strictly on first-pass top-K "
        "chunks. Cumulative adaptive recall is reported separately and never modifies P@K.",
        "fact_coverage_heuristic, completeness_heuristic, evidence_faithfulness_heuristic, "
        "and unsupported_claim_heuristic are deterministic token/substring heuristics, NOT "
        "verified semantic accuracy or hallucination rates (semantic_faithfulness_verified=False).",
    ]
    if mode == "retrieval_only":
        notes.append(
            "LLM answer metrics are unverified/omitted in retrieval_only mode, and agentic_rag "
            "executes identical single-pass retrieval (no LLM query rewrite or partial recovery)."
        )

    return EvaluationReport(
        generated_at=datetime.now(UTC).isoformat(),
        dataset_version=dataset.version,
        mode=mode,
        top_k=k,
        min_score=score_threshold,
        question_count=len(questions),
        embedding_model=settings.EMBEDDING_MODEL_NAME,
        embedding_warmup_ms=warmup_ms,
        llm_model=llm_model,
        aggregates=aggregates,
        results=trad_results + agent_results,
        methodology_notes=notes,
    )


def write_reports(report: EvaluationReport, output_dir: str | Path) -> tuple[Path, Path]:
    """Write evaluation report as JSON and flat per-question CSV files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = out / f"eval_{report.mode}_{stamp}.json"
    csv_path = out / f"eval_{report.mode}_{stamp}.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    fieldnames = [
        "question_id",
        "category",
        "answerable",
        "system",
        "mode",
        "verification_status",
        "retrieved_count",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "relevant_evidence_retrieved",
        "cumulative_chunk_count",
        "cumulative_recall",
        "cumulative_relevant_evidence_retrieved",
        "actual_status",
        "fact_coverage_heuristic",
        "completeness_heuristic",
        "citation_accuracy",
        "citation_count",
        "insufficient_evidence_correct",
        "unsupported_claim_heuristic",
        "evidence_faithfulness_heuristic",
        "partial_recovery_triggered",
        "partial_recovery_succeeded",
        "latency_ms",
        "llm_calls_used",
        "retrieval_attempts",
        "generation_attempts",
        "partial_recovery_attempts",
        "provider_error",
        "workflow_outcome",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in report.results:
            ans = item.answer
            writer.writerow(
                {
                    "question_id": item.question_id,
                    "category": item.category,
                    "answerable": item.answerable,
                    "system": item.system,
                    "mode": item.mode,
                    "verification_status": item.verification_status,
                    "retrieved_count": item.retrieval.retrieved_count,
                    "precision_at_k": item.retrieval.precision_at_k,
                    "recall_at_k": item.retrieval.recall_at_k,
                    "mrr": item.retrieval.mrr,
                    "relevant_evidence_retrieved": item.retrieval.relevant_evidence_retrieved,
                    "cumulative_chunk_count": item.retrieval.cumulative_chunk_count,
                    "cumulative_recall": item.retrieval.cumulative_recall,
                    "cumulative_relevant_evidence_retrieved": (
                        item.retrieval.cumulative_relevant_evidence_retrieved
                    ),
                    "actual_status": ans.actual_status if ans else None,
                    "fact_coverage_heuristic": ans.fact_coverage_heuristic if ans else None,
                    "completeness_heuristic": ans.completeness_heuristic if ans else None,
                    "citation_accuracy": ans.citation_accuracy if ans else None,
                    "citation_count": ans.citation_count if ans else None,
                    "insufficient_evidence_correct": (
                        ans.insufficient_evidence_correct if ans else None
                    ),
                    "unsupported_claim_heuristic": (
                        ans.unsupported_claim_heuristic if ans else None
                    ),
                    "evidence_faithfulness_heuristic": (
                        ans.evidence_faithfulness_heuristic if ans else None
                    ),
                    "partial_recovery_triggered": ans.partial_recovery_triggered if ans else None,
                    "partial_recovery_succeeded": ans.partial_recovery_succeeded if ans else None,
                    "latency_ms": item.performance.latency_ms,
                    "llm_calls_used": item.performance.llm_calls_used,
                    "retrieval_attempts": item.performance.retrieval_attempts,
                    "generation_attempts": item.performance.generation_attempts,
                    "partial_recovery_attempts": item.performance.partial_recovery_attempts,
                    "provider_error": item.performance.provider_error,
                    "workflow_outcome": item.workflow_outcome,
                }
            )

    return json_path, csv_path
