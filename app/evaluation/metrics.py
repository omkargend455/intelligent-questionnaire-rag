"""Deterministic retrieval, answer, and aggregate metric calculations for RAG evaluation."""

import re
from collections.abc import Sequence

from app.evaluation.schemas import (
    AggregateMetrics,
    AnswerMetrics,
    BenchmarkQuestion,
    EvaluationMode,
    ExpectedSource,
    QuestionEvaluationResult,
    RetrievalMetrics,
    SystemName,
    VerificationStatus,
)
from app.schemas.answer import AnswerGenerationResponse
from app.schemas.retrieval import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for deterministic substring matching."""
    return " ".join(text.lower().split())


def _source_key(filename: str, page_number: int) -> tuple[str, int]:
    """Canonical matching key for a source PDF page."""
    return (filename.strip().lower(), page_number)


def is_relevant_chunk(chunk: RetrievedChunk, expected_sources: Sequence[ExpectedSource]) -> bool:
    """Return True if a retrieved chunk matches an expected (filename, page_number) source."""
    expected_keys = {_source_key(s.filename, s.page_number) for s in expected_sources}
    return _source_key(chunk.filename, chunk.page_number) in expected_keys


def compute_retrieval_metrics(
    chunks: Sequence[RetrievedChunk],
    expected_sources: Sequence[ExpectedSource],
    k: int,
    answerable: bool,
    cumulative_chunks: Sequence[RetrievedChunk] | None = None,
) -> RetrievalMetrics:
    """Compute initial Precision@K, Recall@K, MRR, and optional cumulative adaptive recall.

    ``precision_at_k`` is strictly computed over ``chunks[:k]`` divided by ``k``.
    ``cumulative_chunks`` (when provided) only computes ``cumulative_recall`` and
    ``cumulative_relevant_evidence_retrieved`` so extra adaptive chunks never alter Precision@K.
    """
    top_chunks = list(chunks[:k]) if k > 0 else []
    if not answerable or not expected_sources:
        return RetrievalMetrics(
            retrieved_count=len(top_chunks),
            cumulative_chunk_count=(
                len(cumulative_chunks) if cumulative_chunks is not None else None
            ),
        )

    expected_keys = {_source_key(s.filename, s.page_number) for s in expected_sources}
    relevant_hits = 0
    matched_expected: set[tuple[str, int]] = set()
    first_relevant_rank: int | None = None

    for rank, chunk in enumerate(top_chunks, start=1):
        key = _source_key(chunk.filename, chunk.page_number)
        if key in expected_keys:
            relevant_hits += 1
            matched_expected.add(key)
            if first_relevant_rank is None:
                first_relevant_rank = rank

    denom_k = k if k > 0 else 1
    precision = relevant_hits / denom_k
    recall = len(matched_expected) / len(expected_keys)
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0

    cum_count: int | None = None
    cum_recall: float | None = None
    cum_rel: bool | None = None
    if cumulative_chunks is not None:
        cum_count = len(cumulative_chunks)
        cum_matched = {
            _source_key(c.filename, c.page_number)
            for c in cumulative_chunks
            if _source_key(c.filename, c.page_number) in expected_keys
        }
        cum_recall = round(len(cum_matched) / len(expected_keys), 4)
        cum_rel = len(cum_matched) > 0

    return RetrievalMetrics(
        retrieved_count=len(top_chunks),
        precision_at_k=round(precision, 4),
        recall_at_k=round(recall, 4),
        mrr=round(mrr, 4),
        relevant_evidence_retrieved=len(matched_expected) > 0,
        cumulative_chunk_count=cum_count,
        cumulative_recall=cum_recall,
        cumulative_relevant_evidence_retrieved=cum_rel,
    )


def compute_answer_metrics(
    question: BenchmarkQuestion,
    response: AnswerGenerationResponse,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> AnswerMetrics:
    """Compute deterministic answer, citation, and heuristic faithfulness metrics.

    Note: Fact coverage and citation checks are deterministic heuristics, NOT full
    semantic entailment verification (`semantic_faithfulness_verified=False`).
    """
    normalized_answer = _normalize_text(response.answer)
    citation_count = len(response.citations)
    expected_keys = {_source_key(s.filename, s.page_number) for s in question.expected_sources}

    recovery_triggered = response.partial_recovery_attempts > 0
    recovery_succeeded = (
        recovery_triggered and response.status == "answered" and response.error is None
    )

    if not question.answerable:
        ie_correct = response.status == "insufficient_evidence"
        unsupported = not ie_correct
        return AnswerMetrics(
            actual_status=response.status,
            fact_coverage_heuristic=None,
            completeness_heuristic=ie_correct,
            citation_accuracy=None,
            citation_count=citation_count,
            expected_source_count=0,
            insufficient_evidence_correct=ie_correct,
            unsupported_claim_heuristic=unsupported,
            evidence_faithfulness_heuristic=1.0 if ie_correct else 0.0,
            partial_recovery_triggered=recovery_triggered,
            partial_recovery_succeeded=False,
            semantic_faithfulness_verified=False,
        )

    # Required fact coverage (deterministic substring heuristic)
    if question.required_facts:
        matched_facts = sum(
            1 for fact in question.required_facts if _normalize_text(fact) in normalized_answer
        )
        fact_coverage: float | None = round(matched_facts / len(question.required_facts), 4)
        all_facts_present = matched_facts == len(question.required_facts)
    else:
        fact_coverage = None
        all_facts_present = response.status == "answered"

    # Citation accuracy: fraction of returned citations matching expected sources
    if citation_count > 0:
        valid_citations = sum(
            1 for c in response.citations if _source_key(c.filename, c.page_number) in expected_keys
        )
        citation_accuracy: float | None = round(valid_citations / citation_count, 4)
    else:
        citation_accuracy = 0.0 if response.status != "insufficient_evidence" else None

    # Unsupported claim flag: claims answered/partial with zero citations
    unsupported = response.status in ("answered", "partially_answered") and citation_count == 0

    # Heuristic faithfulness: overlap of answer tokens with cited chunk texts
    faithfulness: float | None = None
    if response.status == "insufficient_evidence":
        faithfulness = None
    elif citation_count > 0 and retrieved_chunks:
        cited_ids = {c.chunk_id for c in response.citations}
        cited_text = " ".join(
            ch.chunk_text.lower() for ch in retrieved_chunks if ch.chunk_id in cited_ids
        )
        evidence_tokens = set(_WORD_RE.findall(cited_text))
        answer_tokens = [t for t in _WORD_RE.findall(normalized_answer) if len(t) > 2]
        if answer_tokens and evidence_tokens:
            supported_tokens = sum(1 for t in answer_tokens if t in evidence_tokens)
            faithfulness = round(supported_tokens / len(answer_tokens), 4)
    else:
        faithfulness = 0.0

    complete = response.status == "answered" and all_facts_present and not unsupported

    return AnswerMetrics(
        actual_status=response.status,
        fact_coverage_heuristic=fact_coverage,
        completeness_heuristic=complete,
        citation_accuracy=citation_accuracy,
        citation_count=citation_count,
        expected_source_count=len(expected_keys),
        insufficient_evidence_correct=None,
        unsupported_claim_heuristic=unsupported,
        evidence_faithfulness_heuristic=faithfulness,
        partial_recovery_triggered=recovery_triggered,
        partial_recovery_succeeded=recovery_succeeded,
        semantic_faithfulness_verified=False,
    )


def _mean(values: Sequence[float]) -> float | None:
    """Return rounded mean of non-empty sequence, or None if empty."""
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def aggregate_results(
    system: SystemName,
    mode: EvaluationMode,
    results: Sequence[QuestionEvaluationResult],
) -> AggregateMetrics:
    """Compute aggregate retrieval, answer, and performance metrics for one system."""
    verification_status: VerificationStatus
    if mode == "retrieval_only":
        verification_status = "measured"
    elif mode == "mocked_llm":
        verification_status = "mocked"
    else:
        verification_status = "measured"

    total = len(results)
    answerable_results = [r for r in results if r.answerable]
    unanswerable_results = [r for r in results if not r.answerable]

    precisions = [
        r.retrieval.precision_at_k
        for r in answerable_results
        if r.retrieval.precision_at_k is not None
    ]
    recalls = [
        r.retrieval.recall_at_k
        for r in answerable_results
        if r.retrieval.recall_at_k is not None
    ]
    mrrs = [r.retrieval.mrr for r in answerable_results if r.retrieval.mrr is not None]
    rel_flags = [
        1.0 if r.retrieval.relevant_evidence_retrieved else 0.0
        for r in answerable_results
        if r.retrieval.relevant_evidence_retrieved is not None
    ]
    cum_recalls = [
        r.retrieval.cumulative_recall
        for r in answerable_results
        if r.retrieval.cumulative_recall is not None
    ]
    cum_rel_flags = [
        1.0 if r.retrieval.cumulative_relevant_evidence_retrieved else 0.0
        for r in answerable_results
        if r.retrieval.cumulative_relevant_evidence_retrieved is not None
    ]

    answered_entries = [r for r in results if r.answer is not None]
    fact_coverages = [
        r.answer.fact_coverage_heuristic
        for r in answered_entries
        if r.answer is not None and r.answer.fact_coverage_heuristic is not None
    ]
    completeness = [
        1.0 if r.answer.completeness_heuristic else 0.0
        for r in answered_entries
        if r.answer is not None
    ]
    cit_accs = [
        r.answer.citation_accuracy
        for r in answered_entries
        if r.answer is not None and r.answer.citation_accuracy is not None
    ]
    faiths = [
        r.answer.evidence_faithfulness_heuristic
        for r in answered_entries
        if r.answer is not None and r.answer.evidence_faithfulness_heuristic is not None
    ]
    unsupported = [
        1.0 if r.answer.unsupported_claim_heuristic else 0.0
        for r in answered_entries
        if r.answer is not None
    ]
    ie_checks = [
        1.0 if r.answer.insufficient_evidence_correct else 0.0
        for r in answered_entries
        if r.answer is not None and r.answer.insufficient_evidence_correct is not None
    ]
    recovery_triggers = [
        r for r in answered_entries if r.answer is not None and r.answer.partial_recovery_triggered
    ]
    recovery_successes = [
        r for r in recovery_triggers if r.answer is not None and r.answer.partial_recovery_succeeded
    ]

    provider_failures = sum(1 for r in results if r.performance.provider_error is not None)

    return AggregateMetrics(
        system=system,
        mode=mode,
        verification_status=verification_status,
        question_count=total,
        answerable_count=len(answerable_results),
        unanswerable_count=len(unanswerable_results),
        mean_precision_at_k=_mean(precisions),
        mean_recall_at_k=_mean(recalls),
        mrr=_mean(mrrs),
        relevant_evidence_rate=_mean(rel_flags),
        mean_cumulative_recall=_mean(cum_recalls),
        cumulative_relevant_evidence_rate=_mean(cum_rel_flags),
        mean_fact_coverage_heuristic=_mean(fact_coverages),
        completeness_heuristic_rate=_mean(completeness),
        mean_citation_accuracy=_mean(cit_accs),
        mean_evidence_faithfulness_heuristic=_mean(faiths),
        unsupported_claim_heuristic_rate=_mean(unsupported),
        insufficient_evidence_detection_rate=_mean(ie_checks),
        mean_latency_ms=_mean([r.performance.latency_ms for r in results]) or 0.0,
        mean_llm_calls=_mean([float(r.performance.llm_calls_used) for r in results]) or 0.0,
        mean_retrieval_attempts=(
            _mean([float(r.performance.retrieval_attempts) for r in results]) or 0.0
        ),
        mean_generation_attempts=(
            _mean([float(r.performance.generation_attempts) for r in results]) or 0.0
        ),
        provider_failure_rate=round(provider_failures / total, 4) if total else 0.0,
        partial_recovery_trigger_count=len(recovery_triggers),
        partial_recovery_success_rate=(
            round(len(recovery_successes) / len(recovery_triggers), 4)
            if recovery_triggers
            else None
        ),
    )
