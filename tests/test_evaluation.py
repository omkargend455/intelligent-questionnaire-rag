"""Automated tests for Phase 9 RAG evaluation and performance benchmarking."""

import csv
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.evaluation.metrics import (
    compute_answer_metrics,
    compute_retrieval_metrics,
    is_relevant_chunk,
)
from app.evaluation.runner import load_benchmark_dataset, run_evaluation, write_reports
from app.evaluation.schemas import (
    BenchmarkDataset,
    BenchmarkQuestion,
    ExpectedSource,
)
from app.schemas.answer import AnswerCitation, AnswerGenerationResponse, LLMAnswerPayload
from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.retrieval import RetrievedChunk, SourceCitation
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import LLMProvider, LLMProviderError
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore
from scripts.evaluate_rag import main as eval_cli_main


def _make_chunk(
    chunk_id: str,
    filename: str = "Access_Control_Expanded.pdf",
    page_number: int = 12,
    text: str = "Passwords must contain at least 14 characters.",
    score: float = 0.85,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc_ac",
        filename=filename,
        page_number=page_number,
        chunk_index=0,
        chunk_text=text,
        similarity_score=score,
        start_char=0,
        end_char=len(text),
        char_count=len(text),
        page_chunk_index=0,
        citation=SourceCitation(
            document_id="doc_ac",
            filename=filename,
            page_number=page_number,
            chunk_index=0,
            chunk_id=chunk_id,
        ),
    )


class ScriptedLLM(LLMProvider):
    """Mock LLMProvider returning scripted payloads or raising scripted errors."""

    def __init__(self, responses: list[Any], model_name: str = "mock-gemini") -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self.last_call_attempts = 0

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[Any],
    ) -> Any:
        self.last_call_attempts = 1
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_benchmark_dataset_file_is_valid_and_covers_all_categories() -> None:
    """Verify evaluation/benchmark_dataset.json validates and spans all required categories."""
    dataset = load_benchmark_dataset("evaluation/benchmark_dataset.json")
    assert len(dataset.questions) >= 10
    categories = {q.category for q in dataset.questions}
    assert categories == {
        "direct",
        "numerical",
        "multi_part",
        "cross_document",
        "partial_recovery",
        "unanswerable",
    }


def test_dataset_validation_rejects_invalid_definitions() -> None:
    """Verify duplicate IDs and inconsistent answerable/source entries are rejected."""
    with pytest.raises(ValidationError):
        BenchmarkQuestion(
            id="q_bad",
            category="direct",
            question="Test?",
            expected_answer="Yes",
            expected_sources=[],
            answerable=True,
        )
    with pytest.raises(ValidationError):
        BenchmarkQuestion(
            id="q_unans_with_src",
            category="unanswerable",
            question="Test?",
            expected_answer="No",
            expected_sources=[ExpectedSource(filename="a.pdf", page_number=1)],
            answerable=False,
        )
    with pytest.raises(ValidationError):
        q = BenchmarkQuestion(
            id="dup",
            category="unanswerable",
            question="Test?",
            expected_answer="No",
            answerable=False,
        )
        BenchmarkDataset(version="1.0", questions=[q, q])


def test_retrieval_metrics_precision_recall_mrr_and_empty() -> None:
    """Verify deterministic Precision@K, Recall@K, MRR, and empty/unanswerable handling."""
    expected = [
        ExpectedSource(filename="Security_Policy_Expanded.pdf", page_number=9),
        ExpectedSource(filename="Security_Policy_Expanded.pdf", page_number=10),
    ]
    c_irrel = _make_chunk("c1", "Other.pdf", 1, "unrelated")
    c_p9 = _make_chunk("c2", "Security_Policy_Expanded.pdf", 9, "quarterly")
    c_p10 = _make_chunk("c3", "Security_Policy_Expanded.pdf", 10, "monthly")

    assert is_relevant_chunk(c_p9, expected) is True
    assert is_relevant_chunk(c_irrel, expected) is False

    metrics = compute_retrieval_metrics([c_irrel, c_p9, c_p10], expected, k=4, answerable=True)
    assert metrics.precision_at_k == 0.5
    assert metrics.recall_at_k == 1.0
    assert metrics.mrr == 0.5
    assert metrics.relevant_evidence_retrieved is True

    # Regression: cumulative adaptive chunks beyond K must NOT alter initial Precision@K/Recall@K.
    sep = compute_retrieval_metrics(
        chunks=[c_irrel, c_p9],
        expected_sources=expected,
        k=2,
        answerable=True,
        cumulative_chunks=[c_irrel, c_p9, c_p10],
    )
    assert sep.precision_at_k == 0.5
    assert sep.recall_at_k == 0.5
    assert sep.mrr == 0.5
    assert sep.cumulative_chunk_count == 3
    assert sep.cumulative_recall == 1.0
    assert sep.cumulative_relevant_evidence_retrieved is True

    empty = compute_retrieval_metrics([], expected, k=5, answerable=True)
    assert empty.precision_at_k == 0.0
    assert empty.recall_at_k == 0.0
    assert empty.mrr == 0.0
    assert empty.relevant_evidence_retrieved is False

    unans = compute_retrieval_metrics([c_irrel], [], k=5, answerable=False)
    assert unans.precision_at_k is None
    assert unans.recall_at_k is None
    assert unans.mrr is None


def test_answer_metrics_complete_unsupported_partial_and_unanswerable() -> None:
    """Verify answer metrics handle complete, missing citation, partial, and unanswerable cases."""
    q_ans = BenchmarkQuestion(
        id="q1",
        category="numerical",
        question="What is the minimum password length?",
        expected_answer="14 characters",
        expected_sources=[ExpectedSource(filename="Access_Control_Expanded.pdf", page_number=12)],
        required_facts=["14"],
        answerable=True,
    )
    chunk = _make_chunk("ac_p12", "Access_Control_Expanded.pdf", 12, "at least 14 characters.")
    cit = AnswerCitation(
        chunk_id="ac_p12",
        document_id="doc_ac",
        filename="Access_Control_Expanded.pdf",
        page_number=12,
        similarity_score=0.9,
    )

    good = AnswerGenerationResponse(
        question_text=q_ans.question,
        answer="Passwords must be at least 14 characters.",
        status="answered",
        evidence_sufficiency="strong",
        citations=[cit],
        evidence_explanation="Supported.",
        retrieved_chunk_count=1,
        model_name="mock",
        partial_recovery_attempts=1,
    )
    m_good = compute_answer_metrics(q_ans, good, [chunk])
    assert m_good.completeness_heuristic is True
    assert m_good.fact_coverage_heuristic == 1.0
    assert m_good.citation_accuracy == 1.0
    assert m_good.unsupported_claim_heuristic is False
    assert m_good.partial_recovery_triggered is True
    assert m_good.partial_recovery_succeeded is True
    assert m_good.semantic_faithfulness_verified is False

    no_cit = good.model_copy(update={"citations": []})
    m_nocit = compute_answer_metrics(q_ans, no_cit, [chunk])
    assert m_nocit.completeness_heuristic is False
    assert m_nocit.unsupported_claim_heuristic is True
    assert m_nocit.citation_accuracy == 0.0

    q_unans = BenchmarkQuestion(
        id="q2",
        category="unanswerable",
        question="Quantum deadline?",
        expected_answer="Insufficient evidence",
        answerable=False,
    )
    hallucinated = good.model_copy(update={"question_text": q_unans.question})
    m_hal = compute_answer_metrics(q_unans, hallucinated, [])
    assert m_hal.insufficient_evidence_correct is False
    assert m_hal.unsupported_claim_heuristic is True


def test_run_evaluation_and_report_generation_with_temp_faiss(tmp_path: Path) -> None:
    """Verify retrieval_only and mocked_llm runs, provider error capture, and JSON/CSV reports."""
    vec_pw = [1.0] + [0.0] * 383
    vec_other = [0.0, 1.0] + [0.0] * 382
    mock_hf = MagicMock()
    mock_hf.embed_query.return_value = vec_pw

    store = FaissVectorStore()
    t_pw = "Passwords must contain at least 14 characters."
    t_ot = "General office hours are 9am to 5pm."
    store.add_chunks(
        [
            TextChunk(
                chunk_id="ac_p12",
                document_id="doc_ac",
                filename="Access_Control_Expanded.pdf",
                page_number=12,
                chunk_index=0,
                text=t_pw,
                metadata=ChunkMetadata(
                    start_char=0, end_char=len(t_pw), char_count=len(t_pw), page_chunk_index=0
                ),
            ),
            TextChunk(
                chunk_id="other_p1",
                document_id="doc_ot",
                filename="Other.pdf",
                page_number=1,
                chunk_index=0,
                text=t_ot,
                metadata=ChunkMetadata(
                    start_char=0, end_char=len(t_ot), char_count=len(t_ot), page_chunk_index=0
                ),
            ),
        ],
        [vec_pw, vec_other],
    )
    retriever = SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(embeddings_client=mock_hf),
        vector_store=store,
    )

    dataset = BenchmarkDataset(
        version="test",
        questions=[
            BenchmarkQuestion(
                id="q_pw",
                category="numerical",
                question="What is the minimum password length?",
                expected_answer="14 characters",
                expected_sources=[
                    ExpectedSource(filename="Access_Control_Expanded.pdf", page_number=12)
                ],
                required_facts=["14"],
                answerable=True,
            ),
            BenchmarkQuestion(
                id="q_unans",
                category="unanswerable",
                question="What is the cybersecurity budget?",
                expected_answer="Insufficient evidence",
                answerable=False,
            ),
        ],
    )

    # 1. Offline retrieval_only mode with limit=1
    ret_report = run_evaluation(
        dataset=dataset,
        retriever=retriever,
        mode="retrieval_only",
        top_k=1,
        limit=1,
    )
    assert ret_report.question_count == 1
    assert ret_report.embedding_warmup_ms is not None
    assert ret_report.embedding_warmup_ms >= 0.0
    assert ret_report.aggregates["traditional_rag"].verification_status == "measured"
    assert ret_report.aggregates["traditional_rag"].mean_recall_at_k == 1.0
    assert ret_report.aggregates["traditional_rag"].mean_fact_coverage_heuristic is None

    # 2. Mocked LLM mode comparing Traditional RAG (provider error) vs Agentic RAG (answered)
    trad_llm = ScriptedLLM(
        [
            LLMProviderError("Rate limited 429", error_code="gemini_rate_limited"),
            LLMAnswerPayload(
                answer="Insufficient evidence.",
                status="insufficient_evidence",
                evidence_sufficiency="none",
                referenced_chunk_ids=[],
                evidence_explanation="Not found.",
            ),
        ]
    )
    agent_llm = ScriptedLLM(
        [
            LLMAnswerPayload(
                answer="Minimum password length is 14 characters.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["ac_p12"],
                evidence_explanation="Page 12.",
            ),
            LLMAnswerPayload(
                answer="Insufficient evidence.",
                status="insufficient_evidence",
                evidence_sufficiency="none",
                referenced_chunk_ids=[],
                evidence_explanation="Not found.",
            ),
        ]
    )
    report = run_evaluation(
        dataset=dataset,
        retriever=retriever,
        mode="mocked_llm",
        traditional_generator=AnswerGenerator(llm_provider=trad_llm),
        agentic_workflow=AgenticRAGWorkflow(retriever=retriever, llm_provider=agent_llm),
        top_k=1,
    )
    assert report.aggregates["traditional_rag"].verification_status == "mocked"
    assert report.aggregates["traditional_rag"].provider_failure_rate == 0.5
    assert report.aggregates["agentic_rag"].completeness_heuristic_rate == 1.0
    assert report.aggregates["agentic_rag"].insufficient_evidence_detection_rate == 1.0

    json_path, csv_path = write_reports(report, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["question_count"] == 2
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4  # 2 questions x 2 systems


def test_cli_refuses_live_gemini_without_opt_in_flag() -> None:
    """Verify scripts/evaluate_rag.py blocks live_gemini without --live-confirm."""
    exit_code = eval_cli_main(["--mode", "live_gemini"])
    assert exit_code == 2


def test_agentic_cumulative_retrieval_does_not_inflate_precision_at_k() -> None:
    """Verify adaptive partial recovery separates initial P@K from cumulative recall."""
    c_ord = _make_chunk("sec_p9", "Security_Policy_Expanded.pdf", 9, "quarterly user access")
    c_priv = _make_chunk("sec_p10", "Security_Policy_Expanded.pdf", 10, "monthly privileged access")
    retriever = MagicMock()
    retriever.embedding_provider.embed_text.return_value = [1.0] + [0.0] * 383
    retriever.retrieve_for_query.side_effect = [[c_ord], [c_ord, c_priv]]

    dataset = BenchmarkDataset(
        version="test",
        questions=[
            BenchmarkQuestion(
                id="partial_q",
                category="partial_recovery",
                question="How frequently must user access and privileged access be reviewed?",
                expected_answer="quarterly and monthly",
                expected_sources=[
                    ExpectedSource(filename="Security_Policy_Expanded.pdf", page_number=9),
                    ExpectedSource(filename="Security_Policy_Expanded.pdf", page_number=10),
                ],
                required_facts=["quarterly", "monthly"],
                answerable=True,
            )
        ],
    )
    trad_llm = ScriptedLLM(
        [
            LLMAnswerPayload(
                answer="User access is reviewed quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9"],
                evidence_explanation="Missing privileged.",
            )
        ]
    )
    agent_llm = ScriptedLLM(
        [
            LLMAnswerPayload(
                answer="User access is reviewed quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9"],
                evidence_explanation="Missing privileged.",
                missing_requirements=["privileged access review frequency"],
            ),
            LLMAnswerPayload(
                answer="User access quarterly; privileged access monthly.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["sec_p9", "sec_p10"],
                evidence_explanation="Both found.",
            ),
        ]
    )
    # Reset side_effect for traditional (1 call) then agentic (2 calls: initial + recovery)
    retriever.retrieve_for_query.side_effect = [[c_ord], [c_ord], [c_ord, c_priv]]

    report = run_evaluation(
        dataset=dataset,
        retriever=retriever,
        mode="mocked_llm",
        traditional_generator=AnswerGenerator(llm_provider=trad_llm),
        agentic_workflow=AgenticRAGWorkflow(retriever=retriever, llm_provider=agent_llm),
        top_k=1,
    )
    agent_res = next(r for r in report.results if r.system == "agentic_rag")
    assert agent_res.retrieval.retrieved_count == 1
    assert agent_res.retrieval.precision_at_k == 1.0  # bounded to initial K=1
    assert agent_res.retrieval.recall_at_k == 0.5  # only p9 on initial pass
    assert agent_res.retrieval.cumulative_chunk_count == 2
    assert agent_res.retrieval.cumulative_recall == 1.0  # p9 + p10 after recovery
    assert report.embedding_warmup_ms is not None


def test_dataset_sources_match_persisted_metadata_if_present() -> None:
    """Verify every expected source and required fact exists in vector_store/metadata.json."""
    meta_path = Path("vector_store/metadata.json")
    if not meta_path.exists():
        pytest.skip("vector_store/metadata.json not present")
    records = json.loads(meta_path.read_text(encoding="utf-8"))["records"]
    by_id = {r["chunk_id"]: r for r in records}
    dataset = load_benchmark_dataset("evaluation/benchmark_dataset.json")
    for q in dataset.questions:
        if not q.answerable:
            continue
        combined = ""
        for src in q.expected_sources:
            rec = by_id[src.chunk_id]
            assert rec["filename"] == src.filename
            assert rec["page_number"] == src.page_number
            assert rec["document_id"] == src.document_id
            combined += " " + " ".join(rec["chunk_text"].lower().split())
        for fact in q.required_facts:
            assert fact.lower() in combined, f"{q.id} missing fact {fact!r}"


def test_question_ids_filter_and_unknown_id_validation() -> None:
    """Verify question_ids selects exact questions for both systems and rejects unknown IDs."""
    from scripts.evaluate_rag import parse_args

    args = parse_args(
        [
            "--mode",
            "retrieval_only",
            "--question-ids",
            "partial_access_review_frequencies",
            "cross_aes256_encryption",
            "unanswerable_post_quantum",
        ]
    )
    assert args.question_ids == [
        "partial_access_review_frequencies",
        "cross_aes256_encryption",
        "unanswerable_post_quantum",
    ]

    dataset = load_benchmark_dataset("evaluation/benchmark_dataset.json")
    retriever = MagicMock()
    retriever.embedding_provider.embed_text.return_value = [1.0] + [0.0] * 383
    retriever.retrieve_for_query.return_value = []

    report = run_evaluation(
        dataset=dataset,
        retriever=retriever,
        mode="retrieval_only",
        top_k=5,
        question_ids=args.question_ids,
    )
    assert report.question_count == 3
    trad_ids = [r.question_id for r in report.results if r.system == "traditional_rag"]
    agent_ids = [r.question_id for r in report.results if r.system == "agentic_rag"]
    assert trad_ids == args.question_ids
    assert agent_ids == args.question_ids

    with pytest.raises(ValueError, match="Unknown benchmark question ID"):
        run_evaluation(
            dataset=dataset,
            retriever=retriever,
            mode="retrieval_only",
            question_ids=["nonexistent_id"],
        )
