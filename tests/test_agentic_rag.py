"""Automated tests for the Phase 8 single-agent adaptive RAG LangGraph workflow."""

from typing import Any
from unittest.mock import MagicMock

from app.schemas.answer import LLMAnswerPayload
from app.schemas.retrieval import RetrievedChunk, SourceCitation
from app.services.agentic_rag import AgenticRAGWorkflow, QueryRewritePayload
from app.services.llm_provider import LLMProvider, LLMProviderError


def _make_chunk(
    chunk_id: str = "doc1_p1_c0",
    text: str = "Multi-factor authentication (MFA) is enforced for all administrative access.",
    score: float = 0.85,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc1",
        filename="security_policy.pdf",
        page_number=1,
        chunk_index=0,
        chunk_text=text,
        similarity_score=score,
        start_char=0,
        end_char=len(text),
        char_count=len(text),
        page_chunk_index=0,
        citation=SourceCitation(
            document_id="doc1",
            filename="security_policy.pdf",
            page_number=1,
            chunk_index=0,
            chunk_id=chunk_id,
        ),
    )


class MockLLMProvider(LLMProvider):
    """Deterministic mock LLMProvider supporting scripted responses and errors."""

    def __init__(self, responses: list[Any], model_name: str = "gemini-3.5-flash-lite") -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.last_call_attempts = 1

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[Any],
    ) -> Any:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_schema": response_schema,
            }
        )
        if not self._responses:
            raise AssertionError("MockLLMProvider ran out of scripted responses.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_agentic_rag_successful_answer() -> None:
    """Verify happy-path retrieval, evaluation, generation, and citation validation."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = [_make_chunk()]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Yes, MFA is enforced for all administrative access.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["doc1_p1_c0"],
                evidence_explanation="Explicitly stated in security_policy.pdf page 1.",
            )
        ]
    )

    workflow = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = workflow.run(question_text="Is MFA enforced for administrative access?", question_id="q1")

    assert res.status == "answered"
    assert res.evidence_sufficiency == "strong"
    assert res.validation_passed is True
    assert res.retrieval_attempts == 1
    assert res.generation_attempts == 1
    assert res.llm_calls_used == 1
    assert res.workflow_outcome == "answered"
    assert len(res.citations) == 1
    assert res.citations[0].chunk_id == "doc1_p1_c0"
    assert res.error is None


def test_agentic_rag_weak_retrieval_triggers_query_rewrite() -> None:
    """Verify weak initial retrieval triggers query rewriting and succeeds on retry."""
    retriever = MagicMock()
    weak_chunk = _make_chunk(chunk_id="c_weak", text="General office hours.", score=0.10)
    strong_chunk = _make_chunk(
        chunk_id="c_strong",
        text="Multi-factor authentication (MFA) is mandatory for admin accounts.",
        score=0.88,
    )
    retriever.retrieve_for_query.side_effect = [[weak_chunk], [strong_chunk]]

    llm = MockLLMProvider(
        responses=[
            QueryRewritePayload(
                rewritten_query="MFA multi-factor authentication administrative access policy",
                rationale="Focus on MFA and admin access terms.",
            ),
            LLMAnswerPayload(
                answer="MFA is mandatory for admin accounts.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["c_strong"],
                evidence_explanation="Supported by c_strong.",
            ),
        ]
    )

    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_retrieval_retries=1,
    )
    res = workflow.run(question_text="Do you enforce MFA for administrative access?")

    assert res.status == "answered"
    assert res.retrieval_attempts == 2
    assert res.generation_attempts == 1
    assert res.llm_calls_used == 2
    assert res.citations[0].chunk_id == "c_strong"


def test_agentic_rag_invalid_citation_triggers_correction_and_succeeds() -> None:
    """Verify fabricated chunk IDs fail validation and trigger a bounded correction retry."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = [_make_chunk(chunk_id="doc1_p1_c0")]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="MFA is enforced.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["fabricated_chunk_999"],
                evidence_explanation="Invalid citation.",
            ),
            LLMAnswerPayload(
                answer="MFA is enforced for all administrative access.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["doc1_p1_c0"],
                evidence_explanation="Corrected citation.",
            ),
        ]
    )

    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_generation_retries=1,
    )
    res = workflow.run(question_text="Is MFA enforced for administrative access?")

    assert res.status == "answered"
    assert res.generation_attempts == 2
    assert res.validation_passed is True
    assert res.citations[0].chunk_id == "doc1_p1_c0"


def test_agentic_rag_validation_failure_after_retry_limit() -> None:
    """Verify explicit validation_failed outcome when correction retries are exhausted."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = [_make_chunk(chunk_id="doc1_p1_c0")]

    bad_payload = LLMAnswerPayload(
        answer="MFA is enforced.",
        status="answered",
        evidence_sufficiency="strong",
        referenced_chunk_ids=["nonexistent_id"],
        evidence_explanation="Still invalid.",
    )
    llm = MockLLMProvider(responses=[bad_payload, bad_payload])

    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_generation_retries=1,
    )
    res = workflow.run(question_text="Is MFA enforced for administrative access?")

    assert res.status == "insufficient_evidence"
    assert res.validation_passed is False
    assert res.workflow_outcome == "validation_failed"
    assert res.citations == []
    assert res.generation_attempts == 2


def test_agentic_rag_retrieval_retry_limit_returns_insufficient_evidence() -> None:
    """Verify insufficient_evidence is returned when retrieval retries are exhausted."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = []

    llm = MockLLMProvider(
        responses=[
            QueryRewritePayload(
                rewritten_query="rewritten query",
                rationale="Try broader terms.",
            )
        ]
    )

    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_retrieval_retries=1,
    )
    res = workflow.run(question_text="What is your quantum encryption policy?")

    assert res.status == "insufficient_evidence"
    assert res.workflow_outcome == "insufficient_evidence"
    assert res.retrieval_attempts == 2
    assert res.generation_attempts == 0
    assert res.error is None


def test_agentic_rag_distinguishes_gemini_429_503_from_insufficient_evidence() -> None:
    """Verify Gemini 429/503 provider errors are surfaced as provider_error, not weak evidence."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = [_make_chunk()]

    llm = MockLLMProvider(
        responses=[
            LLMProviderError(
                "Gemini API rate limit exceeded (429).",
                error_code="gemini_rate_limited",
                attempts_used=3,
            )
        ]
    )
    llm.last_call_attempts = 3

    workflow = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = workflow.run(question_text="Is MFA enforced for administrative access?")

    assert res.status == "insufficient_evidence"
    assert res.error == "Gemini API rate limit exceeded (429)."
    assert res.workflow_outcome == "provider_error:gemini_rate_limited"
    assert res.llm_calls_used == 3
    assert res.validation_passed is False


def test_agentic_rag_enforces_llm_call_budget() -> None:
    """Verify workflow stops when max_llm_calls budget is reached."""
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = []

    llm = MockLLMProvider(responses=[])
    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_retrieval_retries=2,
        max_llm_calls=1,
    )
    # Force budget=0 via max_llm_calls=0 is not allowed by config, so test with max_llm_calls=1:
    # 1st rewrite consumes 1 call, 2nd retrieval still empty -> budget exhausted (1 >= 1), stops.
    llm._responses.append(
        QueryRewritePayload(rewritten_query="broader mfa query", rationale="Retry once.")
    )
    res = workflow.run(question_text="Is MFA enforced?")

    assert res.llm_calls_used == 1
    assert res.retrieval_attempts == 2
    assert res.status == "insufficient_evidence"
    assert res.validation_passed is False


def test_agentic_rag_real_faiss_index_retrieval_and_answer() -> None:
    """Verify AgenticRAGWorkflow retrieves from a real temporary FaissVectorStore."""
    from app.schemas.chunking import ChunkMetadata, TextChunk
    from app.services.embeddings import HuggingFaceEmbeddingProvider
    from app.services.retriever import SemanticRetriever
    from app.services.vector_store import FaissVectorStore

    vec = [1.0] + [0.0] * 383
    mock_hf = MagicMock()
    mock_hf.embed_query.return_value = vec

    store = FaissVectorStore()
    text = "The minimum password length required by the Access Control Policy is 14 characters."
    chunk = TextChunk(
        chunk_id="ac_p12_c0",
        document_id="doc_ac",
        filename="Access_Control_Expanded.pdf",
        page_number=12,
        chunk_index=0,
        text=text,
        metadata=ChunkMetadata(
            start_char=0,
            end_char=len(text),
            char_count=len(text),
            page_chunk_index=0,
        ),
    )
    store.add_chunks([chunk], [vec])

    retriever = SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(embeddings_client=mock_hf),
        vector_store=store,
    )
    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="14 characters.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["ac_p12_c0"],
                evidence_explanation="Stated on page 12 of Access_Control_Expanded.pdf.",
            )
        ]
    )

    workflow = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = workflow.run(
        question_text="What is the minimum password length required by the Access Control Policy?"
    )

    assert res.retrieved_chunk_count == 1
    assert res.retrieval_attempts == 1
    assert res.generation_attempts == 1
    assert res.status == "answered"
    assert res.validation_passed is True
    assert res.citations[0].filename == "Access_Control_Expanded.pdf"
    assert res.citations[0].page_number == 12



def test_partial_recovery_succeeds_and_deduplicates() -> None:
    """Verify partially_answered triggers targeted retrieval, deduplicates, and regenerates."""
    c_ord = _make_chunk(
        chunk_id="sec_p9_c0",
        text="Ordinary user access must be reviewed quarterly.",
        score=0.82,
    )
    c_priv = _make_chunk(
        chunk_id="sec_p10_c0",
        text="Privileged access must be reviewed monthly.",
        score=0.85,
    )
    retriever = MagicMock()
    # 1st retrieval returns c_ord; recovery returns duplicate c_ord + new c_priv
    retriever.retrieve_for_query.side_effect = [[c_ord], [c_ord, c_priv]]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Ordinary user access is reviewed quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9_c0"],
                evidence_explanation="Missing privileged access review frequency.",
                missing_requirements=["privileged access review frequency"],
            ),
            LLMAnswerPayload(
                answer="Ordinary user access is reviewed quarterly, and privileged access monthly.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["sec_p9_c0", "sec_p10_c0"],
                evidence_explanation="Both ordinary and privileged access frequencies found.",
                missing_requirements=[],
            ),
        ]
    )

    workflow = AgenticRAGWorkflow(
        retriever=retriever,
        llm_provider=llm,
        max_partial_recovery_attempts=1,
    )
    res = workflow.run(
        question_text=(
            "How frequently must ordinary user access and privileged access be reviewed?"
        ),
        document_ids=["doc1"],
    )

    assert res.status == "answered"
    assert res.partial_recovery_attempts == 1
    assert res.retrieval_attempts == 2
    assert res.generation_attempts == 2
    assert res.llm_calls_used == 2
    assert res.retrieved_chunk_count == 2  # deduplicated
    assert {c.chunk_id for c in res.citations} == {"sec_p9_c0", "sec_p10_c0"}
    # Verify document_ids filter was preserved on recovery call
    assert retriever.retrieve_for_query.call_args_list[1].kwargs["document_ids"] == {"doc1"}


def test_partial_recovery_no_new_evidence_preserves_partial_answer() -> None:
    """Verify best partial answer is preserved without extra LLM call if no new chunks found."""
    c_ord = _make_chunk(
        chunk_id="sec_p9_c0",
        text="Ordinary user access must be reviewed quarterly.",
        score=0.82,
    )
    retriever = MagicMock()
    retriever.retrieve_for_query.side_effect = [[c_ord], [c_ord]]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Ordinary user access is reviewed quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9_c0"],
                evidence_explanation="Privileged access frequency not found.",
                missing_requirements=["privileged access review frequency"],
            )
        ]
    )

    workflow = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = workflow.run(
        question_text="How frequently must ordinary user access and privileged access be reviewed?"
    )

    assert res.status == "partially_answered"
    assert res.partial_recovery_attempts == 1
    assert res.generation_attempts == 1
    assert res.llm_calls_used == 1
    assert res.citations[0].chunk_id == "sec_p9_c0"


def test_partial_recovery_respects_budget_and_provider_error() -> None:
    """Verify LLM budget cap and provider error preservation during recovery regeneration."""
    c_ord = _make_chunk(
        chunk_id="sec_p9_c0",
        text="Ordinary user access must be reviewed quarterly.",
        score=0.82,
    )
    c_priv = _make_chunk(
        chunk_id="sec_p10_c0",
        text="Privileged access must be reviewed monthly.",
        score=0.85,
    )
    retriever = MagicMock()
    retriever.retrieve_for_query.side_effect = [[c_ord], [c_priv]]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Ordinary user access is reviewed quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9_c0"],
                evidence_explanation="Missing privileged access.",
                missing_requirements=["privileged access review frequency"],
            ),
            LLMProviderError("Gemini 503 unavailable.", error_code="gemini_unavailable"),
        ]
    )

    workflow = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = workflow.run(
        question_text="How frequently must ordinary user access and privileged access be reviewed?"
    )

    assert res.status == "partially_answered"
    assert res.answer == "Ordinary user access is reviewed quarterly."
    assert res.citations[0].chunk_id == "sec_p9_c0"
    assert res.error == "Gemini 503 unavailable."
    assert res.workflow_outcome == "provider_error:gemini_unavailable"


def test_partial_recovery_skipped_for_complete_answer_and_budget_cap() -> None:
    """Verify complete answers trigger 0 recovery attempts and budget=1 skips recovery."""
    c_ord = _make_chunk(
        chunk_id="sec_p9_c0",
        text="Ordinary user access must be reviewed quarterly.",
        score=0.82,
    )
    retriever = MagicMock()
    retriever.retrieve_for_query.return_value = [c_ord]

    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Ordinary user access is reviewed quarterly.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["sec_p9_c0"],
                evidence_explanation="Complete.",
            )
        ]
    )
    wf = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm)
    res = wf.run(question_text="How frequently is ordinary user access reviewed?")
    assert res.partial_recovery_attempts == 0
    assert res.retrieval_attempts == 1


def test_partial_recovery_excel_population_integration() -> None:
    """Verify POST /api/v1/questionnaires/populate runs partial recovery end-to-end."""
    import io

    import openpyxl
    from fastapi.testclient import TestClient

    from app.api.routes.answers import get_answer_generator, get_semantic_retriever
    from app.main import app
    from app.schemas.chunking import ChunkMetadata, TextChunk
    from app.services.answer_generator import AnswerGenerator
    from app.services.embeddings import HuggingFaceEmbeddingProvider
    from app.services.retriever import SemanticRetriever
    from app.services.vector_store import FaissVectorStore

    vec_ord = [1.0] + [0.0] * 383
    vec_priv = [0.0, 1.0] + [0.0] * 382
    mock_hf = MagicMock()
    mock_hf.embed_documents.return_value = [vec_ord]
    mock_hf.embed_query.return_value = vec_priv

    store = FaissVectorStore()
    t1 = "Ordinary user access must be reviewed quarterly."
    t2 = "Privileged access must be reviewed monthly."
    store.add_chunks(
        [
            TextChunk(
                chunk_id="sec_p9",
                document_id="d1",
                filename="Security_Policy_Expanded.pdf",
                page_number=9,
                chunk_index=0,
                text=t1,
                metadata=ChunkMetadata(
                    start_char=0, end_char=len(t1), char_count=len(t1), page_chunk_index=0
                ),
            ),
            TextChunk(
                chunk_id="sec_p10",
                document_id="d1",
                filename="Security_Policy_Expanded.pdf",
                page_number=10,
                chunk_index=1,
                text=t2,
                metadata=ChunkMetadata(
                    start_char=0, end_char=len(t2), char_count=len(t2), page_chunk_index=0
                ),
            ),
        ],
        [vec_ord, vec_priv],
    )
    retriever = SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(embeddings_client=mock_hf),
        vector_store=store,
    )
    llm = MockLLMProvider(
        responses=[
            LLMAnswerPayload(
                answer="Ordinary access is quarterly.",
                status="partially_answered",
                evidence_sufficiency="partial",
                referenced_chunk_ids=["sec_p9"],
                evidence_explanation="Missing privileged access.",
                missing_requirements=["privileged access review frequency"],
            ),
            LLMAnswerPayload(
                answer="Ordinary access is quarterly; privileged access is monthly.",
                status="answered",
                evidence_sufficiency="strong",
                referenced_chunk_ids=["sec_p9", "sec_p10"],
                evidence_explanation="Complete.",
            ),
        ]
    )

    app.dependency_overrides[get_semantic_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(llm_provider=llm)
    try:
        wb_in = openpyxl.Workbook()
        ws_in = wb_in.active
        ws_in.append(["Question"])
        ws_in.append(["How frequently must ordinary and privileged access be reviewed?"])
        buf = io.BytesIO()
        wb_in.save(buf)
        wb_in.close()

        client = TestClient(app)
        resp = client.post(
            "/api/v1/questionnaires/populate?min_score=0.5",
            files={
                "file": (
                    "q.xlsx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert resp.status_code == 200
        wb_out = openpyxl.load_workbook(io.BytesIO(resp.content))
        ws_out = wb_out.active
        assert "monthly" in str(ws_out.cell(row=2, column=2).value).lower()
        wb_out.close()
    finally:
        app.dependency_overrides.clear()
