"""Automated tests for Gemini LLM provider, answer generation, and /api/v1/answers/generate."""

import json
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from google.genai import errors
from pydantic import ValidationError

from app.api.routes.answers import get_answer_generator, get_semantic_retriever
from app.core.config import Settings
from app.main import app
from app.schemas.answer import LLMAnswerPayload
from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.retrieval import RetrievedChunk, SourceCitation
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import GeminiLLMProvider, LLMProviderError
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore


def _make_retrieved_chunk(
    chunk_id: str = "doc1_p2_c0",
    document_id: str = "doc1",
    filename: str = "security_policy.pdf",
    page_number: int = 2,
    chunk_text: str = "MFA is enforced for all administrative logins.",
    similarity_score: float = 0.91,
) -> RetrievedChunk:
    """Create a RetrievedChunk fixture with full citation metadata."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        chunk_index=0,
        chunk_text=chunk_text,
        similarity_score=similarity_score,
        citation=SourceCitation(
            document_id=document_id,
            filename=filename,
            page_number=page_number,
            chunk_id=chunk_id,
            chunk_index=0,
        ),
    )


def _mock_gemini_client(payload_dict: dict | str | None) -> MagicMock:
    """Create a mock google-genai Client returning a controlled response.text."""
    mock_client = MagicMock()
    text_value = json.dumps(payload_dict) if isinstance(payload_dict, dict) else payload_dict
    mock_client.models.generate_content.return_value = SimpleNamespace(text=text_value)
    return mock_client


def _make_api_error(code: int, message: str = "API error") -> errors.APIError:
    """Construct a google.genai.errors.APIError for unit testing."""
    return errors.APIError(
        code=code,
        response_json={"error": {"code": code, "message": message}},
    )


def test_answer_generation_fully_supported_and_resolves_backend_citations() -> None:
    """Verify fully supported answer resolves filename and page_number from backend chunks."""
    chunk = _make_retrieved_chunk(
        chunk_id="doc_sec_p4_c1",
        document_id="doc_sec",
        filename="infosec_policy.pdf",
        page_number=4,
        chunk_text="Administrative access requires hardware-backed MFA.",
        similarity_score=0.93,
    )
    mock_client = _mock_gemini_client(
        {
            "answer": "Yes, administrative access requires hardware-backed MFA.",
            "status": "answered",
            "evidence_sufficiency": "strong",
            "referenced_chunk_ids": ["doc_sec_p4_c1", "doc_sec_p4_c1"],  # Duplicate ID
            "evidence_explanation": "Chunk doc_sec_p4_c1 explicitly states MFA is required.",
        }
    )

    provider = GeminiLLMProvider(
        api_key="test-key", model_name="gemini-3.5-flash-lite", client=mock_client
    )
    generator = AnswerGenerator(llm_provider=provider)
    result = generator.generate_answer(
        question_text="Is MFA required for administrative access?",
        retrieved_chunks=[chunk],
        question_id="q_row_2",
    )

    assert result.question_id == "q_row_2"
    assert result.status == "answered"
    assert result.evidence_sufficiency == "strong"
    assert result.error is None
    assert result.retrieved_chunk_count == 1
    assert result.model_name == "gemini-3.5-flash-lite"
    assert "hardware-backed MFA" in result.answer

    # Backend-resolved deduplicated citation
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.chunk_id == "doc_sec_p4_c1"
    assert citation.document_id == "doc_sec"
    assert citation.filename == "infosec_policy.pdf"
    assert citation.page_number == 4
    assert citation.similarity_score == 0.93


def test_answer_generation_partially_supported() -> None:
    """Verify partially_answered status and partial evidence explanation are preserved."""
    chunk = _make_retrieved_chunk(
        chunk_id="doc_dr_p1_c0",
        filename="dr_plan.pdf",
        page_number=1,
        chunk_text="Database backups run daily at 02:00 UTC.",
    )
    mock_client = _mock_gemini_client(
        {
            "answer": (
                "Supported: Backups run daily at 02:00 UTC. "
                "Unknown: The retention period is not stated in the evidence."
            ),
            "status": "partially_answered",
            "evidence_sufficiency": "partial",
            "referenced_chunk_ids": ["doc_dr_p1_c0"],
            "evidence_explanation": "Frequency is specified, but retention duration is missing.",
        }
    )

    provider = GeminiLLMProvider(api_key="test-key", client=mock_client)
    result = AnswerGenerator(provider).generate_answer(
        question_text="How often do backups run and how long are they retained?",
        retrieved_chunks=[chunk],
    )

    assert result.status == "partially_answered"
    assert result.evidence_sufficiency == "partial"
    assert len(result.citations) == 1
    assert result.citations[0].filename == "dr_plan.pdf"


def test_answer_generation_insufficient_evidence_and_no_chunks() -> None:
    """Verify abstention both when no chunks are retrieved and when Gemini abstains."""
    mock_client = _mock_gemini_client(
        {
            "answer": "Insufficient evidence in the supplied documents.",
            "status": "insufficient_evidence",
            "evidence_sufficiency": "none",
            "referenced_chunk_ids": [],
            "evidence_explanation": "No mention of SOC 2 Type II audit dates.",
        }
    )
    provider = GeminiLLMProvider(api_key="test-key", client=mock_client)
    generator = AnswerGenerator(provider)

    # Case 1: No retrieved chunks -> skips LLM call
    no_chunks_res = generator.generate_answer("When was your last SOC 2 audit?", [])
    assert no_chunks_res.status == "insufficient_evidence"
    assert no_chunks_res.evidence_sufficiency == "none"
    assert no_chunks_res.citations == []
    mock_client.models.generate_content.assert_not_called()

    # Case 2: Retrieved chunk is irrelevant -> Gemini abstains
    irrelevant = _make_retrieved_chunk(chunk_text="Office hours are 9am to 5pm.")
    abstain_res = generator.generate_answer("When was your last SOC 2 audit?", [irrelevant])
    assert abstain_res.status == "insufficient_evidence"
    assert abstain_res.evidence_sufficiency == "none"
    assert abstain_res.citations == []


def test_fabricated_or_invalid_chunk_ids_rejected() -> None:
    """Verify chunk IDs not supplied to Gemini are rejected with zero citations."""
    chunk = _make_retrieved_chunk(chunk_id="real_chunk_1")
    mock_client = _mock_gemini_client(
        {
            "answer": "Fabricated answer citing a non-existent chunk.",
            "status": "answered",
            "evidence_sufficiency": "strong",
            "referenced_chunk_ids": ["real_chunk_1", "fabricated_chunk_999"],
            "evidence_explanation": "Claims support from fabricated chunk.",
        }
    )

    provider = GeminiLLMProvider(api_key="test-key", client=mock_client)
    result = AnswerGenerator(provider).generate_answer("Is encryption enabled?", [chunk])

    assert result.status == "insufficient_evidence"
    assert result.evidence_sufficiency == "none"
    assert result.citations == []
    assert result.error == "Model referenced invalid or unsupplied chunk IDs."


def test_answered_without_citations_rejected() -> None:
    """Verify an 'answered' response with empty referenced_chunk_ids is rejected."""
    chunk = _make_retrieved_chunk(chunk_id="real_chunk_1")
    mock_client = _mock_gemini_client(
        {
            "answer": "Yes, everything is compliant.",
            "status": "answered",
            "evidence_sufficiency": "strong",
            "referenced_chunk_ids": [],
            "evidence_explanation": "No chunk cited.",
        }
    )

    provider = GeminiLLMProvider(api_key="test-key", client=mock_client)
    result = AnswerGenerator(provider).generate_answer("Are you compliant?", [chunk])

    assert result.status == "insufficient_evidence"
    assert result.citations == []
    assert result.error == "Model returned an answer without supporting chunk references."


def test_gemini_malformed_json_and_empty_response_handled() -> None:
    """Verify malformed JSON and empty responses return consistent abstention with error."""
    chunk = _make_retrieved_chunk()

    # Malformed JSON
    bad_json_provider = GeminiLLMProvider(
        api_key="test-key",
        client=_mock_gemini_client("{not valid json"),
    )
    res_bad_json = AnswerGenerator(bad_json_provider).generate_answer("Question?", [chunk])
    assert res_bad_json.status == "insufficient_evidence"
    assert res_bad_json.citations == []
    assert res_bad_json.error == "Gemini returned malformed JSON."

    # Empty response
    empty_provider = GeminiLLMProvider(
        api_key="test-key",
        client=_mock_gemini_client("   "),
    )
    res_empty = AnswerGenerator(empty_provider).generate_answer("Question?", [chunk])
    assert res_empty.status == "insufficient_evidence"
    assert res_empty.citations == []
    assert res_empty.error == "Gemini returned an empty response."


def test_gemini_missing_api_key_raises_sanitized_error() -> None:
    """Verify missing API key raises LLMProviderError without calling SDK."""
    provider = GeminiLLMProvider(api_key="", model_name="gemini-3.5-flash-lite")
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_structured("sys", "user", LLMAnswerPayload)
    assert exc_info.value.error_code == "missing_api_key"


@pytest.mark.parametrize(
    ("side_effect", "expected_code"),
    [
        (_make_api_error(401, "Invalid API key"), "auth_error"),
        (_make_api_error(403, "Permission denied"), "auth_error"),
        (_make_api_error(429, "Quota exceeded"), "rate_limit"),
        (_make_api_error(504, "Gateway timeout"), "timeout"),
        (TimeoutError("Timed out"), "timeout"),
        (httpx.ReadTimeout("HTTP timeout"), "timeout"),
        (ConnectionError("Connection reset"), "network_error"),
        (httpx.ConnectError("DNS failed"), "network_error"),
    ],
)
def test_gemini_api_and_network_errors_mapped_cleanly(
    side_effect: Exception,
    expected_code: str,
) -> None:
    """Verify auth, rate-limit, timeout, and network errors are mapped to sanitized errors."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = side_effect

    provider = GeminiLLMProvider(api_key="secret-key-do-not-leak", client=mock_client)
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_structured("sys", "user", LLMAnswerPayload)

    assert exc_info.value.error_code == expected_code
    assert "secret-key-do-not-leak" not in exc_info.value.message


def test_settings_thinking_level_validation() -> None:
    """Verify GEMINI_THINKING_LEVEL normalizes case and rejects unsupported values like MINIMAL."""
    valid = Settings(GEMINI_THINKING_LEVEL="medium")
    assert valid.GEMINI_THINKING_LEVEL == "MEDIUM"

    with pytest.raises(ValidationError):
        Settings(GEMINI_THINKING_LEVEL="MINIMAL")


@pytest.fixture()
def api_client() -> Generator[TestClient]:
    """TestClient fixture that clears dependency_overrides after each test."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_answers_generate_endpoint_success_and_error(api_client: TestClient) -> None:
    """Verify POST /api/v1/answers/generate end-to-end with FAISS and mocked Gemini."""
    # Build real FAISS vector store with mocked 384-dim embeddings
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.return_value = [vec]

    emb_provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_hf)
    store = FaissVectorStore()
    chunk = TextChunk(
        chunk_id="doc_pol_p3_c0",
        document_id="doc_pol",
        filename="security_policy.pdf",
        page_number=3,
        chunk_index=0,
        text="All production databases are encrypted at rest using AES-256.",
        metadata=ChunkMetadata(start_char=0, end_char=61, char_count=61, page_chunk_index=0),
    )
    store.add_chunks([chunk], [vec])
    retriever = SemanticRetriever(embedding_provider=emb_provider, vector_store=store)

    mock_gemini = _mock_gemini_client(
        {
            "answer": "Production databases are encrypted at rest using AES-256.",
            "status": "answered",
            "evidence_sufficiency": "strong",
            "referenced_chunk_ids": ["doc_pol_p3_c0"],
            "evidence_explanation": "Directly confirmed by chunk doc_pol_p3_c0.",
        }
    )
    generator = AnswerGenerator(
        GeminiLLMProvider(
            api_key="test-key", model_name="gemini-3.5-flash-lite", client=mock_gemini
        )
    )

    app.dependency_overrides[get_semantic_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: generator

    response = api_client.post(
        "/api/v1/answers/generate",
        json={
            "question_id": "q_row_7",
            "question_text": "Are production databases encrypted at rest?",
            "top_k": 3,
        },
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["question_id"] == "q_row_7"
    assert data["status"] == "answered"
    assert data["evidence_sufficiency"] == "strong"
    assert data["model_name"] == "gemini-3.5-flash-lite"
    assert data["retrieved_chunk_count"] == 1
    assert data["citations"] == [
        {
            "chunk_id": "doc_pol_p3_c0",
            "document_id": "doc_pol",
            "filename": "security_policy.pdf",
            "page_number": 3,
            "similarity_score": 1.0,
        }
    ]

    # Verify consistent response schema when Gemini fails with rate limit
    mock_gemini.models.generate_content.side_effect = _make_api_error(429, "Quota exceeded")
    err_response = api_client.post(
        "/api/v1/answers/generate",
        json={"question_text": "Are production databases encrypted at rest?"},
    )
    assert err_response.status_code == status.HTTP_200_OK
    err_data = err_response.json()
    assert err_data["status"] == "insufficient_evidence"
    assert err_data["citations"] == []
    assert "rate limit" in err_data["error"].lower()


def test_answers_generate_endpoint_uninitialized_vector_store(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Verify clear HTTP 400 error when no FAISS vector store has been persisted."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "nonexistent_store"))

    response = api_client.post(
        "/api/v1/answers/generate",
        json={"question_text": "Is MFA enabled?"},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Vector store is not initialized" in response.json()["detail"]


def test_gemini_retry_succeeds_after_transient_503_and_429() -> None:
    """Verify transient 503 and 429 errors are retried with exponential backoff and succeed."""
    chunk = _make_retrieved_chunk(
        chunk_id="doc_sec_p10_c0",
        filename="Security_Policy_Expanded.pdf",
        page_number=10,
        chunk_text="Yes. MFA is mandatory for all interactive administrative access.",
    )
    success_response = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "Yes, MFA is mandatory for all interactive administrative access.",
                "status": "answered",
                "evidence_sufficiency": "strong",
                "referenced_chunk_ids": ["doc_sec_p10_c0"],
                "evidence_explanation": "Confirmed on page 10.",
            }
        )
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_api_error(503, "Service unavailable"),
        _make_api_error(429, "Rate limit"),
        success_response,
    ]

    provider = GeminiLLMProvider(
        api_key="test-key",
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        retry_base_delay=1.0,
        client=mock_client,
    )

    with patch("app.services.llm_provider.time.sleep") as mock_sleep:
        result = AnswerGenerator(provider).generate_answer(
            question_text="Do you enforce MFA for administrative access?",
            retrieved_chunks=[chunk],
            question_id="q_row_2",
        )

    assert result.status == "answered"
    assert result.evidence_sufficiency == "strong"
    assert len(result.citations) == 1
    assert result.citations[0].page_number == 10
    assert mock_client.models.generate_content.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [1.0, 2.0]


def test_gemini_retry_exhaustion_marks_insufficient_evidence() -> None:
    """Verify persistent 503 exhausts retries and returns abstention without fabricated answer."""
    chunk = _make_retrieved_chunk()
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_api_error(503, "Overloaded")

    provider = GeminiLLMProvider(
        api_key="test-key",
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        retry_base_delay=0.5,
        client=mock_client,
    )

    with patch("app.services.llm_provider.time.sleep") as mock_sleep:
        result = AnswerGenerator(provider).generate_answer(
            question_text="Do you enforce MFA for administrative access?",
            retrieved_chunks=[chunk],
            question_id="q_row_2",
        )

    assert result.status == "insufficient_evidence"
    assert result.evidence_sufficiency == "none"
    assert result.citations == []
    assert "Unable to generate" in result.answer
    assert "status 503" in (result.error or "")
    assert mock_client.models.generate_content.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [0.5, 1.0]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_gemini_permanent_errors_not_retried(status_code: int) -> None:
    """Verify permanent client/auth errors fail immediately without retrying."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_api_error(status_code, "Permanent")

    provider = GeminiLLMProvider(
        api_key="test-key",
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        retry_base_delay=1.0,
        client=mock_client,
    )

    with patch("app.services.llm_provider.time.sleep") as mock_sleep:
        with pytest.raises(LLMProviderError):
            provider.generate_structured("sys", "user", LLMAnswerPayload)

    assert mock_client.models.generate_content.call_count == 1
    mock_sleep.assert_not_called()
