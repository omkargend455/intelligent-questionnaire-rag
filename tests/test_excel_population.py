"""Automated tests for Excel questionnaire population and download endpoint."""

import io
import json
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import openpyxl
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from google.genai import errors
from openpyxl.styles import Font

from app.api.routes.answers import get_answer_generator, get_semantic_retriever
from app.main import app
from app.schemas.answer import AnswerCitation, AnswerGenerationResponse
from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.questionnaire import ExtractedQuestion
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.excel_populator import populate_questionnaire_workbook
from app.services.llm_provider import GeminiLLMProvider
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@pytest.fixture()
def api_client() -> Generator[TestClient]:
    """TestClient fixture that clears dependency_overrides after each test."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _build_formatted_workbook() -> bytes:
    """Create an in-memory .xlsx workbook with merged banner, custom widths, and extra sheet."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Assessment"

    # Merged title banner on row 1
    ws.merge_cells("A1:D1")
    ws["A1"] = "Vendor Security Questionnaire"
    ws["A1"].font = Font(bold=True, size=14)

    # Header row on row 2
    ws.append(["ID", "Question", "Answer", "Owner"])
    ws.column_dimensions["B"].width = 60

    # Questions with a blank row in between (rows 3, 5, 6; row 4 blank)
    ws.append(["Q1", "Do you enforce MFA for administrative access?", "", "Security"])
    ws.append(["Q2", None, "", "Security"])  # Blank question at row 4
    ws.append(["Q3", "Are databases encrypted at rest?", "", "Infra"])
    ws.append(["Q4", "What is your physical badge vendor?", "", "Facilities"])

    # Extra worksheet that must be preserved untouched
    cover = wb.create_sheet(title="Instructions")
    cover["A1"] = "Complete all security questions."

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_populate_workbook_preserves_formatting_merges_and_row_mapping() -> None:
    """Verify exact row mapping, citation formatting, and workbook preservation."""
    original_bytes = _build_formatted_workbook()

    questions = [
        ExtractedQuestion(
            question_id="q_row_3",
            row_number=3,
            worksheet_name="Assessment",
            question_text="Do you enforce MFA for administrative access?",
        ),
        ExtractedQuestion(
            question_id="q_row_5",
            row_number=5,
            worksheet_name="Assessment",
            question_text="Are databases encrypted at rest?",
        ),
        ExtractedQuestion(
            question_id="q_row_6",
            row_number=6,
            worksheet_name="Assessment",
            question_text="What is your physical badge vendor?",
        ),
    ]

    answers = [
        AnswerGenerationResponse(
            question_id="q_row_3",
            question_text=questions[0].question_text,
            answer="Yes, hardware-backed MFA is required for all administrators.",
            status="answered",
            evidence_sufficiency="strong",
            citations=[
                AnswerCitation(
                    chunk_id="c1",
                    document_id="d1",
                    filename="Security_Policy.pdf",
                    page_number=4,
                    similarity_score=0.92,
                ),
                AnswerCitation(
                    chunk_id="c2",
                    document_id="d1",
                    filename="Security_Policy.pdf",
                    page_number=4,
                    similarity_score=0.88,
                ),
            ],
            evidence_explanation="Explicitly stated in Section 3.1.",
            retrieved_chunk_count=2,
            model_name="gemini-3.5-flash-lite",
        ),
        AnswerGenerationResponse(
            question_id="q_row_5",
            question_text=questions[1].question_text,
            answer="Supported: AES-256 is used. Unknown: Key rotation interval is not stated.",
            status="partially_answered",
            evidence_sufficiency="partial",
            citations=[
                AnswerCitation(
                    chunk_id="c3",
                    document_id="d1",
                    filename="Security_Policy.pdf",
                    page_number=11,
                    similarity_score=0.81,
                )
            ],
            evidence_explanation="Encryption algorithm found, rotation interval missing.",
            retrieved_chunk_count=1,
            model_name="gemini-3.5-flash-lite",
        ),
        AnswerGenerationResponse(
            question_id="q_row_6",
            question_text=questions[2].question_text,
            answer="Insufficient evidence in the supplied documents.",
            status="insufficient_evidence",
            evidence_sufficiency="none",
            citations=[],
            evidence_explanation="No mention of physical badge vendor.",
            retrieved_chunk_count=1,
            model_name="gemini-3.5-flash-lite",
        ),
    ]

    populated_bytes = populate_questionnaire_workbook(
        file_bytes=original_bytes,
        worksheet_name="Assessment",
        questions=questions,
        answers=answers,
    )

    wb = openpyxl.load_workbook(io.BytesIO(populated_bytes))
    try:
        # Original sheets, merged cells, and column widths preserved
        assert wb.sheetnames == ["Assessment", "Instructions"]
        assert wb["Instructions"]["A1"].value == "Complete all security questions."

        ws = wb["Assessment"]
        assert any(str(r) == "A1:D1" for r in ws.merged_cells.ranges)
        assert ws["A1"].value == "Vendor Security Questionnaire"
        assert ws["A1"].font.bold is True
        assert ws.column_dimensions["B"].width == 60

        # Original question text untouched & blank row 4 untouched
        assert ws.cell(row=3, column=2).value == "Do you enforce MFA for administrative access?"
        assert ws.cell(row=4, column=2).value is None
        assert ws.cell(row=4, column=3).value == "" or ws.cell(row=4, column=3).value is None
        assert ws.cell(row=5, column=2).value == "Are databases encrypted at rest?"

        # Existing 'Answer' column (col 3) reused; review columns appended at cols 5-8
        assert ws.cell(row=2, column=3).value == "Answer"
        assert ws.cell(row=2, column=5).value == "Answer Status"
        assert ws.cell(row=2, column=6).value == "Evidence Sufficiency"
        assert ws.cell(row=2, column=7).value == "Source Citations"
        assert ws.cell(row=2, column=8).value == "Evidence Notes"

        # Row 3 (answered, deduplicated citation)
        assert "hardware-backed MFA" in ws.cell(row=3, column=3).value
        assert ws.cell(row=3, column=5).value == "answered"
        assert ws.cell(row=3, column=6).value == "strong"
        assert ws.cell(row=3, column=7).value == "Security_Policy.pdf (p. 4)"

        # Row 5 (partially answered)
        assert "AES-256" in ws.cell(row=5, column=3).value
        assert ws.cell(row=5, column=5).value == "partially_answered"
        assert ws.cell(row=5, column=6).value == "partial"
        assert ws.cell(row=5, column=7).value == "Security_Policy.pdf (p. 11)"

        # Row 6 (insufficient evidence)
        assert "Insufficient evidence" in ws.cell(row=6, column=3).value
        assert ws.cell(row=6, column=5).value == "insufficient_evidence"
        assert ws.cell(row=6, column=6).value == "none"
        assert ws.cell(row=6, column=7).value == "None"
    finally:
        wb.close()


def test_populate_endpoint_returns_downloadable_xlsx(api_client: TestClient) -> None:
    """Verify POST /api/v1/questionnaires/populate end-to-end with mocked Gemini & FAISS."""
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.return_value = [vec, vec]

    emb_provider = HuggingFaceEmbeddingProvider(embeddings_client=mock_hf)
    store = FaissVectorStore()
    chunk = TextChunk(
        chunk_id="doc_sec_p4_c0",
        document_id="doc_sec",
        filename="Security_Policy_Expanded.pdf",
        page_number=4,
        chunk_index=0,
        text="Administrative access requires MFA.",
        metadata=ChunkMetadata(start_char=0, end_char=35, char_count=35, page_chunk_index=0),
    )
    store.add_chunks([chunk], [vec])
    retriever = SemanticRetriever(embedding_provider=emb_provider, vector_store=store)

    mock_gemini = MagicMock()
    mock_gemini.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "Yes, MFA is required for all administrative access.",
                    "status": "answered",
                    "evidence_sufficiency": "strong",
                    "referenced_chunk_ids": ["doc_sec_p4_c0"],
                    "evidence_explanation": "Confirmed in Security_Policy_Expanded.pdf page 4.",
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "Insufficient evidence in the supplied documents.",
                    "status": "insufficient_evidence",
                    "evidence_sufficiency": "none",
                    "referenced_chunk_ids": [],
                    "evidence_explanation": "No information about database encryption.",
                }
            )
        ),
    ]
    generator = AnswerGenerator(
        GeminiLLMProvider(
            api_key="test-key", model_name="gemini-3.5-flash-lite", client=mock_gemini
        )
    )

    app.dependency_overrides[get_semantic_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: generator

    # Build minimal input workbook without an Answer column (tests appending Answer column)
    wb_in = openpyxl.Workbook()
    ws_in = wb_in.active
    ws_in.title = "Sheet1"
    ws_in.append(["ID", "Question"])
    ws_in.append([1, "Do you enforce MFA?"])
    ws_in.append([2, "Are backups tested?"])
    in_buf = io.BytesIO()
    wb_in.save(in_buf)
    wb_in.close()

    response = api_client.post(
        "/api/v1/questionnaires/populate",
        files={"file": ("vendor_q.xlsx", in_buf.getvalue(), XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"] == XLSX_MIME
    assert 'filename="vendor_q_populated.xlsx"' in response.headers["content-disposition"]

    wb_out = openpyxl.load_workbook(io.BytesIO(response.content))
    try:
        ws_out = wb_out["Sheet1"]
        assert ws_out.cell(row=1, column=3).value == "Answer"
        assert ws_out.cell(row=2, column=2).value == "Do you enforce MFA?"
        assert "MFA is required" in ws_out.cell(row=2, column=3).value
        assert ws_out.cell(row=2, column=4).value == "answered"
        assert ws_out.cell(row=2, column=6).value == "Security_Policy_Expanded.pdf (p. 4)"

        assert ws_out.cell(row=3, column=2).value == "Are backups tested?"
        assert ws_out.cell(row=3, column=4).value == "insufficient_evidence"
        assert ws_out.cell(row=3, column=6).value == "None"
    finally:
        wb_out.close()


def test_populate_endpoint_handles_gemini_failure_gracefully(api_client: TestClient) -> None:
    """Verify workbook still downloads with error notes when Gemini fails on a question."""
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_documents.return_value = [vec]

    store = FaissVectorStore()
    chunk = TextChunk(
        chunk_id="c1",
        document_id="d1",
        filename="policy.pdf",
        page_number=1,
        chunk_index=0,
        text="Policy text.",
        metadata=ChunkMetadata(start_char=0, end_char=12, char_count=12, page_chunk_index=0),
    )
    store.add_chunks([chunk], [vec])
    retriever = SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(embeddings_client=mock_hf),
        vector_store=store,
    )

    mock_gemini = MagicMock()
    mock_gemini.models.generate_content.side_effect = errors.APIError(
        code=503,
        response_json={"error": {"code": 503, "message": "Overloaded"}},
    )
    generator = AnswerGenerator(
        GeminiLLMProvider(
            api_key="test-key", model_name="gemini-3.5-flash-lite", client=mock_gemini
        )
    )

    app.dependency_overrides[get_semantic_retriever] = lambda: retriever
    app.dependency_overrides[get_answer_generator] = lambda: generator

    wb_in = openpyxl.Workbook()
    ws_in = wb_in.active
    ws_in.append(["Question"])
    ws_in.append(["Is MFA enforced?"])
    in_buf = io.BytesIO()
    wb_in.save(in_buf)
    wb_in.close()

    response = api_client.post(
        "/api/v1/questionnaires/populate",
        files={"file": ("q.xlsx", in_buf.getvalue(), XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    wb_out = openpyxl.load_workbook(io.BytesIO(response.content))
    try:
        ws_out = wb_out.active
        assert ws_out.cell(row=2, column=3).value == "insufficient_evidence"
        assert "status 503" in ws_out.cell(row=2, column=6).value
    finally:
        wb_out.close()


def test_populate_endpoint_rejects_invalid_workbook(api_client: TestClient) -> None:
    """Verify invalid/corrupt workbook returns HTTP 400."""
    app.dependency_overrides[get_semantic_retriever] = lambda: MagicMock()
    app.dependency_overrides[get_answer_generator] = lambda: MagicMock()

    response = api_client.post(
        "/api/v1/questionnaires/populate",
        files={"file": ("corrupt.xlsx", b"not an excel file", XLSX_MIME)},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Unable to open Excel workbook" in response.json()["detail"]
