"""Regression tests ensuring parser/document-processing logs never leak sensitive data."""

import io
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import openpyxl
import pymupdf
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_application
from app.schemas.answer import AnswerGenerationResponse
from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.questionnaire import ExtractedQuestion
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.excel_populator import populate_questionnaire_workbook
from app.services.llm_provider import LLMProviderError
from app.services.pdf_parser import parse_pdf_bytes
from app.services.questionnaire_parser import parse_questionnaire_bytes
from app.services.text_chunker import chunk_document
from app.services.vector_store import FaissVectorStore


def _make_pdf_bytes(text: str, *, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    if password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _make_xlsx_bytes(sheet_name: str, question_col: str, question_text: str) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.append([question_col])
    ws.append([question_text])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_pdf_parser_logs_omit_filename_and_content(caplog):
    secret_name = "confidential_soc2_audit_2026.pdf"
    secret_body = "TOP_SECRET_PDF_BODY_9911"

    with caplog.at_level(logging.INFO, logger="app.services.pdf_parser"):
        # Missing magic header
        with pytest.raises(HTTPException):
            parse_pdf_bytes(b"NOT_A_PDF " + secret_body.encode(), secret_name)
        # Corrupt PDF
        with pytest.raises(HTTPException):
            parse_pdf_bytes(b"%PDF-1.4\ncorrupt " + secret_body.encode(), secret_name)
        # Encrypted PDF
        with pytest.raises(HTTPException):
            parse_pdf_bytes(_make_pdf_bytes(secret_body, password="pw"), secret_name)
        # Valid PDF
        parsed = parse_pdf_bytes(_make_pdf_bytes(secret_body), secret_name)

    text = caplog.text
    assert "missing PDF magic header" in text
    assert "FileDataError" in text
    assert "password-protected" in text
    assert f"id={parsed.metadata.document_id}" in text
    assert secret_name not in text
    assert secret_body not in text


def test_questionnaire_parser_logs_omit_filename_sheet_col_and_exc_message(caplog):
    secret_name = "vendor_board_questionnaire.xlsx"
    secret_sheet = "SecretBoardTab"
    secret_col = "ConfidentialPromptCol"
    secret_question = "SECRET_QUESTION_ALPHA_7722"
    secret_exc = "XML leak: SecretBoardTab / token=abc123"

    with caplog.at_level(logging.INFO, logger="app.services.questionnaire_parser"):
        # Corrupt workbook (BadZipFile)
        with pytest.raises(HTTPException):
            parse_questionnaire_bytes(b"not-a-zip", secret_name)

        # Format corruption ValueError with sensitive message
        with (
            patch(
                "app.services.questionnaire_parser.openpyxl.load_workbook",
                side_effect=ValueError(secret_exc),
            ),
            pytest.raises(HTTPException),
        ):
            parse_questionnaire_bytes(b"PK\x03\x04dummy", secret_name)

        # Unexpected exception with sensitive message
        with (
            patch(
                "app.services.questionnaire_parser.openpyxl.load_workbook",
                side_effect=RuntimeError(secret_exc),
            ),
            pytest.raises(HTTPException),
        ):
            parse_questionnaire_bytes(b"PK\x03\x04dummy", secret_name)

        # Valid workbook
        valid_xlsx = _make_xlsx_bytes(secret_sheet, secret_col, secret_question)
        result = parse_questionnaire_bytes(
            valid_xlsx,
            secret_name,
            sheet_name=secret_sheet,
            question_column=secret_col,
        )
        assert len(result.questions) == 1

    text = caplog.text
    assert "BadZipFile" in text
    assert "ValueError" in text
    assert "RuntimeError" in text
    assert "extracted 1 questions" in text
    assert secret_name not in text
    assert secret_sheet not in text
    assert secret_col not in text
    assert secret_question not in text
    assert secret_exc not in text
    assert "abc123" not in text


def test_chunker_and_excel_populator_logs_omit_filename_sheet_and_content(caplog):
    secret_name = "private_policy_draft.pdf"
    secret_body = "CONFIDENTIAL_CHUNK_TEXT_4455"
    secret_sheet = "PrivateAnswersSheet"
    secret_answer = "CONFIDENTIAL_ANSWER_TEXT_8899"

    parsed = parse_pdf_bytes(_make_pdf_bytes(secret_body), secret_name)
    xlsx_bytes = _make_xlsx_bytes(secret_sheet, "Question", "Private question?")
    q = ExtractedQuestion(
        question_id="q_row_2",
        row_number=2,
        worksheet_name=secret_sheet,
        question_text="Private question?",
    )
    ans = AnswerGenerationResponse(
        question_id="q_row_2",
        question_text="Private question?",
        answer=secret_answer,
        status="answered",
        evidence_sufficiency="strong",
        citations=[],
        evidence_explanation="PRIVATE_EXPLANATION_3321",
        retrieved_chunk_count=1,
        model_name="gemini-3.5-flash-lite",
    )

    with caplog.at_level(logging.INFO, logger="app.services.text_chunker"):
        chunks = chunk_document(parsed)
    with caplog.at_level(logging.INFO, logger="app.services.excel_populator"):
        populate_questionnaire_workbook(xlsx_bytes, secret_sheet, [q], [ans])

    text = caplog.text
    assert f"id={parsed.metadata.document_id}" in text
    assert f"into {len(chunks)} chunks" in text
    assert "Populated 1 question rows in workbook." in text
    for forbidden in (
        secret_name,
        secret_body,
        secret_sheet,
        secret_answer,
        "PRIVATE_EXPLANATION_3321",
    ):
        assert forbidden not in text


def test_request_logger_omits_query_parameters_and_client_request_id():
    secret_sheet = "ConfidentialSheetXYZ"
    secret_col = "SecretQuestionColABC"
    client_req_id = "client_supplied_secret_id_99"
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    req_logger = logging.getLogger("app.requests")
    app_instance = create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))
    req_logger.addHandler(handler)
    try:
        client = TestClient(app_instance)
        resp = client.post(
            "/api/v1/questionnaires/upload"
            f"?sheet_name={secret_sheet}&question_column={secret_col}",
            headers={"X-Request-ID": client_req_id},
        )
        output = stream.getvalue()
        # API response contract preserved
        assert resp.headers.get("X-Request-ID") == client_req_id
        # Logs contain route template + server log_id only
        assert "route=/questionnaires/upload" in output
        assert "log_id=" in output
        assert client_req_id not in output
        assert secret_sheet not in output
        assert secret_col not in output
        assert "sheet_name" not in output
    finally:
        req_logger.removeHandler(handler)


def test_unmatched_route_and_unhandled_exception_use_safe_route_and_log_id():
    secret_path = "/api/v1/secret_probe_token_xyz"
    client_req_id = "client_exc_id_77"
    secret_exc_msg = "DB_PASSWORD_LEAK_555"

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    req_logger = logging.getLogger("app.requests")
    life_logger = logging.getLogger("app.lifecycle")
    app_instance = create_application(Settings(ENVIRONMENT="testing", API_AUTH_ENABLED=False))

    @app_instance.get("/api/v1/boom-test")
    async def _boom():
        raise RuntimeError(secret_exc_msg)

    req_logger.addHandler(handler)
    life_logger.addHandler(handler)
    try:
        client = TestClient(app_instance, raise_server_exceptions=False)
        r404 = client.get(secret_path, headers={"X-Request-ID": client_req_id})
        assert r404.status_code == 404
        assert r404.headers.get("X-Request-ID") == client_req_id

        r500 = client.get("/api/v1/boom-test", headers={"X-Request-ID": client_req_id})
        assert r500.status_code == 500
        assert r500.json()["request_id"] == client_req_id

        output = stream.getvalue()
        assert "route=<unmatched>" in output
        assert "route=/api/v1/boom-test" in output
        assert "error_type=RuntimeError" in output
        assert "log_id=" in output
        assert secret_path not in output
        assert client_req_id not in output
        assert secret_exc_msg not in output
    finally:
        req_logger.removeHandler(handler)
        life_logger.removeHandler(handler)


def test_rag_services_omit_client_question_id_from_logs(caplog):
    secret_qid = "CLIENT_SECRET_QID_4242"
    fake_llm = MagicMock()
    fake_llm.model_name = "gemini-3.5-flash-lite"
    fake_llm.generate_structured.side_effect = LLMProviderError("boom", error_code="timeout")
    fake_llm.generate_structured_with_meta.side_effect = LLMProviderError(
        "boom", error_code="timeout"
    )
    fake_retriever = MagicMock()
    fake_retriever.retrieve_for_query.return_value = []

    chunk = MagicMock(
        chunk_id="c1",
        document_id="doc_1",
        filename="f.pdf",
        page_number=1,
        similarity_score=0.9,
        chunk_text="text",
    )

    with caplog.at_level(logging.INFO, logger="app.services.answer_generator"):
        AnswerGenerator(fake_llm).generate_answer("q?", [chunk], question_id=secret_qid)

    with caplog.at_level(logging.INFO, logger="app.services.agentic_rag"):
        AgenticRAGWorkflow(fake_retriever, fake_llm).run(
            question_text="q?", question_id=secret_qid
        )

    assert "code=timeout" in caplog.text
    assert "stage=finalize_response" in caplog.text
    assert secret_qid not in caplog.text


def test_vector_store_logs_omit_filesystem_paths(tmp_path, caplog):
    secret_dir = tmp_path / "sess_deadbeefdeadbeefdeadbeefdeadbeef"
    store = FaissVectorStore()
    chunk = TextChunk(
        chunk_id="c1",
        document_id="doc_1",
        filename="secret.pdf",
        page_number=1,
        chunk_index=0,
        text="sample text",
        metadata=ChunkMetadata(start_char=0, end_char=11, char_count=11, page_chunk_index=0),
    )
    store.add_chunks([chunk], [[0.1, 0.2, 0.3, 0.4]])

    with caplog.at_level(logging.INFO, logger="app.services.vector_store"):
        store.save(secret_dir)
        FaissVectorStore.load(secret_dir)

    assert "Persisted FAISS index (1 vectors)." in caplog.text
    assert "Loaded FAISS index (1 vectors)." in caplog.text
    assert str(secret_dir) not in caplog.text
    assert "sess_deadbeefdeadbeefdeadbeefdeadbeef" not in caplog.text


def test_pymupdf_c_level_errors_and_warnings_disabled():
    assert pymupdf.TOOLS.mupdf_display_errors() == 0
    assert pymupdf.TOOLS.mupdf_display_warnings() == 0


def test_dockerfile_disables_uvicorn_access_log_and_keeps_single_worker():
    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile"
    content = dockerfile.read_text(encoding="utf-8")
    assert '"--workers", "1"' in content
    assert '"--no-access-log"' in content
