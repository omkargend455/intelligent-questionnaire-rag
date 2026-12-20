"""Automated tests for PDF document upload, validation, and page-level extraction."""

import io
import json
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import openpyxl
import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.api.routes.answers import get_answer_generator
from app.core.config import settings
from app.main import app
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import EmbeddingGenerationError, HuggingFaceEmbeddingProvider
from app.services.llm_provider import GeminiLLMProvider
from app.services.vector_store import FaissVectorStore

PDF_MIME = "application/pdf"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _make_mock_hf_client() -> MagicMock:
    """Create a deterministic 384-dim mock HuggingFaceEmbeddings client."""
    mock_hf = MagicMock()
    vec = [1.0] + [0.0] * 383
    mock_hf.embed_query.return_value = vec
    mock_hf.embed_documents.side_effect = lambda texts: [vec for _ in texts]
    return mock_hf


@pytest.fixture()
def client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient]:
    """Test client fixture with isolated temporary vector store and mocked embeddings."""
    monkeypatch.setattr(settings, "VECTOR_STORE_DIR", str(tmp_path / "vector_store"))
    mock_hf = _make_mock_hf_client()

    with patch("app.services.embeddings.HuggingFaceEmbeddings", return_value=mock_hf):
        with TestClient(app) as test_client:
            yield test_client

    app.dependency_overrides.clear()


def build_test_pdf(
    page_texts: list[str],
    user_password: str | None = None,
) -> bytes:
    """Generate an in-memory PDF document using PyMuPDF with one page per entry."""
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)

        if user_password:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=user_password,
                owner_pw="owner_secret",
            )
        return doc.tobytes()
    finally:
        doc.close()


def test_upload_single_page_pdf(client: TestClient) -> None:
    """Verify successful upload and text extraction for a single-page PDF."""
    pdf_bytes = build_test_pdf(["Section 1: Access control policy requires MFA."])

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("access_policy.pdf", pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["total_documents"] == 1
    assert len(data["documents"]) == 1

    doc = data["documents"][0]
    metadata = doc["metadata"]
    assert metadata["document_id"].startswith("doc_")
    assert metadata["filename"] == "access_policy.pdf"
    assert metadata["total_pages"] == 1
    assert metadata["pages_with_text"] == 1
    assert metadata["requires_ocr"] is False
    assert metadata["status"] == "processed"

    assert len(doc["pages"]) == 1
    assert doc["pages"][0]["page_number"] == 1
    assert "Access control policy requires MFA." in doc["pages"][0]["text"]


def test_upload_multi_page_pdf_and_page_number_preservation(client: TestClient) -> None:
    """Verify multi-page PDF preserves 1-based page numbers and separates page text."""
    pdf_bytes = build_test_pdf(
        [
            "Page one introduction.",
            "",  # Blank middle page
            "Page three disaster recovery.",
        ]
    )

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("dr_plan.pdf", pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_200_OK
    doc = response.json()["documents"][0]
    metadata = doc["metadata"]
    assert metadata["total_pages"] == 3
    assert metadata["pages_with_text"] == 2
    assert metadata["requires_ocr"] is False
    assert metadata["status"] == "processed"

    pages = doc["pages"]
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert "Page one introduction." in pages[0]["text"]
    assert pages[1]["text"] == ""
    assert "Page three disaster recovery." in pages[2]["text"]


def test_upload_multiple_pdfs_in_one_request(client: TestClient) -> None:
    """Verify uploading multiple PDFs in a single multipart request."""
    pdf_one = build_test_pdf(["Policy A content."])
    pdf_two = build_test_pdf(["Policy B page 1.", "Policy B page 2."])

    response = client.post(
        "/api/v1/documents/upload",
        files=[
            ("files", ("policy_a.pdf", pdf_one, PDF_MIME)),
            ("files", ("policy_b.pdf", pdf_two, PDF_MIME)),
        ],
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["total_documents"] == 2
    assert len(data["documents"]) == 2
    assert data["documents"][0]["metadata"]["filename"] == "policy_a.pdf"
    assert data["documents"][0]["metadata"]["total_pages"] == 1
    assert data["documents"][1]["metadata"]["filename"] == "policy_b.pdf"
    assert data["documents"][1]["metadata"]["total_pages"] == 2
    assert (
        data["documents"][0]["metadata"]["document_id"]
        != data["documents"][1]["metadata"]["document_id"]
    )


def test_filename_path_sanitization_and_stable_id(client: TestClient) -> None:
    """Verify directory paths are stripped from filenames and document_id is stable."""
    pdf_bytes = build_test_pdf(["Deterministic ID check."])

    res1 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("../../sensitive/dir/report.pdf", pdf_bytes, PDF_MIME))],
    )
    res2 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("C:\\fakepath\\report.pdf", pdf_bytes, PDF_MIME))],
    )

    assert res1.status_code == status.HTTP_200_OK
    assert res2.status_code == status.HTTP_200_OK
    meta1 = res1.json()["documents"][0]["metadata"]
    meta2 = res2.json()["documents"][0]["metadata"]
    assert meta1["filename"] == "report.pdf"
    assert meta2["filename"] == "report.pdf"
    assert meta1["document_id"] == meta2["document_id"]


def test_empty_pdf_upload_rejected(client: TestClient) -> None:
    """Verify zero-byte PDF upload returns HTTP 400."""
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("empty.pdf", b"", PDF_MIME))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty (0 bytes)" in response.json()["detail"]


def test_wrong_file_extension_rejected(client: TestClient) -> None:
    """Verify non-.pdf file extension returns HTTP 400."""
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("notes.txt", b"Plain text notes", "text/plain"))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Only '.pdf' PDF documents are supported" in response.json()["detail"]


def test_non_pdf_content_renamed_as_pdf_rejected(client: TestClient) -> None:
    """Verify non-PDF content with a .pdf extension is rejected."""
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("fake.pdf", b"This is plain text, not a PDF.", PDF_MIME))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "not a valid PDF document" in response.json()["detail"]


def test_corrupted_pdf_rejected(client: TestClient) -> None:
    """Verify a corrupted PDF payload starting with %PDF- is rejected cleanly."""
    corrupted_bytes = b"%PDF-1.7\n%corrupted-binary-payload-without-xref-or-trailer"
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("corrupt.pdf", corrupted_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Unable to open PDF" in response.json()["detail"]


def test_password_protected_pdf_rejected(client: TestClient) -> None:
    """Verify password-protected/encrypted PDF returns clear HTTP 400 error."""
    encrypted_bytes = build_test_pdf(["Confidential text"], user_password="secret")

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("encrypted.pdf", encrypted_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "password-protected or encrypted" in response.json()["detail"]


def test_pdf_with_no_extractable_text_flagged_for_ocr(client: TestClient) -> None:
    """Verify PDFs with no extractable text are flagged requires_ocr=True without fake text."""
    blank_pdf_bytes = build_test_pdf(["", ""])

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("scanned_doc.pdf", blank_pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_200_OK
    doc = response.json()["documents"][0]
    metadata = doc["metadata"]
    assert metadata["total_pages"] == 2
    assert metadata["pages_with_text"] == 0
    assert metadata["requires_ocr"] is True
    assert metadata["status"] == "ocr_required"
    assert [p["text"] for p in doc["pages"]] == ["", ""]


def test_oversized_pdf_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PDF exceeding MAX_UPLOAD_SIZE_BYTES returns HTTP 413."""
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", 200)

    pdf_bytes = build_test_pdf(["This PDF is larger than 200 bytes."])
    assert len(pdf_bytes) > 200

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("oversized.pdf", pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_413_CONTENT_TOO_LARGE
    assert "exceeds maximum allowed size" in response.json()["detail"]


def test_default_upload_limit_allows_pdf_over_10mb(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default MAX_UPLOAD_SIZE_BYTES is 50 MB and accepts a >10 MB valid PDF."""
    from app.core.config import Settings

    monkeypatch.delenv("MAX_UPLOAD_SIZE_BYTES", raising=False)
    default_limit = Settings(_env_file=None).MAX_UPLOAD_SIZE_BYTES
    assert default_limit == 50 * 1024 * 1024 == 52428800
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", default_limit)

    base_pdf = build_test_pdf(["Large PDF upload verification content above 10 MB."])
    target_size = 11 * 1024 * 1024  # 11 MB (> 10 MB, < 50 MB)
    padded_pdf = base_pdf + b"\n%" + (b"0" * (target_size - len(base_pdf)))
    assert 10 * 1024 * 1024 < len(padded_pdf) < 50 * 1024 * 1024

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("large_11mb.pdf", padded_pdf, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_200_OK
    payload = response.json()
    assert payload["indexing_status"] == "indexed"
    assert payload["added_chunk_count"] >= 1


def test_max_page_count_enforced(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PDF exceeding MAX_PDF_PAGES returns HTTP 400."""
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", 3)

    pdf_bytes = build_test_pdf(["Page 1", "Page 2", "Page 3", "Page 4"])

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("too_many_pages.pdf", pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "exceeding the maximum allowed limit of 3 pages" in response.json()["detail"]


def test_default_max_pdf_pages_1000_boundary(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default MAX_PDF_PAGES is 1000: 1000 pages accepted, 1001 pages rejected."""
    from app.core.config import Settings

    monkeypatch.delenv("MAX_PDF_PAGES", raising=False)
    monkeypatch.delenv("MAX_UPLOAD_SIZE_BYTES", raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.MAX_PDF_PAGES == 1000
    assert defaults.MAX_UPLOAD_SIZE_BYTES == 50 * 1024 * 1024
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", defaults.MAX_PDF_PAGES)
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", defaults.MAX_UPLOAD_SIZE_BYTES)

    def _make_n_page_pdf(n: int) -> bytes:
        doc = pymupdf.open()
        try:
            for _ in range(n):
                doc.new_page()
            return doc.tobytes()
        finally:
            doc.close()

    pdf_1000 = _make_n_page_pdf(1000)
    resp_ok = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("limit_1000_pages.pdf", pdf_1000, PDF_MIME))],
    )
    assert resp_ok.status_code == status.HTTP_200_OK
    assert resp_ok.json()["documents"][0]["metadata"]["total_pages"] == 1000

    pdf_1001 = _make_n_page_pdf(1001)
    resp_err = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("over_1001_pages.pdf", pdf_1001, PDF_MIME))],
    )
    assert resp_err.status_code == status.HTTP_400_BAD_REQUEST
    assert "exceeding the maximum allowed limit of 1000 pages" in resp_err.json()["detail"]


def test_documents_upload_openapi_schema_uses_binary_file_items(client: TestClient) -> None:
    """Verify OpenAPI schema exposes files as an array of binary file items for Swagger UI."""
    response = client.get("/openapi.json")
    assert response.status_code == status.HTTP_200_OK
    schema = response.json()

    body_schema = schema["components"]["schemas"][
        "Body_upload_documents_api_v1_documents_upload_post"
    ]
    files_prop = body_schema["properties"]["files"]
    assert files_prop["type"] == "array"
    assert files_prop["items"] == {"type": "string", "format": "binary"}


def test_upload_auto_indexes_and_returns_counts(client: TestClient) -> None:
    """Verify /documents/upload automatically indexes chunks and returns indexing metadata."""
    pdf_bytes = build_test_pdf(
        [
            "Page 1: MFA is mandatory for all administrative logins.",
            "Page 2: Passwords must be at least 14 characters.",
        ]
    )

    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("iam_policy.pdf", pdf_bytes, PDF_MIME))],
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["total_documents"] == 1
    assert data["indexing_status"] == "indexed"
    assert data["indexed_document_count"] == 1
    assert data["indexed_chunk_count"] == 2
    assert data["added_chunk_count"] == 2
    assert data["skipped_duplicate_count"] == 0


def test_upload_preserves_previous_documents_and_prevents_duplicates(client: TestClient) -> None:
    """Verify subsequent uploads preserve prior docs and skip duplicate chunks."""
    pdf_one = build_test_pdf(["Document 1: Access control policy."])
    pdf_two = build_test_pdf(["Document 2: Backup and recovery policy."])

    res1 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("doc1.pdf", pdf_one, PDF_MIME))],
    )
    assert res1.status_code == status.HTTP_200_OK
    assert res1.json()["indexed_document_count"] == 1
    assert res1.json()["indexed_chunk_count"] == 1

    # Upload second distinct PDF: both documents must be preserved
    res2 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("doc2.pdf", pdf_two, PDF_MIME))],
    )
    assert res2.status_code == status.HTTP_200_OK
    assert res2.json()["indexing_status"] == "indexed"
    assert res2.json()["indexed_document_count"] == 2
    assert res2.json()["indexed_chunk_count"] == 2
    assert res2.json()["added_chunk_count"] == 1

    # Re-upload doc1: duplicate chunks must be skipped
    res3 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("doc1.pdf", pdf_one, PDF_MIME))],
    )
    assert res3.status_code == status.HTTP_200_OK
    data3 = res3.json()
    assert data3["indexing_status"] == "already_indexed"
    assert data3["indexed_document_count"] == 2
    assert data3["indexed_chunk_count"] == 2
    assert data3["added_chunk_count"] == 0
    assert data3["skipped_duplicate_count"] == 1


def test_upload_failed_indexing_does_not_corrupt_existing_store(client: TestClient) -> None:
    """Verify embedding/indexing failure leaves existing persisted FAISS index intact."""
    pdf_one = build_test_pdf(["Existing valid policy content."])
    res1 = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("existing.pdf", pdf_one, PDF_MIME))],
    )
    assert res1.status_code == status.HTTP_200_OK

    pdf_two = build_test_pdf(["New policy that fails during embedding."])
    with patch.object(
        HuggingFaceEmbeddingProvider,
        "embed_chunks",
        side_effect=EmbeddingGenerationError("Simulated embedding failure"),
    ):
        res2 = client.post(
            "/api/v1/documents/upload",
            files=[("files", ("failing.pdf", pdf_two, PDF_MIME))],
        )

    assert res2.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert "existing vector store was not modified" in res2.json()["detail"]

    # Reload persisted store and confirm only the original document is present
    reloaded = FaissVectorStore.load(settings.VECTOR_STORE_DIR)
    assert reloaded.total_vectors == 1
    assert len(reloaded.indexed_document_ids) == 1


def test_uploaded_pdf_immediately_available_for_questionnaire_population(
    client: TestClient,
) -> None:
    """Verify uploaded PDF is immediately usable in /questionnaires/populate."""
    pdf_bytes = build_test_pdf(["Section 10: MFA is mandatory for all remote access and VPN."])
    upload_res = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("Access_Control_Expanded.pdf", pdf_bytes, PDF_MIME))],
    )
    assert upload_res.status_code == status.HTTP_200_OK
    doc_id = upload_res.json()["documents"][0]["metadata"]["document_id"]
    expected_chunk_id = f"{doc_id}_p1_c0"

    # Mock only Gemini for /questionnaires/populate; retrieval uses the real persisted FAISS store
    mock_gemini = MagicMock()
    mock_gemini.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer": "Yes, MFA is mandatory for all remote access and VPN.",
                "status": "answered",
                "evidence_sufficiency": "strong",
                "referenced_chunk_ids": [expected_chunk_id],
                "evidence_explanation": "Confirmed on page 1 of Access_Control_Expanded.pdf.",
            }
        )
    )
    app.dependency_overrides[get_answer_generator] = lambda: AnswerGenerator(
        GeminiLLMProvider(
            api_key="test-key", model_name="gemini-3.5-flash-lite", client=mock_gemini
        )
    )

    wb_in = openpyxl.Workbook()
    ws_in = wb_in.active
    ws_in.append(["Question"])
    ws_in.append(["Is MFA mandatory for remote access?"])
    buf = io.BytesIO()
    wb_in.save(buf)
    wb_in.close()

    pop_res = client.post(
        "/api/v1/questionnaires/populate",
        files={"file": ("iam_q.xlsx", buf.getvalue(), XLSX_MIME)},
    )
    assert pop_res.status_code == status.HTTP_200_OK

    wb_out = openpyxl.load_workbook(io.BytesIO(pop_res.content))
    try:
        ws_out = wb_out.active
        assert "MFA is mandatory" in ws_out.cell(row=2, column=2).value
        assert ws_out.cell(row=2, column=3).value == "answered"
        assert ws_out.cell(row=2, column=5).value == "Access_Control_Expanded.pdf (p. 1)"
    finally:
        wb_out.close()
