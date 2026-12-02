"""Automated tests for PDF document upload, validation, and page-level extraction."""

from collections.abc import Generator

import pymupdf
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

PDF_MIME = "application/pdf"


@pytest.fixture(scope="module")
def client() -> Generator[TestClient]:
    """Test client fixture scoped per module."""
    with TestClient(app) as test_client:
        yield test_client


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
