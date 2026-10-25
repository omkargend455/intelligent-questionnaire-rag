"""Automated tests for Excel questionnaire upload, validation, and parsing."""

import io
from collections.abc import Generator
from typing import Any

import openpyxl
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@pytest.fixture(scope="module")
def client() -> Generator[TestClient]:
    """Test client fixture scoped per module."""
    with TestClient(app) as test_client:
        yield test_client


def build_test_workbook(
    rows: list[list[Any]],
    sheet_title: str = "Sheet1",
    extra_sheets: dict[str, list[list[Any]]] | None = None,
) -> bytes:
    """Helper to generate an in-memory Excel workbook (.xlsx) as raw bytes."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_title
    for row in rows:
        ws.append(row)

    if extra_sheets:
        for title, sheet_rows in extra_sheets.items():
            new_sheet = wb.create_sheet(title=title)
            for r in sheet_rows:
                new_sheet.append(r)

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_upload_valid_questionnaire(client: TestClient) -> None:
    """Verify successful upload, parsing, and response metadata for a standard questionnaire."""
    content = build_test_workbook(
        rows=[
            ["ID", "Topic", "Question", "Answer"],
            [1, "Security", "Do you enforce multi-factor authentication (MFA)?", ""],
            [2, "Data Protection", "Are databases encrypted at rest using AES-256?", ""],
            [3, "Disaster Recovery", "What is your RTO and RPO for primary services?", ""],
        ],
        sheet_title="Vendor Assessment",
    )

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("vendor_assessment.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()

    assert "metadata" in data
    assert "questions" in data
    metadata = data["metadata"]
    assert metadata["filename"] == "vendor_assessment.xlsx"
    assert metadata["worksheet_name"] == "Vendor Assessment"
    assert metadata["question_column"] == "Question"
    assert metadata["total_questions"] == 3
    assert metadata["file_size_bytes"] == len(content)

    questions = data["questions"]
    assert len(questions) == 3
    assert questions[0]["question_id"] == "q_row_2"
    assert questions[0]["row_number"] == 2
    assert questions[0]["worksheet_name"] == "Vendor Assessment"
    assert questions[0]["question_text"] == "Do you enforce multi-factor authentication (MFA)?"


def test_row_number_preservation_and_blank_skipping(client: TestClient) -> None:
    """Verify original 1-based row numbers are preserved and blank/whitespace rows are skipped."""
    content = build_test_workbook(
        rows=[
            ["ID", "Question"],
            [1, "First question at row 2"],
            [2, None],  # Blank cell at row 3 (should be ignored)
            [3, "Second question at row 4"],
            [4, ""],  # Empty string at row 5 (should be ignored)
            [5, "   "],  # Whitespace only at row 6 (should be ignored)
            [6, "Third question at row 7"],
        ]
    )

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("sparse_questionnaire.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    questions = response.json()["questions"]
    assert len(questions) == 3

    assert [q["row_number"] for q in questions] == [2, 4, 7]
    assert [q["question_id"] for q in questions] == ["q_row_2", "q_row_4", "q_row_7"]
    assert questions[0]["question_text"] == "First question at row 2"
    assert questions[1]["question_text"] == "Second question at row 4"
    assert questions[2]["question_text"] == "Third question at row 7"


def test_custom_sheet_and_question_column(client: TestClient) -> None:
    """Verify targeting an explicit worksheet and custom column header name."""
    content = build_test_workbook(
        rows=[["Overview", "This is an introductory sheet."]],
        sheet_title="Cover",
        extra_sheets={
            "Security Requirements": [
                ["Req ID", "Requirement Text", "Compliant"],
                ["SEC-01", "Is data transmitted over TLS 1.3?", "Yes"],
                ["SEC-02", "Are vulnerability scans conducted quarterly?", "Yes"],
            ]
        },
    )

    url = (
        "/api/v1/questionnaires/upload"
        "?sheet_name=Security Requirements&question_column=Requirement Text"
    )
    response = client.post(
        url,
        files={"file": ("custom_questionnaire.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["metadata"]["worksheet_name"] == "Security Requirements"
    assert data["metadata"]["question_column"] == "Requirement Text"
    assert data["metadata"]["total_questions"] == 2
    assert data["questions"][0]["question_text"] == "Is data transmitted over TLS 1.3?"


def test_column_specified_by_letter(client: TestClient) -> None:
    """Verify questions can be extracted by passing a column letter (e.g. 'B')."""
    content = build_test_workbook(
        rows=[
            ["Index", "Inquiry", "Owner"],
            [1, "How is data retained?", "Legal"],
            [2, "How is data destroyed?", "Legal"],
        ]
    )

    response = client.post(
        "/api/v1/questionnaires/upload?question_column=B",
        files={"file": ("col_letter.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["metadata"]["question_column"] == "Column B"
    assert data["metadata"]["total_questions"] == 2
    assert data["questions"][0]["question_text"] == "How is data retained?"


def test_synonym_header_detection(client: TestClient) -> None:
    """Verify that common synonyms like 'Question Text' or 'Requirements' match default column."""
    content = build_test_workbook(
        rows=[
            ["ID", "Requirements", "Status"],
            [1, "Must support SSO via SAML 2.0 or OIDC.", "Planned"],
        ]
    )

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("synonyms.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["metadata"]["question_column"] == "Requirements"
    assert data["metadata"]["total_questions"] == 1


def test_empty_workbook_rejected(client: TestClient) -> None:
    """Verify empty workbook returns clear HTTP 400 error."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "EmptySheet"
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("empty_workbook.xlsx", buf.getvalue(), XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "contains no data" in response.json()["detail"] or "empty" in response.json()["detail"]


def test_empty_file_rejected(client: TestClient) -> None:
    """Verify 0-byte file upload returns HTTP 400 error."""
    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("zero_bytes.xlsx", b"", XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty (0 bytes)" in response.json()["detail"]


def test_invalid_extension_rejected(client: TestClient) -> None:
    """Verify non-.xlsx file extension returns HTTP 400 error."""
    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("document.pdf", b"%PDF-1.4 sample content", "application/pdf")},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Only '.xlsx' Excel workbooks are supported" in response.json()["detail"]


def test_corrupt_file_rejected(client: TestClient) -> None:
    """Verify corrupted file with .xlsx extension returns HTTP 400 error."""
    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("corrupted.xlsx", b"This is plain text, not a valid zip", XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Unable to open Excel workbook" in response.json()["detail"]


def test_missing_question_column_rejected(client: TestClient) -> None:
    """Verify error when the requested column does not exist."""
    content = build_test_workbook(
        rows=[
            ["ID", "Department", "Notes"],
            [1, "Sales", "No questions here"],
        ]
    )

    response = client.post(
        "/api/v1/questionnaires/upload?question_column=NonExistentColumn",
        files={"file": ("missing_col.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Could not locate question column matching" in response.json()["detail"]


def test_no_questions_in_column_rejected(client: TestClient) -> None:
    """Verify error when the question column contains only empty cells."""
    content = build_test_workbook(
        rows=[
            ["ID", "Question"],
            [1, None],
            [2, ""],
            [3, "   "],
        ]
    )

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("no_questions.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "No valid questions found" in response.json()["detail"]


def test_nonexistent_sheet_rejected(client: TestClient) -> None:
    """Verify error when requested worksheet name is not in the workbook."""
    content = build_test_workbook(
        rows=[["ID", "Question"], [1, "Valid question?"]],
        sheet_title="MainSheet",
    )

    response = client.post(
        "/api/v1/questionnaires/upload?sheet_name=NonExistentSheet",
        files={"file": ("missing_sheet.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Worksheet 'NonExistentSheet' not found" in response.json()["detail"]


def test_oversized_file_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify file exceeding MAX_UPLOAD_SIZE_BYTES returns HTTP 413."""
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", 200)

    content = build_test_workbook(
        rows=[
            ["ID", "Question"],
            [1, "Is this oversized?"],
        ]
    )
    assert len(content) > 200

    response = client.post(
        "/api/v1/questionnaires/upload",
        files={"file": ("oversized.xlsx", content, XLSX_MIME)},
    )

    assert response.status_code == status.HTTP_413_CONTENT_TOO_LARGE
    assert "exceeds maximum allowed size" in response.json()["detail"]
