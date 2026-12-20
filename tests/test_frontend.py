"""Phase 11 tests: Streamlit frontend API client, security, reports, and UI smoke tests."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import openpyxl
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import XLSX_MEDIA_TYPE, BackendAPIClient, BackendAPIError
from frontend.config import FrontendConfig, load_config
from frontend.reports import classify_mode, list_report_files, load_csv_report, load_json_report
from frontend.ui import classify_answer_outcome, read_populated_workbook_preview

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
APP_ENTRYPOINT = FRONTEND_DIR / "app.py"


def _build_xlsx_bytes(rows: list[list[str]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _make_mock_populated_xlsx() -> bytes:
    return _build_xlsx_bytes(
        [
            [
                "Question",
                "Answer",
                "Answer Status",
                "Evidence Sufficiency",
                "Source Citations",
                "Evidence Notes",
            ],
            [
                "Is MFA required?",
                "Yes, MFA is enforced for all admins.",
                "answered",
                "strong",
                "policy.pdf (p. 2)",
                "Directly stated in section 2.",
            ],
            [
                "How often is access reviewed?",
                "Standard access is reviewed quarterly.",
                "partially_answered",
                "partial",
                "policy.pdf (p. 4)",
                "Privileged review frequency missing.",
            ],
            [
                "Do you use post-quantum crypto?",
                "Insufficient evidence in indexed documents.",
                "insufficient_evidence",
                "none",
                "None",
                "No mention found.",
            ],
            [
                "What is the BCP RTO?",
                "Insufficient evidence to answer this question due to an LLM provider error.",
                "insufficient_evidence",
                "none",
                "None",
                "Gemini API rate limit or quota exceeded. Please retry later.",
            ],
        ]
    )


def _sample_json_report(mode: str = "live_gemini", question_count: int = 3) -> dict:
    is_offline = mode == "retrieval_only"
    return {
        "generated_at": "2026-12-19T10:28:08+00:00",
        "dataset_version": "1.0.0",
        "mode": mode,
        "top_k": 5,
        "min_score": 0.0,
        "question_count": question_count,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_warmup_ms": 1500.0,
        "llm_model": None if is_offline else "gemini-3.5-flash-lite",
        "aggregates": {
            "traditional_rag": {
                "system": "traditional_rag",
                "mode": mode,
                "verification_status": "mocked" if mode == "mocked_llm" else "measured",
                "question_count": question_count,
                "answerable_count": max(1, question_count - 1),
                "unanswerable_count": 1,
                "mean_precision_at_k": 0.4,
                "mean_recall_at_k": 0.7,
                "mrr": 0.8,
                "relevant_evidence_rate": 1.0,
                "mean_cumulative_recall": None,
                "cumulative_relevant_evidence_rate": None,
                "mean_fact_coverage_heuristic": None if is_offline else 0.75,
                "completeness_heuristic_rate": None if is_offline else 0.67,
                "mean_citation_accuracy": None if is_offline else 0.85,
                "mean_evidence_faithfulness_heuristic": None if is_offline else 0.8,
                "unsupported_claim_heuristic_rate": None if is_offline else 0.0,
                "insufficient_evidence_detection_rate": None if is_offline else 1.0,
                "mean_latency_ms": 12.0 if is_offline else 5200.0,
                "mean_llm_calls": 0.0 if is_offline else 2.0,
                "mean_retrieval_attempts": 1.0,
                "mean_generation_attempts": 0.0 if is_offline else 1.0,
                "provider_failure_rate": 0.0,
                "partial_recovery_trigger_count": 0,
                "partial_recovery_success_rate": None,
            },
            "agentic_rag": {
                "system": "agentic_rag",
                "mode": mode,
                "verification_status": "mocked" if mode == "mocked_llm" else "measured",
                "question_count": question_count,
                "answerable_count": max(1, question_count - 1),
                "unanswerable_count": 1,
                "mean_precision_at_k": 0.4,
                "mean_recall_at_k": 0.7,
                "mrr": 0.8,
                "relevant_evidence_rate": 1.0,
                "mean_cumulative_recall": None if is_offline else 1.0,
                "cumulative_relevant_evidence_rate": None if is_offline else 1.0,
                "mean_fact_coverage_heuristic": None if is_offline else 1.0,
                "completeness_heuristic_rate": None if is_offline else 1.0,
                "mean_citation_accuracy": None if is_offline else 0.9,
                "mean_evidence_faithfulness_heuristic": None if is_offline else 0.95,
                "unsupported_claim_heuristic_rate": None if is_offline else 0.0,
                "insufficient_evidence_detection_rate": None if is_offline else 1.0,
                "mean_latency_ms": 11.0 if is_offline else 4100.0,
                "mean_llm_calls": 0.0 if is_offline else 1.5,
                "mean_retrieval_attempts": 1.0 if is_offline else 1.33,
                "mean_generation_attempts": 0.0 if is_offline else 1.33,
                "provider_failure_rate": 0.0,
                "partial_recovery_trigger_count": 0 if is_offline else 1,
                "partial_recovery_success_rate": None if is_offline else 1.0,
            },
        },
        "results": [
            {
                "question_id": "q1",
                "category": "partial_recovery",
                "answerable": True,
                "system": "agentic_rag",
                "mode": mode,
                "verification_status": "mocked" if mode == "mocked_llm" else "measured",
                "retrieval": {
                    "retrieved_count": 5,
                    "precision_at_k": 0.4,
                    "recall_at_k": 0.5,
                    "mrr": 1.0,
                    "cumulative_recall": None if is_offline else 1.0,
                },
                "answer": None
                if is_offline
                else {
                    "actual_status": "answered",
                    "fact_coverage_heuristic": 1.0,
                    "evidence_faithfulness_heuristic": 0.95,
                    "partial_recovery_triggered": True,
                    "partial_recovery_succeeded": True,
                },
                "performance": {
                    "latency_ms": 11.0 if is_offline else 4100.0,
                    "llm_calls_used": 0 if is_offline else 2,
                    "retrieval_attempts": 1 if is_offline else 2,
                    "generation_attempts": 0 if is_offline else 2,
                    "partial_recovery_attempts": 0 if is_offline else 1,
                    "provider_error": None,
                },
                "workflow_outcome": "retrieval_only" if is_offline else "answered",
            }
        ],
        "methodology_notes": ["Heuristic metrics are not semantically verified."],
    }


# ---------------------------------------------------------------------------
# Architecture & security invariants
# ---------------------------------------------------------------------------


def test_frontend_has_no_direct_backend_or_rag_imports() -> None:
    """Frontend must strictly communicate via HTTP and never import FAISS/Gemini/LangGraph."""
    forbidden = {"faiss", "langgraph", "app"}
    for py_file in FRONTEND_DIR.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file} imports forbidden module {alias.name}"
                    assert not alias.name.startswith("google.genai")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file} imports forbidden module {node.module}"
                assert not node.module.startswith("google.genai")


def test_config_masks_api_key_and_validates_url(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_value = "super-secret-frontend-key-98765"
    monkeypatch.setenv("BACKEND_URL", "http://localhost:9000/")
    monkeypatch.setenv("BACKEND_API_KEY", secret_value)
    cfg = load_config()

    assert cfg.backend_url == "http://localhost:9000"
    assert cfg.is_api_key_configured is True
    assert secret_value not in repr(cfg)
    assert secret_value not in json.dumps(cfg.public_summary())
    assert cfg.public_summary()["api_key_configured"] is True

    monkeypatch.setenv("BACKEND_URL", "ftp://invalid.example.com")
    assert load_config().backend_url == "http://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# API Client tests (mocked httpx.MockTransport)
# ---------------------------------------------------------------------------


def test_api_client_health_probes_omit_auth_and_handle_503_ready() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "environment": "test", "version": "0.7.0"},
                headers={"X-Request-ID": "req_health_1"},
            )
        if request.url.path == "/health/ready":
            return httpx.Response(
                503,
                json={
                    "status": "not_ready",
                    "vector_store": "corrupted_or_inconsistent",
                    "version": "0.7.0",
                },
                headers={"X-Request-ID": "req_ready_1"},
            )
        return httpx.Response(404)

    client = BackendAPIClient(
        "http://backend.test",
        api_key="do-not-send-on-probes",
        transport=httpx.MockTransport(handler),
    )

    h = client.get_health()
    assert h.status_code == 200
    assert h.request_id == "req_health_1"
    assert h.data["version"] == "0.7.0"

    r = client.get_readiness()
    assert r.status_code == 503
    assert r.request_id == "req_ready_1"
    assert r.data["status"] == "not_ready"

    for hdrs in seen_headers:
        assert "x-api-key" not in {k.lower() for k in hdrs}
        assert "x-request-id" in {k.lower() for k in hdrs}


def test_api_client_uploads_downloads_and_auth_header() -> None:
    xlsx_bytes = _make_mock_populated_xlsx()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert request.headers.get("X-API-Key") == "secret-abc"
        assert request.headers.get("X-Request-ID")

        if request.url.path == "/api/v1/documents/upload":
            return httpx.Response(
                200,
                json={
                    "total_documents": 2,
                    "indexing_status": "indexed",
                    "indexed_document_count": 2,
                    "indexed_chunk_count": 10,
                    "added_chunk_count": 8,
                    "skipped_duplicate_count": 2,
                    "documents": [],
                },
                headers={"X-Request-ID": "req_docs"},
            )
        if request.url.path == "/api/v1/questionnaires/upload":
            assert request.url.params["sheet_name"] == "Sheet1"
            assert request.url.params["question_column"] == "Question"
            return httpx.Response(
                200,
                json={
                    "metadata": {
                        "filename": "q.xlsx",
                        "file_size_bytes": 100,
                        "worksheet_name": "Sheet1",
                        "question_column": "Question",
                        "total_questions": 1,
                    },
                    "questions": [
                        {
                            "question_id": "q_row_2",
                            "row_number": 2,
                            "worksheet_name": "Sheet1",
                            "question_text": "Is MFA enabled?",
                        }
                    ],
                },
                headers={"X-Request-ID": "req_q_up"},
            )
        if request.url.path == "/api/v1/questionnaires/populate":
            assert request.url.params["top_k"] == "4"
            return httpx.Response(
                200,
                content=xlsx_bytes,
                headers={
                    "Content-Type": XLSX_MEDIA_TYPE,
                    "Content-Disposition": 'attachment; filename="../../evil_populated.xlsx"',
                    "X-Request-ID": "req_q_pop",
                },
            )
        if request.url.path == "/api/v1/answers/generate":
            body = json.loads(request.content.decode("utf-8"))
            assert body["document_ids"] == ["doc_1"]
            return httpx.Response(
                200,
                json={
                    "question_text": body["question_text"],
                    "answer": "Yes.",
                    "status": "answered",
                    "evidence_sufficiency": "strong",
                    "citations": [],
                    "evidence_explanation": "Supported.",
                    "retrieved_chunk_count": 2,
                    "model_name": "gemini-3.5-flash-lite",
                    "retrieval_attempts": 1,
                    "generation_attempts": 1,
                    "partial_recovery_attempts": 0,
                    "llm_calls_used": 1,
                    "validation_passed": True,
                    "workflow_outcome": "answered",
                },
                headers={"X-Request-ID": "req_ans"},
            )
        return httpx.Response(404)

    client = BackendAPIClient(
        "http://backend.test",
        api_key="secret-abc",
        transport=httpx.MockTransport(handler),
    )

    doc_res = client.upload_documents([("a.pdf", b"%PDF-1.4 a"), ("b.pdf", b"%PDF-1.4 b")])
    assert doc_res.request_id == "req_docs"
    assert doc_res.data["added_chunk_count"] == 8

    q_res = client.upload_questionnaire(
        "q.xlsx", b"PK\x03\x04", sheet_name="Sheet1", question_column="Question"
    )
    assert q_res.data["metadata"]["total_questions"] == 1

    pop_res = client.populate_questionnaire("q.xlsx", b"PK\x03\x04", top_k=4)
    assert pop_res.data == xlsx_bytes  # Exact unmodified bytes
    assert pop_res.filename == "evil_populated.xlsx"  # Traversal stripped
    assert pop_res.request_id == "req_q_pop"

    ans_res = client.generate_answer("MFA?", document_ids=["doc_1", "  "])
    assert ans_res.data["workflow_outcome"] == "answered"
    assert len(captured) == 4


@pytest.mark.parametrize(
    ("status_code", "expected_kind"),
    [(401, "auth"), (429, "rate_limit"), (503, "unavailable"), (422, "validation")],
)
def test_api_client_error_mapping_and_no_retries(status_code: int, expected_kind: str) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status_code,
            json={
                "detail": f"Error {status_code}",
                "error_code": f"code_{status_code}",
                "request_id": f"rid_{status_code}",
                "errors": [{"loc": ["body", "question_text"], "msg": "field required"}]
                if status_code == 422
                else [],
            },
            headers={"X-Request-ID": f"rid_{status_code}"},
        )

    client = BackendAPIClient(
        "http://backend.test",
        api_key="key",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(BackendAPIError) as exc_info:
        client.generate_answer("test?")

    assert calls == 1  # Never automatically retries LLM requests
    assert exc_info.value.kind == expected_kind
    assert exc_info.value.status_code == status_code
    assert exc_info.value.error_code == f"code_{status_code}"
    assert exc_info.value.request_id == f"rid_{status_code}"
    if status_code == 422:
        assert len(exc_info.value.validation_errors) == 1


def test_api_client_timeout_and_connect_error_no_retry() -> None:
    calls = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    c_timeout = BackendAPIClient(
        "http://backend.test",
        upload_timeout_seconds=600.0,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(BackendAPIError) as exc_t:
        c_timeout.generate_answer("q?")
    assert exc_t.value.kind == "timeout"
    assert "LLM calls" in exc_t.value.message
    assert calls == 1

    with pytest.raises(BackendAPIError) as exc_u:
        c_timeout.upload_documents([("big.pdf", b"%PDF-1.4")])
    assert exc_u.value.kind == "timeout"
    assert "600s" in exc_u.value.message
    assert "indexing" in exc_u.value.message
    assert "LLM calls" not in exc_u.value.message
    assert calls == 2

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    c_conn = BackendAPIClient(
        "http://backend.test",
        transport=httpx.MockTransport(conn_handler),
    )
    with pytest.raises(BackendAPIError) as exc_c:
        c_conn.get_health()
    assert exc_c.value.kind == "connection"


def test_api_client_rejects_non_xlsx_populate_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-a-zip-file", headers={"X-Request-ID": "bad_xlsx"})

    client = BackendAPIClient("http://backend.test", transport=httpx.MockTransport(handler))
    with pytest.raises(BackendAPIError) as exc:
        client.populate_questionnaire("q.xlsx", b"PK\x03\x04")
    assert exc.value.kind == "bad_response"
    assert exc.value.request_id == "bad_xlsx"


# ---------------------------------------------------------------------------
# Reports & XLSX preview helpers
# ---------------------------------------------------------------------------


def test_reports_loader_and_path_traversal_protection(tmp_path: Path) -> None:
    report_json = tmp_path / "eval_live_gemini_test.json"
    report_json.write_text(json.dumps(_sample_json_report("live_gemini")), encoding="utf-8")
    report_csv = tmp_path / "eval_retrieval_only_test.csv"
    report_csv.write_text(
        "question_id,system,mode,latency_ms\nq1,traditional_rag,retrieval_only,10.0\n",
        encoding="utf-8",
    )
    (tmp_path / "ignored.txt").write_text("nope", encoding="utf-8")

    listed = list_report_files(tmp_path)
    assert {r.name for r in listed} == {
        "eval_live_gemini_test.json",
        "eval_retrieval_only_test.csv",
    }

    loaded = load_json_report(tmp_path, "eval_live_gemini_test.json")
    assert loaded["mode"] == "live_gemini"
    df = load_csv_report(tmp_path, "eval_retrieval_only_test.csv")
    assert len(df) == 1

    with pytest.raises(ValueError):
        load_json_report(tmp_path, "../secrets.json")
    with pytest.raises(ValueError):
        load_json_report(tmp_path, "sub/report.json")
    with pytest.raises(ValueError):
        load_json_report(tmp_path, "ignored.txt")

    assert "Offline" in classify_mode("retrieval_only")[0]
    assert "Mocked" in classify_mode("mocked_llm")[0]
    assert "Live Gemini" in classify_mode("live_gemini")[0]


def test_read_populated_workbook_preview_preserves_bytes_and_tallies_outcomes() -> None:
    raw = _make_mock_populated_xlsx()
    raw_copy = bytes(raw)
    df, sheet, counts = read_populated_workbook_preview(raw)

    assert raw == raw_copy
    assert sheet
    assert len(df) == 4
    assert counts["answered"] == 1
    assert counts["partially_answered"] == 1
    assert counts["insufficient_evidence"] == 1
    assert counts["provider_error_inferred"] == 1
    assert classify_answer_outcome("insufficient_evidence", "provider_error:rate_limit") == (
        "provider_error"
    )


# ---------------------------------------------------------------------------
# Streamlit AppTest UI smoke tests (mocked backend client, no live Gemini)
# ---------------------------------------------------------------------------


def _build_ui_mock_client(*, secret_key: str = "hidden-ui-test-key-xyz") -> BackendAPIClient:
    xlsx_bytes = _make_mock_populated_xlsx()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "environment": "test", "version": "0.7.0"},
                headers={"X-Request-ID": "ui_health_1"},
            )
        if path == "/health/ready":
            return httpx.Response(
                200,
                json={"status": "ready", "vector_store": "loaded", "total_vectors": 42},
                headers={"X-Request-ID": "ui_ready_1"},
            )
        if path == "/api/v1/documents/upload":
            return httpx.Response(
                200,
                json={
                    "total_documents": 1,
                    "indexing_status": "indexed",
                    "indexed_document_count": 1,
                    "indexed_chunk_count": 6,
                    "added_chunk_count": 4,
                    "skipped_duplicate_count": 2,
                    "documents": [
                        {
                            "metadata": {
                                "document_id": "doc_test123",
                                "filename": "security_policy.pdf",
                                "total_pages": 2,
                                "pages_with_text": 2,
                                "requires_ocr": False,
                                "status": "processed",
                            },
                            "pages": [{"page_number": 1, "text": "FULL SECRET PAGE CONTENT"}],
                        }
                    ],
                },
                headers={"X-Request-ID": "ui_docs_1"},
            )
        if path == "/api/v1/questionnaires/upload":
            return httpx.Response(
                200,
                json={
                    "metadata": {
                        "filename": "vendor.xlsx",
                        "file_size_bytes": 1234,
                        "worksheet_name": "Sheet",
                        "question_column": "Question",
                        "total_questions": 2,
                    },
                    "questions": [
                        {
                            "question_id": "q_row_2",
                            "row_number": 2,
                            "worksheet_name": "Sheet",
                            "question_text": "Is MFA enabled?",
                        },
                        {
                            "question_id": "q_row_3",
                            "row_number": 3,
                            "worksheet_name": "Sheet",
                            "question_text": "Is data encrypted?",
                        },
                    ],
                },
                headers={"X-Request-ID": "ui_q_up_1"},
            )
        if path == "/api/v1/questionnaires/populate":
            return httpx.Response(
                200,
                content=xlsx_bytes,
                headers={
                    "Content-Type": XLSX_MEDIA_TYPE,
                    "Content-Disposition": 'attachment; filename="vendor_populated.xlsx"',
                    "X-Request-ID": "ui_q_pop_1",
                },
            )
        if path == "/api/v1/answers/generate":
            return httpx.Response(
                200,
                json={
                    "question_text": "Is MFA enabled?",
                    "answer": "Yes, MFA is required for administrative access.",
                    "status": "answered",
                    "evidence_sufficiency": "strong",
                    "citations": [
                        {
                            "chunk_id": "c1",
                            "document_id": "doc_test123",
                            "filename": "security_policy.pdf",
                            "page_number": 1,
                            "similarity_score": 0.9123,
                        }
                    ],
                    "evidence_explanation": "Directly confirmed on page 1.",
                    "retrieved_chunk_count": 3,
                    "model_name": "gemini-3.5-flash-lite",
                    "retrieval_attempts": 2,
                    "generation_attempts": 1,
                    "partial_recovery_attempts": 1,
                    "llm_calls_used": 2,
                    "validation_passed": True,
                    "workflow_outcome": "answered",
                },
                headers={"X-Request-ID": "ui_ans_1"},
            )
        return httpx.Response(404)

    return BackendAPIClient(
        "http://mock-backend.local",
        api_key=secret_key,
        transport=httpx.MockTransport(handler),
    )


def test_dashboard_and_settings_smoke_no_secret_exposure(tmp_path: Path) -> None:
    secret_key = "hidden-ui-test-key-xyz"
    cfg = FrontendConfig(
        backend_url="http://mock-backend.local",
        api_key=secret_key,
        reports_dir=tmp_path,
        backend_url_source="env:BACKEND_URL",
        api_key_source="env:BACKEND_API_KEY",
    )
    mock_client = _build_ui_mock_client(secret_key=secret_key)

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", return_value=mock_client),
    ):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Version"] == "0.7.0"
        assert metrics["Total vectors"] == "42"

        at.switch_page("app_pages/settings.py").run()
        assert not at.exception
        # Ensure secret API key never appears anywhere in rendered Settings elements.
        rendered_text = " ".join(
            [m.value for m in at.markdown]
            + [c.value for c in at.caption]
            + [df.value.to_string() for df in at.dataframe]
        )
        assert secret_key not in rendered_text
        assert "Yes (hidden)" in rendered_text


def test_documents_page_upload_and_collapsed_text() -> None:
    mock_client = _build_ui_mock_client()
    with patch("frontend.ui.get_configured_client", return_value=mock_client):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        at.switch_page("app_pages/documents.py").run()
        assert not at.exception

        at.file_uploader(key="pdf_uploader").upload("security_policy.pdf", b"%PDF-1.4 sample").run()
        at.button(key="btn_upload_pdfs").click().run()

        assert not at.exception
        assert "doc_test123" in at.session_state["known_documents"]
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Added chunks"] == "4"
        assert metrics["Skipped duplicates"] == "2"
        # Full extracted text is hidden by default
        assert not any("FULL SECRET PAGE CONTENT" in ta.value for ta in at.text_area)


def test_questionnaires_preview_confirmation_and_dedup() -> None:
    calls = {"populate": 0}
    xlsx_in = _build_xlsx_bytes([["Question"], ["Is MFA enabled?"]])
    xlsx_out = _make_mock_populated_xlsx()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "environment": "test", "version": "1"})
        if request.url.path == "/health/ready":
            return httpx.Response(
                200,
                json={"status": "ready", "vector_store": "loaded", "total_vectors": 5},
            )
        if request.url.path == "/api/v1/questionnaires/upload":
            return httpx.Response(
                200,
                json={
                    "metadata": {
                        "filename": "vendor.xlsx",
                        "file_size_bytes": len(xlsx_in),
                        "worksheet_name": "Sheet",
                        "question_column": "Question",
                        "total_questions": 1,
                    },
                    "questions": [
                        {
                            "question_id": "q_row_2",
                            "row_number": 2,
                            "worksheet_name": "Sheet",
                            "question_text": "Is MFA enabled?",
                        }
                    ],
                },
            )
        if request.url.path == "/api/v1/questionnaires/populate":
            calls["populate"] += 1
            return httpx.Response(
                200,
                content=xlsx_out,
                headers={"Content-Disposition": 'attachment; filename="vendor_populated.xlsx"'},
            )
        return httpx.Response(404)

    mock_client = BackendAPIClient("http://mock.local", transport=httpx.MockTransport(handler))
    with patch("frontend.ui.get_configured_client", return_value=mock_client):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        at.switch_page("app_pages/questionnaires.py").run()
        at.file_uploader(key="xlsx_uploader").upload("vendor.xlsx", xlsx_in).run()
        at.button(key="btn_preview_questionnaire").click().run()
        assert not at.exception
        assert calls["populate"] == 0

        # Populate button must be disabled before confirmation checkbox is ticked.
        pop_btn = next(b for b in at.button if b.key and b.key.startswith("btn_populate_"))
        assert pop_btn.disabled is True

        confirm_cb = next(c for c in at.checkbox if c.key and c.key.startswith("confirm_quota_"))
        confirm_cb.check().run()
        pop_btn = next(b for b in at.button if b.key and b.key.startswith("btn_populate_"))
        assert pop_btn.disabled is False

        pop_btn.click().run()
        assert not at.exception
        assert calls["populate"] == 1

        # Exact unmodified workbook bytes preserved in session state
        sig = at.session_state["active_populated_sig"]
        assert at.session_state["populated_runs"][sig]["bytes"] == xlsx_out

        # Button is now blocked against duplicate rerun submissions
        pop_btn_after = next(b for b in at.button if b.key and b.key.startswith("btn_populate_"))
        assert pop_btn_after.disabled is True


def test_ask_ai_page_renders_citations_and_telemetry() -> None:
    mock_client = _build_ui_mock_client()
    with patch("frontend.ui.get_configured_client", return_value=mock_client):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        at.switch_page("app_pages/ask_ai.py").run()
        assert not at.exception

        at.text_area[0].set_value("Is MFA enabled?")
        at.form_submit_button[0].click().run()
        assert not at.exception

        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Retrieval attempts"] == "2"
        assert metrics["Generation attempts"] == "1"
        assert metrics["Partial recovery"] == "1"
        assert metrics["LLM calls used"] == "2"
        assert metrics["Validation"] == "PASSED"
        assert len(at.session_state["ask_ai_history"]) == 1


def test_evaluation_dashboard_renders_json_and_csv_reports(tmp_path: Path) -> None:
    (tmp_path / "eval_live.json").write_text(
        json.dumps(_sample_json_report("live_gemini", question_count=3)), encoding="utf-8"
    )
    (tmp_path / "eval_offline.csv").write_text(
        "question_id,system,mode,latency_ms\nq1,traditional_rag,retrieval_only,10.0\n",
        encoding="utf-8",
    )
    cfg = FrontendConfig(
        backend_url="http://mock-backend.local",
        reports_dir=tmp_path,
    )
    mock_client = _build_ui_mock_client()

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", return_value=mock_client),
    ):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        at.switch_page("app_pages/evaluation.py").run()
        assert not at.exception
        at.selectbox(key="selected_eval_report").select("eval_live.json").run()
        assert not at.exception
        assert len(at.get("plotly_chart")) >= 3

        at.selectbox(key="selected_eval_report").select("eval_offline.csv").run()
        assert not at.exception
        assert len(at.dataframe) >= 1
