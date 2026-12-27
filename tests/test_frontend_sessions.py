"""Phase 13.5 tests: Streamlit session integration, isolation, errors, and AppTest flows."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import openpyxl
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from frontend.api_client import XLSX_MEDIA_TYPE, BackendAPIClient, BackendAPIError
from frontend.config import FrontendConfig, load_config
from frontend.session import (
    check_session_mode_compatibility,
    clear_private_workspace_state,
    delete_workspace_session,
    ensure_workspace_session,
    handle_workspace_api_error,
    has_active_session_credentials,
    is_session_kb_empty,
    load_backend_public_limits,
)
from frontend.ui import (
    GEMINI_API_TERMS_URL,
    PUBLIC_DEMO_PRIVACY_NOTICE,
    TEMPORARY_WORKSPACE_WARNING,
    format_mib,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
APP_ENTRYPOINT = FRONTEND_DIR / "app.py"

SESSION_LIMITS = {
    "max_upload_size_bytes": 15728640,
    "max_upload_files_per_request": 3,
    "max_pdf_pages": 200,
    "max_questions_per_workbook": 25,
    "max_documents_per_session": 5,
    "max_vectors_per_session": 5000,
    "max_session_storage_bytes": 104857600,
    "session_idle_timeout_seconds": 3600,
    "session_max_lifetime_seconds": 14400,
}


def _build_xlsx_bytes(rows: list[list[str]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _mock_populated_xlsx() -> bytes:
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
                "Yes, MFA is required.",
                "answered",
                "strong",
                "policy.pdf (p. 1)",
                "Verified.",
            ],
        ]
    )


def _session_config(
    tmp_path: Path, *, enabled: bool = True, api_key: str = "k-secret-1"
) -> FrontendConfig:
    return FrontendConfig(
        backend_url="http://mock-session.local",
        api_key=api_key,
        reports_dir=tmp_path,
        session_mode_enabled=enabled,
        backend_url_source="env:BACKEND_URL",
        api_key_source="env:BACKEND_API_KEY",
        session_mode_source="env:SESSION_MODE_ENABLED",
    )


def _make_client_factory(
    transport: httpx.BaseTransport,
    api_key: str = "k-secret-1",
):
    """Mirror frontend.ui.get_configured_client reading live st.session_state per call."""

    def factory(
        config: FrontendConfig | None = None, *, include_session: bool = True
    ) -> BackendAPIClient:
        sid = ""
        tok = ""
        if include_session and (config is None or config.session_mode_enabled):
            sid = str(st.session_state.get("workspace_session_id") or "")
            tok = str(st.session_state.get("workspace_session_token") or "")
        return BackendAPIClient(
            base_url="http://mock-session.local",
            api_key=api_key,
            session_id=sid,
            session_token=tok,
            transport=transport,
        )

    return factory


# ---------------------------------------------------------------------------
# Static security & config invariants
# ---------------------------------------------------------------------------


def test_frontend_uses_no_shared_streamlit_caches() -> None:
    """Private credentials, answers, and workbook bytes must never enter @st.cache_*."""
    for py_file in FRONTEND_DIR.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {
                "cache_data",
                "cache_resource",
                "cache",
            }:
                pytest.fail(f"{py_file} uses forbidden shared Streamlit cache: {node.attr}")


def test_config_parses_session_mode_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SESSION_MODE_ENABLED", "true")
    cfg = load_config()
    assert cfg.session_mode_enabled is True
    assert cfg.session_mode_source == "env:SESSION_MODE_ENABLED"
    assert cfg.public_summary()["session_mode_enabled"] is True

    monkeypatch.setenv("SESSION_MODE_ENABLED", "0")
    cfg_off = load_config()
    assert cfg_off.session_mode_enabled is False


# ---------------------------------------------------------------------------
# API client session header isolation & standardized error mapping
# ---------------------------------------------------------------------------


def test_api_client_attaches_session_headers_only_on_session_routes() -> None:
    recorded: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(
            (request.method, request.url.path, {k.lower(): v for k, v in request.headers.items()})
        )
        path = request.url.path
        if path in {"/health", "/health/live", "/health/ready"}:
            return httpx.Response(200, json={"status": "ready", "session_mode": True})
        if path == "/api/v1/sessions" and request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "session_id": "sess_a",
                    "session_token": "tok_a",
                    "document_count": 0,
                    "vector_count": 0,
                },
            )
        if path == "/api/v1/sessions/current" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "session_id": "sess_a",
                    "document_count": 1,
                    "vector_count": 4,
                    "knowledge_base_initialized": True,
                },
            )
        if path == "/api/v1/sessions/current" and request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        if path == "/api/v1/documents/upload":
            return httpx.Response(
                200,
                json={"total_documents": 1, "indexed_document_count": 1, "indexed_chunk_count": 4},
            )
        if path == "/api/v1/answers/generate":
            return httpx.Response(200, json={"status": "answered", "answer": "Yes."})
        if path == "/api/v1/questionnaires/populate":
            return httpx.Response(
                200, content=_mock_populated_xlsx(), headers={"Content-Type": XLSX_MEDIA_TYPE}
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client_a = BackendAPIClient(
        "http://mock.local",
        api_key="api-k",
        session_id="sess_a",
        session_token="tok_a",
        transport=transport,
    )
    client_b = BackendAPIClient(
        "http://mock.local",
        api_key="api-k",
        session_id="sess_b",
        session_token="tok_b",
        transport=transport,
    )

    client_a.get_health()
    client_a.get_liveness()
    client_a.get_readiness()
    client_a.create_session()
    client_a.get_current_session()
    client_a.upload_documents([("a.pdf", b"%PDF-1.4 a")])
    client_a.generate_answer("MFA?")
    client_a.populate_questionnaire("q.xlsx", b"PK\x03\x04")
    client_b.get_current_session()
    client_a.delete_current_session()

    for method, path, hdrs in recorded:
        if path.startswith("/health"):
            assert "x-api-key" not in hdrs
            assert "x-session-id" not in hdrs
            assert "x-session-token" not in hdrs
        elif path == "/api/v1/sessions" and method == "POST":
            assert hdrs["x-api-key"] == "api-k"
            assert "x-session-id" not in hdrs
            assert "x-session-token" not in hdrs
        else:
            assert hdrs["x-api-key"] == "api-k"
            assert hdrs["x-session-id"] in {"sess_a", "sess_b"}
            assert hdrs["x-session-token"] in {"tok_a", "tok_b"}

    # Verify client_b never picked up client_a headers and vice versa.
    assert recorded[-2][2]["x-session-id"] == "sess_b"
    assert recorded[-2][2]["x-session-token"] == "tok_b"
    assert recorded[-1][2]["x-session-id"] == "sess_a"
    assert recorded[-1][2]["x-session-token"] == "tok_a"


@pytest.mark.parametrize(
    ("status_code", "headers", "detail", "expected_kind", "expected_retry"),
    [
        (
            401,
            {"WWW-Authenticate": "Session"},
            "Invalid or missing session credentials.",
            "session_auth",
            None,
        ),
        (401, {"WWW-Authenticate": "ApiKey"}, "Invalid or missing API key.", "auth", None),
        (403, {}, "Forbidden.", "forbidden", None),
        (409, {}, "Active operation.", "conflict", None),
        (413, {}, "Too large.", "validation", None),
        (429, {"Retry-After": "12"}, "Rate limited.", "rate_limit", "12"),
        (500, {}, "Server error.", "server_error", None),
        (503, {"Retry-After": "5"}, "Busy.", "unavailable", "5"),
        (507, {}, "Storage full.", "storage_full", None),
    ],
)
def test_api_client_standardized_error_mapping(
    status_code: int,
    headers: dict[str, str],
    detail: str,
    expected_kind: str,
    expected_retry: str | None,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status_code, json={"detail": detail, "error_code": f"e_{status_code}"}, headers=headers
        )

    client = BackendAPIClient(
        "http://mock.local", api_key="k", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(BackendAPIError) as exc_info:
        client.create_session()

    assert calls == 1  # No automatic retries even on session creation
    assert exc_info.value.kind == expected_kind
    assert exc_info.value.status_code == status_code
    assert exc_info.value.retry_after == expected_retry


# ---------------------------------------------------------------------------
# Session lifecycle unit tests (st.session_state via AppTest / dict mock)
# ---------------------------------------------------------------------------


def test_session_mode_compatibility_fails_closed(tmp_path: Path) -> None:
    fake_state: dict = {}
    with patch("frontend.session.st.session_state", fake_state):
        ok, msg = check_session_mode_compatibility(
            _session_config(tmp_path, enabled=True),
            {"status": "ready", "vector_store": "loaded", "total_vectors": 10},
        )
        assert ok is False
        assert msg and "mismatch" in msg.lower()
        assert fake_state["workspace_status"] == "mismatch"

        ok2, msg2 = check_session_mode_compatibility(
            _session_config(tmp_path, enabled=False),
            {
                "status": "ready",
                "vector_store": "session_isolated",
                "session_mode": True,
                "limits": SESSION_LIMITS,
            },
        )
        assert ok2 is False
        assert msg2 and "mismatch" in msg2.lower()

        ok3, msg3 = check_session_mode_compatibility(
            _session_config(tmp_path, enabled=True),
            {
                "status": "ready",
                "vector_store": "session_isolated",
                "session_mode": True,
                "limits": SESSION_LIMITS,
            },
        )
        assert ok3 is True
        assert msg3 is None
        assert fake_state["backend_public_limits"] == SESSION_LIMITS


def test_lazy_session_creation_dedup_and_error_isolation(tmp_path: Path) -> None:
    create_calls = 0
    fake_state: dict = {"workspace_uploader_nonce": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal create_calls
        if request.url.path == "/api/v1/sessions" and request.method == "POST":
            create_calls += 1
            return httpx.Response(
                201,
                json={
                    "session_id": f"sess_{create_calls}",
                    "session_token": f"tok_{create_calls}",
                    "document_count": 0,
                    "vector_count": 0,
                    "knowledge_base_initialized": False,
                },
            )
        return httpx.Response(404)

    cfg = _session_config(tmp_path, enabled=True)
    transport = httpx.MockTransport(handler)
    client_factory = lambda: BackendAPIClient("http://mock.local", api_key="k", transport=transport)  # noqa: E731

    with patch("frontend.session.st.session_state", fake_state):
        # Not created when create_if_missing=False
        ok, exc = ensure_workspace_session(cfg, client_factory, create_if_missing=False)
        assert ok is False and exc is None and create_calls == 0

        # Created once on demand
        ok, exc = ensure_workspace_session(cfg, client_factory, create_if_missing=True)
        assert ok is True and exc is None and create_calls == 1
        assert has_active_session_credentials() is True
        assert is_session_kb_empty(cfg) is True

        # Repeated calls (reruns) reuse existing credentials
        ok, exc = ensure_workspace_session(cfg, client_factory, create_if_missing=True)
        assert ok is True and create_calls == 1

        # Seed private data and workbook bytes
        fake_state["ask_ai_result"] = {"data": {"answer": "secret"}}
        fake_state["populated_runs"] = {"sig1": {"bytes": b"PK\x03\x04secret"}}
        fake_state["known_documents"] = {"doc_1": "secret.pdf"}

        # Backend API key 401 does NOT wipe session credentials or private state
        handle_workspace_api_error(
            BackendAPIError("bad api key", kind="auth", status_code=401, auth_scope="api")
        )
        assert has_active_session_credentials() is True
        assert fake_state["populated_runs"]

        # Session 401 clears credentials AND all private state / workbook bytes
        handle_workspace_api_error(
            BackendAPIError("expired", kind="session_auth", status_code=401, auth_scope="session")
        )
        assert has_active_session_credentials() is False
        assert fake_state["workspace_status"] == "expired"
        assert fake_state["populated_runs"] == {}
        assert fake_state["ask_ai_result"] is None
        assert fake_state["known_documents"] == {}
        assert fake_state["workspace_uploader_nonce"] == 2


def test_delete_workspace_conflict_and_outage_preserve_credentials(tmp_path: Path) -> None:
    mode = {"response": "conflict"}
    fake_state: dict = {
        "workspace_session_id": "sess_live",
        "workspace_session_token": "tok_live",
        "workspace_session_info": {
            "document_count": 1,
            "vector_count": 5,
            "knowledge_base_initialized": True,
        },
        "workspace_uploader_nonce": 0,
        "populated_runs": {"sig": {"bytes": b"PK\x03\x04xlsx"}},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if mode["response"] == "conflict":
            return httpx.Response(409, json={"detail": "Operation in progress."})
        if mode["response"] == "unavailable":
            return httpx.Response(
                503, json={"detail": "Down temporarily."}, headers={"Retry-After": "5"}
            )
        if mode["response"] == "deleted":
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(404)

    client = BackendAPIClient(
        "http://mock.local",
        api_key="k",
        session_id="sess_live",
        session_token="tok_live",
        transport=httpx.MockTransport(handler),
    )

    with patch("frontend.session.st.session_state", fake_state):
        outcome, msg = delete_workspace_session(client)
        assert outcome == "busy"
        assert "No backend data was deleted" in msg
        assert fake_state["workspace_session_id"] == "sess_live"
        assert fake_state["populated_runs"]

        mode["response"] = "unavailable"
        outcome, msg = delete_workspace_session(client)
        assert outcome == "unavailable"
        assert fake_state["workspace_session_id"] == "sess_live"
        assert fake_state["populated_runs"]

        mode["response"] = "deleted"
        outcome, _ = delete_workspace_session(client)
        assert outcome == "deleted"
        assert fake_state["workspace_session_id"] is None
        assert fake_state["workspace_session_token"] is None
        assert fake_state["populated_runs"] == {}
        assert fake_state["workspace_uploader_nonce"] == 1


# ---------------------------------------------------------------------------
# Streamlit AppTest end-to-end flows in session mode
# ---------------------------------------------------------------------------


def _build_session_backend_handler(state: dict):
    """Stateful fake backend tracking created sessions and asserting header scoping."""
    xlsx_out = _mock_populated_xlsx()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        state["calls"].append((request.method, path, hdrs.get("x-session-id")))

        if path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "environment": "production", "version": "0.7.0"}
            )
        if path == "/health/ready":
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "vector_store": "session_isolated",
                    "session_mode": True,
                    "limits": SESSION_LIMITS,
                },
            )
        if path == "/api/v1/sessions" and request.method == "POST":
            state["seq"] += 1
            sid = f"sess_{state['seq']}"
            tok = f"tok_{state['seq']}"
            state["sessions"][sid] = {"token": tok, "docs": 0, "vectors": 0}
            return httpx.Response(
                201,
                json={
                    "session_id": sid,
                    "session_token": tok,
                    "document_count": 0,
                    "vector_count": 0,
                    "knowledge_base_initialized": False,
                    "expires_at": "2026-12-22T15:00:00+00:00",
                },
            )
        if path == "/api/v1/sessions/current":
            sid = hdrs.get("x-session-id", "")
            tok = hdrs.get("x-session-token", "")
            sess = state["sessions"].get(sid)
            if not sess or sess["token"] != tok:
                return httpx.Response(
                    401,
                    json={"detail": "Invalid or missing session credentials."},
                    headers={"WWW-Authenticate": "Session"},
                )
            if request.method == "DELETE":
                state["sessions"].pop(sid, None)
                return httpx.Response(200, json={"deleted": True})
            return httpx.Response(
                200,
                json={
                    "session_id": sid,
                    "document_count": sess["docs"],
                    "vector_count": sess["vectors"],
                    "knowledge_base_initialized": sess["vectors"] > 0,
                    "expires_at": "2026-12-22T15:00:00+00:00",
                },
            )
        if path == "/api/v1/documents/upload":
            sid = hdrs.get("x-session-id", "")
            sess = state["sessions"].get(sid)
            if not sess:
                return httpx.Response(
                    401,
                    json={"detail": "Invalid or missing session credentials."},
                    headers={"WWW-Authenticate": "Session"},
                )
            sess["docs"] += 1
            sess["vectors"] += 5
            return httpx.Response(
                200,
                json={
                    "total_documents": 1,
                    "indexing_status": "indexed",
                    "indexed_document_count": sess["docs"],
                    "indexed_chunk_count": sess["vectors"],
                    "added_chunk_count": 5,
                    "skipped_duplicate_count": 0,
                    "documents": [
                        {
                            "metadata": {
                                "document_id": f"doc_{sid}",
                                "filename": "policy.pdf",
                                "total_pages": 1,
                                "pages_with_text": 1,
                                "requires_ocr": False,
                                "status": "processed",
                            },
                            "pages": [{"page_number": 1, "text": f"Evidence for {sid}"}],
                        }
                    ],
                },
            )
        if path == "/api/v1/answers/generate":
            sid = hdrs.get("x-session-id", "")
            return httpx.Response(
                200,
                json={
                    "question_text": json.loads(request.content.decode())["question_text"],
                    "answer": f"Scoped answer for {sid}.",
                    "status": "answered",
                    "evidence_sufficiency": "strong",
                    "citations": [],
                    "evidence_explanation": f"From {sid}.",
                    "retrieved_chunk_count": 2,
                    "model_name": "gemini-3.5-flash-lite",
                    "retrieval_attempts": 1,
                    "generation_attempts": 1,
                    "partial_recovery_attempts": 0,
                    "llm_calls_used": 1,
                    "validation_passed": True,
                    "workflow_outcome": "answered",
                },
            )
        if path == "/api/v1/questionnaires/populate":
            return httpx.Response(
                200,
                content=xlsx_out,
                headers={"Content-Disposition": 'attachment; filename="scoped_populated.xlsx"'},
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_apptest_session_mode_full_lifecycle_and_restrictions(tmp_path: Path) -> None:
    cfg = _session_config(tmp_path, enabled=True, api_key="top-secret-api-key")
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    transport = _build_session_backend_handler(state)
    factory = _make_client_factory(transport, api_key="top-secret-api-key")

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        assert not at.exception
        # No session created lazily just by visiting Dashboard, and no status polling!
        assert state["seq"] == 0
        assert not any(path == "/api/v1/sessions/current" for _, path, _ in state["calls"])
        # Evaluation shortcut hidden on Dashboard
        assert not any(b.key == "nav_eval" for b in at.button)

        # Evaluation page is excluded from navigation in session mode
        with pytest.raises(ValueError, match="evaluation.py"):
            at.switch_page("app_pages/evaluation.py")

        # Evaluation page itself is also guarded if executed directly
        eval_at = AppTest.from_file(
            str(FRONTEND_DIR / "app_pages" / "evaluation.py"), default_timeout=10
        ).run()
        assert not eval_at.exception
        assert any("disabled" in w.value.lower() for w in eval_at.warning)

        # Settings hides Backend URL and Evaluation reports dir, leaks no token/key
        at.switch_page("app_pages/settings.py").run()
        assert not at.exception
        settings_text = " ".join(df.value.to_string() for df in at.dataframe)
        assert "Session mode enabled" in settings_text
        assert "Backend URL" not in settings_text
        assert "Evaluation reports directory" not in settings_text
        assert "top-secret-api-key" not in settings_text

        # Empty KB disables Ask AI submit
        at.switch_page("app_pages/ask_ai.py").run()
        assert not at.exception
        assert at.form_submit_button[0].disabled is True

        # Empty KB disables Questionnaire populate
        xlsx_in = _build_xlsx_bytes([["Question"], ["Is MFA enabled?"]])
        at.switch_page("app_pages/questionnaires.py").run()
        at.file_uploader(key="xlsx_uploader").upload("vendor.xlsx", xlsx_in).run()
        confirm_cb = next(c for c in at.checkbox if c.key and c.key.startswith("confirm_quota_"))
        confirm_cb.check().run()
        pop_btn = next(b for b in at.button if b.key and b.key.startswith("btn_populate_"))
        assert pop_btn.disabled is True

        # Documents page displays privacy notice & lazily creates ONE session on upload
        at.switch_page("app_pages/documents.py").run()
        assert not at.exception
        assert any("Privacy Notice" in info.value for info in at.info)
        at.file_uploader(key="pdf_uploader").upload("policy.pdf", b"%PDF-1.4 demo").run()
        at.button(key="btn_upload_pdfs").click().run()
        assert not at.exception
        assert state["seq"] == 1
        assert at.session_state["workspace_session_id"] == "sess_1"
        assert at.session_state["workspace_session_info"]["vector_count"] == 5

        # Session token never appears anywhere in rendered UI
        rendered_docs = " ".join(
            [m.value for m in at.markdown]
            + [c.value for c in at.caption]
            + [s.value for s in at.success]
            + [i.value for i in at.info]
        )
        assert "tok_1" not in rendered_docs

        # Re-clicking upload with identical batch skips duplicate upload
        upload_count_before = sum(
            1 for _, p, _ in state["calls"] if p == "/api/v1/documents/upload"
        )
        at.button(key="btn_upload_pdfs").click().run()
        upload_count_after = sum(1 for _, p, _ in state["calls"] if p == "/api/v1/documents/upload")
        assert upload_count_after == upload_count_before

        # Ask AI is now enabled and attaches X-Session-ID
        at.switch_page("app_pages/ask_ai.py").run()
        assert at.form_submit_button[0].disabled is False
        at.text_area[0].set_value("Is MFA required?")
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert at.session_state["ask_ai_result"]["data"]["answer"] == "Scoped answer for sess_1."

        # Confirmed Clear Workspace calls DELETE, clears state, bumps uploader nonce
        at.checkbox(key="sidebar_confirm_clear_ws").check().run()
        at.button(key="sidebar_clear_ws").click().run()
        assert not at.exception
        assert "sess_1" not in state["sessions"]
        assert at.session_state["workspace_session_id"] is None
        assert at.session_state["ask_ai_result"] is None
        assert at.session_state["populated_runs"] == {}
        assert at.session_state["workspace_uploader_nonce"] >= 1


def test_apptest_two_independent_users_do_not_share_sessions(tmp_path: Path) -> None:
    cfg = _session_config(tmp_path, enabled=True)
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    transport = _build_session_backend_handler(state)
    factory = _make_client_factory(transport)

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        user_a = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        user_a.switch_page("app_pages/documents.py").run()
        user_a.file_uploader(key="pdf_uploader").upload("a.pdf", b"%PDF-1.4 userA").run()
        user_a.button(key="btn_upload_pdfs").click().run()

        user_b = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        user_b.switch_page("app_pages/documents.py").run()
        user_b.file_uploader(key="pdf_uploader").upload("b.pdf", b"%PDF-1.4 userB").run()
        user_b.button(key="btn_upload_pdfs").click().run()

        assert user_a.session_state["workspace_session_id"] == "sess_1"
        assert user_b.session_state["workspace_session_id"] == "sess_2"
        assert (
            user_a.session_state["workspace_session_token"]
            != user_b.session_state["workspace_session_token"]
        )
        assert "doc_sess_1" in user_a.session_state["known_documents"]
        assert "doc_sess_1" not in user_b.session_state["known_documents"]
        assert "doc_sess_2" in user_b.session_state["known_documents"]


def test_apptest_mismatch_stops_dashboard_fail_closed(tmp_path: Path) -> None:
    cfg = _session_config(tmp_path, enabled=True)

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "environment": "production", "version": "0.7.0"}
            )
        if request.url.path == "/health/ready":
            return httpx.Response(
                200, json={"status": "ready", "vector_store": "loaded", "total_vectors": 10}
            )
        return httpx.Response(404)

    factory = _make_client_factory(httpx.MockTransport(mismatch_handler))
    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        assert not at.exception
        assert any("mismatch" in e.value.lower() for e in at.error)
        assert at.session_state["workspace_status"] == "mismatch"


def test_clear_private_workspace_state_resets_everything() -> None:
    fake_state: dict = {
        "workspace_session_id": "s",
        "workspace_session_token": "t",
        "workspace_session_info": {"vector_count": 1},
        "workspace_last_upload_sig": "abc",
        "workspace_status": "active",
        "workspace_uploader_nonce": 2,
        "document_history": [1],
        "known_documents": {"d": "f.pdf"},
        "questionnaire_preview": {"a": 1},
        "questionnaire_preview_sig": "sig",
        "populated_runs": {"p": {"bytes": b"x"}},
        "active_populated_sig": "p",
        "ask_ai_result": {"r": 1},
        "ask_ai_history": [1],
        "just_populated_msg": "ok",
    }
    with patch("frontend.session.st.session_state", fake_state):
        clear_private_workspace_state(mark_expired=True)
    assert fake_state["workspace_session_id"] is None
    assert fake_state["workspace_session_token"] is None
    assert fake_state["workspace_status"] == "expired"
    assert fake_state["workspace_uploader_nonce"] == 3
    assert fake_state["populated_runs"] == {}
    assert "just_populated_msg" not in fake_state


# ---------------------------------------------------------------------------
# Phase C.3 UI consistency regression tests
# ---------------------------------------------------------------------------


def test_format_mib_units() -> None:
    assert format_mib(15728640) == "15.0 MiB"
    assert format_mib(104857600) == "100.0 MiB"
    assert format_mib(None) == "—"
    assert format_mib(0) == "—"
    assert format_mib(-10) == "—"
    assert format_mib(False) == "—"


def test_load_backend_public_limits_lazy_cache_and_failure_handling(tmp_path: Path) -> None:
    ready_calls = 0
    mode = {"response": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ready_calls
        if request.url.path == "/health/ready":
            ready_calls += 1
            if mode["response"] == "error":
                raise httpx.ConnectError("backend down")
            if mode["response"] == "mismatch":
                return httpx.Response(
                    200, json={"status": "ready", "vector_store": "loaded", "total_vectors": 1}
                )
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "vector_store": "session_isolated",
                    "session_mode": True,
                    "limits": SESSION_LIMITS,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    factory = lambda: BackendAPIClient("http://mock.local", api_key="k", transport=transport)  # noqa: E731

    # Disabled session mode skips readiness probe.
    fake_state: dict = {}
    with patch("frontend.session.st.session_state", fake_state):
        assert load_backend_public_limits(_session_config(tmp_path, enabled=False), factory) is None
        assert ready_calls == 0

    # Failure sets unavailable sentinel and avoids hammering /health/ready on reruns.
    mode["response"] = "error"
    fake_state = {}
    with patch("frontend.session.st.session_state", fake_state):
        cfg = _session_config(tmp_path, enabled=True)
        assert load_backend_public_limits(cfg, factory) is None
        assert ready_calls == 1
        assert fake_state["backend_public_limits_unavailable"] is True
        assert load_backend_public_limits(cfg, factory) is None
        assert ready_calls == 1

    # Success populates cache and reuses it without extra calls.
    mode["response"] = "ok"
    fake_state = {}
    with patch("frontend.session.st.session_state", fake_state):
        cfg = _session_config(tmp_path, enabled=True)
        limits = load_backend_public_limits(cfg, factory)
        assert limits == SESSION_LIMITS
        assert ready_calls == 2
        assert load_backend_public_limits(cfg, factory) == SESSION_LIMITS
        assert ready_calls == 2

    # Mismatch fails closed without caching limits.
    mode["response"] = "mismatch"
    fake_state = {}
    with patch("frontend.session.st.session_state", fake_state):
        cfg = _session_config(tmp_path, enabled=True)
        assert load_backend_public_limits(cfg, factory) is None
        assert fake_state["workspace_status"] == "mismatch"
        assert "backend_public_limits" not in fake_state


@pytest.mark.parametrize(
    ("page_rel", "expected_snippets"),
    [
        (
            "app_pages/documents.py",
            [
                "15.0 MiB",
                "Files/request: **3**",
                "PDF pages: **200**",
                "Docs/workspace: **5**",
                "Vectors/workspace: **5000**",
                "100.0 MiB",
            ],
        ),
        (
            "app_pages/questionnaires.py",
            [
                "15.0 MiB",
                "Questions/workbook: **25**",
            ],
        ),
    ],
)
def test_apptest_direct_navigation_loads_and_caches_limits(
    tmp_path: Path, page_rel: str, expected_snippets: list[str]
) -> None:
    cfg = _session_config(tmp_path, enabled=True)
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    factory = _make_client_factory(_build_session_backend_handler(state))

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / page_rel), default_timeout=10)
        at.session_state["populated_runs"] = {}
        at.run()
        assert not at.exception
        captions = " ".join(c.value for c in at.caption)
        for snippet in expected_snippets:
            assert snippet in captions, f"Missing {snippet!r} in {captions!r}"
        assert " MB**" not in captions
        ready_after_first = sum(1 for _, p, _ in state["calls"] if p == "/health/ready")
        assert ready_after_first == 1

        # Second rerun reuses cached backend_public_limits with no additional /health/ready call.
        at.run()
        assert not at.exception
        ready_after_rerun = sum(1 for _, p, _ in state["calls"] if p == "/health/ready")
        assert ready_after_rerun == 1


@pytest.mark.parametrize("page_rel", ["app_pages/documents.py", "app_pages/questionnaires.py"])
def test_apptest_readiness_failure_shows_no_invented_limits(tmp_path: Path, page_rel: str) -> None:
    cfg = _session_config(tmp_path, enabled=True)

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable")

    factory = _make_client_factory(httpx.MockTransport(failing_handler))
    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / page_rel), default_timeout=10)
        at.session_state["populated_runs"] = {}
        at.run()
        assert not at.exception
        captions = " ".join(c.value for c in at.caption)
        assert "currently unavailable" in captions.lower()
        assert "15.0 MiB" not in captions
        assert "100.0 MiB" not in captions
        assert "Questions/workbook" not in captions
        assert "PDF pages" not in captions


def test_apptest_temporary_workspace_warning_in_privacy_notice_and_sidebar(tmp_path: Path) -> None:
    cfg = _session_config(tmp_path, enabled=True)
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    factory = _make_client_factory(_build_session_backend_handler(state))

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=10).run()
        at.switch_page("app_pages/documents.py").run()
        assert not at.exception
        privacy_text = " ".join(info.value for info in at.info)
        sidebar_captions = " ".join(c.value for c in at.sidebar.caption)
        assert TEMPORARY_WORKSPACE_WARNING in privacy_text
        assert "Clear workspace" in privacy_text
        assert "closing a tab" in privacy_text.lower()
        assert TEMPORARY_WORKSPACE_WARNING in sidebar_captions
        assert "Clear workspace" in sidebar_captions
        assert "closing a tab" in sidebar_captions.lower()


def test_compose_frontend_upload_limit_default() -> None:
    compose_text = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    expected = "STREAMLIT_SERVER_MAX_UPLOAD_SIZE: ${STREAMLIT_SERVER_MAX_UPLOAD_SIZE:-15}"
    assert expected in compose_text


@pytest.mark.parametrize(
    ("page_rel", "expect_in_info"),
    [
        ("app_pages/dashboard.py", False),
        ("app_pages/documents.py", True),
        ("app_pages/ask_ai.py", False),
        ("app_pages/questionnaires.py", False),
    ],
)
def test_apptest_public_demo_privacy_notice_on_all_core_pages(
    tmp_path: Path, page_rel: str, expect_in_info: bool
) -> None:
    cfg = _session_config(tmp_path, enabled=True)
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    factory = _make_client_factory(_build_session_backend_handler(state))

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / page_rel), default_timeout=10)
        at.session_state["populated_runs"] = {}
        at.session_state["ask_ai_history"] = []
        at.run()
        assert not at.exception
        container = at.info if expect_in_info else at.warning
        combined = " ".join(el.value for el in container)
        assert PUBLIC_DEMO_PRIVACY_NOTICE in combined
        assert GEMINI_API_TERMS_URL in combined
        if expect_in_info:
            assert TEMPORARY_WORKSPACE_WARNING in combined
            assert "Clear workspace" in combined


def test_public_demo_privacy_notice_hidden_in_shared_mode(tmp_path: Path) -> None:
    cfg = _session_config(tmp_path, enabled=False)
    state: dict = {"seq": 0, "sessions": {}, "calls": []}
    factory = _make_client_factory(_build_session_backend_handler(state))

    with (
        patch("frontend.ui.get_runtime_config", return_value=cfg),
        patch("frontend.ui.get_configured_client", side_effect=factory),
    ):
        for page_rel in (
            "app_pages/dashboard.py",
            "app_pages/documents.py",
            "app_pages/ask_ai.py",
            "app_pages/questionnaires.py",
        ):
            at = AppTest.from_file(str(FRONTEND_DIR / page_rel), default_timeout=10)
            at.session_state["populated_runs"] = {}
            at.session_state["ask_ai_history"] = []
            at.run()
            assert not at.exception
            combined = " ".join(el.value for el in list(at.info) + list(at.warning))
            assert PUBLIC_DEMO_PRIVACY_NOTICE not in combined


def test_privacy_notice_text_defined_once_in_shared_ui() -> None:
    snippet = "public demonstration using Google Gemini's free tier"
    hits = [
        p.name
        for p in FRONTEND_DIR.rglob("*.py")
        if snippet in p.read_text(encoding="utf-8")
    ]
    assert hits == ["ui.py"]
