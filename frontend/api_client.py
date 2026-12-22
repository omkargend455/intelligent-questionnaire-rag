"""Reusable HTTPX client for the Intelligent Questionnaire Prepopulation FastAPI backend.

Strictly communicates over HTTP using documented endpoints, handles standardized
error payloads and correlation IDs, attaches X-API-Key when configured, and never
automatically retries LLM generation or questionnaire population requests.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PDF_MEDIA_TYPE = "application/pdf"
_CONTENT_DISPOSITION_FILENAME_RE = re.compile(r'filename="?([^";\r\n]+)"?', re.IGNORECASE)
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class BackendAPIError(Exception):
    """Sanitized, structured error raised for failed backend HTTP calls."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "error",
        status_code: int | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        validation_errors: list[dict[str, Any]] | None = None,
        retry_after: str | None = None,
        auth_scope: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.status_code = status_code
        self.error_code = error_code
        self.request_id = request_id
        self.validation_errors = validation_errors or []
        self.retry_after = retry_after
        self.auth_scope = auth_scope


@dataclass(frozen=True)
class APIResponse[T]:
    """Typed wrapper around a backend response with correlation metadata."""

    data: T
    status_code: int
    request_id: str | None = None
    filename: str | None = None


def _sanitize_download_filename(raw: str | None, fallback: str = "populated.xlsx") -> str:
    """Extract a safe single-segment filename from Content-Disposition headers."""
    if not raw:
        return fallback
    match = _CONTENT_DISPOSITION_FILENAME_RE.search(raw)
    candidate = match.group(1).strip() if match else fallback
    # Strip any directory components and unsafe characters.
    candidate = candidate.replace("\\", "/").split("/")[-1]
    candidate = _UNSAFE_FILENAME_CHARS_RE.sub("", candidate).strip(". ")
    return candidate or fallback


def _extract_request_id(
    response: httpx.Response, payload: dict[str, Any] | None, fallback: str
) -> str:
    header_id = response.headers.get("X-Request-ID")
    if header_id and header_id.strip():
        return header_id.strip()
    if payload and isinstance(payload.get("request_id"), str) and payload["request_id"].strip():
        return payload["request_id"].strip()
    return fallback


def _safe_json_dict(response: httpx.Response) -> dict[str, Any] | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _build_api_error(response: httpx.Response, generated_request_id: str) -> BackendAPIError:
    """Translate HTTP error responses (including standardized backend errors) cleanly."""
    payload = _safe_json_dict(response)
    request_id = _extract_request_id(response, payload, generated_request_id)
    status_code = response.status_code
    error_code = str(payload["error_code"]) if payload and payload.get("error_code") else None
    raw_detail = payload.get("detail") if payload else None
    detail = raw_detail if isinstance(raw_detail, str) and raw_detail.strip() else None
    raw_errors = payload.get("errors") if payload else None
    validation_errors = raw_errors if isinstance(raw_errors, list) else []
    retry_after = response.headers.get("Retry-After")
    www_auth = response.headers.get("WWW-Authenticate", "").strip().lower()

    if status_code == 401:
        is_session_auth = www_auth == "session" or (
            detail is not None and "session credentials" in detail.lower()
        )
        if is_session_auth:
            return BackendAPIError(
                detail or "Session credentials are invalid or expired (HTTP 401).",
                kind="session_auth",
                status_code=status_code,
                error_code=error_code or "http_401",
                request_id=request_id,
                auth_scope="session",
            )
        return BackendAPIError(
            detail
            or (
                "Authentication failed (HTTP 401). "
                "Verify server-side BACKEND_API_KEY configuration."
            ),
            kind="auth",
            status_code=status_code,
            error_code=error_code or "http_401",
            request_id=request_id,
            auth_scope="api",
        )
    if status_code == 403:
        return BackendAPIError(
            detail or "Operation is forbidden by backend policy (HTTP 403).",
            kind="forbidden",
            status_code=status_code,
            error_code=error_code or "http_403",
            request_id=request_id,
        )
    if status_code == 409:
        return BackendAPIError(
            detail or "Operation conflicts with an active workspace operation (HTTP 409).",
            kind="conflict",
            status_code=status_code,
            error_code=error_code or "http_409",
            request_id=request_id,
        )
    if status_code == 429:
        return BackendAPIError(
            detail
            or (
                "Rate limit or API quota exceeded (HTTP 429). "
                "Wait before manually retrying the request."
            ),
            kind="rate_limit",
            status_code=status_code,
            error_code=error_code or "http_429",
            request_id=request_id,
            retry_after=retry_after,
        )
    if status_code == 507:
        return BackendAPIError(
            detail or "Storage capacity or free disk space is exhausted (HTTP 507).",
            kind="storage_full",
            status_code=status_code,
            error_code=error_code or "http_507",
            request_id=request_id,
        )
    if status_code == 503:
        return BackendAPIError(
            detail or "Backend service is temporarily unavailable or not ready (HTTP 503).",
            kind="unavailable",
            status_code=status_code,
            error_code=error_code or "http_503",
            request_id=request_id,
            retry_after=retry_after,
        )
    if status_code == 422:
        return BackendAPIError(
            detail or "Request validation failed (HTTP 422).",
            kind="validation",
            status_code=status_code,
            error_code=error_code or "validation_error",
            request_id=request_id,
            validation_errors=validation_errors,
        )
    if status_code == 413:
        return BackendAPIError(
            detail or "Uploaded file exceeds the backend's maximum allowed size (HTTP 413).",
            kind="validation",
            status_code=status_code,
            error_code=error_code or "http_413",
            request_id=request_id,
        )
    if 400 <= status_code < 500:
        return BackendAPIError(
            detail or f"Request rejected by backend (HTTP {status_code}).",
            kind="client_error",
            status_code=status_code,
            error_code=error_code or f"http_{status_code}",
            request_id=request_id,
        )
    return BackendAPIError(
        detail or f"Backend encountered an internal error (HTTP {status_code}).",
        kind="server_error",
        status_code=status_code,
        error_code=error_code or f"http_{status_code}",
        request_id=request_id,
    )


class BackendAPIClient:
    """Stateless-per-call HTTPX client targeting the FastAPI RAG backend."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        session_id: str = "",
        session_token: str = "",
        timeout_seconds: float = 180.0,
        upload_timeout_seconds: float = 600.0,
        health_timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._session_id = session_id
        self._session_token = session_token
        self.timeout_seconds = timeout_seconds
        self.upload_timeout_seconds = upload_timeout_seconds
        self.health_timeout_seconds = health_timeout_seconds
        self._transport = transport

    def _headers(
        self,
        *,
        include_auth: bool,
        include_session: bool,
        request_id: str,
    ) -> dict[str, str]:
        headers = {"X-Request-ID": request_id}
        if include_auth and self._api_key:
            headers["X-API-Key"] = self._api_key
        if include_session and self._session_id and self._session_token:
            headers["X-Session-ID"] = self._session_id
            headers["X-Session-Token"] = self._session_token
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        include_auth: bool = True,
        include_session: bool = False,
        timeout: float | None = None,
        allow_statuses: tuple[int, ...] = (),
        **kwargs: Any,
    ) -> tuple[httpx.Response, str]:
        """Execute a single HTTP request with zero automatic retries."""
        request_id = uuid.uuid4().hex
        headers = self._headers(
            include_auth=include_auth,
            include_session=include_session,
            request_id=request_id,
        )
        if "headers" in kwargs and isinstance(kwargs["headers"], dict):
            headers.update(kwargs.pop("headers"))

        effective_timeout = self.timeout_seconds if timeout is None else timeout
        url = f"{self.base_url}{path}"

        try:
            with httpx.Client(
                timeout=effective_timeout,
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = client.request(method, url, headers=headers, **kwargs)
        except httpx.TimeoutException as exc:
            hint = (
                "The backend may still be finishing document indexing; "
                "check the Dashboard vector count before re-uploading."
                if path == "/api/v1/documents/upload"
                else "The backend may still be processing; avoid blindly resubmitting LLM calls."
            )
            raise BackendAPIError(
                f"Request to {path} timed out after {effective_timeout:.0f}s. {hint}",
                kind="timeout",
                request_id=request_id,
            ) from exc
        except httpx.ConnectError as exc:
            raise BackendAPIError(
                f"Could not connect to backend at {self.base_url}. "
                "Verify the FastAPI server is running and BACKEND_URL is correct.",
                kind="connection",
                request_id=request_id,
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendAPIError(
                f"Network error communicating with backend ({type(exc).__name__}).",
                kind="connection",
                request_id=request_id,
            ) from exc

        if response.status_code >= 400 and response.status_code not in allow_statuses:
            raise _build_api_error(response, request_id)

        return response, request_id

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        include_auth: bool = True,
        include_session: bool = False,
        timeout: float | None = None,
        allow_statuses: tuple[int, ...] = (),
        **kwargs: Any,
    ) -> APIResponse[dict[str, Any]]:
        response, generated_id = self._request(
            method,
            path,
            include_auth=include_auth,
            include_session=include_session,
            timeout=timeout,
            allow_statuses=allow_statuses,
            **kwargs,
        )
        payload = _safe_json_dict(response)
        request_id = _extract_request_id(response, payload, generated_id)
        if payload is None:
            raise BackendAPIError(
                f"Backend returned an unexpected non-JSON response for {path}.",
                kind="bad_response",
                status_code=response.status_code,
                request_id=request_id,
            )
        return APIResponse(data=payload, status_code=response.status_code, request_id=request_id)

    # ------------------------------------------------------------------
    # Public health & readiness probes (no X-API-Key, zero Gemini calls)
    # ------------------------------------------------------------------

    def get_health(self) -> APIResponse[dict[str, Any]]:
        return self._request_json(
            "GET",
            "/health",
            include_auth=False,
            timeout=self.health_timeout_seconds,
        )

    def get_liveness(self) -> APIResponse[dict[str, Any]]:
        return self._request_json(
            "GET",
            "/health/live",
            include_auth=False,
            timeout=self.health_timeout_seconds,
        )

    def get_readiness(self) -> APIResponse[dict[str, Any]]:
        """Query /health/ready; returns structured body for both 200 (ready) and 503 (not_ready)."""
        return self._request_json(
            "GET",
            "/health/ready",
            include_auth=False,
            timeout=self.health_timeout_seconds,
            allow_statuses=(503,),
        )

    # ------------------------------------------------------------------
    # Session lifecycle routes (Phase 13.5 — no automatic retries)
    # ------------------------------------------------------------------

    def create_session(self) -> APIResponse[dict[str, Any]]:
        """Create a new isolated workspace session via POST /api/v1/sessions."""
        return self._request_json(
            "POST",
            "/api/v1/sessions",
            include_auth=True,
            include_session=False,
            timeout=self.health_timeout_seconds,
        )

    def get_current_session(self) -> APIResponse[dict[str, Any]]:
        """Fetch authenticated session metadata via GET /api/v1/sessions/current."""
        return self._request_json(
            "GET",
            "/api/v1/sessions/current",
            include_auth=True,
            include_session=True,
            timeout=self.health_timeout_seconds,
        )

    def delete_current_session(self) -> APIResponse[dict[str, Any]]:
        """Invalidate and delete the current session via DELETE /api/v1/sessions/current."""
        return self._request_json(
            "DELETE",
            "/api/v1/sessions/current",
            include_auth=True,
            include_session=True,
            timeout=self.health_timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Protected API routes (X-API-Key + optional X-Session-* headers)
    # ------------------------------------------------------------------

    def upload_documents(
        self, files: Sequence[tuple[str, bytes]]
    ) -> APIResponse[dict[str, Any]]:
        """Upload and index one or more PDF files via POST /api/v1/documents/upload."""
        if not files:
            raise ValueError("At least one PDF file must be provided.")
        multipart = [("files", (name, data, PDF_MEDIA_TYPE)) for name, data in files]
        return self._request_json(
            "POST",
            "/api/v1/documents/upload",
            include_session=True,
            timeout=self.upload_timeout_seconds,
            files=multipart,
        )

    def upload_questionnaire(
        self,
        filename: str,
        content: bytes,
        *,
        sheet_name: str | None = None,
        question_column: str | None = None,
        has_header: bool = True,
    ) -> APIResponse[dict[str, Any]]:
        """Parse and preview an XLSX questionnaire via POST /api/v1/questionnaires/upload."""
        params: dict[str, Any] = {"has_header": has_header}
        if sheet_name and sheet_name.strip():
            params["sheet_name"] = sheet_name.strip()
        if question_column and question_column.strip():
            params["question_column"] = question_column.strip()
        return self._request_json(
            "POST",
            "/api/v1/questionnaires/upload",
            include_session=True,
            params=params,
            files={"file": (filename, content, XLSX_MEDIA_TYPE)},
        )

    def populate_questionnaire(
        self,
        filename: str,
        content: bytes,
        *,
        sheet_name: str | None = None,
        question_column: str | None = None,
        answer_column: str | None = None,
        has_header: bool = True,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> APIResponse[bytes]:
        """Populate an XLSX questionnaire via POST /api/v1/questionnaires/populate.

        Returns exact unmodified workbook bytes from the backend. Never retries automatically.
        """
        params: dict[str, Any] = {"has_header": has_header}
        if sheet_name and sheet_name.strip():
            params["sheet_name"] = sheet_name.strip()
        if question_column and question_column.strip():
            params["question_column"] = question_column.strip()
        if answer_column and answer_column.strip():
            params["answer_column"] = answer_column.strip()
        if top_k is not None:
            params["top_k"] = top_k
        if min_score is not None:
            params["min_score"] = min_score

        response, generated_id = self._request(
            "POST",
            "/api/v1/questionnaires/populate",
            include_session=True,
            params=params,
            files={"file": (filename, content, XLSX_MEDIA_TYPE)},
        )
        request_id = _extract_request_id(response, None, generated_id)
        output_filename = _sanitize_download_filename(
            response.headers.get("Content-Disposition"),
            fallback="questionnaire_populated.xlsx",
        )
        if not response.content.startswith(b"PK\x03\x04"):
            raise BackendAPIError(
                "Backend did not return a valid XLSX workbook.",
                kind="bad_response",
                status_code=response.status_code,
                request_id=request_id,
            )
        return APIResponse(
            data=response.content,
            status_code=response.status_code,
            request_id=request_id,
            filename=output_filename,
        )

    def generate_answer(
        self,
        question_text: str,
        *,
        question_id: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> APIResponse[dict[str, Any]]:
        """Generate a single evidence-grounded answer via POST /api/v1/answers/generate.

        Never retries automatically.
        """
        payload: dict[str, Any] = {"question_text": question_text}
        if question_id and question_id.strip():
            payload["question_id"] = question_id.strip()
        if top_k is not None:
            payload["top_k"] = top_k
        if min_score is not None:
            payload["min_score"] = min_score
        if document_ids:
            cleaned_ids = [doc_id.strip() for doc_id in document_ids if doc_id.strip()]
            if cleaned_ids:
                payload["document_ids"] = cleaned_ids

        return self._request_json(
            "POST",
            "/api/v1/answers/generate",
            include_session=True,
            json=payload,
        )
