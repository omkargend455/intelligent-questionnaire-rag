"""API security helpers: constant-time API-key and session authentication."""

import secrets
from dataclasses import dataclass

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings
from app.schemas.session import SessionInfoResponse
from app.services.session_manager import SessionAuthError, session_manager

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
admin_api_key_header = APIKeyHeader(name="X-Admin-API-Key", auto_error=False)
session_id_header = APIKeyHeader(name="X-Session-ID", auto_error=False)
session_token_header = APIKeyHeader(name="X-Session-Token", auto_error=False)


@dataclass(frozen=True)
class AuthenticatedSession:
    """Verified session context attached to authenticated session routes."""

    session_id: str
    info: SessionInfoResponse


async def verify_api_key(
    provided_key: str | None = Security(api_key_header),
) -> None:
    """Enforce constant-time X-API-Key authentication when API_AUTH_ENABLED is True."""
    if not settings.API_AUTH_ENABLED:
        return

    configured_key = settings.API_KEY
    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is enabled but server API key is not configured.",
        )

    if not provided_key or not secrets.compare_digest(provided_key, configured_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


async def require_indexing_allowed(
    provided_admin_key: str | None = Security(admin_api_key_header),
) -> None:
    """Block public document uploads/indexing in demo mode unless a valid admin key is supplied."""
    if not settings.DEMO_MODE:
        return

    configured_admin_key = settings.ADMIN_API_KEY
    if not configured_admin_key or not provided_admin_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document upload and indexing are disabled in demo mode.",
        )

    if not secrets.compare_digest(provided_admin_key, configured_admin_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document upload and indexing are disabled in demo mode.",
        )


async def authorize_rag_request(
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
) -> AuthenticatedSession | None:
    """Authorize retrieval/generation routes in either session mode or shared mode.

    - ``SESSION_MODE_ENABLED=True``: requires valid ``X-Session-ID`` and ``X-Session-Token``
      (``ADMIN_API_KEY`` cannot bypass session isolation).
    - ``SESSION_MODE_ENABLED=False``: preserves existing shared-corpus behavior.
    """
    if not settings.SESSION_MODE_ENABLED:
        return None
    return await get_authenticated_session(
        provided_session_id=provided_session_id,
        provided_session_token=provided_session_token,
    )


async def authorize_document_upload(
    provided_admin_key: str | None = Security(admin_api_key_header),
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
) -> AuthenticatedSession | None:
    """Authorize POST /api/v1/documents/upload under either session mode or shared/demo mode.

    - ``SESSION_MODE_ENABLED=True``: requires valid session credentials; ``ADMIN_API_KEY``
      cannot bypass session isolation, and ``DEMO_MODE`` blocks only shared storage.
    - ``SESSION_MODE_ENABLED=False``: preserves existing ``DEMO_MODE`` / ``ADMIN_API_KEY`` rules.
    """
    if settings.SESSION_MODE_ENABLED:
        return await get_authenticated_session(
            provided_session_id=provided_session_id,
            provided_session_token=provided_session_token,
        )

    await require_indexing_allowed(provided_admin_key=provided_admin_key)
    return None


async def require_session_mode_enabled() -> None:
    """Disable session endpoints cleanly when SESSION_MODE_ENABLED is False."""
    if not settings.SESSION_MODE_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session mode is disabled.",
        )


async def get_authenticated_session(
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
) -> AuthenticatedSession:
    """Verify X-Session-ID and X-Session-Token together without leaking existence details."""
    await require_session_mode_enabled()
    try:
        info = session_manager.authenticate(
            session_id=provided_session_id,
            session_token=provided_session_token,
            touch=True,
        )
    except SessionAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc

    return AuthenticatedSession(session_id=info.session_id, info=info)
