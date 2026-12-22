"""API security helpers: constant-time API-key authentication."""

import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
admin_api_key_header = APIKeyHeader(name="X-Admin-API-Key", auto_error=False)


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
