"""API routes for temporary isolated anonymous session management."""

from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, Security, status

from app.core.rate_limit import require_rate_limit
from app.core.security import (
    AuthenticatedSession,
    get_authenticated_session,
    require_session_mode_enabled,
    session_id_header,
    session_token_header,
)
from app.schemas.session import (
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionInfoResponse,
)
from app.services.session_manager import (
    SessionAuthError,
    SessionBusyError,
    SessionCapacityError,
    SessionStorageError,
    SessionStorageLimitError,
    session_manager,
)
from app.services.storage_resolver import inspect_knowledge_base_status
from app.services.vector_store import VectorStoreError

router = APIRouter(
    prefix="/sessions",
    tags=["Sessions"],
    dependencies=[Depends(require_session_mode_enabled)],
)


@router.post(
    "",
    response_model=SessionCreateResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(require_rate_limit("sessions_create", "RATE_LIMIT_SESSION_CREATE_PER_MINUTE"))
    ],
    summary="Create a new isolated temporary session",
    description=(
        "Creates a temporary session with dedicated server-controlled storage. "
        "The plaintext session token is returned only once in this response."
    ),
)
async def create_session() -> SessionCreateResponse:
    """Create a new temporary session."""
    try:
        return await anyio.to_thread.run_sync(session_manager.create_session)
    except SessionCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "60"},
        ) from exc
    except SessionStorageLimitError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
    except SessionStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.get(
    "/current",
    response_model=SessionInfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect current authenticated session metadata",
    description="Returns metadata for the authenticated session without exposing its secret token.",
)
async def get_current_session(
    auth_session: Annotated[AuthenticatedSession, Depends(get_authenticated_session)],
    provided_session_token: str | None = Security(session_token_header),
) -> SessionInfoResponse:
    """Return metadata and isolated KB counts for the currently authenticated session."""
    try:
        session_dir = session_manager.resolve_session_dir(auth_session.session_id)
        initialized, doc_count, vec_count = await anyio.to_thread.run_sync(
            inspect_knowledge_base_status,
            session_dir,
        )
        # Re-verify session survived concurrent deletion/expiry before returning status.
        latest_info = session_manager.authenticate(
            auth_session.session_id,
            provided_session_token or "",
            touch=False,
        )
    except (FileNotFoundError, SessionAuthError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc
    except (SessionStorageError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Session knowledge base status could not be loaded.",
        ) from exc

    session_manager.update_counts(auth_session.session_id, doc_count, vec_count)
    return latest_info.model_copy(
        update={
            "knowledge_base_initialized": initialized,
            "document_count": doc_count,
            "vector_count": vec_count,
        }
    )


@router.delete(
    "/current",
    response_model=SessionDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Invalidate and clean up current session",
    description=(
        "Invalidates the authenticated session and deletes its dedicated storage directory "
        "when no operation lease is active."
    ),
)
async def delete_current_session(
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
) -> SessionDeleteResponse:
    """Invalidate and clean up the authenticated session safely."""
    try:
        await anyio.to_thread.run_sync(
            session_manager.delete_session,
            provided_session_id or "",
            provided_session_token or "",
        )
    except SessionAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc
    except SessionBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except SessionStorageLimitError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
    except SessionStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return SessionDeleteResponse(session_id=provided_session_id or "", status="deleted")
