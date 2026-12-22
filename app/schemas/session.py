"""Pydantic schemas for temporary isolated session management."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class SessionInfoResponse(BaseModel):
    """Public metadata for an authenticated session (never includes session token)."""

    session_id: str = Field(..., description="Opaque server-generated session identifier")
    created_at: datetime = Field(..., description="UTC timestamp when the session was created")
    last_activity_at: datetime = Field(..., description="UTC timestamp of last session activity")
    idle_expires_at: datetime = Field(..., description="UTC timestamp of idle expiry")
    max_expires_at: datetime = Field(..., description="UTC timestamp of absolute lifetime expiry")
    expires_at: datetime = Field(
        ..., description="Effective UTC expiry (earlier of idle and max lifetime)"
    )
    active_operations: int = Field(default=0, ge=0, description="Active operation leases")
    knowledge_base_initialized: bool = Field(
        default=False,
        description="Whether this session has an initialized FAISS index on disk",
    )
    document_count: int = Field(default=0, ge=0, description="Documents tracked in this session")
    vector_count: int = Field(default=0, ge=0, description="Vectors tracked in this session")
    max_documents: int = Field(..., ge=1, description="Configured max documents per session")
    max_vectors: int = Field(..., ge=1, description="Configured max vectors per session")
    max_concurrent_ops: int = Field(
        ..., ge=1, description="Configured max concurrent operations per session"
    )


class SessionCreateResponse(SessionInfoResponse):
    """Response returned once upon session creation, including the plaintext token."""

    session_token: str = Field(
        ...,
        description="High-entropy secret session token (returned only at creation)",
    )


class SessionDeleteResponse(BaseModel):
    """Confirmation returned after session invalidation and storage cleanup."""

    session_id: str = Field(..., description="Identifier of the invalidated session")
    status: Literal["deleted"] = Field(default="deleted", description="Deletion outcome")
