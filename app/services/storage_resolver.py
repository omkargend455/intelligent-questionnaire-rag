"""Centralized session-aware FAISS storage resolution and read-only status inspection."""

from dataclasses import dataclass
from pathlib import Path

from app.core.config import settings
from app.services.session_manager import session_manager
from app.services.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FaissVectorStore,
    VectorStoreError,
    acquire_dir_lock,
)


class EmptyKnowledgeBaseError(Exception):
    """Raised when the target FAISS knowledge base has no indexed documents/vectors."""


class CorruptedKnowledgeBaseError(Exception):
    """Raised when an existing FAISS knowledge base cannot be read or validated."""


@dataclass(frozen=True)
class StorageTarget:
    """Resolved server-controlled FAISS storage directory and optional session limits."""

    store_dir: Path
    session_id: str | None = None
    max_documents: int | None = None
    max_vectors: int | None = None


def resolve_storage_target(
    session_id: str | None = None,
    session_token: str | None = None,
    *,
    touch: bool = True,
) -> StorageTarget:
    """Resolve the active FAISS directory without ever falling back to shared storage in sessions.

    - ``SESSION_MODE_ENABLED=False``: returns the configured shared ``VECTOR_STORE_DIR``.
    - ``SESSION_MODE_ENABLED=True``: authenticates credentials and returns the session's
      dedicated directory along with its configured per-session limits.
    """
    if not settings.SESSION_MODE_ENABLED:
        return StorageTarget(store_dir=Path(settings.VECTOR_STORE_DIR))

    info = session_manager.authenticate(
        session_id=session_id,
        session_token=session_token,
        touch=touch,
    )
    session_dir = session_manager.resolve_session_dir(info.session_id)
    return StorageTarget(
        store_dir=session_dir,
        session_id=info.session_id,
        max_documents=info.max_documents,
        max_vectors=info.max_vectors,
    )


def load_vector_store_for_target(target: StorageTarget) -> FaissVectorStore:
    """Load an existing FAISS store under its directory lock, distinguishing empty vs corrupt."""
    with acquire_dir_lock(target.store_dir):
        index_exists = (target.store_dir / INDEX_FILENAME).exists()
        metadata_exists = (target.store_dir / METADATA_FILENAME).exists()
        if not index_exists and not metadata_exists:
            if target.session_id is not None:
                raise EmptyKnowledgeBaseError(
                    "Session knowledge base is empty. Upload and index PDF documents first."
                )
            raise EmptyKnowledgeBaseError(
                "Vector store is not initialized or could not be loaded. "
                "Index PDF documents before generating answers."
            )
        try:
            store = FaissVectorStore.load(target.store_dir)
        except VectorStoreError as exc:
            if target.session_id is not None:
                raise CorruptedKnowledgeBaseError(
                    "Session knowledge base is corrupted or unreadable."
                ) from exc
            raise CorruptedKnowledgeBaseError(
                "Vector store is not initialized or could not be loaded. "
                "Index PDF documents before generating answers."
            ) from exc

        if store.total_vectors == 0:
            if target.session_id is not None:
                raise EmptyKnowledgeBaseError(
                    "Session knowledge base is empty. Upload and index PDF documents first."
                )
            raise EmptyKnowledgeBaseError(
                "Vector store is not initialized or could not be loaded. "
                "Index PDF documents before generating answers."
            )
        return store


def inspect_knowledge_base_status(store_dir: Path) -> tuple[bool, int, int]:
    """Inspect a FAISS directory under its directory lock.

    Returns ``(initialized, document_count, vector_count)``.
    """
    with acquire_dir_lock(store_dir):
        if not store_dir.exists():
            raise FileNotFoundError("Session storage directory no longer exists.")
        index_exists = (store_dir / INDEX_FILENAME).exists()
        metadata_exists = (store_dir / METADATA_FILENAME).exists()
        if not index_exists and not metadata_exists:
            return False, 0, 0
        store = FaissVectorStore.load(store_dir)
        return True, len(store.indexed_document_ids), store.total_vectors
