"""API routes for PDF document upload, text extraction, and automatic FAISS indexing."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Security, UploadFile, status

from app.core.config import settings
from app.core.rate_limit import require_rate_limit, run_with_concurrency_guard
from app.core.security import (
    AuthenticatedSession,
    authorize_document_upload,
    session_id_header,
    session_token_header,
)
from app.schemas.document import DocumentUploadResponse, ParsedDocument
from app.schemas.retrieval import IndexSummary
from app.services.embeddings import EmbeddingGenerationError, HuggingFaceEmbeddingProvider
from app.services.file_validation import read_and_validate_upload, sanitize_filename
from app.services.pdf_parser import parse_pdf_bytes
from app.services.retriever import SemanticRetriever
from app.services.session_manager import (
    SessionAuthError,
    SessionBusyError,
    SessionStorageError,
    SessionStorageLimitError,
    measure_dir_bytes,
    session_manager,
)
from app.services.storage_resolver import StorageTarget, resolve_storage_target
from app.services.text_chunker import chunk_documents
from app.services.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FaissVectorStore,
    VectorStoreError,
    acquire_dir_lock,
)

logger = logging.getLogger("app.api.routes.documents")

router = APIRouter(prefix="/documents", tags=["Documents"])


def get_document_indexer() -> SemanticRetriever:
    """Construct a SemanticRetriever; the store itself is loaded under the directory lock."""
    return SemanticRetriever(embedding_provider=HuggingFaceEmbeddingProvider())


def _parse_and_index_under_lock(
    retriever: SemanticRetriever,
    raw_uploads: list[tuple[bytes, str]],
    target: StorageTarget,
) -> tuple[list[ParsedDocument], IndexSummary]:
    """Parse PDFs and serialize load -> limit check -> embed -> add -> save under dir lock."""
    parsed_documents = [
        parse_pdf_bytes(
            file_bytes=data,
            filename=name,
            max_pages=settings.MAX_PDF_PAGES,
        )
        for data, name in raw_uploads
    ]

    store_dir = target.store_dir
    # ponytail: process-local RLock serializes threads in one Uvicorn worker (--workers 1);
    # multi-worker or multi-host deployments require an external lock or managed vector store.
    with acquire_dir_lock(store_dir):
        index_exists = (store_dir / INDEX_FILENAME).exists()
        metadata_exists = (store_dir / METADATA_FILENAME).exists()

        if index_exists or metadata_exists:
            try:
                retriever.vector_store = FaissVectorStore.load(store_dir)
            except VectorStoreError as exc:
                logger.error("Failed to load existing FAISS vector store for indexing.")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=(
                        "Existing vector store could not be loaded; aborting to prevent data loss."
                    ),
                ) from exc
        else:
            retriever.vector_store = FaissVectorStore()

        chunks = chunk_documents(parsed_documents)
        # Check projected per-session document/vector limits BEFORE embedding.
        # Duplicate chunks already present in the index do not count toward limits.
        new_chunk_ids: set[str] = set()
        new_doc_ids: set[str] = set()
        projected_text_bytes = 0
        for chunk in chunks:
            if not retriever.vector_store.has_chunk(chunk.chunk_id):
                if chunk.chunk_id not in new_chunk_ids:
                    new_chunk_ids.add(chunk.chunk_id)
                    new_doc_ids.add(chunk.document_id)
                    projected_text_bytes += len(chunk.text.encode("utf-8"))

        reserved_bytes = 0
        if new_chunk_ids and target.session_id is not None:
            if target.max_documents is not None:
                projected_docs = len(retriever.vector_store.indexed_document_ids | new_doc_ids)
                if projected_docs > target.max_documents:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Upload would exceed session document limit "
                            f"({projected_docs} > {target.max_documents})."
                        ),
                    )
            if target.max_vectors is not None:
                projected_vectors = retriever.vector_store.total_vectors + len(new_chunk_ids)
                if projected_vectors > target.max_vectors:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Upload would exceed session vector limit "
                            f"({projected_vectors} > {target.max_vectors})."
                        ),
                    )

            # Conservative estimate including float32 vector + JSON overhead + staging copy.
            projected_bytes = (len(new_chunk_ids) * 4096) + (projected_text_bytes * 2)
            current_session_bytes = measure_dir_bytes(store_dir)
            try:
                reserved_bytes = session_manager.reserve_storage(
                    target.session_id,
                    projected_bytes,
                    current_session_bytes=current_session_bytes,
                )
            except SessionStorageLimitError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        try:
            summary = retriever.index_chunks(
                chunks=chunks,
                persist=True,
                persist_dir=store_dir,
                max_dir_bytes=(
                    settings.MAX_SESSION_STORAGE_BYTES if target.session_id is not None else None
                ),
                min_free_disk_bytes=(
                    settings.MIN_FREE_DISK_BYTES if target.session_id is not None else None
                ),
                pre_commit_check=(
                    session_manager.verify_total_storage_within_limit
                    if target.session_id is not None
                    else None
                ),
            )
            if target.session_id is not None:
                session_manager.update_counts(
                    target.session_id,
                    summary.indexed_documents,
                    summary.total_vectors,
                )
            return parsed_documents, summary
        finally:
            if target.session_id is not None and reserved_bytes > 0:
                session_manager.release_storage_reservation(target.session_id, reserved_bytes)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(authorize_document_upload),
        Depends(require_rate_limit("documents_upload", "RATE_LIMIT_UPLOAD_PER_MINUTE")),
    ],
    summary="Upload, extract, and automatically index PDF documents",
    description=(
        "Accepts one or more PDF files via multipart/form-data, validates format, size, "
        "and page count limits, extracts text page by page, and automatically chunks, "
        "embeds, and persists them into either the authenticated session's isolated FAISS "
        "store (when SESSION_MODE_ENABLED=true) or the shared local store without duplicates."
    ),
)
async def upload_documents(
    retriever: Annotated[SemanticRetriever, Depends(get_document_indexer)],
    auth_session: Annotated[AuthenticatedSession | None, Depends(authorize_document_upload)],
    provided_session_id: str | None = Security(session_id_header),
    provided_session_token: str | None = Security(session_token_header),
    files: list[UploadFile] = File(  # noqa: B008
        ...,
        description="One or more PDF documents (.pdf)",
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    ),
) -> DocumentUploadResponse:
    """Handle single/multi-PDF upload, page-level extraction, and automatic FAISS indexing."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )
    if len(files) > settings.MAX_UPLOAD_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many files uploaded ({len(files)}). Maximum allowed per request is "
                f"{settings.MAX_UPLOAD_FILES_PER_REQUEST}."
            ),
        )

    try:
        target = resolve_storage_target(
            session_id=provided_session_id,
            session_token=provided_session_token,
            touch=auth_session is not None,
        )
    except SessionAuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session credentials.",
            headers={"WWW-Authenticate": "Session"},
        ) from exc
    except SessionStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    raw_uploads: list[tuple[bytes, str]] = []
    for upload in files:
        file_bytes = await read_and_validate_upload(
            file=upload,
            max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
            allowed_extension=".pdf",
            file_label="PDF documents",
        )
        safe_name = sanitize_filename(upload.filename, fallback="document.pdf")
        raw_uploads.append((file_bytes, safe_name))

    on_release = None
    if target.session_id is not None:
        try:
            session_manager.acquire_operation_lease(
                target.session_id,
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
        leased_session_id = target.session_id
        on_release = lambda: session_manager.release_operation_lease(leased_session_id)  # noqa: E731

    try:
        parsed_documents, summary = await run_with_concurrency_guard(
            _parse_and_index_under_lock,
            retriever,
            raw_uploads,
            target,
            on_release=on_release,
        )
    except (EmbeddingGenerationError, VectorStoreError) as exc:
        if isinstance(exc.__cause__, SessionStorageLimitError):
            raise HTTPException(
                status_code=exc.__cause__.status_code,
                detail=str(exc.__cause__),
            ) from exc
        logger.error("Automatic PDF indexing failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document indexing failed; existing vector store was not modified.",
        ) from exc
    except HTTPException:
        raise

    if summary.added_chunks > 0:
        indexing_status = "indexed"
    elif summary.skipped_duplicates > 0:
        indexing_status = "already_indexed"
    else:
        indexing_status = "skipped_no_text"

    logger.info(
        "Completed PDF upload & indexing (docs=%d, status=%s, added=%d, skipped=%d, total=%d).",
        len(parsed_documents),
        indexing_status,
        summary.added_chunks,
        summary.skipped_duplicates,
        summary.total_vectors,
    )

    return DocumentUploadResponse(
        total_documents=len(parsed_documents),
        indexing_status=indexing_status,
        indexed_document_count=summary.indexed_documents,
        indexed_chunk_count=summary.total_vectors,
        added_chunk_count=summary.added_chunks,
        skipped_duplicate_count=summary.skipped_duplicates,
        documents=parsed_documents,
    )
