"""API routes for PDF document upload, text extraction, and automatic FAISS indexing."""

import logging
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.core.rate_limit import require_rate_limit, run_with_concurrency_guard
from app.core.security import require_indexing_allowed
from app.schemas.document import DocumentUploadResponse, ParsedDocument
from app.schemas.retrieval import IndexSummary
from app.services.embeddings import EmbeddingGenerationError, HuggingFaceEmbeddingProvider
from app.services.file_validation import read_and_validate_upload, sanitize_filename
from app.services.pdf_parser import parse_pdf_bytes
from app.services.retriever import SemanticRetriever
from app.services.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FaissVectorStore,
    VectorStoreError,
    get_dir_lock,
)

logger = logging.getLogger("app.api.routes.documents")

router = APIRouter(prefix="/documents", tags=["Documents"])


def get_document_indexer() -> SemanticRetriever:
    """Construct a SemanticRetriever; the store itself is loaded under the directory lock."""
    return SemanticRetriever(embedding_provider=HuggingFaceEmbeddingProvider())


def _index_under_dir_lock(
    retriever: SemanticRetriever,
    parsed_documents: list[ParsedDocument],
    store_dir: Path,
) -> IndexSummary:
    """Serialize the full FAISS load -> chunk -> embed -> add -> save cycle per directory."""
    # ponytail: process-local RLock serializes threads in one Uvicorn worker (--workers 1);
    # multi-worker or multi-host deployments require an external lock or managed vector store.
    with get_dir_lock(store_dir):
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

        return retriever.index_documents(
            documents=parsed_documents,
            persist=True,
            persist_dir=store_dir,
        )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(require_indexing_allowed),
        Depends(require_rate_limit("documents_upload", "RATE_LIMIT_UPLOAD_PER_MINUTE")),
    ],
    summary="Upload, extract, and automatically index PDF documents",
    description=(
        "Accepts one or more PDF files via multipart/form-data, validates format, size, "
        "and page count limits, extracts text page by page, and automatically chunks, "
        "embeds, and persists them into the local FAISS vector store without duplicates."
    ),
)
async def upload_documents(
    retriever: Annotated[SemanticRetriever, Depends(get_document_indexer)],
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

    parsed_documents: list[ParsedDocument] = []
    for upload in files:
        file_bytes = await read_and_validate_upload(
            file=upload,
            max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
            allowed_extension=".pdf",
            file_label="PDF documents",
        )
        safe_name = sanitize_filename(upload.filename, fallback="document.pdf")
        parsed_doc = await anyio.to_thread.run_sync(
            lambda data=file_bytes, name=safe_name: parse_pdf_bytes(
                file_bytes=data,
                filename=name,
                max_pages=settings.MAX_PDF_PAGES,
            )
        )
        parsed_documents.append(parsed_doc)

    store_dir = Path(settings.VECTOR_STORE_DIR)
    try:
        summary = await run_with_concurrency_guard(
            _index_under_dir_lock,
            retriever,
            parsed_documents,
            store_dir,
        )
    except (EmbeddingGenerationError, VectorStoreError) as exc:
        logger.error("Automatic PDF indexing failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document indexing failed; existing vector store was not modified.",
        ) from exc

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
