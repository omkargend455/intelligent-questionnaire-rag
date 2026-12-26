"""Service for validating, parsing, and extracting page-by-page text from PDF documents."""

import hashlib
import logging

import pymupdf
from fastapi import HTTPException, status

from app.core.config import settings
from app.schemas.document import (
    DocumentMetadata,
    ExtractedPage,
    ParsedDocument,
)
from app.services.file_validation import sanitize_filename

logger = logging.getLogger("app.services.pdf_parser")

# Suppress MuPDF's raw C-level stderr/stdout messages, which bypass Python logging
# and can emit untrusted PDF object fragments on malformed uploads.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

PDF_MAGIC_HEADER = b"%PDF-"


def _build_document_id(file_bytes: bytes, filename: str) -> str:
    """Generate a deterministic, stable document identifier from content and filename."""
    digest = hashlib.sha256(file_bytes + filename.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def parse_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_pages: int | None = None,
) -> ParsedDocument:
    """Parse a PDF document in memory and extract text page by page."""
    safe_filename = sanitize_filename(filename, fallback="document.pdf")
    page_limit = max_pages if max_pages is not None else settings.MAX_PDF_PAGES

    if not file_bytes.lstrip().startswith(PDF_MAGIC_HEADER):
        logger.warning("Rejected uploaded PDF: missing PDF magic header.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File '{safe_filename}' is not a valid PDF document.",
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to open uploaded PDF (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unable to open PDF '{safe_filename}'. The file may be malformed or corrupted."
            ),
        ) from exc

    try:
        if doc.needs_pass:
            logger.warning("Rejected password-protected PDF upload.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"PDF '{safe_filename}' is password-protected or encrypted. "
                    "Please upload an unencrypted PDF."
                ),
            )

        total_pages = doc.page_count
        if total_pages == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"PDF '{safe_filename}' contains no pages.",
            )

        if total_pages > page_limit:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"PDF '{safe_filename}' has {total_pages} pages, exceeding the "
                    f"maximum allowed limit of {page_limit} pages."
                ),
            )

        pages: list[ExtractedPage] = []
        pages_with_text = 0

        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            extracted_text = page.get_text("text").strip()
            if extracted_text:
                pages_with_text += 1
            pages.append(
                ExtractedPage(
                    page_number=page_index + 1,
                    text=extracted_text,
                )
            )

        requires_ocr = pages_with_text == 0
        doc_status = "ocr_required" if requires_ocr else "processed"
        document_id = _build_document_id(file_bytes, safe_filename)

        logger.info(
            "Processed PDF (id=%s, pages=%d, pages_with_text=%d, requires_ocr=%s)",
            document_id,
            total_pages,
            pages_with_text,
            requires_ocr,
        )

        return ParsedDocument(
            metadata=DocumentMetadata(
                document_id=document_id,
                filename=safe_filename,
                total_pages=total_pages,
                pages_with_text=pages_with_text,
                requires_ocr=requires_ocr,
                status=doc_status,
            ),
            pages=pages,
        )
    finally:
        doc.close()
