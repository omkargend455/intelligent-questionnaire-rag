"""API routes for PDF document upload and page-level text extraction."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas.document import DocumentUploadResponse, ParsedDocument
from app.services.file_validation import read_and_validate_upload, sanitize_filename
from app.services.pdf_parser import parse_pdf_bytes

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and extract text from PDF documents",
    description=(
        "Accepts one or more PDF files via multipart/form-data, validates format, size, "
        "and page count limits, and extracts text page by page while preserving original "
        "page numbers and metadata."
    ),
)
async def upload_documents(
    files: list[UploadFile] = File(  # noqa: B008
        ...,
        description="One or more PDF documents (.pdf)",
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    ),
) -> DocumentUploadResponse:
    """Handle single or multi-PDF upload, validation, and page-level text extraction."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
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
        parsed_doc = parse_pdf_bytes(
            file_bytes=file_bytes,
            filename=safe_name,
            max_pages=settings.MAX_PDF_PAGES,
        )
        parsed_documents.append(parsed_doc)

    return DocumentUploadResponse(
        total_documents=len(parsed_documents),
        documents=parsed_documents,
    )
