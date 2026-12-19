"""Shared file upload validation and sanitization utilities."""

import io
import re
import zipfile
from pathlib import PurePosixPath

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\"']+")
_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"


def sanitize_filename(raw_filename: str | None, fallback: str) -> str:
    """Strip directory components, quotes, and control characters from an uploaded filename."""
    if not raw_filename:
        return fallback
    # Normalize Windows backslashes so PurePosixPath strips all path segments on any OS.
    cleaned = PurePosixPath(raw_filename.replace("\\", "/")).name
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned).strip()
    return cleaned or fallback


def _validate_xlsx_zip(data: bytes, filename: str) -> None:
    """Guard uploaded XLSX ZIP containers against malformed archives and ZIP bombs."""
    try:
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as archive:
            infos = archive.infolist()
            if len(infos) > settings.MAX_XLSX_ZIP_ENTRIES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Uploaded workbook '{filename}' exceeds maximum allowed ZIP entries "
                        f"({settings.MAX_XLSX_ZIP_ENTRIES})."
                    ),
                )
            total_uncompressed = 0
            for info in infos:
                total_uncompressed += info.file_size
                if total_uncompressed > settings.MAX_XLSX_UNCOMPRESSED_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Uploaded workbook '{filename}' exceeds maximum allowed "
                            "uncompressed archive size."
                        ),
                    )
                if info.compress_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > settings.MAX_XLSX_COMPRESSION_RATIO:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=(
                                f"Uploaded workbook '{filename}' rejected due to excessive "
                                "compression ratio."
                            ),
                        )
    except HTTPException:
        raise
    except zipfile.BadZipFile as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{filename}' is not a valid XLSX archive.",
        ) from exc


def validate_file_signature(data: bytes, filename: str, allowed_extension: str) -> None:
    """Verify file magic bytes and archive safety for supported upload types."""
    ext = allowed_extension.lower()
    if ext == ".pdf":
        if not data.startswith(_PDF_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is not a valid PDF document.",
            )
    elif ext == ".xlsx":
        if not data.startswith(_ZIP_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unable to open Excel workbook '{filename}': invalid XLSX signature.",
            )
        _validate_xlsx_zip(data, filename)


async def read_and_validate_upload(
    file: UploadFile,
    max_size_bytes: int,
    allowed_extension: str = ".xlsx",
    file_label: str = "Excel workbooks",
) -> bytes:
    """Read an uploaded file in chunks, validating extension, non-emptiness, and size limits."""
    filename = sanitize_filename(file.filename, fallback=f"unknown{allowed_extension}")

    if not filename.lower().endswith(allowed_extension.lower()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file format. Only '{allowed_extension}' {file_label} are supported.",
        )

    contents = bytearray()
    chunk_size = 64 * 1024  # 64 KB chunks
    total_bytes = 0

    while chunk := await file.read(chunk_size):
        total_bytes += len(chunk)
        if total_bytes > max_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Uploaded file '{filename}' exceeds maximum allowed size of "
                    f"{max_size_bytes} bytes ({max_size_bytes // (1024 * 1024)} MB)."
                ),
            )
        contents.extend(chunk)

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{filename}' is empty (0 bytes).",
        )

    raw_bytes = bytes(contents)
    validate_file_signature(raw_bytes, filename, allowed_extension)
    return raw_bytes
