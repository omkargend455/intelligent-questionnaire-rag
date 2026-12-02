"""Shared file upload validation and sanitization utilities."""

from pathlib import PurePosixPath

from fastapi import HTTPException, UploadFile, status


def sanitize_filename(raw_filename: str | None, fallback: str) -> str:
    """Strip any directory components from an uploaded filename."""
    if not raw_filename:
        return fallback
    # Normalize Windows backslashes so PurePosixPath strips all path segments on any OS.
    cleaned = PurePosixPath(raw_filename.replace("\\", "/")).name.strip()
    return cleaned or fallback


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

    return bytes(contents)
