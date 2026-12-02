"""Service for splitting extracted PDF page text using LangChain RecursiveCharacterTextSplitter."""

import logging
from collections.abc import Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.schemas.chunking import ChunkMetadata, TextChunk
from app.schemas.document import ParsedDocument

logger = logging.getLogger("app.services.text_chunker")


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunking parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly smaller than "
            f"chunk_size ({chunk_size})."
        )


def _create_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Instantiate a configured LangChain RecursiveCharacterTextSplitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
        strip_whitespace=True,
    )


def chunk_document(
    document: ParsedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split a ParsedDocument's pages into overlapping TextChunks preserving page provenance."""
    resolved_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP
    _validate_chunk_params(resolved_size, resolved_overlap)

    splitter = _create_splitter(resolved_size, resolved_overlap)
    doc_meta = document.metadata
    chunks: list[TextChunk] = []
    doc_chunk_index = 0

    for page in document.pages:
        cleaned_page = page.text.strip()
        if not cleaned_page:
            continue

        split_docs = splitter.create_documents([cleaned_page])
        page_chunk_idx = 0

        for split_doc in split_docs:
            chunk_text = split_doc.page_content.strip()
            if not chunk_text:
                continue

            raw_start = split_doc.metadata.get("start_index", 0)
            start_char = max(0, int(raw_start)) if isinstance(raw_start, int) else 0
            end_char = start_char + len(chunk_text)

            chunk_id = f"{doc_meta.document_id}_p{page.page_number}_c{page_chunk_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=doc_meta.document_id,
                    filename=doc_meta.filename,
                    page_number=page.page_number,
                    chunk_index=doc_chunk_index,
                    text=chunk_text,
                    metadata=ChunkMetadata(
                        start_char=start_char,
                        end_char=end_char,
                        char_count=len(chunk_text),
                        page_chunk_index=page_chunk_idx,
                    ),
                )
            )
            page_chunk_idx += 1
            doc_chunk_index += 1

    logger.info(
        "Chunked document '%s' (id=%s, pages=%d) into %d chunks.",
        doc_meta.filename,
        doc_meta.document_id,
        doc_meta.total_pages,
        len(chunks),
    )
    return chunks


def chunk_documents(
    documents: Sequence[ParsedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split multiple ParsedDocuments into a flat list of TextChunks."""
    all_chunks: list[TextChunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                document=doc,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
