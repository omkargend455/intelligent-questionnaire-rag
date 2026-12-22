"""Local FAISS vector store with metadata persistence and duplicate prevention."""

import json
import logging
import os
import shutil
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.config import settings
from app.schemas.chunking import TextChunk
from app.schemas.retrieval import IndexSummary, RetrievedChunk, SourceCitation

logger = logging.getLogger("app.services.vector_store")

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"

@dataclass
class _DirLockEntry:
    lock: threading.RLock
    refs: int = 0


_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[Path, _DirLockEntry] = {}


@contextmanager
def acquire_dir_lock(directory: Path) -> Iterator[threading.RLock]:
    """Acquire a ref-counted per-directory lock and reclaim unused entries safely."""
    resolved = directory.resolve()
    with _DIR_LOCKS_GUARD:
        entry = _DIR_LOCKS.get(resolved)
        if entry is None:
            entry = _DirLockEntry(lock=threading.RLock())
            _DIR_LOCKS[resolved] = entry
        entry.refs += 1

    entry.lock.acquire()
    try:
        yield entry.lock
    finally:
        entry.lock.release()
        with _DIR_LOCKS_GUARD:
            entry.refs -= 1
            if entry.refs <= 0 and _DIR_LOCKS.get(resolved) is entry:
                del _DIR_LOCKS[resolved]


def dir_lock_registry_size() -> int:
    """Return current number of tracked directory lock entries (for leak tests)."""
    with _DIR_LOCKS_GUARD:
        return len(_DIR_LOCKS)


class VectorStoreError(Exception):
    """Raised when vector store indexing, persistence, loading, or search fails."""


def _normalize_vectors(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert vectors to float32 numpy array and L2-normalize for cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise VectorStoreError("Vectors must be a non-empty 2D numeric array.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise VectorStoreError("Zero-norm vectors cannot be normalized for cosine similarity.")

    return arr / norms


class FaissVectorStore:
    """FAISS IndexFlatIP wrapper storing PDF chunk embeddings and citation metadata."""

    def __init__(
        self, index: faiss.Index | None = None, records: list[dict[str, Any]] | None = None
    ):
        self._lock = threading.RLock()
        self._index: faiss.Index | None = index
        self._records: list[dict[str, Any]] = list(records) if records else []
        self._dimensions: int = int(index.d) if index is not None else 0
        self._indexed_chunk_ids: set[str] = {rec["chunk_id"] for rec in self._records}

    @property
    def total_vectors(self) -> int:
        """Return total number of vectors stored in the FAISS index."""
        return len(self._records)

    @property
    def dimensions(self) -> int:
        """Return embedding vector dimensionality, or 0 if uninitialized."""
        return self._dimensions

    @property
    def indexed_document_ids(self) -> set[str]:
        """Return the set of distinct document IDs currently indexed."""
        return {rec["document_id"] for rec in self._records}

    def has_chunk(self, chunk_id: str) -> bool:
        """Return True if a chunk_id is already present in the index."""
        return chunk_id in self._indexed_chunk_ids

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> IndexSummary:
        """Add text chunks and their embedding vectors, skipping duplicate chunk_ids."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk and embedding count mismatch: {len(chunks)} chunks vs "
                f"{len(embeddings)} embeddings."
            )

        with self._lock:
            new_records: list[dict[str, Any]] = []
            new_vectors: list[Sequence[float]] = []
            seen_in_batch: set[str] = set()
            skipped_duplicates = 0

            for chunk, vector in zip(chunks, embeddings, strict=True):
                if chunk.chunk_id in self._indexed_chunk_ids or chunk.chunk_id in seen_in_batch:
                    skipped_duplicates += 1
                    continue

                seen_in_batch.add(chunk.chunk_id)
                new_vectors.append(vector)
                new_records.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "chunk_text": chunk.text,
                    }
                )

            if not new_vectors:
                return IndexSummary(
                    total_vectors=self.total_vectors,
                    indexed_documents=len(self.indexed_document_ids),
                    dimensions=self._dimensions,
                    added_chunks=0,
                    skipped_duplicates=skipped_duplicates,
                )

            normalized = _normalize_vectors(new_vectors)
            dims = int(normalized.shape[1])

            if self._index is None:
                self._index = faiss.IndexFlatIP(dims)
                self._dimensions = dims
            elif dims != self._dimensions:
                raise VectorStoreError(
                    f"Embedding dimension mismatch: index expects {self._dimensions}, got {dims}."
                )

            self._index.add(normalized)
            self._records.extend(new_records)
            self._indexed_chunk_ids.update(seen_in_batch)

            logger.info(
                "Added %d vectors to FAISS index (skipped_duplicates=%d, total=%d).",
                len(new_records),
                skipped_duplicates,
                self.total_vectors,
            )

            return IndexSummary(
                total_vectors=self.total_vectors,
                indexed_documents=len(self.indexed_document_ids),
                dimensions=self._dimensions,
                added_chunks=len(new_records),
                skipped_duplicates=skipped_duplicates,
            )

    def search_by_vector(
        self,
        query_vector: Sequence[float],
        top_k: int | None = None,
        min_score: float | None = None,
        document_ids: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Search the FAISS index for the top-K most similar chunks."""
        k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        score_threshold = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE

        if k <= 0:
            raise VectorStoreError(f"top_k must be positive, got {k}.")

        with self._lock:
            if self._index is None or self.total_vectors == 0:
                return []

            if len(query_vector) != self._dimensions:
                raise VectorStoreError(
                    f"Query vector dimension mismatch: index expects {self._dimensions}, "
                    f"got {len(query_vector)}."
                )

            normalized_query = _normalize_vectors([query_vector])
            search_k = self.total_vectors if document_ids else min(k, self.total_vectors)

            scores, indices = self._index.search(normalized_query, search_k)
            records_snapshot = list(self._records)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(records_snapshot):
                continue

            similarity = float(score)
            if similarity < score_threshold:
                continue

            rec = records_snapshot[idx]
            if document_ids is not None and rec["document_id"] not in document_ids:
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    document_id=rec["document_id"],
                    filename=rec["filename"],
                    page_number=rec["page_number"],
                    chunk_index=rec["chunk_index"],
                    chunk_text=rec["chunk_text"],
                    similarity_score=round(similarity, 6),
                    citation=SourceCitation(
                        document_id=rec["document_id"],
                        filename=rec["filename"],
                        page_number=rec["page_number"],
                        chunk_id=rec["chunk_id"],
                        chunk_index=rec["chunk_index"],
                    ),
                )
            )
            if len(results) >= k:
                break

        return results

    def save(
        self,
        directory: str | Path | None = None,
        *,
        max_dir_bytes: int | None = None,
        min_free_disk_bytes: int | None = None,
        pre_commit_check: Callable[[], None] | None = None,
    ) -> Path:
        """Persist the FAISS index and JSON metadata consistently with rollback on failure."""
        target_dir = Path(directory) if directory is not None else Path(settings.VECTOR_STORE_DIR)

        with self._lock, acquire_dir_lock(target_dir):
            if self._index is None or self.total_vectors == 0:
                raise VectorStoreError("Cannot persist an empty FAISS vector store.")

            target_dir.mkdir(parents=True, exist_ok=True)
            index_path = target_dir / INDEX_FILENAME
            metadata_path = target_dir / METADATA_FILENAME
            tmp_index_path = target_dir / f"{INDEX_FILENAME}.tmp"
            tmp_metadata_path = target_dir / f"{METADATA_FILENAME}.tmp"
            backup_index_path = target_dir / f"{INDEX_FILENAME}.bak"

            payload = {
                "dimensions": self._dimensions,
                "total_vectors": self.total_vectors,
                "records": list(self._records),
            }

            index_replaced = False
            had_existing_index = index_path.exists()
            try:
                faiss.write_index(self._index, str(tmp_index_path))
                tmp_metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                if had_existing_index:
                    shutil.copy2(index_path, backup_index_path)

                if max_dir_bytes is not None:
                    staged_total = 0
                    with os.scandir(target_dir) as entries:
                        for entry in entries:
                            if entry.is_file(follow_symlinks=False):
                                staged_total += entry.stat(follow_symlinks=False).st_size
                    if staged_total > max_dir_bytes:
                        raise VectorStoreError(
                            f"Staged persistence size ({staged_total} bytes) exceeds "
                            f"limit ({max_dir_bytes} bytes)."
                        )

                if min_free_disk_bytes is not None:
                    free_bytes = shutil.disk_usage(target_dir).free
                    if free_bytes < min_free_disk_bytes:
                        raise VectorStoreError(
                            "Insufficient free disk space remaining to commit vector store."
                        )

                if pre_commit_check is not None:
                    pre_commit_check()

                os.replace(tmp_index_path, index_path)
                index_replaced = True
                os.replace(tmp_metadata_path, metadata_path)
            except Exception as exc:
                if index_replaced and had_existing_index and backup_index_path.exists():
                    try:
                        os.replace(backup_index_path, index_path)
                    except OSError:
                        logger.error("Failed to restore index backup in '%s'.", target_dir)
                raise VectorStoreError(
                    f"Failed to persist FAISS vector store to '{target_dir}': {type(exc).__name__}"
                ) from exc
            finally:
                for tmp_file in (tmp_index_path, tmp_metadata_path, backup_index_path):
                    if tmp_file.exists():
                        tmp_file.unlink(missing_ok=True)

            logger.info(
                "Persisted FAISS index (%d vectors) to '%s'.",
                self.total_vectors,
                target_dir,
            )
            return target_dir

    @classmethod
    def load(cls, directory: str | Path | None = None) -> "FaissVectorStore":
        """Load and validate a persisted FAISS index and JSON metadata from disk."""
        target_dir = Path(directory) if directory is not None else Path(settings.VECTOR_STORE_DIR)
        index_path = target_dir / INDEX_FILENAME
        metadata_path = target_dir / METADATA_FILENAME

        if not index_path.exists() or not metadata_path.exists():
            raise VectorStoreError(f"FAISS vector store files not found in '{target_dir}'.")

        try:
            index = faiss.read_index(str(index_path))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to load FAISS vector store from '{target_dir}': {type(exc).__name__}"
            ) from exc

        if not isinstance(metadata, dict):
            raise VectorStoreError("Corrupted FAISS vector store: metadata must be a JSON object.")

        records = metadata.get("records")
        if not isinstance(records, list) or len(records) != index.ntotal:
            raise VectorStoreError(
                "Corrupted FAISS vector store: metadata record count does not match index size."
            )

        declared_dims = metadata.get("dimensions")
        if declared_dims is not None and declared_dims != index.d:
            raise VectorStoreError(
                "Corrupted FAISS vector store: metadata dimensions do not match index dimensions."
            )

        declared_total = metadata.get("total_vectors")
        if declared_total is not None and declared_total != index.ntotal:
            raise VectorStoreError(
                "Corrupted FAISS vector store: metadata total_vectors does not match index size."
            )

        seen_ids: set[str] = set()
        for rec in records:
            cid = rec.get("chunk_id") if isinstance(rec, dict) else None
            if not isinstance(cid, str) or not cid or cid in seen_ids:
                raise VectorStoreError(
                    "Corrupted FAISS vector store: invalid or duplicate chunk_id in metadata."
                )
            seen_ids.add(cid)

        logger.info(
            "Loaded FAISS index (%d vectors) from '%s'.",
            index.ntotal,
            target_dir,
        )
        return cls(index=index, records=records)
