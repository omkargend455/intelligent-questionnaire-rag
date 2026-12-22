"""Thread-safe, in-memory session manager with hashed tokens, leases, quotas, and cleanup.

Limitations:
- Registry state is process-local (requires Uvicorn ``--workers 1``). Multi-worker or
  multi-host deployments require a shared external store (e.g., Redis/database).
- Process restarts drop all active session records; orphaned directories inside
  ``SESSION_STORAGE_DIR`` are cleaned on startup only when this process holds the
  exclusive ``.session_manager.lock`` file.
- Filesystem quotas and reverse-proxy body-size limits are separate operational layers
  and should still be enforced in production alongside in-app reservations.
"""

import hashlib
import logging
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.core.config import settings
from app.schemas.session import SessionCreateResponse, SessionInfoResponse

logger = logging.getLogger("app.services.session_manager")

_SESSION_ID_RE = re.compile(r"^sess_[0-9a-f]{32}$")
_TOKEN_MIN_LEN = 16
_PROCESS_LOCK_FILENAME = ".session_manager.lock"
_MAX_PENDING_CLEANUP = 1000


class SessionError(Exception):
    """Base error for session management failures."""


class SessionAuthError(SessionError):
    """Raised when session credentials are missing, invalid, expired, or deleted."""


class SessionCapacityError(SessionError):
    """Raised when MAX_ACTIVE_SESSIONS has been reached."""


class SessionBusyError(SessionError):
    """Raised when an operation or deletion conflicts with active session leases."""


class SessionStorageError(SessionError):
    """Raised when server-controlled session storage validation or cleanup fails."""


class SessionStorageLimitError(SessionStorageError):
    """Raised when per-session storage, aggregate storage, or free disk limits are exceeded."""

    def __init__(self, message: str, *, status_code: int = 507) -> None:
        super().__init__(message)
        self.status_code = status_code


def _hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of a high-entropy random session token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_session_id_format(session_id: str) -> bool:
    """Strictly validate server-generated session identifier format."""
    return bool(session_id and _SESSION_ID_RE.fullmatch(session_id))


def _default_wall_clock() -> datetime:
    return datetime.now(UTC)


def _default_disk_free_bytes(target_dir: Path) -> int:
    """Return available free bytes for the filesystem containing ``target_dir``."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def measure_dir_bytes(directory: Path) -> int:
    """Safely sum regular-file byte sizes under ``directory`` without following symlinks."""
    if not directory.exists() or directory.is_symlink():
        return 0
    total = 0
    stack: list[Path] = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _try_lock_file_nonblocking(fd: int) -> bool:
    """Acquire a non-blocking exclusive OS lock on ``fd``."""
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_file(fd: int) -> None:
    """Release an OS file lock acquired by ``_try_lock_file_nonblocking``."""
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


@dataclass
class SessionRecord:
    """Internal in-memory session record storing only the hashed auth token."""

    session_id: str
    token_hash: str = field(repr=False)
    created_mono: float
    last_activity_mono: float
    created_at: datetime
    last_activity_at: datetime
    idle_timeout_seconds: int
    max_lifetime_seconds: int
    max_documents: int
    max_vectors: int
    max_concurrent_ops: int
    active_ops: int = 0
    deleting: bool = False
    document_count: int = 0
    vector_count: int = 0

    def idle_expires_mono(self) -> float:
        return self.last_activity_mono + self.idle_timeout_seconds

    def max_expires_mono(self) -> float:
        return self.created_mono + self.max_lifetime_seconds

    def is_expired(self, now_mono: float) -> bool:
        return now_mono >= self.idle_expires_mono() or now_mono >= self.max_expires_mono()

    def to_info(self) -> SessionInfoResponse:
        idle_exp = self.last_activity_at + timedelta(seconds=self.idle_timeout_seconds)
        max_exp = self.created_at + timedelta(seconds=self.max_lifetime_seconds)
        return SessionInfoResponse(
            session_id=self.session_id,
            created_at=self.created_at,
            last_activity_at=self.last_activity_at,
            idle_expires_at=idle_exp,
            max_expires_at=max_exp,
            expires_at=min(idle_exp, max_exp),
            active_operations=self.active_ops,
            document_count=self.document_count,
            vector_count=self.vector_count,
            max_documents=self.max_documents,
            max_vectors=self.max_vectors,
            max_concurrent_ops=self.max_concurrent_ops,
        )


class SessionManager:
    """Manages cryptographically isolated temporary sessions, storage quotas, and cleanup."""

    def __init__(
        self,
        monotonic_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = _default_wall_clock,
        disk_free_bytes_fn: Callable[[Path], int] = _default_disk_free_bytes,
    ) -> None:
        self._mono = monotonic_clock
        self._wall = wall_clock
        self._disk_free = disk_free_bytes_fn
        # ponytail: process-local registry & lock require Uvicorn --workers 1.
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionRecord] = {}
        self._pending_cleanup: set[str] = set()
        self._reserved_bytes: dict[str, int] = {}
        self._total_reserved_bytes: int = 0
        self._process_lock_fd: int | None = None

    def _resolve_base_dir(self) -> Path:
        """Resolve and validate SESSION_STORAGE_DIR so it cannot overlap VECTOR_STORE_DIR."""
        base_dir = Path(settings.SESSION_STORAGE_DIR).resolve()
        shared_store_dir = Path(settings.VECTOR_STORE_DIR).resolve()
        if (
            base_dir == shared_store_dir
            or base_dir.is_relative_to(shared_store_dir)
            or shared_store_dir.is_relative_to(base_dir)
        ):
            raise SessionStorageError(
                "SESSION_STORAGE_DIR must be separate from VECTOR_STORE_DIR."
            )
        return base_dir

    def resolve_session_dir(self, session_id: str) -> Path:
        """Return the safe, resolved storage path for a validated server-generated session ID."""
        if not _validate_session_id_format(session_id):
            raise SessionStorageError("Invalid session identifier format.")

        base_dir = self._resolve_base_dir()
        candidate = (base_dir / session_id).resolve()
        if candidate.parent != base_dir or not candidate.is_relative_to(base_dir):
            raise SessionStorageError("Session storage path escapes allowed base directory.")
        if candidate.is_symlink():
            raise SessionStorageError("Session storage path must not be a symlink.")
        return candidate

    def acquire_process_lock(self) -> bool:
        """Acquire exclusive single-process ownership lock on SESSION_STORAGE_DIR."""
        with self._lock:
            if self._process_lock_fd is not None:
                return True
            base_dir = self._resolve_base_dir()
            try:
                base_dir.mkdir(parents=True, exist_ok=True)
                lock_path = base_dir / _PROCESS_LOCK_FILENAME
                if lock_path.is_symlink():
                    logger.warning("Refusing symlinked session ownership lock file.")
                    return False
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(lock_path), flags, 0o600)
            except OSError as exc:
                logger.warning("Unable to open session ownership lock (%s).", type(exc).__name__)
                return False

            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"1")
            except OSError:
                os.close(fd)
                return False

            if not _try_lock_file_nonblocking(fd):
                os.close(fd)
                logger.warning(
                    "Session storage ownership lock is held by another process; "
                    "skipping destructive orphan cleanup."
                )
                return False

            self._process_lock_fd = fd
            return True

    def release_process_lock(self) -> None:
        """Release the single-process ownership lock file if held."""
        with self._lock:
            fd = self._process_lock_fd
            self._process_lock_fd = None
        if fd is not None:
            _unlock_file(fd)
            try:
                os.close(fd)
            except OSError:
                pass

    def has_process_lock(self) -> bool:
        """Return True if this manager currently owns the exclusive process lock."""
        with self._lock:
            return self._process_lock_fd is not None

    def _enqueue_pending_cleanup(self, session_id: str) -> None:
        """Track a failed deletion for retry while bounding structure size."""
        if not _validate_session_id_format(session_id):
            return
        with self._lock:
            if len(self._pending_cleanup) >= _MAX_PENDING_CLEANUP:
                logger.warning("Pending session cleanup queue reached capacity.")
                return
            self._pending_cleanup.add(session_id)

    def _remove_dir_safely(self, session_id: str) -> None:
        """Remove a session's dedicated directory after strict path and symlink checks."""
        session_dir = self.resolve_session_dir(session_id)
        if not session_dir.exists():
            return
        if session_dir.is_symlink():
            raise SessionStorageError("Refusing to remove symlinked session directory.")
        try:
            shutil.rmtree(session_dir)
        except OSError as exc:
            logger.error(
                "Failed to remove storage directory for session_id=%s (%s).",
                session_id,
                type(exc).__name__,
            )
            raise SessionStorageError("Failed to clean up session storage directory.") from exc

    def retry_pending_cleanup(self) -> list[str]:
        """Retry previously failed session directory deletions safely."""
        with self._lock:
            candidates = list(self._pending_cleanup)

        cleaned: list[str] = []
        for sid in candidates:
            try:
                self._remove_dir_safely(sid)
            except SessionStorageError:
                continue
            with self._lock:
                self._pending_cleanup.discard(sid)
            cleaned.append(sid)
        return cleaned

    def cleanup_orphaned_sessions(self) -> list[str]:
        """Remove orphaned session directories on startup (only if process lock is owned)."""
        with self._lock:
            if self._process_lock_fd is None:
                logger.warning("Skipping orphan cleanup because process lock is not owned.")
                return []
            base_dir = self._resolve_base_dir()
            live_ids = set(self._sessions.keys())

        if not base_dir.exists():
            return []

        removed: list[str] = []
        try:
            with os.scandir(base_dir) as entries:
                names = [
                    entry.name
                    for entry in entries
                    if (
                        not entry.is_symlink()
                        and entry.is_dir(follow_symlinks=False)
                        and _validate_session_id_format(entry.name)
                        and entry.name not in live_ids
                    )
                ]
        except OSError as exc:
            logger.warning("Unable to scan session storage for orphans (%s).", type(exc).__name__)
            return []

        for name in names:
            try:
                self._remove_dir_safely(name)
                removed.append(name)
            except SessionStorageError:
                self._enqueue_pending_cleanup(name)

        if removed:
            logger.info("Cleaned up %d orphaned session directory(ies).", len(removed))
        return removed

    def measure_total_storage_bytes(self) -> int:
        """Measure all bytes inside SESSION_STORAGE_DIR (live, orphaned, and pending cleanup)."""
        base_dir = self._resolve_base_dir()
        return measure_dir_bytes(base_dir)

    def reserve_storage(
        self,
        session_id: str,
        projected_bytes: int,
        *,
        current_session_bytes: int | None = None,
    ) -> int:
        """Atomically reserve projected storage bytes across per-session, total, and free disk."""
        projected = max(0, projected_bytes)
        if projected == 0:
            return 0

        base_dir = self._resolve_base_dir()
        session_dir = self.resolve_session_dir(session_id)
        with self._lock:
            if session_id not in self._sessions or self._sessions[session_id].deleting:
                raise SessionAuthError("Invalid or missing session credentials.")

            free_disk = self._disk_free(base_dir)
            if free_disk - projected < settings.MIN_FREE_DISK_BYTES:
                raise SessionStorageLimitError(
                    "Insufficient free disk space to accept this operation.",
                    status_code=507,
                )

            session_used = (
                current_session_bytes
                if current_session_bytes is not None
                else measure_dir_bytes(session_dir)
            )
            session_reserved = self._reserved_bytes.get(session_id, 0)
            if session_used + session_reserved + projected > settings.MAX_SESSION_STORAGE_BYTES:
                raise SessionStorageLimitError(
                    "Operation would exceed per-session storage limit.",
                    status_code=413,
                )

            total_used = self.measure_total_storage_bytes()
            if (
                total_used + self._total_reserved_bytes + projected
                > settings.MAX_TOTAL_SESSION_STORAGE_BYTES
            ):
                raise SessionStorageLimitError(
                    "Aggregate session storage limit reached. Retry after cleanup.",
                    status_code=507,
                )

            self._reserved_bytes[session_id] = session_reserved + projected
            self._total_reserved_bytes += projected
            return projected

    def release_storage_reservation(self, session_id: str, reserved_bytes: int) -> None:
        """Release a previously acquired storage reservation without leaking keys."""
        if reserved_bytes <= 0:
            return
        with self._lock:
            current = self._reserved_bytes.get(session_id, 0)
            remaining = max(0, current - reserved_bytes)
            if remaining == 0:
                self._reserved_bytes.pop(session_id, None)
            else:
                self._reserved_bytes[session_id] = remaining
            self._total_reserved_bytes = max(0, self._total_reserved_bytes - reserved_bytes)

    def verify_total_storage_within_limit(self) -> None:
        """Reject staged commits if actual on-disk session bytes exceed aggregate cap."""
        with self._lock:
            total_used = self.measure_total_storage_bytes()
            if total_used > settings.MAX_TOTAL_SESSION_STORAGE_BYTES:
                raise SessionStorageLimitError(
                    "Aggregate session storage limit exceeded by staged write. "
                    "Retry after cleanup.",
                    status_code=507,
                )

    def _authenticate_locked(
        self,
        session_id: str | None,
        session_token: str | None,
        *,
        touch: bool,
    ) -> SessionRecord:
        """Authenticate credentials while holding ``self._lock``."""
        if not session_id or not session_token:
            raise SessionAuthError("Invalid or missing session credentials.")
        if not _validate_session_id_format(session_id) or len(session_token) < _TOKEN_MIN_LEN:
            raise SessionAuthError("Invalid or missing session credentials.")

        record = self._sessions.get(session_id)
        if record is None or record.deleting:
            raise SessionAuthError("Invalid or missing session credentials.")

        now_mono = self._mono()
        if record.is_expired(now_mono):
            raise SessionAuthError("Invalid or missing session credentials.")

        provided_hash = _hash_token(session_token)
        if not secrets.compare_digest(record.token_hash, provided_hash):
            raise SessionAuthError("Invalid or missing session credentials.")

        if touch:
            record.last_activity_mono = now_mono
            record.last_activity_at = self._wall()
        return record

    def _collect_expired_idle_locked(self) -> list[str]:
        """Evict expired sessions with zero active leases; defer any with active leases."""
        now_mono = self._mono()
        evicted_ids: list[str] = []
        for sid, rec in list(self._sessions.items()):
            if rec.is_expired(now_mono) and rec.active_ops == 0 and not rec.deleting:
                rec.deleting = True
                del self._sessions[sid]
                evicted_ids.append(sid)
        return evicted_ids

    def create_session(self) -> SessionCreateResponse:
        """Create a new isolated session and return its plaintext token exactly once."""
        evicted_ids: list[str] = []
        base_dir = self._resolve_base_dir()
        with self._lock:
            if len(self._sessions) >= settings.MAX_ACTIVE_SESSIONS:
                evicted_ids = self._collect_expired_idle_locked()
            if len(self._sessions) >= settings.MAX_ACTIVE_SESSIONS:
                raise SessionCapacityError(
                    "Maximum number of active sessions reached. Retry later."
                )

            free_disk = self._disk_free(base_dir)
            if free_disk < settings.MIN_FREE_DISK_BYTES:
                raise SessionStorageLimitError(
                    "Insufficient free disk space to create a new session.",
                    status_code=507,
                )

            total_used = self.measure_total_storage_bytes()
            if total_used + self._total_reserved_bytes >= settings.MAX_TOTAL_SESSION_STORAGE_BYTES:
                raise SessionStorageLimitError(
                    "Aggregate session storage limit reached. Retry after cleanup.",
                    status_code=507,
                )

            session_id = f"sess_{secrets.token_hex(16)}"
            while session_id in self._sessions:
                session_id = f"sess_{secrets.token_hex(16)}"

            plaintext_token = secrets.token_urlsafe(32)
            now_mono = self._mono()
            now_wall = self._wall()
            session_dir = self.resolve_session_dir(session_id)
            try:
                session_dir.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                logger.error("Failed to create session directory (%s).", type(exc).__name__)
                raise SessionStorageError("Failed to initialize session storage.") from exc

            record = SessionRecord(
                session_id=session_id,
                token_hash=_hash_token(plaintext_token),
                created_mono=now_mono,
                last_activity_mono=now_mono,
                created_at=now_wall,
                last_activity_at=now_wall,
                idle_timeout_seconds=settings.SESSION_IDLE_TIMEOUT_SECONDS,
                max_lifetime_seconds=settings.SESSION_MAX_LIFETIME_SECONDS,
                max_documents=settings.MAX_DOCUMENTS_PER_SESSION,
                max_vectors=settings.MAX_VECTORS_PER_SESSION,
                max_concurrent_ops=settings.MAX_CONCURRENT_OPS_PER_SESSION,
            )
            self._sessions[session_id] = record
            info = record.to_info()

        for evicted_id in evicted_ids:
            try:
                self._remove_dir_safely(evicted_id)
            except SessionStorageError:
                self._enqueue_pending_cleanup(evicted_id)

        logger.info("Created session session_id=%s", session_id)
        return SessionCreateResponse(**info.model_dump(), session_token=plaintext_token)

    def authenticate(
        self,
        session_id: str | None,
        session_token: str | None,
        *,
        touch: bool = True,
    ) -> SessionInfoResponse:
        """Verify session ID + token in constant time and return non-sensitive metadata."""
        with self._lock:
            record = self._authenticate_locked(session_id, session_token, touch=touch)
            return record.to_info()

    def acquire_operation_lease(
        self,
        session_id: str,
        session_token: str,
    ) -> SessionInfoResponse:
        """Acquire a per-session operation lease preventing deletion while work runs."""
        with self._lock:
            record = self._authenticate_locked(session_id, session_token, touch=True)
            if record.active_ops >= record.max_concurrent_ops:
                raise SessionBusyError(
                    "Session already has the maximum number of active operations."
                )
            record.active_ops += 1
            return record.to_info()

    def release_operation_lease(self, session_id: str) -> None:
        """Release a previously acquired operation lease (safe even after expiry)."""
        with self._lock:
            record = self._sessions.get(session_id)
            if record is not None and record.active_ops > 0:
                record.active_ops -= 1

    def update_counts(
        self,
        session_id: str,
        document_count: int,
        vector_count: int,
    ) -> None:
        """Update tracked document and vector counts for an active session."""
        with self._lock:
            record = self._sessions.get(session_id)
            if record is not None and not record.deleting:
                record.document_count = max(0, document_count)
                record.vector_count = max(0, vector_count)

    @contextmanager
    def operation_lease(
        self,
        session_id: str,
        session_token: str,
    ) -> Iterator[SessionInfoResponse]:
        """Context manager holding a session operation lease safely across exceptions."""
        info = self.acquire_operation_lease(session_id, session_token)
        try:
            yield info
        finally:
            self.release_operation_lease(session_id)

    def delete_session(self, session_id: str, session_token: str) -> None:
        """Invalidate an authenticated session and delete its storage if no lease is active."""
        with self._lock:
            record = self._authenticate_locked(session_id, session_token, touch=False)
            if record.active_ops > 0:
                raise SessionBusyError(
                    "Session cannot be deleted while an operation is active. "
                    "Retry after active operations finish."
                )
            record.deleting = True
            del self._sessions[session_id]

        try:
            self._remove_dir_safely(session_id)
        except SessionStorageError:
            self._enqueue_pending_cleanup(session_id)
            raise
        logger.info("Deleted session session_id=%s", session_id)

    def purge_expired_sessions(self) -> tuple[list[str], int]:
        """Remove expired idle sessions, retry failed cleanups, and defer leased sessions.

        Returns ``(deleted_session_ids, deferred_busy_count)``.
        """
        cleaned = self.retry_pending_cleanup()
        with self._lock:
            now_mono = self._mono()
            deferred = sum(
                1
                for rec in self._sessions.values()
                if rec.is_expired(now_mono) and rec.active_ops > 0
            )
            evicted_ids = self._collect_expired_idle_locked()

        for evicted_id in evicted_ids:
            try:
                self._remove_dir_safely(evicted_id)
                cleaned.append(evicted_id)
            except SessionStorageError:
                self._enqueue_pending_cleanup(evicted_id)
        return cleaned, deferred

    def active_session_count(self) -> int:
        """Return count of sessions currently tracked in memory (including leased)."""
        with self._lock:
            return len(self._sessions)

    def pending_cleanup_count(self) -> int:
        """Return count of invalidated session directories awaiting cleanup retry."""
        with self._lock:
            return len(self._pending_cleanup)

    def reserved_storage_bytes(self) -> int:
        """Return aggregate currently reserved storage bytes across active uploads."""
        with self._lock:
            return self._total_reserved_bytes

    def reset(self) -> None:
        """Clear in-memory session registry without touching filesystem storage (for tests)."""
        with self._lock:
            self._sessions.clear()
            self._pending_cleanup.clear()
            self._reserved_bytes.clear()
            self._total_reserved_bytes = 0


session_manager = SessionManager()


def reset_session_manager() -> None:
    """Clear in-memory session manager state (for tests)."""
    session_manager.reset()
