"""Process-local sliding-window rate limiting and bounded concurrency protection.

Limitations:
- State is process-local (requires Uvicorn ``--workers 1``). Multi-worker or multi-host
  deployments need a shared store (e.g., Redis) or edge/reverse-proxy limiting.
- Because Streamlit Community Cloud calls this API server-to-server using one shared
  ``API_KEY``, buckets are intentionally global per expensive endpoint rather than
  keyed on spoofable ``X-Forwarded-For`` headers or implying per-user API-key isolation.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import anyio
from fastapi import HTTPException, status

from app.core.config import settings


class SlidingWindowRateLimiter:
    """Thread-safe, process-local sliding-window rate limiter keyed by endpoint bucket."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, bucket: str, max_requests: int, window_seconds: int) -> None:
        """Record a request in ``bucket`` or raise HTTP 429 with ``Retry-After``."""
        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            timestamps = self._buckets.setdefault(bucket, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()
            if len(timestamps) >= max_requests:
                retry_after = max(1, math.ceil(window_seconds - (now - timestamps[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded for '{bucket}' "
                        f"({max_requests} requests per {window_seconds}s). Retry later."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )
            timestamps.append(now)

    def reset(self) -> None:
        """Clear all recorded rate-limit timestamps (for tests)."""
        with self._lock:
            self._buckets.clear()


class ConcurrencyGuard:
    """Non-queuing, thread-safe concurrency limiter for expensive RAG operations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0

    @property
    def active_count(self) -> int:
        """Return the number of currently active guarded operations."""
        with self._lock:
            return self._active

    def acquire_or_reject(self, max_concurrent: int) -> None:
        """Acquire a slot immediately or reject with HTTP 503 (no unbounded queue)."""
        with self._lock:
            if self._active >= max_concurrent:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "Server is busy processing concurrent expensive operations. "
                        "Retry shortly."
                    ),
                    headers={"Retry-After": "5"},
                )
            self._active += 1

    def release(self) -> None:
        """Release a previously acquired concurrency slot."""
        with self._lock:
            if self._active > 0:
                self._active -= 1

    def reset(self) -> None:
        """Reset active counter to zero (for tests)."""
        with self._lock:
            self._active = 0


rate_limiter = SlidingWindowRateLimiter()
expensive_op_guard = ConcurrencyGuard()


def reset_protection_state() -> None:
    """Reset process-local rate limiter and concurrency guard state (for tests)."""
    rate_limiter.reset()
    expensive_op_guard.reset()


def require_rate_limit(bucket: str, limit_attr: str) -> Callable[[], None]:
    """Build a FastAPI dependency enforcing a configured global endpoint rate limit."""

    def _dependency() -> None:
        if not settings.RATE_LIMIT_ENABLED:
            return
        limit = getattr(settings, limit_attr)
        rate_limiter.check(
            bucket=bucket,
            max_requests=limit,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )

    return _dependency


async def run_with_concurrency_guard[T](
    func: Callable[..., T],
    *args: Any,
    guard: ConcurrencyGuard | None = None,
    max_concurrent: int | None = None,
    on_release: Callable[[], None] | None = None,
    **kwargs: Any,
) -> T:
    """Run blocking work in a thread while holding a non-queued concurrency permit.

    Permit ownership (and any ``on_release`` callback such as a session operation lease)
    transfers into the worker thread so async cancellation cannot release resources
    prematurely while blocking work is still executing.
    """
    active_guard = guard or expensive_op_guard
    limit = (
        max_concurrent if max_concurrent is not None else settings.MAX_CONCURRENT_EXPENSIVE_OPS
    )
    try:
        active_guard.acquire_or_reject(limit)
    except BaseException:
        if on_release is not None:
            on_release()
        raise
    claimed = False

    def _release_all() -> None:
        try:
            active_guard.release()
        finally:
            if on_release is not None:
                on_release()

    def _wrapped() -> T:
        nonlocal claimed
        claimed = True
        try:
            return func(*args, **kwargs)
        finally:
            _release_all()

    try:
        return await anyio.to_thread.run_sync(_wrapped)
    except BaseException:
        if not claimed:
            _release_all()
        raise
