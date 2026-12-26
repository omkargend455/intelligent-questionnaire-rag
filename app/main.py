"""FastAPI application entrypoint for Intelligent Questionnaire Prepopulation."""

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

import anyio
from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import (
    answers_router,
    documents_router,
    health_router,
    questionnaires_router,
    sessions_router,
)
from app.core.config import Settings, settings
from app.core.security import verify_api_key
from app.services.session_manager import SessionManager, session_manager

logger = logging.getLogger("app.lifecycle")
request_logger = logging.getLogger("app.requests")
_OPERATIONAL_LOGGERS = ("app.requests", "app.lifecycle", "app.services.session_manager")
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _log_route_label(request: Request) -> str:
    """Return the matched FastAPI route template, or a fixed safe label for unmatched routes."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    return route_path if isinstance(route_path, str) else "<unmatched>"


def _configure_operational_logging() -> None:
    """Enable INFO logs on exact operational leaf loggers only (never on parent 'app')."""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in _OPERATIONAL_LOGGERS:
        target = logging.getLogger(name)
        target.setLevel(logging.INFO)
        target.propagate = False
        if not any(getattr(h, "_app_ops_handler", False) for h in target.handlers):
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
            handler._app_ops_handler = True  # type: ignore[attr-defined]
            target.addHandler(handler)


async def _session_cleanup_loop(
    stop_event: asyncio.Event,
    interval_seconds: float,
    manager: SessionManager,
) -> None:
    """Periodically purge expired sessions without overlapping runs or terminating on errors."""
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except TimeoutError:
            pass

        if stop_event.is_set():
            break

        try:
            cleaned, deferred = await anyio.to_thread.run_sync(manager.purge_expired_sessions)
            if cleaned or deferred:
                logger.info(
                    "Session cleanup pass complete (cleaned=%d, deferred_busy=%d).",
                    len(cleaned),
                    deferred,
                )
        except Exception as exc:
            logger.error("Session cleanup pass failed (%s).", type(exc).__name__)


def _build_lifespan(cfg: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Application lifespan context manager for startup and shutdown routines."""
        logger.info("Starting up %s (v%s)...", cfg.PROJECT_NAME, cfg.VERSION)
        stop_event: asyncio.Event | None = None
        cleanup_task: asyncio.Task[None] | None = None
        lock_acquired = False

        if cfg.SESSION_MODE_ENABLED:
            lock_acquired = await anyio.to_thread.run_sync(session_manager.acquire_process_lock)
            if not lock_acquired:
                raise RuntimeError(
                    "Cannot start in session mode: exclusive session storage ownership "
                    "lock could not be acquired."
                )
            try:
                await anyio.to_thread.run_sync(session_manager.cleanup_orphaned_sessions)
            except Exception as exc:
                logger.error("Startup orphan session cleanup failed (%s).", type(exc).__name__)
            stop_event = asyncio.Event()
            cleanup_task = asyncio.create_task(
                _session_cleanup_loop(
                    stop_event=stop_event,
                    interval_seconds=cfg.SESSION_CLEANUP_INTERVAL_SECONDS,
                    manager=session_manager,
                )
            )
            app.state.session_cleanup_task = cleanup_task
        else:
            app.state.session_cleanup_task = None

        try:
            yield
        finally:
            if stop_event is not None and cleanup_task is not None:
                stop_event.set()
                try:
                    await asyncio.wait_for(cleanup_task, timeout=5.0)
                except TimeoutError:
                    cleanup_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await cleanup_task
            if lock_acquired:
                await anyio.to_thread.run_sync(session_manager.release_process_lock)
            logger.info("Shutting down %s...", cfg.PROJECT_NAME)

    return lifespan


lifespan = _build_lifespan(settings)


def create_application(app_settings: Settings | None = None) -> FastAPI:
    """Application factory creating and configuring the FastAPI instance."""
    cfg = app_settings or settings
    _configure_operational_logging()
    application = FastAPI(
        title=cfg.PROJECT_NAME,
        version=cfg.VERSION,
        description=cfg.DESCRIPTION,
        docs_url="/docs" if cfg.docs_enabled else None,
        redoc_url="/redoc" if cfg.docs_enabled else None,
        openapi_url="/openapi.json" if cfg.docs_enabled else None,
        lifespan=_build_lifespan(cfg),
    )

    # Cross-Origin Resource Sharing (CORS) middleware with restrictive defaults
    allow_origins = cfg.CORS_ALLOWED_ORIGINS
    allow_creds = "*" not in allow_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
            "X-Session-ID",
            "X-Session-Token",
        ],
    )

    @application.middleware("http")
    async def request_correlation_middleware(request: Request, call_next):
        """Attach a safe correlation ID to every request and response."""
        incoming_id = request.headers.get("X-Request-ID", "")
        request_id = (
            incoming_id if _SAFE_REQUEST_ID_RE.match(incoming_id) else uuid.uuid4().hex
        )
        # Keep client-supplied X-Request-ID in API responses for compatibility, but log only a
        # separate server-generated correlation ID so client text cannot enter operational logs.
        log_id = uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.log_id = log_id
        try:
            response = await call_next(request)
        except Exception as exc:
            # Handle before Starlette's ServerErrorMiddleware re-raises raw exception
            # messages and tracebacks into uvicorn.error logs.
            logger.error(
                "Unhandled exception method=%s route=%s log_id=%s error_type=%s",
                request.method,
                _log_route_label(request),
                log_id,
                type(exc).__name__,
            )
            response = JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "detail": "Internal server error occurred.",
                    "error_code": "internal_server_error",
                    "request_id": request_id,
                },
            )
        response.headers["X-Request-ID"] = request_id
        if request.url.path != "/health" and not request.url.path.startswith("/health/"):
            request_logger.info(
                "method=%s route=%s status=%d log_id=%s",
                request.method,
                _log_route_label(request),
                response.status_code,
                log_id,
            )
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "error_code": f"http_{exc.status_code}",
                "request_id": request_id,
            },
            headers=getattr(exc, "headers", None),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": "Request validation failed.",
                "error_code": "validation_error",
                "request_id": request_id,
                "errors": [
                    {"loc": list(e.get("loc", ())), "msg": e.get("msg", "")}
                    for e in exc.errors()
                ],
            },
        )

    # Unhandled exception handler ensuring sanitized error responses without stack traces
    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        log_id = getattr(request.state, "log_id", None)
        logger.error(
            "Unhandled exception method=%s route=%s log_id=%s error_type=%s",
            request.method,
            _log_route_label(request),
            log_id,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error occurred.",
                "error_code": "internal_server_error",
                "request_id": request_id,
            },
        )

    # Register API routers (health endpoints remain public for probes)
    protected = [Depends(verify_api_key)]
    application.include_router(health_router)
    application.include_router(
        questionnaires_router, prefix=cfg.API_V1_STR, dependencies=protected
    )
    application.include_router(
        documents_router, prefix=cfg.API_V1_STR, dependencies=protected
    )
    application.include_router(
        answers_router, prefix=cfg.API_V1_STR, dependencies=protected
    )
    application.include_router(
        sessions_router, prefix=cfg.API_V1_STR, dependencies=protected
    )

    return application


app: FastAPI = create_application()
