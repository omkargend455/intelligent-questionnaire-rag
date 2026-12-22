"""FastAPI application entrypoint for Intelligent Questionnaire Prepopulation."""

import logging
import re
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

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
)
from app.core.config import Settings, settings
from app.core.security import verify_api_key

logger = logging.getLogger("app")
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Application lifespan context manager for startup and shutdown routines."""
    logger.info("Starting up %s (v%s)...", settings.PROJECT_NAME, settings.VERSION)
    yield
    logger.info("Shutting down %s...", settings.PROJECT_NAME)


def create_application(app_settings: Settings | None = None) -> FastAPI:
    """Application factory creating and configuring the FastAPI instance."""
    cfg = app_settings or settings
    application = FastAPI(
        title=cfg.PROJECT_NAME,
        version=cfg.VERSION,
        description=cfg.DESCRIPTION,
        docs_url="/docs" if cfg.docs_enabled else None,
        redoc_url="/redoc" if cfg.docs_enabled else None,
        openapi_url="/openapi.json" if cfg.docs_enabled else None,
        lifespan=lifespan,
    )

    # Cross-Origin Resource Sharing (CORS) middleware with restrictive defaults
    allow_origins = cfg.CORS_ALLOWED_ORIGINS
    allow_creds = "*" not in allow_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )

    @application.middleware("http")
    async def request_correlation_middleware(request: Request, call_next):
        """Attach a safe correlation ID to every request and response."""
        incoming_id = request.headers.get("X-Request-ID", "")
        request_id = (
            incoming_id if _SAFE_REQUEST_ID_RE.match(incoming_id) else uuid.uuid4().hex
        )
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "method=%s path=%s status=%d request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            request_id,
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
        logger.error(
            "Unhandled exception method=%s path=%s request_id=%s error_type=%s",
            request.method,
            request.url.path,
            request_id,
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

    return application


app: FastAPI = create_application()
