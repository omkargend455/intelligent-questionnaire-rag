"""Health, liveness, and readiness check endpoints (zero Gemini API calls)."""

from pathlib import Path

import anyio
from fastapi import APIRouter, Response, status

from app.core.config import settings
from app.schemas.health import HealthResponse
from app.services.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FaissVectorStore,
    VectorStoreError,
)

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service Health Check",
    description="Returns the operational status, current environment, and version of the API.",
)
async def get_health() -> HealthResponse:
    """Retrieve service health status."""
    return HealthResponse(
        status="ok",
        environment=settings.ENVIRONMENT,
        version=settings.VERSION,
    )


@router.get(
    "/health/live",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness Probe",
    description="Lightweight process liveness probe; makes no external or LLM calls.",
)
async def get_liveness() -> HealthResponse:
    """Confirm the FastAPI process is alive."""
    return HealthResponse(
        status="ok",
        environment=settings.ENVIRONMENT,
        version=settings.VERSION,
    )


@router.get(
    "/health/ready",
    status_code=status.HTTP_200_OK,
    summary="Readiness Probe",
    description=(
        "Verifies local FAISS vector store consistency if present without consuming Gemini quota."
    ),
)
async def get_readiness(response: Response) -> dict[str, str | int]:
    """Check local vector store readiness and consistency."""
    store_dir = Path(settings.VECTOR_STORE_DIR)
    index_exists = (store_dir / INDEX_FILENAME).exists()
    metadata_exists = (store_dir / METADATA_FILENAME).exists()

    if not index_exists and not metadata_exists:
        return {
            "status": "ready",
            "vector_store": "uninitialized",
            "total_vectors": 0,
            "version": settings.VERSION,
        }

    try:
        store = await anyio.to_thread.run_sync(FaissVectorStore.load, store_dir)
    except VectorStoreError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "not_ready",
            "vector_store": "corrupted_or_inconsistent",
            "version": settings.VERSION,
        }

    return {
        "status": "ready",
        "vector_store": "loaded",
        "total_vectors": store.total_vectors,
        "version": settings.VERSION,
    }
