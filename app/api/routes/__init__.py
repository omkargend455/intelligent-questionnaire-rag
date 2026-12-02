"""API route definitions and sub-routers."""

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.questionnaires import router as questionnaires_router

__all__ = ["documents_router", "health_router", "questionnaires_router"]
