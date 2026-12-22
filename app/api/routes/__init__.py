"""API route definitions and sub-routers."""

from app.api.routes.answers import router as answers_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.questionnaires import router as questionnaires_router
from app.api.routes.sessions import router as sessions_router

__all__ = [
    "answers_router",
    "documents_router",
    "health_router",
    "questionnaires_router",
    "sessions_router",
]
