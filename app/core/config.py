"""Application configuration module using Pydantic Settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application runtime settings and environment configuration."""

    PROJECT_NAME: str = "Intelligent Questionnaire Prepopulation API"
    VERSION: str = "0.3.0"
    DESCRIPTION: str = (
        "Enterprise document intelligence backend for automated questionnaire prepopulation "
        "using Agentic RAG and LLMs."
    )
    API_V1_STR: str = "/api/v1"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    # File Upload & Ingestion Constraints
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
    DEFAULT_QUESTION_COLUMN: str = "Question"
    MAX_PDF_PAGES: int = 200

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()


settings: Settings = get_settings()
