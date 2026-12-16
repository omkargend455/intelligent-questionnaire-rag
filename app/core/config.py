"""Application configuration module using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application runtime settings and environment configuration."""

    PROJECT_NAME: str = "Intelligent Questionnaire Prepopulation API"
    VERSION: str = "0.7.0"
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

    # Text Chunking Configuration
    CHUNK_SIZE: int = Field(default=1000, ge=50, description="Maximum characters per text chunk")
    CHUNK_OVERLAP: int = Field(
        default=200,
        ge=0,
        description="Number of overlapping characters between consecutive chunks",
    )

    # Embedding Configuration (HuggingFace Sentence Transformers)
    EMBEDDING_MODEL_NAME: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        description="HuggingFace sentence-transformers embedding model name",
    )
    EMBEDDING_DEVICE: str = Field(
        default="cpu",
        min_length=1,
        description="Compute device for HuggingFace embeddings (e.g., 'cpu', 'cuda')",
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        default=16,
        ge=1,
        le=256,
        description="Number of chunks processed per embedding batch",
    )

    # FAISS Vector Store & Retrieval Configuration
    VECTOR_STORE_DIR: str = Field(
        default="vector_store",
        min_length=1,
        description="Local directory for persisting the FAISS index and chunk metadata",
    )
    RETRIEVAL_TOP_K: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of top relevant chunks to retrieve per query",
    )
    RETRIEVAL_MIN_SCORE: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Minimum similarity score threshold for retrieved chunks",
    )

    # Google Gemini LLM Configuration
    GEMINI_API_KEY: str = Field(
        default="",
        description="Google Gemini API key (loaded from environment or .env)",
    )
    GEMINI_MODEL_NAME: str = Field(
        default="gemini-3.5-flash-lite",
        min_length=1,
        description="Google Gemini model ID for answer generation",
    )
    GEMINI_THINKING_LEVEL: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        default="MEDIUM",
        description="Thinking level for Gemini 3.5 Flash-Lite (LOW, MEDIUM, HIGH)",
    )
    GEMINI_TIMEOUT_SECONDS: float = Field(
        default=60.0,
        gt=0.0,
        le=300.0,
        description="Request timeout in seconds for Google Gemini API calls",
    )
    GEMINI_MAX_RETRIES: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum number of retries for transient Gemini 429/503 errors",
    )
    GEMINI_RETRY_BASE_DELAY_SECONDS: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Base delay in seconds for exponential backoff on transient Gemini errors",
    )

    # Agentic RAG Workflow Configuration
    AGENT_MAX_RETRIEVAL_RETRIES: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum number of query-rewrite and retrieval retries when evidence is weak",
    )
    AGENT_MAX_GENERATION_RETRIES: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum number of answer-correction retries when validation fails",
    )
    AGENT_MAX_PARTIAL_RECOVERY_ATTEMPTS: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum number of targeted retrieval recovery attempts "
            "for partially_answered responses"
        ),
    )
    AGENT_MAX_LLM_CALLS_PER_QUESTION: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Hard cap on total LLM calls per question, including provider retries",
    )
    AGENT_MIN_EVIDENCE_SCORE: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        description=(
            "Minimum top similarity score required to consider retrieved evidence sufficient"
        ),
    )
    AGENT_MIN_KEYWORD_OVERLAP: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum question keyword overlap ratio required in retrieved evidence",
    )

    @field_validator("GEMINI_THINKING_LEVEL", mode="before")
    @classmethod
    def normalize_thinking_level(cls, value: str) -> str:
        """Normalize thinking level strings to uppercase before Literal validation."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_chunking_settings(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be strictly smaller than "
                f"CHUNK_SIZE ({self.CHUNK_SIZE})."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()


settings: Settings = get_settings()
