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

    # File Upload & Ingestion Constraints (local development defaults; tightened in production)
    MAX_UPLOAD_SIZE_BYTES: int = Field(
        default=50 * 1024 * 1024,  # 50 MB (52428800 bytes)
        ge=1024,
        description="Maximum allowed upload size in bytes per file",
    )
    MAX_UPLOAD_FILES_PER_REQUEST: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of PDF files accepted in a single upload request",
    )
    MAX_XLSX_UNCOMPRESSED_BYTES: int = Field(
        default=50 * 1024 * 1024,  # 50 MB
        ge=1024,
        description="Maximum total uncompressed size allowed for XLSX ZIP archives",
    )
    MAX_XLSX_ZIP_ENTRIES: int = Field(
        default=500,
        ge=1,
        le=10000,
        description="Maximum number of archive entries allowed in an XLSX file",
    )
    MAX_XLSX_COMPRESSION_RATIO: float = Field(
        default=100.0,
        gt=1.0,
        le=1000.0,
        description="Maximum allowed uncompressed-to-compressed ratio for XLSX ZIP entries",
    )
    MAX_QUESTION_LENGTH: int = Field(
        default=2000,
        ge=10,
        le=20000,
        description="Maximum character length allowed for a single question string",
    )
    MAX_QUESTIONS_PER_WORKBOOK: int = Field(
        default=25,
        ge=1,
        le=10000,
        description="Maximum number of questions allowed in an uploaded questionnaire workbook",
    )
    DEFAULT_QUESTION_COLUMN: str = "Question"
    MAX_PDF_PAGES: int = Field(
        default=1000,
        ge=1,
        description="Maximum allowed page count per uploaded PDF document",
    )

    # Process-Local Rate Limiting & Concurrency Protection
    RATE_LIMIT_ENABLED: bool = Field(
        default=False,
        description="Enable global per-endpoint sliding-window rate limiting",
    )
    RATE_LIMIT_WINDOW_SECONDS: int = Field(
        default=60,
        ge=1,
        le=3600,
        description="Sliding window duration in seconds for endpoint rate limits",
    )
    RATE_LIMIT_ANSWERS_PER_MINUTE: int = Field(
        default=5,
        ge=1,
        le=1000,
        description="Maximum requests per window for POST /api/v1/answers/generate",
    )
    RATE_LIMIT_POPULATE_PER_MINUTE: int = Field(
        default=2,
        ge=1,
        le=1000,
        description="Maximum requests per window for POST /api/v1/questionnaires/populate",
    )
    RATE_LIMIT_PREVIEW_PER_MINUTE: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum requests per window for POST /api/v1/questionnaires/upload",
    )
    RATE_LIMIT_UPLOAD_PER_MINUTE: int = Field(
        default=2,
        ge=1,
        le=1000,
        description="Maximum requests per window for POST /api/v1/documents/upload",
    )
    RATE_LIMIT_SESSION_CREATE_PER_MINUTE: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum requests per window for POST /api/v1/sessions",
    )
    MAX_CONCURRENT_EXPENSIVE_OPS: int = Field(
        default=2,
        ge=1,
        le=64,
        description="Maximum concurrent expensive RAG/embedding/LLM operations allowed",
    )

    # API Security & CORS Configuration
    API_AUTH_ENABLED: bool = Field(
        default=False,
        description="Enable X-API-Key authentication for protected API routes",
    )
    API_KEY: str = Field(
        default="",
        description="Secret API key required in X-API-Key header when API_AUTH_ENABLED=true",
    )
    API_DOCS_ENABLED: bool | None = Field(
        default=None,
        description=(
            "Explicitly enable or disable /docs, /redoc, and /openapi.json. "
            "Defaults to enabled outside production and disabled when ENVIRONMENT=production."
        ),
    )
    DEMO_MODE: bool = Field(
        default=False,
        description="Enable read-only public demo mode blocking document uploads and indexing",
    )
    ADMIN_API_KEY: str = Field(
        default="",
        description=(
            "Optional separate secret key required in X-Admin-API-Key to allow document "
            "uploads and indexing when DEMO_MODE=true"
        ),
    )
    CORS_ALLOWED_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"],
        description="Explicit list of allowed CORS origins (never use '*' with credentials)",
    )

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
        default=64,
        ge=1,
        le=256,
        description="Number of chunks processed per embedding batch",
    )

    # Temporary Isolated Session Management (Phase 13.1 — disabled by default)
    SESSION_MODE_ENABLED: bool = Field(
        default=False,
        description="Enable isolated anonymous session management API endpoints",
    )
    SESSION_STORAGE_DIR: str = Field(
        default="session_store",
        min_length=1,
        description="Server-controlled base directory for temporary per-session storage",
    )
    SESSION_IDLE_TIMEOUT_SECONDS: int = Field(
        default=3600,
        ge=60,
        le=86400,
        description="Idle expiry timeout in seconds since last authenticated session activity",
    )
    SESSION_MAX_LIFETIME_SECONDS: int = Field(
        default=14400,
        ge=60,
        le=604800,
        description="Absolute maximum lifetime in seconds since session creation",
    )
    MAX_ACTIVE_SESSIONS: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum number of concurrently active sessions in this process",
    )
    SESSION_CLEANUP_INTERVAL_SECONDS: int = Field(
        default=300,
        ge=10,
        le=86400,
        description="Configured interval in seconds for future periodic session cleanup",
    )
    MAX_DOCUMENTS_PER_SESSION: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Maximum number of uploaded documents allowed per session",
    )
    MAX_VECTORS_PER_SESSION: int = Field(
        default=5000,
        ge=1,
        le=1000000,
        description="Maximum number of indexed vectors allowed per session",
    )
    MAX_CONCURRENT_OPS_PER_SESSION: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Maximum number of concurrent operations allowed within a single session",
    )
    MAX_SESSION_STORAGE_BYTES: int = Field(
        default=100 * 1024 * 1024,  # 104857600 bytes (100 MB)
        ge=1024,
        description="Maximum storage bytes allowed per isolated session directory",
    )
    MAX_TOTAL_SESSION_STORAGE_BYTES: int = Field(
        default=1024 * 1024 * 1024,  # 1073741824 bytes (1 GB)
        ge=1024,
        description="Maximum aggregate storage bytes allowed across all session directories",
    )
    MIN_FREE_DISK_BYTES: int = Field(
        default=512 * 1024 * 1024,  # 536870912 bytes (512 MB)
        ge=1024,
        description="Minimum free disk bytes required before accepting session creation or writes",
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
    MAX_LLM_CALLS_PER_WORKBOOK: int = Field(
        default=60,
        ge=1,
        le=500,
        description="Aggregate hard cap on total LLM calls across a single workbook population",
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

    @field_validator("API_DOCS_ENABLED", mode="before")
    @classmethod
    def normalize_optional_bool(cls, value: object) -> object:
        """Treat blank env strings (e.g., unset Compose interpolation) as None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("GEMINI_THINKING_LEVEL", mode="before")
    @classmethod
    def normalize_thinking_level(cls, value: str) -> str:
        """Normalize thinking level strings to uppercase before Literal validation."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @property
    def docs_enabled(self) -> bool:
        """Return True when OpenAPI docs endpoints should be exposed."""
        if self.API_DOCS_ENABLED is not None:
            return self.API_DOCS_ENABLED
        return self.ENVIRONMENT.strip().lower() != "production"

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
        if self.SESSION_IDLE_TIMEOUT_SECONDS > self.SESSION_MAX_LIFETIME_SECONDS:
            raise ValueError(
                f"SESSION_IDLE_TIMEOUT_SECONDS ({self.SESSION_IDLE_TIMEOUT_SECONDS}) must not "
                f"exceed SESSION_MAX_LIFETIME_SECONDS ({self.SESSION_MAX_LIFETIME_SECONDS})."
            )
        if self.MAX_SESSION_STORAGE_BYTES > self.MAX_TOTAL_SESSION_STORAGE_BYTES:
            raise ValueError(
                f"MAX_SESSION_STORAGE_BYTES ({self.MAX_SESSION_STORAGE_BYTES}) must not "
                f"exceed MAX_TOTAL_SESSION_STORAGE_BYTES "
                f"({self.MAX_TOTAL_SESSION_STORAGE_BYTES})."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()


settings: Settings = get_settings()
