"""LLM provider abstraction and Google Gemini implementation using google-genai."""

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.core.config import settings

logger = logging.getLogger("app.services.llm_provider")

SchemaT = TypeVar("SchemaT", bound=BaseModel)
TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 503})


class LLMProviderError(Exception):
    """Sanitized exception raised when an LLM provider request or response fails."""

    def __init__(self, message: str, error_code: str = "llm_error") -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class LLMProvider(ABC):
    """Abstract base class isolating LLM SDK details from answer-generation logic."""

    model_name: str

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[SchemaT],
    ) -> SchemaT:
        """Generate a validated structured Pydantic response from the LLM."""


class GeminiLLMProvider(LLMProvider):
    """Google Gemini provider backed by the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        thinking_level: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        self.model_name = model_name or settings.GEMINI_MODEL_NAME
        self.thinking_level = (thinking_level or settings.GEMINI_THINKING_LEVEL).strip().upper()
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.GEMINI_TIMEOUT_SECONDS
        )
        self.max_retries = max_retries if max_retries is not None else settings.GEMINI_MAX_RETRIES
        self.retry_base_delay = (
            retry_base_delay
            if retry_base_delay is not None
            else settings.GEMINI_RETRY_BASE_DELAY_SECONDS
        )
        self._client = client
        self.last_call_attempts: int = 0

    def _get_client(self) -> Any:
        """Return injected or lazily initialized google-genai Client."""
        if self._client is not None:
            return self._client

        if not self._api_key or not self._api_key.strip():
            raise LLMProviderError(
                "Gemini API key is not configured.",
                error_code="missing_api_key",
            )

        timeout_ms = max(1000, int(self.timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def _build_config(
        self,
        system_prompt: str,
        response_schema: type[BaseModel],
    ) -> types.GenerateContentConfig:
        """Build GenerateContentConfig with structured output and thinking level."""
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_schema,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
            temperature=0.0,
        )

    @staticmethod
    def _classify_api_error(exc: errors.APIError) -> LLMProviderError:
        """Map google-genai APIError status codes to sanitized LLMProviderError."""
        code = getattr(exc, "code", None)
        if code in (401, 403):
            return LLMProviderError(
                "Gemini authentication failed. Verify GEMINI_API_KEY.",
                error_code="auth_error",
            )
        if code == 429:
            return LLMProviderError(
                "Gemini API rate limit or quota exceeded. Please retry later.",
                error_code="rate_limit",
            )
        if code in (408, 504):
            return LLMProviderError(
                "Gemini API request timed out.",
                error_code="timeout",
            )
        return LLMProviderError(
            f"Gemini API request failed (status {code or 'unknown'}).",
            error_code="api_error",
        )

    def _invoke_with_retry(
        self,
        client: Any,
        user_prompt: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        """Invoke generate_content with limited exponential backoff for transient 429/503 errors."""
        total_attempts = max(1, self.max_retries + 1)

        for attempt in range(total_attempts):
            self.last_call_attempts = attempt + 1
            try:
                return client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code in TRANSIENT_HTTP_STATUS_CODES and attempt < total_attempts - 1:
                    delay = self.retry_base_delay * (2**attempt)
                    logger.warning(
                        "Transient Gemini APIError (status=%s, model=%s). "
                        "Retrying attempt %d/%d in %.2fs.",
                        code,
                        self.model_name,
                        attempt + 2,
                        total_attempts,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[SchemaT],
    ) -> SchemaT:
        """Call Gemini generate_content and validate the structured JSON response."""
        client = self._get_client()
        config = self._build_config(system_prompt=system_prompt, response_schema=response_schema)

        try:
            response = self._invoke_with_retry(
                client=client,
                user_prompt=user_prompt,
                config=config,
            )
        except LLMProviderError:
            raise
        except errors.APIError as exc:
            mapped = self._classify_api_error(exc)
            logger.warning(
                "Gemini APIError classified as %s (model=%s, code=%s).",
                mapped.error_code,
                self.model_name,
                getattr(exc, "code", None),
            )
            raise mapped from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.warning("Gemini request timed out (model=%s).", self.model_name)
            raise LLMProviderError(
                "Gemini API request timed out.",
                error_code="timeout",
            ) from exc
        except (ConnectionError, OSError, httpx.RequestError) as exc:
            logger.warning(
                "Network error calling Gemini (%s, model=%s).",
                type(exc).__name__,
                self.model_name,
            )
            raise LLMProviderError(
                "Network error while communicating with Gemini API.",
                error_code="network_error",
            ) from exc
        except Exception as exc:
            logger.warning(
                "Unexpected error calling Gemini (%s, model=%s).",
                type(exc).__name__,
                self.model_name,
            )
            raise LLMProviderError(
                "Unexpected error while calling Gemini API.",
                error_code="api_error",
            ) from exc

        raw_text = getattr(response, "text", None)
        if not raw_text or not raw_text.strip():
            logger.warning("Gemini returned an empty response (model=%s).", self.model_name)
            raise LLMProviderError(
                "Gemini returned an empty response.",
                error_code="empty_response",
            )

        try:
            parsed_json = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning("Gemini returned malformed JSON (model=%s).", self.model_name)
            raise LLMProviderError(
                "Gemini returned malformed JSON.",
                error_code="malformed_json",
            ) from exc

        try:
            return response_schema.model_validate(parsed_json)
        except ValidationError as exc:
            logger.warning("Gemini JSON failed schema validation (model=%s).", self.model_name)
            raise LLMProviderError(
                "Gemini response did not match the expected schema.",
                error_code="invalid_response",
            ) from exc
