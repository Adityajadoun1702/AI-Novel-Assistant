"""Gemini Developer API adapter for structured entity extraction.

Uses Google's supported google-genai SDK and Pydantic response models.
The adapter returns the same typed response object expected by the extraction engine.
"""
from __future__ import annotations

import os
import random
import time
from typing import Any

from pydantic import BaseModel

from .gemini_errors import (
    FatalProviderError,
    FormatProviderError,
    TransientProviderError,
    error_code,
    is_daily_quota_error,
)
from .usage import UsageTracker


class GeminiAdapter:
    """Generate validated structured output with the Gemini Developer API.

    API key resolution:
      1. Explicit api_key argument
      2. GEMINI_API_KEY environment variable
      3. GOOGLE_API_KEY environment variable

    The SDK is imported lazily so the rest of the extraction package (including
    mock/Ollama usage and unit tests) does not require google-genai to be installed.
    """

    provider = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int = 180,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.5,
        max_output_tokens: int = 8192,
        client: Any | None = None,
        thinking_budget: int | None = None,
        sleep=time.sleep,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        self.model = model or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.max_output_tokens = max(256, int(max_output_tokens))
        # None leaves the model default untouched. 0 disables thinking on models
        # that allow it; thinking tokens are billed as output tokens.
        self.thinking_budget = thinking_budget
        self._sleep = sleep
        self.usage = UsageTracker()

        if client is not None:
            self.client = client
            return

        if not self.api_key:
            raise ValueError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your environment "
                "or pass api_key explicitly. Create a key in Google AI Studio."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "The Gemini adapter requires Google's Gen AI SDK. Install it with: "
                "python -m pip install -r requirements-gemini.txt"
            ) from exc

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout * 1000),
        )

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.0,
    ) -> BaseModel:
        """Call Gemini with JSON-mode + the supplied Pydantic schema.

        We pass the Pydantic model directly as response_schema. The SDK converts
        it to the supported JSON schema representation. The result is validated
        again locally before it enters the extraction pipeline.
        """
        if not isinstance(response_schema, type) or not issubclass(response_schema, BaseModel):
            raise TypeError("response_schema must be a Pydantic BaseModel class")

        config = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.thinking_budget is not None:
            config["thinking_config"] = {"thinking_budget": int(self.thinking_budget)}

        response = self._generate_with_retries(
            contents=user_prompt,
            config=config,
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, BaseModel):
            return response_schema.model_validate(parsed.model_dump())
        if isinstance(parsed, dict):
            return response_schema.model_validate(parsed)

        response_text = self._safe_response_text(response)
        if not response_text:
            raise FormatProviderError(self._empty_response_message(response))

        try:
            return response_schema.model_validate_json(response_text)
        except Exception as exc:
            raise FormatProviderError(
                f"Gemini returned content that does not match "
                f"{response_schema.__name__}: {exc}. "
                f"Response preview: {response_text[:1000]!r}"
            ) from exc

    def _generate_with_retries(self, *, contents: str, config: dict):
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.usage.record_attempt()
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                self._record_usage(response)
                return response
            except Exception as exc:  # SDK surfaces API/network errors from here.
                last_error = exc
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    raise self._classify(exc) from exc
                self._sleep(self._backoff_delay(exc, attempt))

        # Defensive: loop always returns or raises.
        raise TransientProviderError("Gemini request failed") from last_error

    def _backoff_delay(self, exc: Exception, attempt: int) -> float:
        delay = self.retry_backoff_seconds * (2 ** attempt)
        if error_code(exc) == 429:
            delay = max(delay, 5.0)  # per-minute limits need a real pause
        return delay * (1.0 + random.random() * 0.5)  # jitter avoids lock-step retries

    def _record_usage(self, response: Any) -> None:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            self.usage.record(estimated=True)
            return
        self.usage.record(
            prompt_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
            thinking_tokens=getattr(meta, "thoughts_token_count", 0) or 0,
            cached_tokens=getattr(meta, "cached_content_token_count", 0) or 0,
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Retry transient overload, timeout and per-minute rate-limit errors.

        Daily quota, authentication and unknown-model errors are never retried.
        """
        if is_daily_quota_error(exc):
            return False
        code = error_code(exc)
        if code in {401, 403, 404}:
            return False
        if code in {429, 500, 502, 503, 504}:
            return True
        message = str(exc).casefold()
        return any(
            term in message
            for term in (
                "unavailable", "overload", "high demand", "deadline",
                "timed out", "timeout", "temporarily", "connection reset",
            )
        )

    def _classify(self, exc: Exception) -> Exception:
        message = self._format_api_error(exc)
        if error_code(exc) in {401, 403, 404} and not is_daily_quota_error(exc):
            return FatalProviderError(message)
        return TransientProviderError(message)

    @staticmethod
    def _format_api_error(exc: Exception) -> str:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        message = str(exc)
        if code == 429 or "429" in message:
            return (
                "Gemini rate limit or quota response (HTTP 429). Check the model's "
                "free-tier RPM/TPM/RPD limits and your AI Studio project quota. "
                "If this is a daily quota limit, waiting for quota reset is required. "
                f"Provider detail: {message}"
            )
        if code in {401, 403} or "403" in message or "401" in message:
            return (
                "Gemini authentication/permission failed. Check GEMINI_API_KEY and "
                "that the key belongs to a project with Gemini Developer API access. "
                f"Provider detail: {message}"
            )
        if code == 404 or "404" in message:
            return (
                f"Gemini model {message!r} was not found or is unavailable to this key. "
                "Check GEMINI_MODEL and the models available in Google AI Studio."
            )
        return f"Gemini API request failed: {message}"

    @staticmethod
    def _safe_response_text(response: Any) -> str | None:
        try:
            value = response.text
        except Exception:  # noqa: BLE001 - SDK response.text may raise provider-specific errors
            return None
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _empty_response_message(response: Any) -> str:
        details = []
        prompt_feedback = getattr(response, "prompt_feedback", None)
        if prompt_feedback is not None:
            details.append(f"prompt_feedback={prompt_feedback}")
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            first = candidates[0]
            finish_reason = getattr(first, "finish_reason", None)
            if finish_reason is not None:
                details.append(f"finish_reason={finish_reason}")
            finish_message = getattr(first, "finish_message", None)
            if finish_message:
                details.append(f"finish_message={finish_message}")
        suffix = "; ".join(details) if details else "no candidate text was returned"
        return f"Gemini returned an empty response: {suffix}"
