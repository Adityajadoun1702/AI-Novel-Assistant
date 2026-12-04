"""Error classes and classifiers for LLM provider failures.

The pipeline needs to tell four situations apart, because each one calls for a
different reaction:

* daily quota exhausted -> stop the whole run, resume later
* fatal configuration   -> stop the whole run (bad key, unknown model); retrying
                           or splitting requests would only burn more calls
* bad / truncated output -> split the request into smaller pieces and retry
* transient (503/504/...) -> already retried with backoff; fail only this group
"""
from __future__ import annotations

import json
import re

_DAILY_QUOTA_MARKERS = (
    "daily quota",
    "requests per day",
    "requests_per_day",
    "generaterequestsperday",
    "generate_content_free_tier_requests",
)

_FORMAT_MARKERS = (
    "does not match",
    "did not match",
    "invalid json",
    "empty response",
    "no message.content",
)


class ProviderError(RuntimeError):
    """Base class for classified provider failures."""


class TransientProviderError(ProviderError):
    """Overload / timeout that persisted after all retries."""


class FormatProviderError(ProviderError):
    """Empty, truncated or schema-invalid model output."""


class FatalProviderError(ProviderError):
    """Authentication, permission or unknown-model errors."""


def is_daily_quota_error(error: Exception) -> bool:
    message = str(error).casefold()
    return any(marker in message for marker in _DAILY_QUOTA_MARKERS)


def is_fatal_error(error: Exception) -> bool:
    return isinstance(error, FatalProviderError)


def should_split_request(error: Exception) -> bool:
    """True when sending a smaller request could plausibly succeed."""
    if isinstance(error, (FormatProviderError, json.JSONDecodeError)):
        return True
    if type(error).__name__ == "ValidationError":  # pydantic.ValidationError
        return True
    message = str(error).casefold()
    return any(marker in message for marker in _FORMAT_MARKERS)


def error_code(error: Exception) -> int:
    for attr in ("code", "status_code"):
        value = getattr(error, attr, None)
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number:
            return number
    match = re.search(r"\b(4\d\d|5\d\d)\b", str(error))
    return int(match.group(1)) if match else 0
