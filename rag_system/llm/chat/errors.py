"""Errors, and the rule for which failures move a request to the next model.

Every provider integration raises the standard LangChain error classes from
``langchain_core.exceptions`` (``ModelRateLimitError`` for HTTP 429 and so on), so one
rule works for all of them. ``GeminiChatModel`` and ``OllamaChatModel`` fix the two cases
where a provider's error doesn't map onto those classes by itself.
"""

from __future__ import annotations

import httpx
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)


class ChatModelConfigError(RuntimeError):
    """The settings name no chat model that can be used (for example, every key is missing)."""


class MissingApiKeyError(ChatModelConfigError):
    """A model's provider needs an API key that isn't set."""


class GeminiInvalidKeyError(ModelAuthenticationError):
    """Gemini rejected the API key.

    Gemini reports a bad key as HTTP 400 ``INVALID_ARGUMENT`` with the reason
    ``API_KEY_INVALID``, which LangChain classifies as an invalid request. Other providers
    answer 401. This class makes a bad Gemini key an authentication error, like theirs.
    """


FALLBACK_ERRORS: tuple[type[BaseException], ...] = (
    ModelRateLimitError,  # 429: rate limit or daily quota
    ModelAPIError,  # 5xx: the provider failed
    ModelTimeoutError,
    ModelConnectionError,
    ModelAuthenticationError,  # 401, and Gemini's bad-key 400 (GeminiInvalidKeyError)
    ModelPermissionDeniedError,  # 403: key blocked, or free tier unavailable
    TimeoutError,
    ConnectionError,  # the Ollama client raises this when Ollama isn't running
    httpx.TimeoutException,  # the Ollama client doesn't wrap its timeouts
)
"""Failures that make a request move on to the next model in the chain.

Bad requests (400), unknown models (404), prompts that are too long and programming errors
are not on the list: the next model would most likely fail the same way, and falling back
would hide the bug.
"""


def is_fallback_error(error: BaseException) -> bool:
    """True if ``error`` moves a request on to the next model."""
    return isinstance(error, FALLBACK_ERRORS)


def short_error(error: BaseException, limit: int = 160) -> str:
    """``"ErrorClass: first line of the message"``, cut to ``limit`` characters."""
    lines = str(error).strip().splitlines()
    text = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
    return text if len(text) <= limit else text[: limit - 3] + "..."
