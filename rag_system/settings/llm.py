"""Chat models, providers and keys. Owner in Wave 1: Task 13.

Two sets of fields live here:

- The **chat model fields** (``agent_model`` and below) configure the LangChain chat models
  in ``rag_system/llm/chat`` (Task 13). Each role names its model as ``provider:model``.
- The **legacy fields** (``provider``, ``model_name``, ``base_url``, ``openai_api_key``) are
  read only by the old factory (``rag_system/llm/factory.py``). Keep them, with the same
  meaning, until Task 17 removes that factory. ``temperature``, ``max_tokens`` and
  ``gemini_api_key`` are shared by both.
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import AfterValidator, Field, SecretStr

from rag_system.settings.base import EnvAlias, SettingsSection

ChatProvider = Literal["gemini", "openai_compatible", "ollama", "fake"]
"""Providers of the chat models in ``rag_system/llm/chat``."""

CHAT_PROVIDERS: tuple[ChatProvider, ...] = get_args(ChatProvider)

NO_FALLBACK = "none"
"""The ``fallback_models`` value that turns fallback off (an empty value means "unset")."""


def parse_model_spec(text: str) -> tuple[ChatProvider, str]:
    """Split ``"provider:model"`` at the first colon, so ``ollama:llama3.2:3b`` works.

    Raises ``ValueError`` for an unknown provider or a missing model name.
    """
    provider, separator, model = (part.strip() for part in text.partition(":"))
    if separator and model:
        for known in CHAT_PROVIDERS:
            if provider == known:
                return known, model
    raise ValueError(
        f"write the model as provider:model, with provider one of {', '.join(CHAT_PROVIDERS)} "
        "(for example gemini:gemini-3.5-flash-lite)"
    )


def split_model_specs(text: str) -> list[tuple[ChatProvider, str]]:
    """Parse a comma-separated list of model specs. ``"none"`` is the empty list."""
    if text.strip().lower() == NO_FALLBACK:
        return []
    return [parse_model_spec(part) for part in text.split(",") if part.strip()]


def _check_spec(value: str | None) -> str | None:
    if value is not None:
        parse_model_spec(value)
    return value


def _check_spec_list(value: str) -> str:
    split_model_specs(value)
    return value


ModelSpecText = Annotated[str, AfterValidator(_check_spec)]
OptionalModelSpecText = Annotated[str | None, AfterValidator(_check_spec)]


class LLMSettings(SettingsSection):
    """Which chat models answer questions, and how they are called."""

    # --- Chat models (rag_system/llm/chat, Task 13) ---

    agent_model: ModelSpecText = "gemini:gemini-3.5-flash-lite"
    """Model for the agent, as provider:model. Providers: gemini, openai_compatible, ollama, fake."""

    rewriter_model: OptionalModelSpecText = None
    """Model that rewrites follow-up questions. Unset: the agent's model."""

    judge_model: OptionalModelSpecText = None
    """Model that grades answers in the agent eval. Unset: the agent's model."""

    fallback_models: Annotated[str, AfterValidator(_check_spec_list)] = (
        "openai_compatible:openai/gpt-oss-120b"
    )
    """Comma-separated models tried in order when a model fails. "none" turns fallback off."""

    request_timeout_seconds: float = Field(default=30.0, gt=0)
    """Longest wait for one model response before it counts as a timeout."""

    max_retries: int = Field(default=1, ge=0, le=10)
    """Extra attempts at the same model before moving on to the next fallback."""

    gemini_requests_per_minute: int = Field(default=10, ge=0)
    """Most Gemini calls this process makes in any 60 seconds. 0: no limit."""

    openai_compatible_requests_per_minute: int = Field(default=10, ge=0)
    """Most openai_compatible calls this process makes in any 60 seconds. 0: no limit."""

    ollama_requests_per_minute: int = Field(default=0, ge=0)
    """Most Ollama calls this process makes in any 60 seconds. 0: no limit."""

    openai_compatible_base_url: str = "https://api.groq.com/openai/v1"
    """Endpoint of the openai_compatible provider. Default: Groq."""

    openai_compatible_api_key: Annotated[SecretStr | None, EnvAlias("GROQ_API_KEY")] = None
    """Key for the openai_compatible provider (a Groq key by default)."""

    ollama_base_url: str = "http://localhost:11434"
    """Endpoint of a local Ollama server."""

    # --- Shared by the chat models and the legacy factory ---

    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    """Sampling temperature: 0 is most repeatable. Gemini chat models use Google's default."""

    max_tokens: int = Field(default=2048, ge=1)
    """Longest answer, in tokens (thinking tokens count too)."""

    gemini_api_key: Annotated[SecretStr | None, EnvAlias("GEMINI_API_KEY")] = None
    """Gemini API key."""

    # --- Legacy factory only (rag_system/llm/factory.py; Task 17 removes these) ---

    provider: Literal["gemini", "openai", "ollama"] = "gemini"
    """Legacy chat model provider. Set model_name too when you change it."""

    model_name: str = "gemini-3-flash-preview"
    """Legacy model ID at the provider."""

    base_url: str | None = None
    """Legacy endpoint for Ollama or an OpenAI-compatible server. Unset: the provider's default."""

    openai_api_key: Annotated[SecretStr | None, EnvAlias("OPENAI_API_KEY")] = None
    """OpenAI (or compatible) API key for the legacy factory."""
