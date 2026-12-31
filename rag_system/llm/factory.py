"""
LLM factory — builds the right backend from the `llm` settings.

Usage:
    from rag_system.llm.factory import create_llm
    llm = create_llm()             # uses get_settings()
    answer = llm.generate(prompt)
"""

from __future__ import annotations

from typing import Any

from rag_system.settings import Settings, get_settings, secret_value

from .base import BaseLLM, LLMConfig, LLMError


def create_llm(cfg: Settings | dict[str, Any] | None = None) -> BaseLLM:
    """
    Instantiate an LLM from the settings.

    `cfg` is normally a `Settings` object (default: get_settings()). Reads:
        llm.provider      (gemini | openai | ollama)
        llm.model_name
        llm.temperature
        llm.max_tokens
        llm.base_url      (optional — Ollama / OpenAI-compatible)

    A plain dict in the old config.yaml shape ({"llm": {...}}, or the older
    {"gemini": {...}}) is still accepted; the legacy tests use it.

    API keys always come from the settings (environment or .env), never from `cfg`:
        GEMINI_API_KEY    for provider=gemini
        OPENAI_API_KEY    for provider=openai
    """
    settings = cfg if isinstance(cfg, Settings) else get_settings()

    if isinstance(cfg, dict):
        llm_cfg = cfg.get("llm", {})
        # Fall back to legacy `gemini` section for backwards compatibility
        legacy = cfg.get("gemini", {})
        provider = str(llm_cfg.get("provider", "gemini")).lower()
        model_name = llm_cfg.get("model_name") or legacy.get("model_name", "gemini-3-flash-preview")
        temperature = float(llm_cfg.get("temperature", legacy.get("temperature", 0.3)))
        max_tokens = int(llm_cfg.get("max_tokens", legacy.get("max_output_tokens", 2048)))
        base_url = llm_cfg.get("base_url")
    else:
        provider = settings.llm.provider
        model_name = settings.llm.model_name
        temperature = settings.llm.temperature
        max_tokens = settings.llm.max_tokens
        base_url = settings.llm.base_url

    if provider == "gemini":
        api_key = secret_value(settings.llm.gemini_api_key)
        config = LLMConfig(
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )
        from .gemini import GeminiLLM

        return GeminiLLM(config)

    elif provider == "openai":
        api_key = secret_value(settings.llm.openai_api_key)
        config = LLMConfig(
            provider=provider,
            model_name=model_name or "gpt-4o-mini",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=base_url,
        )
        from .openai_llm import OpenAILLM

        return OpenAILLM(config)

    elif provider == "ollama":
        config = LLMConfig(
            provider=provider,
            model_name=model_name or "llama3.2",
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=base_url or "http://localhost:11434",
        )
        from .ollama import OllamaLLM

        return OllamaLLM(config)

    else:
        raise LLMError(f"Unknown LLM provider: '{provider}'. Valid options: gemini, openai, ollama")
