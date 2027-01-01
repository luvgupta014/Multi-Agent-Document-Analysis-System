"""Build one chat model from a ``provider:model`` spec and the ``llm`` settings.

Each provider's LangChain package is imported only when a model of that provider is
built, so importing ``rag_system.llm.chat`` stays fast.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from rag_system.llm.chat.errors import MissingApiKeyError
from rag_system.llm.chat.fake import FakeChatModel
from rag_system.llm.chat.rate_limit import provider_rate_limiter
from rag_system.llm.chat.specs import ModelSpec
from rag_system.settings.llm import LLMSettings

KEY_NAMES = {
    "gemini": "GEMINI_API_KEY",
    "openai_compatible": "GROQ_API_KEY (or RAG__LLM__OPENAI_COMPATIBLE_API_KEY)",
}
"""Where each provider's key comes from, for error messages."""


def _missing_key(spec: ModelSpec) -> MissingApiKeyError:
    return MissingApiKeyError(f"no API key: set {KEY_NAMES[spec.provider]}")


def build_chat_model(spec: ModelSpec, llm: LLMSettings) -> BaseChatModel:
    """One chat model with its timeout, retries and the provider's shared rate limiter.

    Raises ``MissingApiKeyError`` when the provider needs a key that isn't set. Keys are
    always passed explicitly, so the provider packages never read other environment
    variables (such as ``GOOGLE_API_KEY``) behind the settings' back.
    """
    labels = {"rag_provider": spec.provider, "rag_model": spec.model}

    if spec.provider == "gemini":
        if llm.gemini_api_key is None:
            raise _missing_key(spec)
        from rag_system.llm.chat.gemini import GeminiChatModel

        # The keyword names are the fields' aliases: max_tokens sets max_output_tokens,
        # request_timeout sets timeout and retries sets max_retries.
        return GeminiChatModel(
            model=spec.model,
            api_key=llm.gemini_api_key,
            # Google's default. Gemini 3.5 Flash-Lite and newer ignore a temperature (with a
            # warning on every call), and Google advises the default for earlier Gemini 3.
            temperature=None,
            max_tokens=llm.max_tokens,
            request_timeout=llm.request_timeout_seconds,
            # Google's SDK counts attempts, and reads 0 as "its default of 5 retries".
            retries=llm.max_retries + 1,
            rate_limiter=provider_rate_limiter("gemini", llm.gemini_requests_per_minute),
            metadata=labels,
        )

    if spec.provider == "openai_compatible":
        if llm.openai_compatible_api_key is None:
            raise _missing_key(spec)
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=spec.model,
            api_key=llm.openai_compatible_api_key,
            base_url=llm.openai_compatible_base_url,
            temperature=llm.temperature,
            # Sent as max_completion_tokens, which Groq and OpenAI both accept.
            max_completion_tokens=llm.max_tokens,
            timeout=llm.request_timeout_seconds,
            max_retries=llm.max_retries,
            # Chat Completions is the API that OpenAI-compatible servers implement.
            use_responses_api=False,
            rate_limiter=provider_rate_limiter(
                "openai_compatible", llm.openai_compatible_requests_per_minute
            ),
            metadata=labels,
        )

    if spec.provider == "ollama":
        from rag_system.llm.chat.ollama import OllamaChatModel

        return OllamaChatModel(
            model=spec.model,
            base_url=llm.ollama_base_url,
            temperature=llm.temperature,
            num_predict=llm.max_tokens,
            client_kwargs={"timeout": llm.request_timeout_seconds},
            rate_limiter=provider_rate_limiter("ollama", llm.ollama_requests_per_minute),
            metadata=labels,
        )

    return FakeChatModel(model_name=spec.model, metadata=labels)
