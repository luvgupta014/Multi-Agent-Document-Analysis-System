# 0013. LangChain chat models with a fallback chain, one error rule and per-provider rate limits

- **Status:** Accepted
- **Date:** 2027-01-01
- **Task:** 13

## Context

- The legacy LLM layer (`rag_system/llm/`) returns plain strings from one provider. It can't call tools, and its Gemini backend uses `google-generativeai`, whose support has ended.
- The agent (Task 14) needs a chat model that supports tool calling, async calls and streaming, and that LangGraph can use directly.
- The project runs on free tiers. Gemini's free tier has low per-minute and per-day limits, counted per project and shown only in AI Studio. Groq's free plan lists 10 requests per minute and 100 per day for `openai/gpt-oss-120b` (console.groq.com/docs/rate-limits, checked 2027-01-01). A demo must keep answering when one provider says no.
- `langchain-core` 1.9.8 defines standard error classes (`ModelRateLimitError` for 429, `ModelAPIError` for 5xx, `ModelTimeoutError`, `ModelAuthenticationError` and others). `langchain-google-genai` 4.6.1 and `langchain-openai` 1.8.11 raise them; `langchain-ollama` 1.2.0 doesn't.
- A real call with a broken Gemini key (2027-01-01) returned `400 INVALID_ARGUMENT` with the reason `API_KEY_INVALID`, which LangChain classifies as an invalid request, not as an authentication error.

## Decision

1. **Chat models are LangChain `BaseChatModel`s,** built by `create_chat_model(settings, role)` in `rag_system/llm/chat/`. Four providers: `gemini` (`langchain-google-genai`), `openai_compatible` (`langchain-openai`, Groq's endpoint by default), `ollama` and `fake`.
2. **Each role (`agent`, `rewriter`, `judge`) names its model as `provider:model`** in the `llm` settings. The rewriter and the judge default to the agent's model. `llm.fallback_models` lists the fallbacks, in order, for every role.
3. **Fallback uses LangChain's `.with_fallbacks()`** with one list of error classes, `FALLBACK_ERRORS`: rate limits, server errors, timeouts, lost connections, rejected keys (401) and denied permission (403). Bad requests, unknown models and prompts that are too long don't fall back.
4. **Provider quirks are fixed at the provider,** so the rule stays one list: `GeminiChatModel` raises `GeminiInvalidKeyError` (an authentication error) for Gemini's bad-key 400, and `OllamaChatModel` raises the standard classes for Ollama's 429 and 5xx.
5. **Each provider gets one rate limiter per process,** a sliding window of N calls per 60 seconds (`llm.<provider>_requests_per_minute`), passed to the models as LangChain's `rate_limiter`.
6. **Timeouts and retries are explicit:** `llm.request_timeout_seconds` (30) and `llm.max_retries` (1 retry per model before the next fallback).
7. **The default agent model is a stable model,** `gemini:gemini-3.5-flash-lite`, with `openai_compatible:openai/gpt-oss-120b` on Groq as the fallback.

## Alternatives considered

- **Keep the legacy `BaseLLM.generate(prompt) -> str` interface and add tool calling to it.** It would mean writing our own message, tool-call and streaming types, which LangGraph wouldn't understand.
- **Our own fallback loop instead of `.with_fallbacks()`.** It would be a few lines of code, but `.with_fallbacks()` already forwards `bind_tools()` and `with_structured_output()` to every model in the chain, and traces show each attempt.
- **Fall back on every error.** This hides bugs: a malformed tool schema would silently move all traffic to the fallback and use up its 100 requests a day.
- **Fall back only on 429, 5xx and timeouts,** as the plan's guidance says. A revoked, leaked or mistyped key would then take the demo down, and the plan's own demo (a broken Gemini key, and the fallback answers) couldn't work.
- **LangChain's `InMemoryRateLimiter`.** Its token bucket starts empty, so the first call of every process waits `60 / RPM` seconds. Measured at 10 RPM: 6.02 s for its first `acquire()`, against 0.00 s for the sliding window. Every `rag llm ping` and the first question after each restart would pay that wait.
- **One rate limiter per model.** That matches how Gemini counts, but the plan asks for one per provider. Per provider is stricter, so it can only cause waits, never 429s.
- **A preview model as the default** (the legacy default is `gemini-3-flash-preview`). Preview models get lower limits and can be retired at short notice.

## Consequences

- Task 14 builds the agent on `create_chat_model(settings, "agent")` and tests it with `FakeChatModel`. Task 15 uses the `rewriter` role and Task 18 the `judge` role.
- `UsageTracker` records tokens, time, cost and errors of each call, for `rag llm ping` now and for metrics (Task 23) and quotas (Task 21) later.
- Prices in `rag_system/llm/pricing.yaml` must be checked by hand when a model changes.
- `GeminiChatModel` and `OllamaChatModel` override four methods of their LangChain parents (`_generate`, `_agenerate`, `_stream`, `_astream`). A major version of those packages could rename them; the tests in `tests/test_llm_chat_fallback.py` would fail first.
- The rate limits hold within one process only. Several workers with the same key each get the full allowance.
- Gemini chat models are sent no temperature: Gemini 3.5 Flash-Lite and newer ignore it with a warning on every call.
