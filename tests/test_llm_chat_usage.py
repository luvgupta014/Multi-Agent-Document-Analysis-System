"""Token usage from responses, and cost estimates from `rag_system/llm/pricing.yaml`."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from rag_system.llm.chat import (
    FakeChatModel,
    ModelSpec,
    UsageTracker,
    chain_specs,
    estimate_cost,
    load_pricing,
    with_fallbacks,
)
from rag_system.settings.llm import LLMSettings


def _reply(text: str, input_tokens: int, output_tokens: int) -> AIMessage:
    return AIMessage(
        text,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def test_cost_is_tokens_times_the_list_price() -> None:
    # gemini-3.5-flash-lite: $0.30 per 1M input tokens, $2.50 per 1M output tokens.
    cost = estimate_cost("gemini", "gemini-3.5-flash-lite", 1_000_000, 100_000)

    assert cost == pytest.approx(0.30 + 0.25)


def test_a_small_call_costs_a_fraction_of_a_cent() -> None:
    # openai/gpt-oss-120b on Groq: $0.33 in, $0.71 out per 1M tokens.
    cost = estimate_cost("openai_compatible", "openai/gpt-oss-120b", 1200, 300)

    assert cost == pytest.approx(1200 * 0.33e-6 + 300 * 0.71e-6)


def test_an_unknown_model_has_no_estimate() -> None:
    assert estimate_cost("gemini", "gemini-99-ultra", 10, 10) is None
    assert estimate_cost("openai_compatible", "some/other-model", 10, 10) is None


def test_local_and_fake_models_are_free() -> None:
    assert estimate_cost("ollama", "llama3.2:3b", 5000, 5000) == 0.0
    assert estimate_cost("fake", "anything", 5000, 5000) == 0.0


def test_the_price_list_covers_the_default_models() -> None:
    prices = load_pricing()
    defaults = chain_specs(LLMSettings(), "agent")

    assert prices.checked <= date.today()
    for spec in defaults:
        assert estimate_cost(spec.provider, spec.model, 1, 1) is not None, str(spec)
    for provider in prices.providers.values():
        assert provider.source


def test_a_price_list_with_negative_prices_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "checked: 2027-01-01\n"
        "providers:\n"
        "  gemini:\n"
        "    source: test\n"
        "    models:\n"
        "      m: {input: -1, output: 1}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_pricing(path)


def test_the_tracker_records_tokens_and_cost_per_call() -> None:
    tracker = UsageTracker()
    model = FakeChatModel(
        model_name="counter",
        script=[_reply("a", 100, 10), _reply("b", 200, 20)],
        metadata={"rag_provider": "gemini", "rag_model": "gemini-3.5-flash-lite"},
    )

    model.invoke("one", config={"callbacks": [tracker]})
    model.invoke("two", config={"callbacks": [tracker]})

    assert [(c.label, c.input_tokens, c.output_tokens) for c in tracker.calls] == [
        ("gemini:gemini-3.5-flash-lite", 100, 10),
        ("gemini:gemini-3.5-flash-lite", 200, 20),
    ]
    assert all(c.error is None for c in tracker.calls)
    assert all(c.seconds >= 0 for c in tracker.calls)
    totals = tracker.totals()
    assert totals["gemini:gemini-3.5-flash-lite"].calls == 2
    assert totals["gemini:gemini-3.5-flash-lite"].input_tokens == 300
    assert totals["gemini:gemini-3.5-flash-lite"].output_tokens == 30
    assert tracker.total_cost_usd == pytest.approx(300 * 0.30e-6 + 30 * 2.50e-6)


def test_the_tracker_records_which_model_failed_and_which_answered() -> None:
    tracker = UsageTracker()
    primary = FakeChatModel(
        model_name="primary", script=[ModelRateLimitError("429 quota exceeded")]
    )
    backup = FakeChatModel(model_name="backup", script=[_reply("ok", 5, 1)])

    with_fallbacks(primary, [backup]).invoke("hi", config={"callbacks": [tracker]})

    first, second = tracker.calls
    assert first.spec == ModelSpec("fake", "primary")
    assert isinstance(first.error, ModelRateLimitError)
    assert first.input_tokens == 0
    assert second.spec == ModelSpec("fake", "backup")
    assert second.error is None
    assert second.output_tokens == 1
    assert tracker.answered_by is second


def test_unknown_models_count_tokens_but_not_cost() -> None:
    tracker = UsageTracker()
    model = FakeChatModel(
        script=[_reply("a", 10, 10)],
        metadata={"rag_provider": "gemini", "rag_model": "gemini-99-ultra"},
    )

    model.invoke("x", config={"callbacks": [tracker]})

    assert tracker.calls[0].cost_usd is None
    assert tracker.total_cost_usd == 0.0
    assert tracker.totals()["gemini:gemini-99-ultra"].input_tokens == 10
