"""Settings for the web search tool (`rag_system/settings/web_search.py`)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_system.settings import Settings, secret_field_paths, secret_value
from rag_system.settings.web_search import WebSearchSettings


def test_defaults() -> None:
    settings = WebSearchSettings()
    assert settings.tavily_api_key is None
    assert settings.timeout_seconds == 10
    assert settings.max_results == 10
    assert settings.cache_ttl_seconds == 3600
    assert settings.cache_max_entries == 256


def test_tavily_key_is_a_secret() -> None:
    assert "web_search.tavily_api_key" in secret_field_paths()


def test_tavily_key_is_read_from_its_usual_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-from-alias")
    assert secret_value(Settings().web_search.tavily_api_key) == "tvly-from-alias"


def test_canonical_name_beats_the_usual_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-from-alias")
    monkeypatch.setenv("RAG__WEB_SEARCH__TAVILY_API_KEY", "tvly-canonical")
    assert secret_value(Settings().web_search.tavily_api_key) == "tvly-canonical"


def test_key_is_hidden_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-do-not-print")
    settings = Settings()
    assert "tvly-do-not-print" not in repr(settings.web_search)
    assert "tvly-do-not-print" not in str(settings)


def test_values_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__WEB_SEARCH__TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("RAG__WEB_SEARCH__MAX_RESULTS", "4")
    monkeypatch.setenv("RAG__WEB_SEARCH__CACHE_TTL_SECONDS", "0")
    section = Settings().web_search
    assert (section.timeout_seconds, section.max_results, section.cache_ttl_seconds) == (3, 4, 0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", 0),
        ("timeout_seconds", 61),
        ("max_results", 0),
        # Tavily returns at most 20 results per search.
        ("max_results", 21),
        ("cache_ttl_seconds", -1),
        ("cache_max_entries", 0),
    ],
)
def test_out_of_range_values_are_rejected(field: str, value: int) -> None:
    with pytest.raises(ValidationError, match=field):
        WebSearchSettings.model_validate({field: value})
