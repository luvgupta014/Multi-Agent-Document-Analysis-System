"""Invalid configuration fails at startup with a clear message."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsError

from rag_system.settings import InvalidSettingsError, Settings, get_settings

SECTIONS = {
    "llm",
    "embedding",
    "retrieval",
    "chunking",
    "security",
    "api",
    "storage",
    "observability",
    "sql_tool",
    "web_search",
    "agent",
    "evaluation",
    "legacy",
}


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _error_locations(exc: ValidationError) -> list[tuple[str | int, ...]]:
    return [error["loc"] for error in exc.errors()]


def test_every_section_is_registered() -> None:
    assert set(Settings.model_fields) == SECTIONS


@pytest.mark.parametrize(
    ("variable", "value", "location"),
    [
        ("RAG__RETRIEVAL__TOP_K", "0", ("retrieval", "top_k")),
        ("RAG__RETRIEVAL__SIMILARITY_THRESHOLD", "1.5", ("retrieval", "similarity_threshold")),
        ("RAG__CHUNKING__CHUNK_SIZE", "0", ("chunking", "chunk_size")),
        ("RAG__CHUNKING__STRATEGY", "by-magic", ("chunking", "strategy")),
        ("RAG__LLM__PROVIDER", "nope", ("llm", "provider")),
        ("RAG__SECURITY__INJECTION_FILTER_MODE", "shout", ("security", "injection_filter_mode")),
        ("RAG__API__RATE_LIMIT_PER_MINUTE", "-1", ("api", "rate_limit_per_minute")),
        ("RAG__API__PORT", "not-a-number", ("api", "port")),
    ],
)
def test_invalid_values_are_rejected(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, variable: str, value: str, location: tuple[str]
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    assert location in _error_locations(exc_info.value)


def test_top_k_zero_in_config_yaml_is_rejected(workdir: Path) -> None:
    (workdir / "config.yaml").write_text("retrieval:\n  top_k: 0\n", encoding="utf-8")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    assert ("retrieval", "top_k") in _error_locations(exc_info.value)


def test_misspelled_field_is_rejected(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL__TOPK", "3")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    assert ("retrieval", "topk") in _error_locations(exc_info.value)


def test_misspelled_section_in_config_yaml_is_rejected(workdir: Path) -> None:
    (workdir / "config.yaml").write_text("retreival:\n  top_k: 3\n", encoding="utf-8")

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    assert ("retreival",) in _error_locations(exc_info.value)


def test_secrets_in_config_yaml_are_rejected_without_echoing_them(workdir: Path) -> None:
    (workdir / "config.yaml").write_text(
        "llm:\n  gemini_api_key: yaml-secret-123\nsecurity:\n  api_key: yaml-secret-456\n",
        encoding="utf-8",
    )

    with pytest.raises(SettingsError) as exc_info:
        Settings()

    message = str(exc_info.value)
    assert "llm.gemini_api_key" in message
    assert "security.api_key" in message
    assert "yaml-secret" not in message


def test_log_level_is_case_insensitive(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "debug")

    assert Settings().observability.log_level == "DEBUG"


def test_settings_are_read_only() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.retrieval.top_k = 9  # type: ignore[misc]


def test_get_settings_error_names_the_field_but_not_the_value(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A typo in a secret's name must not print the secret.
    monkeypatch.setenv("RAG__LLM__GEMINI_KEY", "sk-typo-secret-789")
    monkeypatch.setenv("RAG__RETRIEVAL__TOP_K", "0")

    with pytest.raises(InvalidSettingsError) as exc_info:
        get_settings()

    message = str(exc_info.value)
    assert "llm.gemini_key" in message
    assert "retrieval.top_k" in message
    assert "sk-typo-secret-789" not in message
    # The original pydantic error holds the input values, so it isn't chained.
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
