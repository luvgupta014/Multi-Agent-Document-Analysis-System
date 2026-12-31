"""Secrets never show up in repr, logs or `rag config show`.

Every `SecretStr` field in every section gets its own value here, so a secret that a
later task adds is covered without editing this file.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from loguru import logger
from typer.testing import CliRunner

from rag_system.cli import app
from rag_system.settings import Settings, get_settings, secret_field_paths

MASK = "**********"


@pytest.fixture
def secrets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Set every secret through its canonical variable; return the values."""
    values = []
    for index, path in enumerate(secret_field_paths()):
        section, field = path.split(".")
        value = f"top-secret-{index}-{field}"
        monkeypatch.setenv(f"RAG__{section.upper()}__{field.upper()}", value)
        values.append(value)
    return values


@pytest.fixture
def captured_logs() -> Iterator[list[str]]:
    lines: list[str] = []
    handler_id = logger.add(lines.append, level="DEBUG", format="{message}")
    yield lines
    logger.remove(handler_id)


def test_the_known_secrets_are_secret_fields() -> None:
    assert {
        "llm.gemini_api_key",
        "llm.openai_api_key",
        "security.api_key",
        "observability.langfuse_public_key",
        "observability.langfuse_secret_key",
    } <= set(secret_field_paths())


def test_secrets_are_loaded(secrets: list[str]) -> None:
    settings = Settings()

    for path, value in zip(secret_field_paths(), secrets, strict=True):
        section, field = path.split(".")
        secret = getattr(getattr(settings, section), field)
        assert secret.get_secret_value() == value


def test_repr_and_str_hide_secrets(secrets: list[str]) -> None:
    settings = Settings()
    texts = [repr(settings), str(settings), settings.model_dump_json()]
    texts += [repr(getattr(settings, section)) for section in Settings.model_fields]

    for text in texts:
        for value in secrets:
            assert value not in text
    assert MASK in repr(settings)


def test_logs_hide_secrets(secrets: list[str], captured_logs: list[str]) -> None:
    settings = Settings()

    logger.info("settings: {}", settings)
    logger.info(f"llm: {settings.llm}, security: {settings.security!r}")
    logger.debug("dump: {}", settings.model_dump())

    joined = "\n".join(captured_logs)
    assert MASK in joined
    for value in secrets:
        assert value not in joined


def test_config_show_hides_secrets(secrets: list[str]) -> None:
    result = CliRunner().invoke(app, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert MASK in result.output
    for value in secrets:
        assert value not in result.output


def test_config_show_marks_unset_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    result = CliRunner().invoke(app, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert "gemini_api_key: null" in result.output
    assert get_settings().llm.gemini_api_key is None
