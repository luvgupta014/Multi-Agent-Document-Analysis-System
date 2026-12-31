"""`.env.example` documents every setting, and the committed config files stay safe.

These checks read the settings classes, so a field a later task adds is checked
without editing this file: document it in your section of `.env.example`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from rag_system.settings import Settings, secret_field_paths
from rag_system.settings.base import env_aliases

ROOT = Path(__file__).resolve().parent.parent
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")
ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _fields() -> list[tuple[str, str, list[str]]]:
    """(section, field, legacy names) for every settings field."""
    rows = []
    for section, section_field in Settings.model_fields.items():
        model = section_field.annotation
        assert isinstance(model, type)
        for name, field in model.model_fields.items():  # type: ignore[attr-defined]
            rows.append((section, name, list(env_aliases(field))))
    return rows


@pytest.mark.parametrize("section", list(Settings.model_fields))
def test_every_section_has_a_header(section: str) -> None:
    assert f"[{section}]" in ENV_EXAMPLE


@pytest.mark.parametrize(("section", "field", "aliases"), _fields())
def test_every_field_and_legacy_name_is_documented(
    section: str, field: str, aliases: list[str]
) -> None:
    assert f"RAG__{section.upper()}__{field.upper()}" in ENV_EXAMPLE
    for alias in aliases:
        assert re.search(rf"\b{alias}\b", ENV_EXAMPLE), f"{alias} is not in .env.example"


def test_secrets_in_the_example_are_empty() -> None:
    secret_names = set()
    for path in secret_field_paths():
        section, field = path.split(".")
        secret_names.add(f"RAG__{section.upper()}__{field.upper()}")
        model = Settings.model_fields[section].annotation
        secret_names.update(env_aliases(model.model_fields[field]))  # type: ignore[union-attr]

    for line in ENV_EXAMPLE.splitlines():
        match = ASSIGNMENT.match(line.strip())
        if match and match.group(1) in secret_names:
            assert match.group(2) == "", f"{match.group(1)} must be empty in .env.example"


def test_the_example_is_a_valid_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)

    Settings(_env_file=ROOT / ".env.example")  # type: ignore[call-arg]


def test_committed_config_yaml_sets_nothing() -> None:
    # Defaults live in rag_system/settings/<section>.py, which each task owns. A value
    # set here would silently override another task's default.
    assert yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) is None
