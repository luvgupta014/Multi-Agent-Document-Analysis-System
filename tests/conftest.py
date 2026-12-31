"""Shared test setup. Only the integrator edits this file (see PARALLEL.md).

Tests must see the same configuration on every machine. CI has no `.env` file and no
`RAG__` variables, so a developer's local `.env` and shell variables are kept out here:

- `Settings` never reads `.env` in tests. A test that needs a dotenv file passes it
  explicitly, for example `Settings(_env_file=tmp_path / ".env")`.
- `RAG__*` variables and the legacy names that settings fields accept (`GEMINI_API_KEY`,
  `API_KEY`, `PORT` ...) are removed from the environment before tests are collected,
  because some legacy modules read the settings when they are imported.
- Every test starts and ends with an empty `get_settings()` cache, so values a test puts
  into `os.environ` are picked up.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from rag_system.settings import Settings, clear_settings_cache, env_alias_names

Settings.model_config["env_file"] = None

_LEGACY_NAMES = {name.upper() for name in env_alias_names()}
for _name in list(os.environ):
    if _name.upper().startswith("RAG__") or _name.upper() in _LEGACY_NAMES:
        del os.environ[_name]


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    clear_settings_cache()
    yield
    clear_settings_cache()
