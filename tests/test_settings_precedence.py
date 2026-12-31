"""Where settings come from, and which source wins.

Order, highest first: environment variables, `.env`, `config.yaml`, code defaults.
Within the environment and within `.env`, the canonical `RAG__<SECTION>__<FIELD>` name
wins over a legacy alias such as `KB_CHUNK_SIZE`.

Each test runs in an empty temporary folder, because `.env` and `config.yaml` are read
from the current working directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_system.settings import Settings, clear_settings_cache, get_settings


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8")


def _load() -> Settings:
    # conftest turns `.env` off for the test session; these tests turn it back on.
    # mypy only knows the field arguments of pydantic models, not `_env_file`.
    return Settings(_env_file=".env")  # type: ignore[call-arg]


def test_defaults_apply_when_nothing_is_set(workdir: Path) -> None:
    settings = _load()

    assert settings.retrieval.top_k == 5
    assert settings.retrieval.similarity_threshold == 0.3
    assert settings.retrieval.hybrid is True
    assert settings.chunking.strategy == "recursive"
    assert settings.llm.provider == "gemini"
    assert settings.llm.gemini_api_key is None
    assert settings.security.api_key is None


def test_each_source_beats_the_ones_below_it(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        workdir,
        "config.yaml",
        "retrieval:\n  top_k: 3\n  rrf_k: 20\n  hybrid: false\nchunking:\n  chunk_size: 300\n",
    )
    _write(workdir, ".env", "RAG__RETRIEVAL__TOP_K=7\nRAG__RETRIEVAL__RRF_K=30\n")
    monkeypatch.setenv("RAG__RETRIEVAL__TOP_K", "9")

    settings = _load()

    assert settings.retrieval.top_k == 9  # environment beats .env and config.yaml
    assert settings.retrieval.rrf_k == 30  # .env beats config.yaml
    assert settings.retrieval.hybrid is False  # config.yaml beats the default
    assert settings.chunking.chunk_size == 300  # other sections merge, too
    assert settings.retrieval.similarity_threshold == 0.3  # default


def test_legacy_names_are_read_from_the_environment(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    monkeypatch.setenv("KB_CHUNK_SIZE", "600")
    monkeypatch.setenv("MCP_SERVER_URL", "http://bus:8000")

    settings = _load()

    assert settings.llm.gemini_api_key is not None
    assert settings.llm.gemini_api_key.get_secret_value() == "env-gemini-key"
    assert settings.chunking.chunk_size == 600
    assert settings.legacy.bus_url == "http://bus:8000"


def test_legacy_names_are_read_from_dotenv(workdir: Path) -> None:
    _write(workdir, ".env", "API_KEY=dotenv-api-key\nKB_CHUNK_SIZE=650\n")
    _write(workdir, "config.yaml", "chunking:\n  chunk_size: 300\n")

    settings = _load()

    assert settings.security.api_key is not None
    assert settings.security.api_key.get_secret_value() == "dotenv-api-key"
    assert settings.chunking.chunk_size == 650  # a legacy name in .env beats config.yaml


def test_canonical_name_beats_legacy_name(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__CHUNKING__CHUNK_SIZE", "400")
    monkeypatch.setenv("KB_CHUNK_SIZE", "600")

    assert _load().chunking.chunk_size == 400


def test_legacy_name_in_environment_beats_canonical_name_in_dotenv(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(workdir, ".env", "RAG__CHUNKING__CHUNK_SIZE=400\n")
    monkeypatch.setenv("KB_CHUNK_SIZE", "600")

    assert _load().chunking.chunk_size == 600


def test_first_listed_legacy_name_wins(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # api.port lists PORT (set by hosting platforms) before MANAGER_API_PORT.
    monkeypatch.setenv("MANAGER_API_PORT", "8100")
    assert _load().api.port == 8100

    monkeypatch.setenv("PORT", "10000")
    assert _load().api.port == 10000


def test_empty_values_count_as_unset(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(workdir, ".env", "API_KEY=\nLANGFUSE_PUBLIC_KEY=\nRAG__RETRIEVAL__TOP_K=7\n")
    monkeypatch.setenv("RAG__RETRIEVAL__TOP_K", "")
    monkeypatch.setenv("KB_CHUNK_SIZE", "")

    settings = _load()

    assert settings.security.api_key is None
    assert settings.observability.langfuse_public_key is None
    assert settings.retrieval.top_k == 7  # the empty environment value doesn't hide .env
    assert settings.chunking.chunk_size == 500


def test_unrelated_dotenv_entries_are_ignored(workdir: Path) -> None:
    # GEMINI_MODEL was in the old .env.example but no code ever read it.
    _write(workdir, ".env", "GEMINI_MODEL=some-model\nSOMETHING_ELSE=1\n")

    assert _load().llm.model_name == "gemini-3-flash-preview"


def test_config_yaml_with_only_comments_is_fine(workdir: Path) -> None:
    _write(workdir, "config.yaml", "# nothing set here\n")

    assert _load().retrieval.top_k == 5


def test_get_settings_is_cached_until_cleared(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL__TOP_K", "8")
    first = get_settings()
    monkeypatch.setenv("RAG__RETRIEVAL__TOP_K", "9")

    assert get_settings() is first
    assert first.retrieval.top_k == 8

    clear_settings_cache()
    assert get_settings().retrieval.top_k == 9
