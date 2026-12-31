"""Repo hygiene checks (Task 2): reproducible installs and builds that can't leak secrets.

These tests read config files only. The end-to-end proof that `.env` stays out of
the image is the `docker` job in `.github/workflows/ci.yml`, which plants a fake
`.env` before building and then checks the image.
"""

from __future__ import annotations

import importlib
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _entries(path: Path) -> list[str]:
    """Non-empty, non-comment lines of an ignore/attributes file."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


@pytest.fixture(scope="module")
def pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


class TestPackaging:
    def test_build_backend_is_importable(self, pyproject: dict[str, Any]) -> None:
        backend = pyproject["build-system"]["build-backend"]
        assert backend == "setuptools.build_meta"
        importlib.import_module(backend)

    def test_lockfile_is_committed(self) -> None:
        assert (ROOT / "uv.lock").is_file()

    def test_python_version_is_pinned_to_312(self) -> None:
        assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"

    def test_dev_group_has_quality_tools(self, pyproject: dict[str, Any]) -> None:
        dev = " ".join(pyproject["dependency-groups"]["dev"])
        for tool in ("pytest", "ruff", "mypy", "pre-commit"):
            assert tool in dev, f"{tool} missing from the dev group"

    def test_single_source_of_dependencies(self) -> None:
        # pyproject.toml + uv.lock replace the old hand-pinned requirements file.
        assert not (ROOT / "requirements.txt").exists()

    def test_torch_comes_from_cpu_index(self, pyproject: dict[str, Any]) -> None:
        # The default Linux wheel from PyPI pulls several GB of CUDA libraries.
        uv = pyproject["tool"]["uv"]
        cpu = [i for i in uv["index"] if i["name"] == "pytorch-cpu"]
        assert cpu and cpu[0]["explicit"] is True
        assert uv["sources"]["torch"] == [{"index": "pytorch-cpu"}]


class TestDockerIgnore:
    REQUIRED = (".env", "venv/", ".venv/", ".git", "chroma_db/", "logs/", "data/*.db")

    def test_excludes_secrets_and_local_state(self) -> None:
        entries = _entries(ROOT / ".dockerignore")
        missing = [pattern for pattern in self.REQUIRED if pattern not in entries]
        assert not missing, f".dockerignore is missing {missing}"

    def test_env_variants_excluded_but_example_kept(self) -> None:
        entries = _entries(ROOT / ".dockerignore")
        assert ".env.*" in entries
        assert "!.env.example" in entries


class TestDockerfile:
    @staticmethod
    def _uv_sync_runs() -> list[str]:
        text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        joined = re.sub(r"\\\n\s*", " ", text)  # join continuation lines
        runs = [line.strip() for line in joined.splitlines() if line.strip().startswith("RUN")]
        return [run for run in runs if "uv sync" in run]

    def test_installs_only_locked_production_dependencies(self) -> None:
        runs = self._uv_sync_runs()
        assert runs, "Dockerfile does not install with uv sync"
        for run in runs:
            assert "--locked" in run and "--no-dev" in run, run

    def test_uv_cache_stays_out_of_the_image(self) -> None:
        # Otherwise every downloaded package is stored in the image a second time,
        # next to the installed copy. The old pip install used --no-cache-dir.
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        no_cache_env = re.search(r"UV_NO_CACHE=(1|true)", dockerfile)
        for run in self._uv_sync_runs():
            assert no_cache_env or "--mount=type=cache" in run or "--no-cache" in run, run


class TestGitIgnore:
    def test_ignores_secrets_local_state_and_tool_caches(self) -> None:
        entries = _entries(ROOT / ".gitignore")
        for pattern in (".env", ".venv/", "chroma_db/", ".mypy_cache/", ".ruff_cache/"):
            assert pattern in entries, f".gitignore is missing {pattern}"


class TestGitAttributes:
    def test_normalizes_line_endings(self) -> None:
        assert "* text=auto eol=lf" in _entries(ROOT / ".gitattributes")

    def test_binary_files_are_never_converted(self) -> None:
        entries = _entries(ROOT / ".gitattributes")
        for pattern in ("*.pdf binary", "*.db binary", "*.docx binary"):
            assert pattern in entries


class TestPreCommit:
    def test_hooks_cover_ruff_format_and_gitleaks(self) -> None:
        import yaml

        config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hook_ids = {hook["id"] for repo in config["repos"] for hook in repo["hooks"]}
        assert {"ruff-check", "ruff-format", "gitleaks"} <= hook_ids
