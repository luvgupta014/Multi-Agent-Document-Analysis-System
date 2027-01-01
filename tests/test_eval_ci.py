"""The retrieval-gate CI job, and the committed matrix that `--matrix` reads."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_system.evaluation.matrix import load_matrix

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def job() -> dict[str, Any]:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    return ci["jobs"]["retrieval-gate"]


def _run_text(job: dict[str, Any]) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_job_runs_the_gate_from_the_lockfile(job: dict[str, Any]) -> None:
    run = _run_text(job)

    assert "uv sync --locked" in run
    assert "rag eval retrieval --gate" in run


def test_job_needs_no_llm_and_no_secrets(job: dict[str, Any]) -> None:
    text = yaml.safe_dump(job)

    assert "secrets." not in text
    assert "API_KEY" not in text


def test_job_caches_the_embedding_model(job: dict[str, Any]) -> None:
    caches = [s for s in job["steps"] if s.get("uses", "").startswith("actions/cache@")]

    assert caches, "no actions/cache step"
    assert "huggingface" in caches[0]["with"]["path"]
    assert "all-MiniLM-L6-v2" in caches[0]["with"]["key"]


def test_job_uses_the_same_pinned_uv_as_the_other_jobs(job: dict[str, Any]) -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    version = re.search(r"ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)", dockerfile)
    setup = next(s for s in job["steps"] if "astral-sh/setup-uv" in s.get("uses", ""))

    assert version is not None
    assert setup["with"]["version"] == version.group(1)
    assert setup["with"]["enable-cache"] is True
    assert re.fullmatch(r"[0-9a-f]{40}", setup["uses"].split("@", 1)[1])


def test_committed_matrix_compares_dense_hybrid_and_reranker() -> None:
    matrix = load_matrix(ROOT / "eval" / "matrix.yaml")
    by_name = {setup.name: setup for setup in matrix.setups}

    assert by_name["dense"].retrieval == {"hybrid": False, "rerank": False}
    assert by_name["hybrid"].retrieval == {"hybrid": True, "rerank": False}
    assert by_name["hybrid+rerank"].retrieval == {"hybrid": True, "rerank": True}
