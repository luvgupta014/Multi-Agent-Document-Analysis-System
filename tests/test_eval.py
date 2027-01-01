"""eval/run_eval.py, now a thin wrapper around `rag eval retrieval`.

Task 5 moved the metric functions to rag_system.evaluation.metrics (tested in
test_eval_metrics.py) and replaced chunk-ID labels with evidence quotes
(test_eval_golden.py). Task 18 removes the Ragas step kept here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

EVAL_DIR = Path(__file__).parent.parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import run_eval


def test_wrapper_runs_rag_eval_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_app(args: list[str], standalone_mode: bool) -> int:
        calls.append({"args": args, "standalone_mode": standalone_mode})
        return 0

    monkeypatch.setattr(run_eval, "app", fake_app)

    assert run_eval.main(["--no-ragas"]) == 0
    assert calls == [{"args": ["eval", "retrieval"], "standalone_mode": False}]


def test_wrapper_passes_on_a_failing_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_eval, "app", lambda args, standalone_mode: 2)

    assert run_eval.main(["--no-ragas"]) == 2


def test_ragas_step_is_skipped_when_ragas_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ragas", None)  # makes `import ragas` fail

    result = run_eval.run_ragas_eval([], vector_store=None)

    assert result["skipped"] is True
