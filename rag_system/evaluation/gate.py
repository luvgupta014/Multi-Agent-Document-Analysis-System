"""The retrieval quality gate and its baseline (``eval/baseline.json``).

The gate passes when Recall@5 and MRR are each no more than ``GATE_TOLERANCE`` below the
baseline. It never updates the baseline itself: that is the deliberate step
``rag eval retrieval --update-baseline``, reviewed like any other change.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from rag_system.evaluation.errors import EvalInputError

GATE_METRICS = ("recall@5", "mrr")
GATE_TOLERANCE = 0.02
"""Largest allowed drop. With 55 answerable questions, one question moving out of the top 5
lowers Recall@5 by 1/55 = 0.018, so a single unlucky question doesn't fail the gate."""


class Baseline(BaseModel):
    """The numbers the gate compares against, and where they came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    created: str
    git_commit: str
    git_dirty: bool
    setup: str
    config_hash: str
    corpus_hash: str
    golden_hash: str
    n_answerable: int
    metrics: dict[str, float]
    results: str | None = None
    """The results folder of the run that produced this baseline, relative to the repo."""

    @model_validator(mode="after")
    def _has_gate_metrics(self) -> Baseline:
        missing = [metric for metric in GATE_METRICS if metric not in self.metrics]
        if missing:
            raise ValueError(f"baseline metrics lack {', '.join(missing)}")
        return self


class GateCheck(BaseModel):
    """One metric compared with the baseline."""

    model_config = ConfigDict(frozen=True)

    metric: str
    baseline: float
    current: float
    drop: float
    passed: bool


def check_gate(
    current: Mapping[str, float], baseline: Baseline, tolerance: float = GATE_TOLERANCE
) -> list[GateCheck]:
    """Compare each gate metric of ``current`` with ``baseline``."""
    checks = []
    for metric in GATE_METRICS:
        drop = round(baseline.metrics[metric] - current[metric], 6)
        checks.append(
            GateCheck(
                metric=metric,
                baseline=baseline.metrics[metric],
                current=current[metric],
                drop=drop,
                passed=drop <= tolerance,
            )
        )
    return checks


def gate_passed(checks: list[GateCheck]) -> bool:
    return all(check.passed for check in checks)


def load_baseline(path: Path) -> Baseline:
    if not path.is_file():
        raise EvalInputError(
            f"no baseline at {path}. Create one with: rag eval retrieval --update-baseline"
        )
    try:
        return Baseline.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise EvalInputError(f"invalid baseline {path}:\n{exc}") from None


def write_baseline(path: Path, baseline: Baseline) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF on every OS, so a baseline written on Windows matches the committed bytes.
    path.write_text(baseline.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
