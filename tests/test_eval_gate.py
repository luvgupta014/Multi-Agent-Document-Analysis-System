"""The quality gate: fail when Recall@5 or MRR drops more than 0.02 below the baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_system.evaluation.errors import EvalInputError
from rag_system.evaluation.gate import (
    GATE_METRICS,
    GATE_TOLERANCE,
    Baseline,
    check_gate,
    gate_passed,
    load_baseline,
    write_baseline,
)

ROOT = Path(__file__).resolve().parent.parent


def _baseline(recall5: float = 0.80, mrr: float = 0.60) -> Baseline:
    return Baseline(
        created="2027-01-01T00:00:00Z",
        git_commit="abc1234",
        git_dirty=False,
        setup="current",
        config_hash="c0ffee",
        corpus_hash="corpus",
        golden_hash="golden",
        n_answerable=55,
        metrics={"recall@1": 0.4, "recall@5": recall5, "mrr": mrr, "ndcg@10": 0.6},
        results="eval/results/x",
    )


def test_the_gate_checks_recall_at_5_and_mrr_with_tolerance_0_02() -> None:
    assert GATE_METRICS == ("recall@5", "mrr")
    assert GATE_TOLERANCE == 0.02


@pytest.mark.parametrize(
    ("recall5", "mrr"),
    [(0.80, 0.60), (0.78, 0.58), (0.95, 0.70), (0.7818, 0.60)],
    ids=["equal", "exactly-0.02-lower", "better", "one-question-lower"],
)
def test_passes_within_tolerance(recall5: float, mrr: float) -> None:
    checks = check_gate({"recall@5": recall5, "mrr": mrr}, _baseline())

    assert gate_passed(checks)
    assert [c.metric for c in checks] == ["recall@5", "mrr"]


@pytest.mark.parametrize(
    ("recall5", "mrr", "failing"),
    [(0.779, 0.60, "recall@5"), (0.80, 0.5799, "mrr"), (0.95, 0.50, "mrr")],
    ids=["recall-drop", "mrr-drop", "mrr-drop-despite-better-recall"],
)
def test_fails_when_a_metric_drops_more_than_the_tolerance(
    recall5: float, mrr: float, failing: str
) -> None:
    checks = check_gate({"recall@5": recall5, "mrr": mrr}, _baseline())

    assert not gate_passed(checks)
    assert [c.metric for c in checks if not c.passed] == [failing]


def test_other_metrics_are_not_gated() -> None:
    checks = check_gate({"recall@1": 0.0, "recall@5": 0.80, "mrr": 0.60}, _baseline())

    assert gate_passed(checks)


def test_each_check_reports_the_drop() -> None:
    check = check_gate({"recall@5": 0.75, "mrr": 0.60}, _baseline())[0]

    assert check.baseline == pytest.approx(0.80)
    assert check.current == pytest.approx(0.75)
    assert check.drop == pytest.approx(0.05)


def test_baseline_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"

    write_baseline(path, _baseline())

    assert load_baseline(path) == _baseline()
    assert json.loads(path.read_text(encoding="utf-8"))["metrics"]["recall@5"] == 0.8


def test_missing_baseline_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="--update-baseline"):
        load_baseline(tmp_path / "nope.json")


def test_baseline_without_a_gate_metric_is_rejected(tmp_path: Path) -> None:
    data = _baseline().model_dump()
    del data["metrics"]["mrr"]
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(EvalInputError, match="mrr"):
        load_baseline(path)


def test_committed_baseline_is_valid() -> None:
    baseline = load_baseline(ROOT / "eval" / "baseline.json")

    assert baseline.n_answerable >= 50
    for metric in GATE_METRICS:
        assert 0.0 < baseline.metrics[metric] <= 1.0
    # The baseline points at the committed run that produced it.
    assert baseline.results is not None
    assert (ROOT / baseline.results / "results.json").is_file()
