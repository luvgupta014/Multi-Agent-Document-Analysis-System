"""Saving and printing results: ``eval/results/<timestamp>_<commit>/results.{json,md}``."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from rag_system.evaluation.gate import GATE_TOLERANCE, Baseline, GateCheck
from rag_system.evaluation.metrics import Spread
from rag_system.evaluation.runner import K_VALUES, RunResult, SetupResult, iter_misses

METRIC_COLUMNS = [*(f"recall@{k}" for k in K_VALUES), "mrr", "ndcg@10"]
HEADERS = [*(f"Recall@{k}" for k in K_VALUES), "MRR", "nDCG@10"]


def git_state(cwd: Path | None = None) -> tuple[str, bool]:
    """Short commit SHA of HEAD and whether tracked files have uncommitted changes.

    ``cwd`` defaults to this package's folder, so the commit is the one of the code that
    ran. Returns ``("unknown", False)`` outside a git checkout.
    """
    cwd = cwd or Path(__file__).resolve().parent
    try:
        commit = _git(["rev-parse", "--short", "HEAD"], cwd)
        dirty = bool(_git(["status", "--porcelain", "--untracked-files=no"], cwd))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, dirty


def _git(args: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
    )
    return completed.stdout.strip()


def run_folder_name(run: RunResult) -> str:
    created = datetime.strptime(run.created, "%Y-%m-%dT%H:%M:%SZ")
    return f"{created:%Y%m%dT%H%M%SZ}_{run.git_commit}"


def save_run(run: RunResult, results_dir: Path) -> Path:
    """Write results.json and results.md into a new folder; return the folder."""
    name = run_folder_name(run)
    folder = results_dir / name
    attempt = 1
    while folder.exists():  # two runs in the same second
        attempt += 1
        folder = results_dir / f"{name}-{attempt}"
    folder.mkdir(parents=True)
    json_text = run.model_dump_json(indent=2) + "\n"
    (folder / "results.json").write_text(json_text, encoding="utf-8", newline="\n")
    (folder / "results.md").write_text(markdown_report(run), encoding="utf-8", newline="\n")
    return folder


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _spread_cell(summary: Spread) -> str:
    if summary.n == 0:
        return "-"
    return f"{_fmt(summary.min)} / {_fmt(summary.median)} / {_fmt(summary.max)}"


def metrics_table(setups: Sequence[SetupResult]) -> str:
    """Markdown table with one row per setup: quality, speed and score spread."""
    header = [
        "Setup",
        *HEADERS,
        "p50 ms",
        "p95 ms",
        "Top sim. answerable (min / median / max)",
        "Top sim. unanswerable (min / median / max)",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for setup in setups:
        cells = [
            setup.name,
            *(_fmt(setup.metrics[m]) for m in METRIC_COLUMNS),
            _fmt(setup.latency_ms["p50"], 1),
            _fmt(setup.latency_ms["p95"], 1),
            _spread_cell(setup.best_similarity["answerable"]),
            _spread_cell(setup.best_similarity["unanswerable"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def newly_missed(baseline: Baseline, current: SetupResult, k: int = 5) -> list[str]:
    """Questions in the top ``k`` in the baseline's saved run but not in ``current``.

    Empty when the baseline's results folder isn't available.
    """
    if baseline.results is None:
        return []
    path = Path(baseline.results) / "results.json"
    try:
        previous_run = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    previous = next((s for s in previous_run.setups if s.name == baseline.setup), None)
    if previous is None:
        return []
    found_before = {
        q.id for q in previous.questions if q.first_relevant_rank and q.first_relevant_rank <= k
    }
    missed_now = {q.id for q in iter_misses(current, k)}
    return sorted(found_before & missed_now)


def gate_report(checks: Sequence[GateCheck]) -> str:
    lines = []
    for check in checks:
        verdict = "ok" if check.passed else "FAILED"
        lines.append(
            f"  {check.metric}: {check.current:.4f} vs baseline {check.baseline:.4f} "
            f"(drop {check.drop:+.4f}, allowed {GATE_TOLERANCE}) {verdict}"
        )
    return "\n".join(lines) + "\n"


def markdown_report(run: RunResult) -> str:
    dirty = " (uncommitted changes)" if run.git_dirty else ""
    out = [
        "# Retrieval evaluation",
        "",
        f"- Created: {run.created}",
        f"- Commit: `{run.git_commit}`{dirty}",
        (
            f"- Golden set: `{run.golden['path']}`, {run.golden['questions']} questions, "
            f"sha256 `{run.golden['sha256'][:12]}`"
        ),
        (
            f"- Corpus: `{run.corpus['path']}`, {len(run.corpus['files'])} files, "
            f"sha256 `{run.corpus['sha256'][:12]}`"
        ),
        (
            "- Metrics are averaged over answerable questions. Recall@k: share of questions "
            "with a relevant chunk in the top k. MRR: mean of 1/rank of the first relevant "
            "chunk in the top 10. Top sim.: the highest cosine similarity among a question's "
            "results."
        ),
        "",
        "## Summary",
        "",
        metrics_table(run.setups),
    ]
    for setup in run.setups:
        out += [
            f"## Setup `{setup.name}`",
            "",
            f"- Config hash: `{setup.config_hash}`",
            f"- Config: `{setup.config}`",
            f"- Index: {setup.index_chunks} chunks, built in {_fmt(setup.index_build_seconds, 1)} s",
            f"- Questions: {setup.n_answerable} answerable, {setup.n_unanswerable} unanswerable",
        ]
        if setup.unlabelled:
            out.append(
                "- **Labels not found in any chunk** (counted as misses): "
                + ", ".join(setup.unlabelled)
            )
        out += ["", "| Source | Questions | Recall@5 | MRR |", "|---|---|---|---|"]
        for source, row in setup.per_source.items():
            out.append(
                f"| {source} | {int(row['n'])} | {_fmt(row['recall@5'])} | {_fmt(row['mrr'])} |"
            )
        misses = list(iter_misses(setup, k=5))
        out += ["", f"Answerable questions missed in the top 5 ({len(misses)}):", ""]
        out += [
            f"- `{q.id}` (first relevant rank: {q.first_relevant_rank or 'none in top 10'})"
            for q in misses
        ] or ["- none"]
        out.append("")
    return "\n".join(out)
