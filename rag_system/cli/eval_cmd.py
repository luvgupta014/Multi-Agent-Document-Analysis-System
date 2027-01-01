"""`rag eval`: measure retrieval and agent quality. Owners: Task 5, then Task 18."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

if TYPE_CHECKING:
    from rag_system.evaluation.gate import Baseline
    from rag_system.evaluation.runner import RunResult

app = typer.Typer(help="Measure retrieval and agent quality.", no_args_is_help=True)

GATE_FAILED = 1
CANNOT_RUN = 2


@app.command("retrieval")
def retrieval(
    gate: Annotated[
        bool,
        typer.Option(
            "--gate",
            help="Compare Recall@5 and MRR with the baseline; exit 1 if either drops by more "
            "than 0.02.",
        ),
    ] = False,
    matrix: Annotated[
        Path | None,
        typer.Option(help="Compare the setups in this file, such as eval/matrix.yaml."),
    ] = None,
    update_baseline: Annotated[
        bool,
        typer.Option("--update-baseline", help="Save this run's numbers as the new baseline."),
    ] = False,
    golden: Annotated[
        Path | None, typer.Option(help="Golden set. Default: evaluation.golden_path.")
    ] = None,
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus file. Default: evaluation.corpus_path.")
    ] = None,
    baseline: Annotated[
        Path | None, typer.Option(help="Baseline file. Default: evaluation.baseline_path.")
    ] = None,
    results_dir: Annotated[
        Path | None, typer.Option(help="Results folder. Default: evaluation.results_dir.")
    ] = None,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Write results.json and results.md.")
    ] = True,
) -> None:
    """Measure retrieval on a fresh temporary index of the eval corpus.

    Uses the current settings, or every setup of --matrix. Never reads chroma_db/.
    Exit codes: 0 done (gate passed), 1 gate failed, 2 the evaluation could not run.
    """
    if update_baseline and (gate or matrix is not None):
        raise typer.BadParameter(
            "use it alone: the baseline comes from one run of the current settings",
            param_hint="--update-baseline",
        )
    if gate and matrix is not None:
        raise typer.BadParameter("the gate checks the current settings only", param_hint="--gate")

    from pydantic_settings import SettingsError

    from rag_system.evaluation.corpus import load_corpus
    from rag_system.evaluation.errors import EvalError, EvalInputError
    from rag_system.evaluation.gate import load_baseline
    from rag_system.evaluation.golden import load_golden_set
    from rag_system.evaluation.matrix import CURRENT, Setup, load_matrix
    from rag_system.evaluation.report import git_state, metrics_table, save_run
    from rag_system.evaluation.runner import evaluate
    from rag_system.settings import get_settings

    try:
        settings = get_settings()
    except SettingsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=CANNOT_RUN) from None
    paths = settings.evaluation
    golden_path = golden or paths.golden_path
    baseline_path = baseline or paths.baseline_path

    previous: Baseline | None = None
    if gate:
        try:
            previous = load_baseline(baseline_path)
        except EvalInputError as exc:
            typer.echo(f"Gate failed: {exc}", err=True)
            raise typer.Exit(code=GATE_FAILED) from None

    try:
        golden_set = load_golden_set(golden_path)
        corpus_spec = load_corpus(corpus or paths.corpus_path)
        setups = load_matrix(matrix).setups if matrix is not None else (Setup(name=CURRENT),)
        typer.echo(
            f"Indexing {len(corpus_spec.files)} files into a temporary index; "
            f"{len(golden_set.questions)} questions, {len(setups)} setup(s).",
            err=True,
        )
        commit, dirty = git_state()
        run = evaluate(
            settings,
            golden_set,
            golden_path,
            corpus_spec,
            setups,
            git_commit=commit,
            git_dirty=dirty,
        )
    except EvalError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=CANNOT_RUN) from None

    typer.echo(metrics_table(run.setups))
    for setup in run.setups:
        if setup.unlabelled:
            typer.echo(
                f"Warning: in setup {setup.name!r}, no chunk contains the evidence of "
                f"{len(setup.unlabelled)} answerable question(s), counted as misses: "
                + ", ".join(setup.unlabelled),
                err=True,
            )

    folder: Path | None = None
    if save:
        folder = save_run(run, results_dir or paths.results_dir)
        typer.echo(f"Results: {folder}")

    if update_baseline:
        _write_baseline(run, baseline_path, folder)
    if previous is not None:
        _check(run, previous)


def _display_path(path: Path) -> str:
    """``path`` relative to the working directory when it is inside it, with / separators."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _write_baseline(run: RunResult, path: Path, folder: Path | None) -> None:
    from rag_system.evaluation.gate import Baseline, write_baseline

    setup = run.setups[0]
    write_baseline(
        path,
        Baseline(
            created=run.created,
            git_commit=run.git_commit,
            git_dirty=run.git_dirty,
            setup=setup.name,
            config_hash=setup.config_hash,
            corpus_hash=run.corpus["sha256"],
            golden_hash=run.golden["sha256"],
            n_answerable=setup.n_answerable,
            metrics=setup.metrics,
            results=_display_path(folder) if folder is not None else None,
        ),
    )
    typer.echo(f"Baseline written: {path}. Review and commit it with the change it measures.")


def _check(run: RunResult, previous: Baseline) -> None:
    from rag_system.evaluation.gate import check_gate, gate_passed
    from rag_system.evaluation.report import gate_report, newly_missed

    setup = run.setups[0]
    notes = []
    if setup.config_hash != previous.config_hash:
        notes.append(
            f"settings differ from the baseline's (config {setup.config_hash} vs {previous.config_hash})"
        )
    if run.golden["sha256"] != previous.golden_hash:
        notes.append("the golden set changed since the baseline")
    if run.corpus["sha256"] != previous.corpus_hash:
        notes.append("the corpus changed since the baseline")
    for note in notes:
        typer.echo(f"Note: {note}.")

    checks = check_gate(setup.metrics, previous)
    typer.echo(f"Quality gate against the baseline from commit {previous.git_commit}:")
    typer.echo(gate_report(checks), nl=False)
    if gate_passed(checks):
        typer.echo("Gate passed.")
        return
    lost = newly_missed(previous, setup)
    if lost:
        typer.echo("Questions in the baseline's top 5 that are not any more: " + ", ".join(lost))
    failed = ", ".join(check.metric for check in checks if not check.passed)
    typer.echo(f"Gate failed: {failed} dropped more than allowed.")
    raise typer.Exit(code=GATE_FAILED)


@app.command("agent", context_settings=STUB_CONTEXT)
def agent() -> None:
    """Answer quality, tool choice and cost (planned in Task 18)."""
    planned("eval agent", 18)
