"""Evaluation settings. Owners: Task 5 (Wave 1), then Task 18."""

from __future__ import annotations

from pathlib import Path

from rag_system.settings.base import SettingsSection


class EvaluationSettings(SettingsSection):
    """Where the retrieval evaluation finds its inputs and writes its results.

    Paths are relative to the working directory, like the other settings. The
    ``rag eval retrieval`` options of the same names override them for one run.
    """

    golden_path: Path = Path("eval/golden_qa.yaml")
    """Questions with evidence labels."""
    corpus_path: Path = Path("eval/corpus.yaml")
    """Documents the evaluation indexes into a temporary index."""
    baseline_path: Path = Path("eval/baseline.json")
    """Numbers the quality gate compares against; written by --update-baseline."""
    results_dir: Path = Path("eval/results")
    """Each run writes a <timestamp>_<commit> folder here."""
