"""`rag eval retrieval` end to end: a temporary Chroma index of a tiny corpus, a fake
embedding model (no download), results on disk, the baseline and the gate."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rag_system.cli import app
from rag_system.knowledge_base import retriever as retriever_module
from rag_system.knowledge_base import vector_store as vs_module

ANSI = re.compile(r"\x1b\[[0-9;]*m")
KEYWORDS = ("solar", "wind", "churn", "cost")
DOCUMENTS = {
    "solar.txt": "Solar panels convert sunlight directly into electricity.",
    "wind.txt": "Wind turbines convert kinetic energy into electricity.",
    "churn.txt": "The churn model reached an AUC-ROC: 0.89 in Q3.",
    "costs.txt": "Serving costs were a total of $18,300 per month.",
}
QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "solar",
        "question": "How do solar panels make electricity?",
        "answer": "From sunlight.",
        "source": "solar.txt",
        "evidence": ["convert sunlight directly"],
    },
    {
        "id": "wind",
        "question": "What do wind turbines convert?",
        "answer": "Kinetic energy.",
        "source": "wind.txt",
        "evidence": ["convert kinetic energy"],
    },
    {
        "id": "churn",
        "question": "What AUC-ROC did the churn model reach?",
        "answer": "0.89",
        "source": "churn.txt",
        "evidence": ["AUC-ROC: 0.89"],
    },
    {
        "id": "q1-churn",
        "question": "What AUC-ROC did the churn model reach in Q1?",
        "answerable": False,
        "note": "Only Q3 is reported.",
    },
]

runner = CliRunner()


class FakeEmbeddingModel:
    """One direction per keyword plus a small shared component."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            vec = np.array([float(k in lowered) for k in KEYWORDS] + [0.1])
            vectors.append(vec / np.linalg.norm(vec))
        return np.array(vectors)

    def get_sentence_embedding_dimension(self) -> int:
        return len(KEYWORDS) + 1


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tiny eval setup in tmp_path; Chroma's temp folders go to tmp_path/tmp."""
    monkeypatch.setattr(vs_module, "SentenceTransformer", FakeEmbeddingModel)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG__STORAGE__CHROMA_DIR", str(tmp_path / "persistent_index"))

    docs = tmp_path / "docs"
    docs.mkdir()
    for name, text in DOCUMENTS.items():
        (docs / name).write_text(text, encoding="utf-8")
    _write_yaml(tmp_path / "corpus.yaml", {"base_dir": "docs", "documents": list(DOCUMENTS)})
    _write_golden(tmp_path / "golden.yaml", QUESTIONS)
    _write_yaml(
        tmp_path / "matrix.yaml",
        {
            "setups": [
                {"name": "dense", "retrieval": {"hybrid": False}},
                {"name": "hybrid", "retrieval": {"hybrid": True, "rrf_k": 60}},
            ]
        },
    )
    return tmp_path


def _write_yaml(path: Path, data: Any) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _write_golden(path: Path, questions: list[dict[str, Any]]) -> None:
    _write_yaml(path, {"version": 2, "questions": questions})


def _invoke(project: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(
        app,
        [
            "eval",
            "retrieval",
            "--golden",
            str(project / "golden.yaml"),
            "--corpus",
            str(project / "corpus.yaml"),
            "--baseline",
            str(project / "baseline.json"),
            "--results-dir",
            str(project / "results"),
            *args,
        ],
    )
    return result.exit_code, ANSI.sub("", result.output)


def _result_files(project: Path) -> list[Path]:
    return sorted((project / "results").glob("*/results.json"))


def test_a_run_prints_metrics_and_saves_json_and_markdown(project: Path) -> None:
    code, output = _invoke(project)

    assert code == 0, output
    assert "Recall@5" in output
    assert "MRR" in output
    [result_file] = _result_files(project)
    run = json.loads(result_file.read_text(encoding="utf-8"))
    assert run["git_commit"]
    assert len(run["setups"]) == 1
    setup = run["setups"][0]
    assert re.fullmatch(r"[0-9a-f]{12}", setup["config_hash"])
    assert set(setup["metrics"]) >= {
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "mrr",
        "ndcg@10",
    }
    assert setup["n_answerable"] == 3
    assert setup["n_unanswerable"] == 1
    assert {"p50", "p95"} <= set(setup["latency_ms"])
    assert {"answerable", "unanswerable"} == set(setup["best_similarity"])
    assert (result_file.parent / "results.md").is_file()
    # Folder name: <UTC timestamp>_<commit>.
    assert re.fullmatch(r"\d{8}T\d{6}Z_\w+", result_file.parent.name)


def test_update_baseline_then_the_gate_passes(project: Path) -> None:
    code, output = _invoke(project, "--update-baseline")
    assert code == 0, output
    baseline = json.loads((project / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["metrics"]["recall@5"] == 1.0
    assert Path(baseline["results"]).name == _result_files(project)[0].parent.name

    code, output = _invoke(project, "--gate", "--no-save")

    assert code == 0, output
    assert "Gate passed" in output


def test_the_gate_fails_when_a_label_is_no_longer_found(project: Path) -> None:
    assert _invoke(project, "--update-baseline")[0] == 0
    # A chunking change that splits a quote shows up as an answerable question
    # with no relevant chunk: it counts as a miss, and Recall@5 drops.
    lost = {
        "id": "lost",
        "question": "How much does serving cost?",
        "answer": "$18,300 per month.",
        "source": "costs.txt",
        "evidence": ["a sentence that no chunk contains"],
    }
    _write_golden(project / "golden.yaml", [*QUESTIONS, lost])

    code, output = _invoke(project, "--gate", "--no-save")

    assert code == 1, output
    assert "Gate failed" in output
    assert "recall@5" in output
    assert "lost" in output  # the unlabelled question is named


def test_the_gate_without_a_baseline_fails_and_names_the_fix(project: Path) -> None:
    code, output = _invoke(project, "--gate", "--no-save")

    assert code == 1
    assert "--update-baseline" in output


def test_matrix_compares_every_setup_on_one_index(project: Path) -> None:
    code, output = _invoke(project, "--matrix", str(project / "matrix.yaml"))

    assert code == 0, output
    assert re.search(r"^\| dense ", output, re.MULTILINE)
    assert re.search(r"^\| hybrid ", output, re.MULTILINE)
    run = json.loads(_result_files(project)[0].read_text(encoding="utf-8"))
    names = [s["name"] for s in run["setups"]]
    assert names == ["dense", "hybrid"]
    assert run["setups"][0]["config"]["retrieval"]["hybrid"] is False
    assert run["setups"][0]["config_hash"] != run["setups"][1]["config_hash"]


def test_matrix_rejects_a_misspelled_setting(project: Path) -> None:
    _write_yaml(project / "matrix.yaml", {"setups": [{"name": "x", "retrieval": {"hybridd": 1}}]})

    code, output = _invoke(project, "--matrix", str(project / "matrix.yaml"))

    assert code == 2
    assert "hybridd" in output


def test_a_reranker_that_fails_to_load_stops_the_run(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(self: retriever_module.HybridRetriever) -> None:
        self.rerank = False

    monkeypatch.setattr(retriever_module.HybridRetriever, "_load_cross_encoder", no_model)
    _write_yaml(
        project / "matrix.yaml", {"setups": [{"name": "rr", "retrieval": {"rerank": True}}]}
    )

    code, output = _invoke(project, "--matrix", str(project / "matrix.yaml"))

    assert code == 2
    assert "reranker" in output


@pytest.mark.parametrize(
    "flags",
    [["--matrix", "matrix.yaml", "--update-baseline"], ["--gate", "--update-baseline"]],
    ids=["matrix+update", "gate+update"],
)
def test_conflicting_flags_are_usage_errors(project: Path, flags: list[str]) -> None:
    code, _ = _invoke(project, *flags)

    assert code == 2
    assert not _result_files(project)


def test_missing_input_file_is_reported(project: Path) -> None:
    (project / "golden.yaml").unlink()

    code, output = _invoke(project)

    assert code == 2
    assert "golden.yaml" in output


def test_the_eval_never_touches_the_persistent_index_and_cleans_up(project: Path) -> None:
    code, output = _invoke(project, "--no-save")

    assert code == 0, output
    assert not (project / "persistent_index").exists()
    assert not (project / "results").exists()
    assert list((project / "tmp").iterdir()) == []


def test_paths_default_to_the_evaluation_settings(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG__EVALUATION__GOLDEN_PATH", str(project / "golden.yaml"))
    monkeypatch.setenv("RAG__EVALUATION__CORPUS_PATH", str(project / "corpus.yaml"))
    monkeypatch.setenv("RAG__EVALUATION__RESULTS_DIR", str(project / "from-settings"))

    result = runner.invoke(app, ["eval", "retrieval"])

    assert result.exit_code == 0, result.output
    assert list((project / "from-settings").glob("*/results.json"))
