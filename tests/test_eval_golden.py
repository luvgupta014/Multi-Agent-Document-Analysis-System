"""The committed golden set and corpus: size, mix, and labels that still match the text.

These read the real files in eval/ and chunk the real documents with today's default
chunking (no embeddings), so a chunking change that breaks a label fails here first.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from rag_system.evaluation.corpus import chunks_from, load_corpus, load_documents
from rag_system.evaluation.evidence import Chunk, is_evidence
from rag_system.evaluation.golden import GoldenSet, load_golden_set
from rag_system.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_COUNTS = {
    "climate_info.txt": 6,
    "renewable_energy.txt": 6,
    "model_performance_report.txt": 7,
    "data_pipeline_architecture.txt": 6,
    "future_feature_roadmap.txt": 5,
}
PDFS = {"rag_lewis_2020.pdf", "react_yao_2022.pdf"}


@pytest.fixture(scope="module")
def golden() -> GoldenSet:
    return load_golden_set(ROOT / "eval" / "golden_qa.yaml")


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    corpus = load_corpus(ROOT / "eval" / "corpus.yaml")
    return chunks_from(load_documents(corpus, Settings().chunking))


def test_about_70_questions_in_the_planned_mix(golden: GoldenSet) -> None:
    sources = Counter(q.source for q in golden.questions)

    assert 65 <= len(golden.questions) <= 75
    # The 30 questions of the first golden set, relabeled with evidence.
    assert {name: sources[name] for name in SAMPLE_COUNTS} == SAMPLE_COUNTS
    assert sum(sources[name] for name in PDFS) >= 22
    assert all(sources[name] >= 10 for name in PDFS)
    assert sources[None] >= 12  # unanswerable


def test_questions_are_unique(golden: GoldenSet) -> None:
    texts = [q.question.strip().lower() for q in golden.questions]

    assert len(set(texts)) == len(texts)


def test_corpus_holds_the_five_samples_and_two_pdfs() -> None:
    corpus = load_corpus(ROOT / "eval" / "corpus.yaml")

    assert {f.name for f in corpus.files} == set(SAMPLE_COUNTS) | PDFS
    assert all(f.path.is_file() for f in corpus.files)


def test_near_duplicate_samples_are_gone() -> None:
    # data/ had shorter rewrites of two files in docs/sample_documents/ (Task 1 finding).
    assert not (ROOT / "data" / "climate_overview.txt").exists()
    assert not (ROOT / "data" / "renewable_energy.txt").exists()


def test_every_source_is_in_the_corpus(golden: GoldenSet) -> None:
    corpus = load_corpus(ROOT / "eval" / "corpus.yaml")
    names = {f.name for f in corpus.files}

    assert {q.source for q in golden.questions if q.answerable} <= names


def test_every_quote_is_found_in_a_chunk_of_its_source(
    golden: GoldenSet, chunks: list[Chunk]
) -> None:
    missing = [
        f"{q.id}: {quote!r}"
        for q in golden.questions
        if q.answerable
        for quote in q.evidence
        if not any(c.filename == q.source and is_evidence(c.text, [quote]) for c in chunks)
    ]

    assert not missing, "quotes not found under the default chunking:\n" + "\n".join(missing)
