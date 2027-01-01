"""The golden set: questions with evidence labels (``eval/golden_qa.yaml``).

An answerable question names its source file and one or more short quotes from it::

    - id: climate-co2
      question: By how much has CO2 concentration increased since pre-industrial times?
      answer: Over 40%.
      source: climate_info.txt
      evidence:
        - increased by over 40% since pre-industrial times

An unanswerable question sounds plausible but has no answer in the corpus. It carries a
note saying why, and no source or evidence::

    - id: unans-churn-q1
      question: What was the AUC-ROC of the churn prediction model in Q1?
      answerable: false
      note: The report gives Q3 (0.89) and Q2 (0.84) only.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_system.evaluation.errors import EvalInputError
from rag_system.evaluation.evidence import normalize

GOLDEN_VERSION = 2


class GoldenQuestion(BaseModel):
    """One question and its evidence label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    """Stable, lowercase ID such as ``rag-nq-em``; results and notes refer to it."""
    question: str = Field(min_length=1)
    answer: str | None = None
    """A short reference answer, for people and for the agent eval (Task 18)."""
    answerable: bool = True
    source: str | None = None
    """File name of the document that answers it, as listed in the corpus."""
    evidence: tuple[str, ...] = ()
    """Short quotes from ``source``. A chunk containing any of them is relevant."""
    note: str | None = None
    """Why an unanswerable question has no answer; optional for answerable ones."""

    @model_validator(mode="after")
    def _labels_match_answerability(self) -> GoldenQuestion:
        if self.answerable:
            missing = [
                name for name in ("source", "answer") if not (getattr(self, name) or "").strip()
            ]
            if not self.evidence:
                missing.append("evidence")
            if missing:
                raise ValueError(f"answerable question needs {', '.join(missing)}")
            if any(not normalize(quote) for quote in self.evidence):
                raise ValueError("evidence quotes must not be blank")
        else:
            if self.source is not None or self.evidence:
                raise ValueError("unanswerable question must not have a source or evidence")
            if not (self.note or "").strip():
                raise ValueError("unanswerable question needs a note saying why")
        return self


class GoldenSet(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=GOLDEN_VERSION, le=GOLDEN_VERSION)
    questions: tuple[GoldenQuestion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> GoldenSet:
        counts = Counter(q.id for q in self.questions)
        duplicates = [qid for qid, count in counts.items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate question ids: {', '.join(sorted(duplicates))}")
        return self

    @property
    def answerable(self) -> tuple[GoldenQuestion, ...]:
        return tuple(q for q in self.questions if q.answerable)


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_golden_set(path: Path) -> GoldenSet:
    """Read and validate a golden set file."""
    if not path.is_file():
        raise EvalInputError(f"golden set not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return GoldenSet.model_validate(data)
    except (yaml.YAMLError, ValidationError) as exc:
        raise EvalInputError(f"invalid golden set {path}:\n{exc}") from None
