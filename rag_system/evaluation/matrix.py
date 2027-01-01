"""Comparison runs: named setups that override settings (``eval/matrix.yaml``).

Each setup changes fields of the ``retrieval``, ``chunking`` or ``embedding`` sections on
top of the current settings. Unknown or invalid fields are errors, as in the settings::

    setups:
      - name: dense
        retrieval: {hybrid: false, rerank: false}
      - name: hybrid+rerank
        retrieval: {hybrid: true, rerank: true}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_system.evaluation.errors import EvalInputError
from rag_system.settings import Settings

CURRENT = "current"
"""Name of the setup that uses the settings exactly as they are."""
SECTIONS = ("retrieval", "chunking", "embedding")


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9+_.-]*$")
    retrieval: dict[str, Any] = Field(default_factory=dict)
    chunking: dict[str, Any] = Field(default_factory=dict)
    embedding: dict[str, Any] = Field(default_factory=dict)


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    setups: tuple[Setup, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_are_unique(self) -> Matrix:
        names = [setup.name for setup in self.setups]
        if len(set(names)) != len(names):
            raise ValueError("setup names must be unique")
        return self


def load_matrix(path: Path) -> Matrix:
    if not path.is_file():
        raise EvalInputError(f"matrix file not found: {path}")
    try:
        return Matrix.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise EvalInputError(f"invalid matrix file {path}:\n{exc}") from None


def apply_setup(settings: Settings, setup: Setup) -> Settings:
    """``settings`` with the setup's overrides, validated like the settings themselves."""
    updates: dict[str, Any] = {}
    for section in SECTIONS:
        overrides: dict[str, Any] = getattr(setup, section)
        if not overrides:
            continue
        current = getattr(settings, section)
        try:
            updates[section] = type(current).model_validate({**current.model_dump(), **overrides})
        except ValidationError as exc:
            raise EvalInputError(f"setup {setup.name!r}, section {section}:\n{exc}") from None
    return settings.model_copy(update=updates)
