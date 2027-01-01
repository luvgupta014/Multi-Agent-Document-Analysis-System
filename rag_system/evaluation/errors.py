"""Errors the retrieval evaluation reports to the user."""

from __future__ import annotations


class EvalError(Exception):
    """The evaluation could not run. The message says what to fix."""


class EvalInputError(EvalError):
    """An input file (golden set, corpus, matrix, baseline) is missing or invalid."""
