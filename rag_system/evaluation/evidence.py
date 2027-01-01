"""Evidence matching: which chunks count as relevant for a question.

A chunk is relevant when it comes from the question's source file and contains one of
the question's evidence quotes. Both texts are normalized first, so PDF extraction
artifacts don't hide a match:

- Unicode NFKC, which turns PDF ligatures such as "ﬁ" into "fi"
- soft hyphens removed
- a word hyphenated across a line break is joined: "knowl-\\nedge" becomes "knowledge"
- runs of whitespace, including line breaks, become one space
- case is ignored

Labels therefore survive any change to chunk size, chunk IDs or the chunking strategy,
as long as a quote still lands inside one chunk.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_system.evaluation.golden import GoldenQuestion

_SOFT_HYPHEN = "\u00ad"
_HYPHENATED_LINE_BREAK = re.compile(r"(?<=\w)-[ \t]*\r?\n\s*(?=\w)")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """The form of ``text`` that evidence matching compares."""
    text = unicodedata.normalize("NFKC", text).replace(_SOFT_HYPHEN, "")
    text = _HYPHENATED_LINE_BREAK.sub("", text)
    return _WHITESPACE.sub(" ", text).strip().casefold()


def is_evidence(text: str, quotes: Iterable[str]) -> bool:
    """True if ``text`` contains at least one of ``quotes`` after normalization."""
    normalized = normalize(text)
    return any(normalize(quote) in normalized for quote in quotes)


@dataclass(frozen=True)
class Chunk:
    """One indexed passage, as the evaluation sees it."""

    id: str
    text: str
    filename: str
    normalized: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "normalized", normalize(self.text))


def relevant_chunk_ids(question: GoldenQuestion, chunks: Sequence[Chunk]) -> set[str]:
    """IDs of the chunks that are evidence for ``question``; empty if it's unanswerable."""
    if not question.answerable:
        return set()
    quotes = [normalize(quote) for quote in question.evidence]
    return {
        chunk.id
        for chunk in chunks
        if chunk.filename == question.source and any(q in chunk.normalized for q in quotes)
    }
