"""The documents the evaluation indexes (``eval/corpus.yaml``), and how they're chunked.

The file lists documents relative to ``base_dir``, which is relative to the corpus file::

    base_dir: ..
    documents:
      - docs/sample_documents/climate_info.txt
      - data/rag_lewis_2020.pdf

Chunking uses today's ``DocumentLoader`` with the chunking settings. Task 6 switches
``load_documents`` to the ingestion pipeline; the rest of the evaluation only needs
chunk IDs, texts and file names.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag_system.evaluation.errors import EvalInputError
from rag_system.evaluation.evidence import Chunk
from rag_system.evaluation.golden import file_sha256
from rag_system.knowledge_base.loader import Document, DocumentLoader
from rag_system.settings.chunking import ChunkingSettings

SUPPORTED_SUFFIXES = (".txt", ".pdf", ".docx")


class _CorpusFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_dir: Path = Path(".")
    documents: tuple[str, ...] = Field(min_length=1)


@dataclass(frozen=True)
class CorpusDocument:
    """One file of the corpus."""

    path: Path
    """Absolute path."""
    listed_as: str
    """The path as written in the corpus file (forward slashes)."""

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class Corpus:
    path: Path
    files: tuple[CorpusDocument, ...]
    sha256: str
    """Hash of every listed path and file content; changes when any document changes."""


def load_corpus(path: Path) -> Corpus:
    """Read the corpus file and check that every document exists and is supported."""
    if not path.is_file():
        raise EvalInputError(f"corpus file not found: {path}")
    try:
        spec = _CorpusFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise EvalInputError(f"invalid corpus file {path}:\n{exc}") from None

    base = (path.parent / spec.base_dir).resolve()
    files = tuple(
        CorpusDocument(path=(base / listed).resolve(), listed_as=Path(listed).as_posix())
        for listed in spec.documents
    )
    problems = [f"missing: {f.listed_as}" for f in files if not f.path.is_file()]
    problems += [
        f"unsupported file type: {f.listed_as}"
        for f in files
        if f.path.suffix.lower() not in SUPPORTED_SUFFIXES
    ]
    # Labels name files by file name, so two files with one name would be ambiguous.
    names = Counter(f.name for f in files)
    problems += [f"file name listed twice: {name}" for name, count in names.items() if count > 1]
    if problems:
        raise EvalInputError(f"corpus {path}: " + "; ".join(problems))

    digest = hashlib.sha256()
    for f in files:
        digest.update(f"{f.listed_as}\0{file_sha256(f.path)}\n".encode())
    return Corpus(path=path, files=files, sha256=digest.hexdigest())


def load_documents(corpus: Corpus, chunking: ChunkingSettings) -> list[Document]:
    """Chunk every corpus file with the legacy loader (Task 6 replaces this)."""
    documents: list[Document] = []
    for f in corpus.files:
        suffix = f.path.suffix.lower()
        if suffix == ".pdf":
            loaded = DocumentLoader.load_pdf_file(
                str(f.path), chunking.chunk_size, chunking.strategy
            )
        elif suffix == ".docx":
            loaded = DocumentLoader.load_docx_file(
                str(f.path), chunking.chunk_size, chunking.strategy
            )
        else:
            loaded = DocumentLoader.load_text_file(
                str(f.path), chunking.chunk_size, chunking.strategy
            )
        if not loaded:
            raise EvalInputError(f"no text extracted from {f.listed_as}")
        documents.extend(loaded)

    ids = Counter(str(doc.doc_id) for doc in documents)
    duplicates = sorted(doc_id for doc_id, count in ids.items() if count > 1)
    if duplicates:
        raise EvalInputError(f"duplicate chunk ids: {', '.join(duplicates[:5])}")
    return documents


def chunks_from(documents: Sequence[Document]) -> list[Chunk]:
    """The evaluation's view of the loaded chunks."""
    return [
        Chunk(
            id=str(doc.doc_id),
            text=doc.content,
            filename=str(doc.metadata.get("filename") or Path(doc.metadata["source"]).name),
        )
        for doc in documents
    ]
