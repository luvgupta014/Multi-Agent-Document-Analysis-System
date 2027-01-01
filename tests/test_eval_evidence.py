"""Evidence labels: a chunk is relevant when it comes from the question's source file
and contains one of its quotes, after normalizing the text."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_system.evaluation.evidence import Chunk, is_evidence, normalize, relevant_chunk_ids
from rag_system.evaluation.golden import GoldenQuestion


def _question(*quotes: str, source: str = "paper.pdf") -> GoldenQuestion:
    return GoldenQuestion(
        id="q-1", question="What?", answer="Something.", source=source, evidence=quotes
    )


class TestNormalize:
    def test_collapses_whitespace_and_line_breaks(self) -> None:
        assert (
            normalize("dense\nvector   index\tof  Wikipedia ") == "dense vector index of wikipedia"
        )

    def test_joins_words_hyphenated_across_a_line_break(self) -> None:
        assert (
            normalize("precisely manipulate knowl-\nedge is") == "precisely manipulate knowledge is"
        )

    def test_joins_consecutive_hyphenated_breaks(self) -> None:
        assert normalize("a-\nb-\nc") == "abc"

    def test_keeps_ordinary_hyphens(self) -> None:
        assert normalize("AUC-ROC: 0.89") == "auc-roc: 0.89"

    def test_replaces_pdf_ligatures(self) -> None:
        # pypdf returns the single character "ﬁ" (U+FB01) for the fi ligature.
        assert normalize("\ufb01ne-tuned") == "fine-tuned"

    def test_removes_soft_hyphens(self) -> None:
        assert normalize("retrie\u00adval") == "retrieval"


class TestIsEvidence:
    def test_quote_found_across_a_pdf_line_break(self) -> None:
        text = "the non-parametric memory is a dense\nvector index of Wikipedia, accessed"
        assert is_evidence(text, ["non-parametric memory is a dense vector index of Wikipedia"])

    def test_any_one_quote_is_enough(self) -> None:
        assert is_evidence("RAG-Seq. 44.5 56.8/68.0", ["not here", "RAG-Seq. 44.5"])

    def test_no_quote_no_evidence(self) -> None:
        assert not is_evidence("Solar panels convert sunlight.", ["wind turbines"])

    def test_matching_ignores_case(self) -> None:
        assert is_evidence("Intermittency of solar and wind", ["intermittency of SOLAR"])


class TestRelevantChunkIds:
    CHUNKS = (
        Chunk(
            id="p:0",
            text="Each Wikipedia article is split into disjoint\n100-word chunks",
            filename="paper.pdf",
        ),
        Chunk(id="p:1", text="Something unrelated.", filename="paper.pdf"),
        Chunk(
            id="o:0",
            text="Each Wikipedia article is split into disjoint 100-word chunks",
            filename="other.txt",
        ),
    )

    def test_only_chunks_from_the_source_file_count(self) -> None:
        question = _question("split into disjoint 100-word chunks")

        assert relevant_chunk_ids(question, self.CHUNKS) == {"p:0"}

    def test_unanswerable_questions_have_no_relevant_chunks(self) -> None:
        question = GoldenQuestion(
            id="u-1", question="What about Q1?", answerable=False, note="Only Q3 is reported."
        )

        assert relevant_chunk_ids(question, self.CHUNKS) == set()


class TestGoldenQuestionValidation:
    def test_answerable_question_needs_source_evidence_and_answer(self) -> None:
        with pytest.raises(ValidationError, match="source"):
            GoldenQuestion(id="q-1", question="What?", answer="A.", evidence=("quote",))
        with pytest.raises(ValidationError, match="evidence"):
            GoldenQuestion(id="q-1", question="What?", answer="A.", source="a.txt")
        with pytest.raises(ValidationError, match="answer"):
            GoldenQuestion(id="q-1", question="What?", source="a.txt", evidence=("quote",))

    def test_blank_quotes_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="blank"):
            _question("  \n ")

    def test_unanswerable_question_has_a_note_and_no_labels(self) -> None:
        with pytest.raises(ValidationError, match="note"):
            GoldenQuestion(id="u-1", question="What?", answerable=False)
        with pytest.raises(ValidationError, match="source"):
            GoldenQuestion(id="u-1", question="What?", answerable=False, note="n", source="a.txt")

    def test_ids_are_lowercase_slugs(self) -> None:
        with pytest.raises(ValidationError):
            GoldenQuestion(id="Q 1", question="What?", answerable=False, note="n")
