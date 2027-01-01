"""Retrieval evaluation (Task 5): evidence labels, metrics, comparison runs and the CI gate.

How a run works:

1. ``golden.py`` loads the questions in ``eval/golden_qa.yaml``. Each answerable question
   names a source file and short evidence quotes; unanswerable ones say why.
2. ``corpus.py`` chunks the files listed in ``eval/corpus.yaml``, and ``index.py`` embeds
   them into a throwaway Chroma index in a temp folder. The persistent ``chroma_db/`` is
   never read, so uploads can't change the numbers.
3. ``evidence.py`` marks a chunk relevant when it comes from the source file and contains
   a quote. ``runner.py`` searches each question and ``metrics.py`` scores the ranking.
4. ``report.py`` writes ``eval/results/<timestamp>_<commit>/``; ``gate.py`` compares
   Recall@5 and MRR with ``eval/baseline.json``.

The ``rag eval retrieval`` command (``rag_system/cli/eval_cmd.py``) ties these together.
This package is light to import; only ``index.py`` loads Chroma and the embedding model.
"""
