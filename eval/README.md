# eval/

The retrieval evaluation (Task 5). It needs no LLM and no API keys: it measures only
whether search puts the right passages near the top.

| File | What it is |
|---|---|
| `golden_qa.yaml` | 70 questions. 55 are answerable: each names a source file and short evidence quotes from it. 15 are plausible but unanswerable. |
| `corpus.yaml` | The 7 documents every run indexes into a fresh temporary index. |
| `matrix.yaml` | Named setups for comparison runs (dense, hybrid, hybrid + reranker). |
| `baseline.json` | The numbers the CI quality gate compares against, and the run they came from. |
| `results/<timestamp>_<commit>/` | One folder per saved run: `results.json` (everything) and `results.md` (readable summary). |
| `run_eval.py` | Old entry point, now a wrapper around `rag eval retrieval` plus an optional Ragas step (Task 18 removes it). |

## Commands

```powershell
# Measure the current settings (about 70 s on a laptop; the first run downloads the model)
uv run rag eval retrieval

# Compare setups on the same index
uv run rag eval retrieval --matrix eval/matrix.yaml

# The CI quality gate: exit 1 if Recall@5 or MRR drops more than 0.02 below the baseline
uv run rag eval retrieval --gate

# After a change that moves the numbers on purpose, record the new baseline and commit it
uv run rag eval retrieval --update-baseline
```

Exit codes: `0` done (and the gate passed), `1` the gate failed or there is no baseline,
`2` the evaluation could not run (bad input file, conflicting flags, model missing).

## How relevance is decided

A retrieved chunk is relevant when it comes from the question's `source` file and contains
one of its `evidence` quotes. Before comparing, both texts are normalized: Unicode NFKC
(PDF ligatures such as "ﬁ" become "fi"), soft hyphens removed, words hyphenated across a
line break joined, whitespace collapsed, case ignored. Labels therefore don't depend on
chunk IDs or chunk sizes. If a chunking change splits a quote across two chunks, the
question has no relevant chunk any more: the run prints a warning naming it and counts it
as a miss, and `tests/test_eval_golden.py` fails.

Metrics are averaged over the answerable questions:

- **Recall@k**: share of questions with a relevant chunk in the top k (k = 1, 3, 5, 10)
- **MRR**: mean of 1 / rank of the first relevant chunk in the top 10 (0 if none)
- **nDCG@10**: rewards ranking all relevant chunks high, not just the first

Each run also records the median and 95th-percentile search time, and the spread of the
best cosine similarity for answerable and unanswerable questions, which Task 9 uses to
calibrate the "not found" threshold.

## Adding questions

1. Copy a quote from the document, under about 100 characters, so it fits in one chunk.
   For PDFs, copy from the extracted text, and avoid words hyphenated at a line end.
2. Give the question a new lowercase `id`.
3. Run `uv run pytest tests/test_eval_golden.py`: it fails if a quote isn't found in any
   chunk of its source.
4. Run `uv run rag eval retrieval --update-baseline` and commit the new baseline with the
   questions.
