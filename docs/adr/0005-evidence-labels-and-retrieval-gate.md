# ADR 0005: Evidence labels and a retrieval quality gate in CI

- **Status:** accepted
- **Date:** 2027-01-01
- **Task:** 5 (retrieval evaluation v2)

## Context

The first evaluation labelled each question with chunk IDs such as
`renewable_energy_chunk_2`. IDs change whenever chunking changes, so the labels went stale
without anyone noticing: under today's default chunking, 17 of the 30 labels point at a
chunk that doesn't contain the answer. On the same index and the same rankings, the old
labels gave dense search an MRR of 0.540, and evidence labels give 0.933. The evaluation
also read the persistent
`chroma_db/` index, so uploaded files changed the numbers. Later tasks (6, 8, 9, 20)
change chunking, embeddings and storage, and each needs a trustworthy before/after number.

## Decision

1. **Label by evidence.** Each answerable question names a source file and short quotes.
   A chunk is relevant when it comes from that file and contains a quote after
   normalization (NFKC, whitespace, hyphenated line breaks, case). Unanswerable questions
   are part of the set, with a note saying why.
2. **Fresh index per run.** `rag eval retrieval` indexes `eval/corpus.yaml` into a temp
   folder and deletes it afterwards.
3. **Gate in CI.** A `retrieval-gate` job runs on every push and pull request. It fails when
   Recall@5 or MRR is more than 0.02 below `eval/baseline.json`. It needs no LLM and no
   secrets. Only `--update-baseline` writes the baseline, and that change is reviewed like
   code.

## Consequences

- Chunking and embedding changes can be measured without relabelling.
- A quote split across two chunks turns into a miss. `tests/test_eval_golden.py` catches
  this when chunking changes.
- With 55 answerable questions, one question is worth 0.018 of Recall@5, so the gate
  tolerates one question moving and fails on two. Small improvements of one question are
  within noise; Task 9 should treat differences under about 0.02 as ties.
- The gate protects against regressions, not against a baseline that was set too low.
  Raising the baseline is a deliberate, reviewed step.
- CI downloads the embedding model once and caches it (`actions/cache`, about 90 MB).

## Alternatives considered

- **Keep chunk-ID labels and relabel after each chunking change.** Rejected: manual, easy
  to forget, and it's what went wrong.
- **LLM-judged relevance (e.g. Ragas context precision) in CI.** Rejected: costs free-tier
  quota on every push and isn't deterministic. Task 18 uses an LLM judge on demand for
  answers, not for the gate.
- **A larger tolerance or a relative threshold.** Rejected for now: 0.02 is about one
  question, which is the smallest change this set can detect.
