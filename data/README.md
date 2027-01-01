# data/

This directory holds the sample corpus (public arXiv papers) and the auto-generated demo SQLite database.

| File | Description |
|---|---|
| `rag_lewis_2020.pdf` | Lewis et al. (2020) — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (arXiv:2005.11401) |
| `react_yao_2022.pdf` | Yao et al. (2022) — *ReAct: Synergizing Reasoning and Acting in Language Models* (arXiv:2210.03629) |
| `sample.db` | Auto-generated SQLite demo database (created on first run by `SQLSpecialistAgent`) |

The text summaries on climate and renewable energy live in `docs/sample_documents/`. Task 5 removed the shorter rewrites of them that used to be here, so the evaluation corpus (`eval/corpus.yaml`) has no near-duplicate documents.

You can index `data/` instead of `docs/sample_documents` by setting `KB_DOC_DIR=data`, or upload individual `.txt`, `.pdf`, or `.docx` files via `POST /upload`.
