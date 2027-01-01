# Retrieval evaluation

- Created: 2027-01-01T03:42:31Z
- Commit: `25481d4` (uncommitted changes)
- Golden set: `eval/golden_qa.yaml`, 70 questions, sha256 `6eb49ba64bdb`
- Corpus: `eval/corpus.yaml`, 7 files, sha256 `06dcfa783fab`
- Metrics are averaged over answerable questions. Recall@k: share of questions with a relevant chunk in the top k. MRR: mean of 1/rank of the first relevant chunk in the top 10. Top sim.: the highest cosine similarity among a question's results.

## Summary

| Setup | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 ms | p95 ms | Top sim. answerable (min / median / max) | Top sim. unanswerable (min / median / max) |
|---|---|---|---|---|---|---|---|---|---|---|
| current | 0.636 | 0.818 | 0.855 | 0.891 | 0.731 | 0.763 | 36.5 | 94.1 | 0.326 / 0.621 / 0.802 | 0.381 / 0.497 / 0.690 |

## Setup `current`

- Config hash: `09d845a02147`
- Config: `{'embedding': {'model_name': 'all-MiniLM-L6-v2'}, 'chunking': {'strategy': 'recursive', 'chunk_size': 500}, 'retrieval': {'top_k': 5, 'similarity_threshold': 0.3, 'hybrid': True, 'rerank': False, 'rrf_k': 60}}`
- Index: 424 chunks, built in 32.9 s
- Questions: 55 answerable, 15 unanswerable

| Source | Questions | Recall@5 | MRR |
|---|---|---|---|
| climate_info.txt | 6 | 1.000 | 1.000 |
| data_pipeline_architecture.txt | 6 | 1.000 | 0.750 |
| future_feature_roadmap.txt | 5 | 1.000 | 0.767 |
| model_performance_report.txt | 7 | 1.000 | 0.929 |
| rag_lewis_2020.pdf | 13 | 0.615 | 0.509 |
| react_yao_2022.pdf | 12 | 0.750 | 0.565 |
| renewable_energy.txt | 6 | 1.000 | 1.000 |

Answerable questions missed in the top 5 (8):

- `rag-generator` (first relevant rank: none in top 10)
- `rag-frozen-parts` (first relevant rank: none in top 10)
- `rag-nq-exact-match` (first relevant rank: 6)
- `rag-fever-gap` (first relevant rank: none in top 10)
- `rag-training-hardware` (first relevant rank: none in top 10)
- `react-base-model` (first relevant rank: none in top 10)
- `react-search-errors` (first relevant rank: 9)
- `react-webshop` (first relevant rank: none in top 10)
