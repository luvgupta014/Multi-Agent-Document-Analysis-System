# Retrieval evaluation

- Created: 2027-01-01T03:51:26Z
- Commit: `555b0a5`
- Golden set: `eval/golden_qa.yaml`, 70 questions, sha256 `6eb49ba64bdb`
- Corpus: `eval/corpus.yaml`, 7 files, sha256 `06dcfa783fab`
- Metrics are averaged over answerable questions. Recall@k: share of questions with a relevant chunk in the top k. MRR: mean of 1/rank of the first relevant chunk in the top 10. Top sim.: the highest cosine similarity among a question's results.

## Summary

| Setup | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 ms | p95 ms | Top sim. answerable (min / median / max) | Top sim. unanswerable (min / median / max) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.600 | 0.764 | 0.782 | 0.818 | 0.686 | 0.712 | 32.1 | 44.5 | 0.326 / 0.626 / 0.802 | 0.381 / 0.497 / 0.690 |
| hybrid | 0.636 | 0.818 | 0.855 | 0.891 | 0.731 | 0.763 | 21.5 | 29.5 | 0.326 / 0.621 / 0.802 | 0.381 / 0.497 / 0.690 |
| hybrid+rerank | 0.818 | 0.873 | 0.873 | 0.891 | 0.845 | 0.846 | 410.3 | 675.1 | 0.326 / 0.621 / 0.802 | 0.381 / 0.497 / 0.690 |

## Setup `dense`

- Config hash: `2d3df59a305d`
- Config: `{'embedding': {'model_name': 'all-MiniLM-L6-v2'}, 'chunking': {'strategy': 'recursive', 'chunk_size': 500}, 'retrieval': {'top_k': 5, 'similarity_threshold': 0.3, 'hybrid': False, 'rerank': False, 'rrf_k': 60}}`
- Index: 424 chunks, built in 29.1 s
- Questions: 55 answerable, 15 unanswerable

| Source | Questions | Recall@5 | MRR |
|---|---|---|---|
| climate_info.txt | 6 | 1.000 | 1.000 |
| data_pipeline_architecture.txt | 6 | 1.000 | 0.917 |
| future_feature_roadmap.txt | 5 | 1.000 | 0.700 |
| model_performance_report.txt | 7 | 0.857 | 0.857 |
| rag_lewis_2020.pdf | 13 | 0.462 | 0.446 |
| react_yao_2022.pdf | 12 | 0.667 | 0.410 |
| renewable_energy.txt | 6 | 1.000 | 1.000 |

Answerable questions missed in the top 5 (12):

- `perf-classifier-lowest-f1` (first relevant rank: none in top 10)
- `rag-memories` (first relevant rank: 8)
- `rag-sequence-vs-token` (first relevant rank: 6)
- `rag-generator` (first relevant rank: none in top 10)
- `rag-frozen-parts` (first relevant rank: none in top 10)
- `rag-nq-exact-match` (first relevant rank: none in top 10)
- `rag-fever-gap` (first relevant rank: none in top 10)
- `rag-training-hardware` (first relevant rank: none in top 10)
- `react-base-model` (first relevant rank: none in top 10)
- `react-search-errors` (first relevant rank: none in top 10)
- `react-finetuning-data` (first relevant rank: none in top 10)
- `react-webshop` (first relevant rank: none in top 10)

## Setup `hybrid`

- Config hash: `09d845a02147`
- Config: `{'embedding': {'model_name': 'all-MiniLM-L6-v2'}, 'chunking': {'strategy': 'recursive', 'chunk_size': 500}, 'retrieval': {'top_k': 5, 'similarity_threshold': 0.3, 'hybrid': True, 'rerank': False, 'rrf_k': 60}}`
- Index: 424 chunks, built in 29.1 s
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

## Setup `hybrid+rerank`

- Config hash: `8ec6c12590e7`
- Config: `{'embedding': {'model_name': 'all-MiniLM-L6-v2'}, 'chunking': {'strategy': 'recursive', 'chunk_size': 500}, 'retrieval': {'top_k': 5, 'similarity_threshold': 0.3, 'hybrid': True, 'rerank': True, 'rrf_k': 60}}`
- Index: 424 chunks, built in 29.1 s
- Questions: 55 answerable, 15 unanswerable

| Source | Questions | Recall@5 | MRR |
|---|---|---|---|
| climate_info.txt | 6 | 1.000 | 1.000 |
| data_pipeline_architecture.txt | 6 | 1.000 | 1.000 |
| future_feature_roadmap.txt | 5 | 1.000 | 1.000 |
| model_performance_report.txt | 7 | 1.000 | 0.929 |
| rag_lewis_2020.pdf | 13 | 0.615 | 0.575 |
| react_yao_2022.pdf | 12 | 0.833 | 0.792 |
| renewable_energy.txt | 6 | 1.000 | 1.000 |

Answerable questions missed in the top 5 (7):

- `rag-generator` (first relevant rank: none in top 10)
- `rag-frozen-parts` (first relevant rank: none in top 10)
- `rag-nq-exact-match` (first relevant rank: 7)
- `rag-fever-gap` (first relevant rank: none in top 10)
- `rag-training-hardware` (first relevant rank: none in top 10)
- `react-base-model` (first relevant rank: none in top 10)
- `react-webshop` (first relevant rank: none in top 10)
