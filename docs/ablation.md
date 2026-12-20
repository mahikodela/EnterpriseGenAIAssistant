# Retrieval & Pipeline Ablation

| Run | Config | Mode | Valid | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | p50 ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only_20261220T090814Z | dense_only | retrieval_only | 11 | 0 | 0.800 | 0.800 | 0.800 | 0.800 | N/A | N/A | N/A | 18.4 | 17276.6 |
| hybrid_20261220T090837Z | hybrid | retrieval_only | 11 | 0 | 0.800 | 0.800 | 0.800 | 1.000 | N/A | N/A | N/A | 26.8 | 14140.2 |
| hybrid_rerank_20261220T090855Z | hybrid_rerank | retrieval_only | 11 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 3550.7 | 22533.3 |

## Models

| Config | Run | Embed Model | Rerank Model | Retrieval Only | Created (UTC) |
| --- | --- | --- | --- | --- | --- |
| dense_only | dense_only_20261220T090814Z | `BAAI/bge-small-en-v1.5` | `none` | True | 2026-12-20T09:08:31Z |
| hybrid | hybrid_20261220T090837Z | `BAAI/bge-small-en-v1.5` | `none` | True | 2026-12-20T09:08:52Z |
| hybrid_rerank | hybrid_rerank_20261220T090855Z | `BAAI/bge-small-en-v1.5` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | True | 2026-12-20T09:09:52Z |

## Per-Metric Category Breakdown

### Hit@5

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 0.667 (2/3) | 1.000 (1/1) | 1.000 (1/1) | 0.800 (4/5) |
| hybrid | 0.667 (2/3) | 1.000 (1/1) | 1.000 (1/1) | 0.800 (4/5) |
| hybrid_rerank | 1.000 (3/3) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (5/5) |

### MRR

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 0.667 (n=3) | 1.000 (n=1) | 1.000 (n=1) | 0.800 (n=5) |
| hybrid | 0.667 (n=3) | 1.000 (n=1) | 1.000 (n=1) | 0.800 (n=5) |
| hybrid_rerank | 1.000 (n=3) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=5) |

### Recall@5

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 0.667 (2/3) | 1.000 (2/2) | 1.000 (1/1) | 0.800 (5/6) |
| hybrid | 0.667 (2/3) | 1.000 (2/2) | 1.000 (1/1) | 0.800 (5/6) |
| hybrid_rerank | 1.000 (3/3) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (6/6) |

### Candidate Recall@20

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 0.667 (2/3) | 1.000 (2/2) | 1.000 (1/1) | 0.800 (5/6) |
| hybrid | 1.000 (3/3) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (6/6) |
| hybrid_rerank | 1.000 (3/3) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (6/6) |

## Mean Per-Stage Latency (ms)

| Config | dense | bm25 | fusion | rerank | p50 Total | p95 Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only | 1587.53 | - | - | - | 18.43 | 17276.63 |
| hybrid | 1303.78 | 4.77 | 0.28 | - | 26.75 | 14140.18 |
| hybrid_rerank | 1568.79 | 9.58 | 0.79 | 3618.08 | 3550.67 | 22533.28 |
