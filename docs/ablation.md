# Retrieval & Pipeline Ablation

| Run | Config | Mode | Valid | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | p50 ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only_20261220T065555Z | dense_only | retrieval_only | 10 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 44.6 | 10756.9 |
| hybrid_20261220T065610Z | hybrid | retrieval_only | 10 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 45.1 | 9843.7 |
| hybrid_rerank_20261220T065625Z | hybrid_rerank | retrieval_only | 10 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 1503.0 | 56822.6 |
| hybrid_rerank_rewrite_20261220T065738Z | hybrid_rerank_rewrite | retrieval_only | 10 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 1433.9 | 13736.5 |

## Models

| Config | Run | Embed Model | Rerank Model | Retrieval Only | Created (UTC) |
| --- | --- | --- | --- | --- | --- |
| dense_only | dense_only_20261220T065555Z | `BAAI/bge-small-en-v1.5` | `none` | True | 2026-12-20T06:56:06Z |
| hybrid | hybrid_20261220T065610Z | `BAAI/bge-small-en-v1.5` | `none` | True | 2026-12-20T06:56:20Z |
| hybrid_rerank | hybrid_rerank_20261220T065625Z | `BAAI/bge-small-en-v1.5` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | True | 2026-12-20T06:57:34Z |
| hybrid_rerank_rewrite | hybrid_rerank_rewrite_20261220T065738Z | `BAAI/bge-small-en-v1.5` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | True | 2026-12-20T06:58:05Z |

## Per-Metric Category Breakdown

### Hit@5

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 1.000 (2/2) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (4/4) |
| hybrid | 1.000 (2/2) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (4/4) |
| hybrid_rerank | 1.000 (2/2) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (4/4) |
| hybrid_rerank_rewrite | 1.000 (2/2) | 1.000 (1/1) | 1.000 (1/1) | 1.000 (4/4) |

### MRR

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 1.000 (n=2) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=4) |
| hybrid | 1.000 (n=2) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=4) |
| hybrid_rerank | 1.000 (n=2) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=4) |
| hybrid_rerank_rewrite | 1.000 (n=2) | 1.000 (n=1) | 1.000 (n=1) | 1.000 (n=4) |

### Recall@5

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid_rerank | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid_rerank_rewrite | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |

### Candidate Recall@20

| Config | factual | multi_doc | structured | OVERALL |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid_rerank | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |
| hybrid_rerank_rewrite | 1.000 (2/2) | 1.000 (2/2) | 1.000 (1/1) | 1.000 (5/5) |

## Mean Per-Stage Latency (ms)

| Config | rewrite | dense | bm25 | fusion | rerank | p50 Total | p95 Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only | - | 1112.38 | - | - | - | 44.56 | 10756.89 |
| hybrid | - | 1016.32 | 7.51 | 0.46 | - | 45.10 | 9843.68 |
| hybrid_rerank | - | 1046.02 | 7.28 | 0.50 | 5891.07 | 1503.05 | 56822.59 |
| hybrid_rerank_rewrite | 0.00 | 1070.78 | 7.91 | 0.50 | 1519.59 | 1433.87 | 13736.47 |
