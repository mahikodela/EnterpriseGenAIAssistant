# Evaluation Summary — `hybrid_rerank`

- **Created (UTC):** 2026-12-20T09:09:52Z
- **Mode:** retrieval_only (0 LLM calls)
- **Models:** embed=`BAAI/bge-small-en-v1.5`, rerank=`cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Total Items:** 11 (valid: 11, errors: 0)
- **Latency (p50 / p95):** 3550.7 ms / 22533.3 ms
- **Mean Stage Latencies:** dense=1568.8 ms, bm25=9.6 ms, fusion=0.8 ms, rerank=3618.1 ms

| Category | N | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | Refusal Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| access_control | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| adversarial | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| factual | 3 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| multi_doc | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| structured | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| unanswerable | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| **OVERALL** | **11** | **0** | **1.000** | **1.000** | **1.000** | **1.000** | **N/A** | **N/A** | **N/A** | **0.000** |
