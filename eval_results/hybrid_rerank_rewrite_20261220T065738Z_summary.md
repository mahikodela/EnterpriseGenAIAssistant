# Evaluation Summary — `hybrid_rerank_rewrite`

- **Created (UTC):** 2026-12-20T06:58:05Z
- **Mode:** retrieval_only (0 LLM calls)
- **Models:** embed=`BAAI/bge-small-en-v1.5`, rerank=`cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Total Items:** 10 (valid: 10, errors: 0)
- **Latency (p50 / p95):** 1433.9 ms / 13736.5 ms
- **Mean Stage Latencies:** rewrite=0.0 ms, dense=1070.8 ms, bm25=7.9 ms, fusion=0.5 ms, rerank=1519.6 ms

| Category | N | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | Refusal Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| access_control | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| adversarial | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| factual | 2 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| multi_doc | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| structured | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| unanswerable | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| **OVERALL** | **10** | **0** | **1.000** | **1.000** | **1.000** | **1.000** | **N/A** | **N/A** | **N/A** | **0.000** |
