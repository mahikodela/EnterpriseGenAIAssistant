# Evaluation Summary — `hybrid`

- **Created (UTC):** 2026-12-20T09:08:52Z
- **Mode:** retrieval_only (0 LLM calls)
- **Models:** embed=`BAAI/bge-small-en-v1.5`, rerank=`none`
- **Total Items:** 11 (valid: 11, errors: 0)
- **Latency (p50 / p95):** 26.8 ms / 14140.2 ms
- **Mean Stage Latencies:** dense=1303.8 ms, bm25=4.8 ms, fusion=0.3 ms

| Category | N | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | Refusal Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| access_control | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| adversarial | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| factual | 3 | 0 | 0.667 | 0.667 | 0.667 | 1.000 | N/A | N/A | N/A | 0.000 |
| multi_doc | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| structured | 1 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | N/A | N/A | 0.000 |
| unanswerable | 2 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.000 |
| **OVERALL** | **11** | **0** | **0.800** | **0.800** | **0.800** | **1.000** | **N/A** | **N/A** | **N/A** | **0.000** |
