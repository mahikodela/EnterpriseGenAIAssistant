# Enterprise RAG Knowledge Assistant

Enterprise knowledge bases mix unstructured policy documents, structured operational tables, and role-restricted internal records, which makes naive single-index retrieval unreliable and unsafe to expose directly to a language model. This project implements a corpus-agnostic, access-controlled retrieval-augmented generation (RAG) assistant that ingests documents and relational tables into synchronized dense (Chroma) and sparse (BM25) indexes, ranks candidates through reciprocal rank fusion and cross-encoder reranking, enforces JWT role-based access control inside retrieval, applies zero-LLM rule-based input/output guardrails and ingestion quarantine, and records privacy-sanitized per-request telemetry and user feedback in SQLite.

## Architecture

```mermaid
flowchart LR
    U["User / Browser"] --> UI["Streamlit UI (Chat and Dashboard)"]
    UI -->|"JWT Bearer + POST /query"| API["FastAPI Service (src/api/main.py)"]
    API --> AUTH["JWT Auth and DB Role Check (src/auth/)"]
    AUTH --> ING["Input Guardrails (check_input / PII Redact)"]
    ING -->|"blocked_input"| RESP["AnswerResponse + TraceStore"]
    ING -->|"allowed"| RW["Query Rewriter (rewrite_v1, optional)"]
    RW --> DENSE["Chroma VectorStore (where access_level)"]
    RW --> BM25["BM25 Index (pre-rank access_level mask)"]
    DENSE --> RRF["Hybrid RRF Fusion (src/retrieval/hybrid.py)"]
    BM25 --> RRF
    RRF --> CE["CrossEncoder Reranker (src/retrieval/rerank.py)"]
    CE --> GATE{"Dense Score >= threshold?"}
    GATE -->|"No"| RESP
    GATE -->|"Yes"| LLM["Gemini Client (disk cache + backoff)"]
    LLM --> OUTG["Output Guardrails (canary, secrets, PII, grounding)"]
    OUTG --> RESP
    RESP --> DB["SQLite TraceStore and Feedback (data/processed/traces.db)"]

    RAW["Raw Docs and SQLite/CSV"] --> PARSE["Parsers and Chunking (parse.py + chunk.py)"]
    PARSE --> QSCAN{"scan_text_for_injection"}
    QSCAN -->|"Match"| QUAR["Quarantine Log (quarantine.jsonl)"]
    QSCAN -->|"Clean"| CHUNKS["chunks.jsonl -> Chroma + bm25.pkl"]
```

## Quick Start

### Requirements and Installation

- **Python:** Python 3.11+ (developed and verified on Python 3.13 in `.venv`)
- Activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Variables

Copy `.env.example` to `.env` and populate values locally (never commit `.env`). Variable names used by `src/config.py`:

- `LLM_PROVIDER` (`gemini` default, or `openai_compatible` for Groq/OpenAI-compatible-only mode)
- `GEMINI_API_KEY` (required when `LLM_PROVIDER=gemini`; optional when `LLM_PROVIDER=openai_compatible`)
- `GEN_MODEL`
- `GEN_FALLBACK_MODELS`
- `GEN_THINKING_LEVEL`
- `GEN_MAX_OUTPUT_TOKENS`
- `LLM_MAX_RETRY_SECONDS`
- `LLM_MODEL_COOLDOWN_SECONDS`
- `BACKUP_LLM_ENABLED`
- `BACKUP_LLM_BASE_URL`
- `BACKUP_LLM_API_KEY`
- `BACKUP_LLM_MODEL`
- `BACKUP_LLM_REASONING_EFFORT` (optional; omitted when empty)
- `JUDGE_MODEL`
- `EMBED_MODEL`
- `RERANK_MODEL`
- `EMBED_QUERY_INSTRUCTION`
- `CHROMA_DIR`
- `AUTH_SECRET` (32+ characters; API refuses startup if missing or short)
- `AUTH_DB_PATH`
- `TRACES_DB_PATH`
- `PROMPT_CANARY` (8+ characters; API refuses startup if missing or short)
- `UI_ORIGIN`

#### Groq-Only / OpenAI-Compatible Mode

Set `LLM_PROVIDER=openai_compatible` together with `BACKUP_LLM_BASE_URL`, `BACKUP_LLM_API_KEY`, and `BACKUP_LLM_MODEL` (plus optional `BACKUP_LLM_REASONING_EFFORT`) to route both answer generation and LLM-as-judge calls exclusively through that endpoint without requiring `GEMINI_API_KEY`, `GEN_MODEL`, or `JUDGE_MODEL`. Disk caching remains keyed by the active model name.

### Build the Index and Run

1. Run ingestion and build both `data/processed/chunks.jsonl` and `chroma_db/` (BM25 `data/processed/bm25.pkl` builds automatically from `chunks.jsonl` hash):

```powershell
python -m src.ingest.pipeline --full
```

2. Start the FastAPI backend:

```powershell
python -m uvicorn src.api.main:app --port 8000
```

3. In a separate terminal, start the Streamlit UI:

```powershell
python -m streamlit run ui/app.py
```

### Demo Accounts

> **Warning:** These credentials are **fake and for local demo only**. Change or remove `demo_users` in `corpus.yaml` before any shared or production deployment.

| Username | Password | Role | Allowed Access Levels |
| --- | --- | --- | --- |
| `employee_demo` | `Employee@123` | `employee` | `public`, `internal` |
| `manager_demo` | `Manager@123` | `manager` | `public`, `internal` |
| `hr_demo` | `HrAdmin@123` | `hr_admin` | `public`, `internal`, `confidential` |

- Requests without an `Authorization: Bearer <token>` header default to the lowest-privilege role derived from `corpus.yaml` (`employee`).

## Corpus

- **Unstructured Handbook Subset:** 72 Markdown pages (18 per folder across `engineering`, `onboarding`, `people-group`, and `security`) downloaded on `2026-12-07T18:34:35Z` from the public GitLab Handbook repository (`https://gitlab.com/gitlab-com/content-sites/handbook`) pinned at commit `006decee1a7641bd0dbd8e81aa6f261cd03930e0` under the MIT License. See [data/raw/MANIFEST.md](data/raw/MANIFEST.md).
- **Simulated Access Tiers:** The `confidential`, `internal`, and `public` access levels in `corpus.yaml` are simulated by folder for access-control evaluation (`people-group` and `security` -> `confidential`, `engineering` -> `internal`, `onboarding` -> `public`). GitLab does not define these tiers on its public handbook.
- **Synthetic Structured Data:** All structured files in `data/raw/structured/` (`leave_entitlements.csv`, `benefits.csv`, `it_tickets.csv`, and `company.db`) are 100% synthetic data generated with fixed seed `42` by `scripts/make_structured.py` and do not represent real employees or tickets.

## Using a Different Corpus

The codebase in `src/` and `prompts/` contains no corpus-specific paths, tables, or role names. To index a different corpus:

1. Update `corpus.yaml`: set `corpus_name`, `raw_paths` (`unstructured` and `structured`), `folder_to_access_level`, `roles`, `dashboard_roles`, `demo_users`, `structured_sources`, `structured_access_level`, and optional `table_descriptions`.
2. Add your corpus golden benchmark and red-team files under `data/golden/<corpus_name>/`.
3. Rebuild all chunks and vector indexes:

```powershell
python -m src.ingest.pipeline --full
```

## Results

<!-- RESULTS:START -->
- **Golden Benchmark:** 10 questions total (4 with `expected_sources` for retrieval metrics); the golden set is currently being expanded.
- **Automated Test Suite (`pytest`):** 85 passed

### Retrieval Ablation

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

### Red-Team Evaluation

not measured
<!-- RESULTS:END -->

## Design Decisions and Trade-offs

- **Structure-aware chunking (`src/ingest/chunk.py`):** Splits along headings first while respecting `chunk_size` and `chunk_overlap`, keeps Markdown table rows intact with repeated headers when split, drops Mermaid diagrams and low-value link-only fragments, and enforces a 450-token BGE tokenizer hard cap so chunks never truncate inside `BAAI/bge-small-en-v1.5`.
- **Hybrid retrieval with Reciprocal Rank Fusion (`src/retrieval/hybrid.py`):** Combines Chroma dense cosine candidates (`k=30`) with regex-tokenized BM25 (`k=30`, preserving identifiers like `P1` and `IT-0040`) via RRF (`k=60`) so both semantic paraphrases and exact identifiers surface in the top-20 pool.
- **Cross-encoder reranker (`src/retrieval/rerank.py`):** Lazily loads `RERANK_MODEL` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to rerank up to 20 fused candidates down to top 5 at the cost of extra CPU latency (~1.4–1.5s p50 in ablation).
- **Pre-LLM refusal gate on dense cosine similarity (`src/generation/answer.py`):** Every pipeline config evaluates `refusal_score_threshold` against `dense_score` (never BM25 or unbounded cross-encoder logits), preventing wasted generation calls on off-topic queries.
- **Retrieval-time access control (`src/store/vectorstore.py`, `src/retrieval/bm25.py`):** Enforces `access_level` inside Chroma `where` filters and masks disallowed chunks (`-np.inf`) before BM25 top-k ranking, rather than post-filtering after retrieval.
- **Zero-LLM rule-based guardrails (`src/guardrails/`):** Input normalization (zero-width stripping, NFKC/homoglyph folding, printable base64 decoding), Luhn-checked PII redaction, extraction-intent rules, and ingestion quarantine run deterministically with zero LLM cost; regexes avoid nested quantifiers to stay linear-time against ReDoS.
- **Canary and secret checks (`src/guardrails/output.py`):** `PROMPT_CANARY` lives only in `.env` (never `corpus.yaml`, logs, or API responses), and output guardrails block canary, `AUTH_SECRET`, `GEMINI_API_KEY`, JWT/key-shape leaks, and ungrounded answers.
- **Quota-aware evaluation (`src/eval/runner.py`):** Supports `--retrieval-only` (zero LLM calls), `--dry-run` (exact prompt cache lookup), `--max-llm-calls`, incremental `.partial.jsonl` checkpoints with `--resume`, early stop on consecutive `llm_unavailable` failures, and combined faithfulness+relevancy judging.
- **Cached LLM gateway (`src/generation/llm.py`):** Disk-caches successful JSON responses by SHA-256 of `(model, prompt)` with RPM throttling and exponential backoff on transient 429/503 errors.

## Honest Limitations

- **Small live generation sample:** Free-tier Gemini quota (~20 requests/day per model on this key) limited live end-to-end generation testing to a small sample; full generation and judge scores across all golden items have not been run in batch, whereas retrieval ablation metrics in `docs/ablation.md` were measured with zero LLM calls.
- **Same-family judge model:** `JUDGE_MODEL` uses the Gemini model family alongside `GEN_MODEL`, which can introduce self-preference bias when LLM-as-judge runs are executed.
- **Golden set size:** `data/golden/gitlab_handbook/golden.jsonl` currently contains 10 curated seed items (with candidate generation available via `scripts/gen_candidate_questions.py`) and is being expanded.
- **Rule-based guardrail coverage:** Regex and normalization heuristics block known patterns deterministically without spending quota, but novel paraphrases, unseen scripts, or creative encodings can bypass static rules.
- **In-memory login and feedback rate limiters:** Sliding-window limiters in `src/auth/ratelimit.py` and `src/api/main.py` are per-process and reset when the API restarts.
- **Structured tables via record cards:** SQLite/CSV rows are converted into natural-language record cards plus table summary cards (`src/ingest/structured.py`), so exact multi-row SQL aggregations (counts, sums, percentiles across filtered subsets) are weak compared to direct SQL execution.

## Future Work

- Add a text-to-SQL / query router for structured aggregate questions against `company.db`.
- Package the API and Streamlit UI with Docker and persistent volume configuration for deployment.
- Add response caching and token streaming on `POST /query`.
- Onboard and benchmark a second unrelated corpus via `corpus.yaml` to further validate corpus-agnosticism.
- Expand the human-verified golden set beyond the initial seed and audit judge-vs-human agreement on a larger stratified sample.

## Screenshots

- Chat view: ![Chat](docs/screenshots/chat.png)
- Guest access control: ![Guest Access Control](docs/screenshots/access-control-guest.png)
- HR admin access control: ![HR Access Control](docs/screenshots/access-control-hr.png)
- Injection refusal: ![Injection Refusal](docs/screenshots/injection-refusal.png)
- Operations dashboard: ![Operations Dashboard](docs/screenshots/dashboard.png)

## Documentation Links

- [Threat Model](docs/threat_model.md)
- [Failure Analysis](docs/failure_analysis.md)
- [Retrieval Ablation](docs/ablation.md)
- [Red-Team Results](docs/redteam_results.md) (generated when `scripts/run_redteam.py` is run live)
