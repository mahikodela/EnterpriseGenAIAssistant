# AGENTS.md — Standing Engineering Rules

## Tech Stack & Standards
- **Python**: Python 3.11+ (developed on 3.13). Keep the existing `.venv`.
- **Typing**: Use type hints everywhere (all function signatures, return types, class attributes, and module constants).
- **Data Models**: Use **Pydantic v2** for all data models.
- **Testing**: Use **pytest** for all tests.

## Architecture & Module Boundaries
- **Single Source of Truth for Models**: All shared data models live **ONLY** in `src/schemas.py`. Never redefine them elsewhere.
- **Configuration**: All configuration comes from `.env` (`GEMINI_API_KEY`, `GEN_MODEL`, `JUDGE_MODEL`, `EMBED_MODEL`, `RERANK_MODEL`) and `corpus.yaml`, both loaded in `src/config.py`. Never hardcode model names, API keys, or secrets anywhere in code or prompts.
- **Corpus-Agnostic Design**: The system must remain strictly corpus-agnostic. No corpus-specific names, paths, folder names, table names, or roles may appear in `src/` or `prompts/`. All corpus-specific definitions live in `corpus.yaml` (and golden sets live per corpus at `data/golden/<corpus_name>/`).
- **LLM Access**: Every LLM call must go through `src/generation/llm.py`, which provides disk caching (keyed by hash of `model + prompt`), exponential backoff on rate-limit errors, and a global requests-per-minute throttle.
- **Prompts**: Prompts are versioned text files under `prompts/` (e.g., `prompts/answer_v1_baseline.txt`), never inline strings in Python modules.
- **Scope Discipline**: Do not modify files outside the module you were asked to work on.

## Verification & Definition of Done
- Every module gets corresponding unit tests in `tests/`.
- A task is complete **only** when `pytest` passes and the full test output has been shown to the user.

## Git Rules
- Never commit `.env`, `cache/`, `data/processed/`, the Chroma directory (`chroma_db/`), or raw corpus files (`data/raw/`).
- Make one commit per completed task with a clear commit message.
- Never rewrite git history or force-push.
