"""Unit tests for BM25, hybrid RRF, reranking, query rewriting, and dense refusal gating."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from src.api.main import SUPPORTED_PIPELINE_CONFIGS, build_pipeline
from src.config import CorpusConfig
from src.generation.answer import answer_question
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.hybrid import reciprocal_rank_fusion, retrieve_with_stages
from src.retrieval.rerank import Reranker
from src.retrieval.rewrite import rewrite
from src.schemas import AccessLevel, Chunk, QueryRequest, RetrievedChunk


def _chunk(
    cid: str,
    text: str,
    *,
    access_level: AccessLevel = "public",
    source: str | None = None,
    doc_type: str = "md",
) -> Chunk:
    return Chunk(
        id=cid,
        text=text,
        source=source or f"{access_level}/{cid}.md",
        section="Section",
        doc_type=doc_type,
        access_level=access_level,
        content_hash=f"hash_{cid}",
        metadata={"title": "Doc"},
    )


def _corpus_cfg(tmp_path: Path, *, threshold: float = 0.55) -> CorpusConfig:
    return CorpusConfig(
        corpus_name="test_corpus",
        raw_paths={"unstructured": [str(tmp_path)], "structured": [str(tmp_path)]},
        folder_to_access_level={
            "public": "public",
            "internal": "internal",
            "confidential": "confidential",
        },
        roles={
            "employee": ["public", "internal"],
            "hr_admin": ["public", "internal", "confidential"],
            "guest": ["public"],
        },
        structured_sources=[],
        refusal_score_threshold=threshold,
        chunk_size=384,
        chunk_overlap=48,
        hybrid_candidate_k=10,
        rrf_k=60,
        rerank_candidates=10,
        rerank_top_k=5,
        demo_users=[
            {"username": "g", "password": "P1", "role": "guest"},
            {"username": "e", "password": "P2", "role": "employee"},
            {"username": "h", "password": "P3", "role": "hr_admin"},
        ],
    )


def _write_chunks_jsonl(path: Path, chunks: Sequence[Chunk]) -> None:
    path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")


class _FakeLLM:
    def __init__(self, reply: str = "Rewritten query", *, fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.calls: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("simulated LLM outage")
        return self.reply


class _DummyVectorStore:
    def __init__(self, results_by_level: list[RetrievedChunk] | None = None) -> None:
        self._results = list(results_by_level or [])

    def query(
        self, text: str, k: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        allowed = set(allowed_levels)
        return [r for r in self._results if r.chunk.access_level in allowed][:k]


def test_tokenize_preserves_identifiers_and_numbers() -> None:
    tokens = tokenize("Ticket IT-0040 severity P1 SLA 2026!")
    assert tokens == ["ticket", "it-0040", "it", "0040", "severity", "p1", "sla", "2026"]


def test_bm25_prefilters_by_access_level_and_still_returns_k_results(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    cache_path = tmp_path / "bm25.pkl"
    # Give confidential & internal chunks higher keyword overlap than public chunks
    # to prove pre-filtering happens BEFORE top-k truncation.
    chunks = [
        _chunk("c_conf_1", "alpha policy secret alpha policy", access_level="confidential"),
        _chunk("c_conf_2", "alpha policy confidential alpha policy", access_level="confidential"),
        _chunk("c_int_1", "alpha policy internal alpha", access_level="internal"),
        _chunk("c_pub_1", "alpha onboarding guide", access_level="public"),
        _chunk("c_pub_2", "alpha handbook overview", access_level="public"),
        _chunk("c_pub_3", "beta unrelated topic", access_level="public"),
        _chunk(
            "s_pub_1",
            "Table it_tickets: record id IT-0040 category access status closed",
            access_level="public",
            source="it_tickets",
            doc_type="structured",
        ),
    ]
    _write_chunks_jsonl(chunks_path, chunks)

    index = BM25Index(chunks_path=chunks_path, cache_path=cache_path)
    results = index.retrieve("alpha", k=2, allowed_levels=["public"])
    assert len(results) == 2
    assert all(r.chunk.access_level == "public" for r in results)
    assert all(r.retriever == "bm25" for r in results)
    assert {r.chunk.id for r in results} == {"c_pub_1", "c_pub_2"}

    # Exact structured ID lookup works via BM25
    id_hits = index.retrieve("IT-0040", k=2, allowed_levels=["public"])
    assert id_hits and id_hits[0].chunk.id == "s_pub_1"
    assert index.retrieve("alpha", k=2, allowed_levels=[]) == []


def test_bm25_pickle_cache_hits_and_rebuilds_when_chunks_change(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    cache_path = tmp_path / "bm25.pkl"
    _write_chunks_jsonl(chunks_path, [_chunk("p1", "onboarding buddy support")])

    idx1 = BM25Index(chunks_path=chunks_path, cache_path=cache_path)
    assert cache_path.is_file()
    assert idx1.built_from_cache is False

    idx2 = BM25Index(chunks_path=chunks_path, cache_path=cache_path)
    assert idx2.built_from_cache is True

    _write_chunks_jsonl(
        chunks_path,
        [_chunk("p1", "onboarding buddy support"), _chunk("p2", "expense policy laptop")],
    )
    idx3 = BM25Index(chunks_path=chunks_path, cache_path=cache_path)
    assert idx3.built_from_cache is False
    hits = idx3.retrieve("expense laptop", k=2, allowed_levels=["public"])
    assert any(h.chunk.id == "p2" for h in hits)


def test_rrf_exact_scores_and_metadata_preservation() -> None:
    c1 = _chunk("c1", "Doc one")
    c2 = _chunk("c2", "Doc two")
    c3 = _chunk("c3", "Doc three")

    dense_results = [
        RetrievedChunk(chunk=c1, score=0.90, retriever="dense"),  # rank 1 -> 1/(60+1)
        RetrievedChunk(chunk=c2, score=0.70, retriever="dense"),  # rank 2 -> 1/(60+2)
    ]
    bm25_results = [
        RetrievedChunk(chunk=c2, score=12.0, retriever="bm25"),  # rank 1 -> 1/(60+1)
        RetrievedChunk(chunk=c3, score=8.0, retriever="bm25"),   # rank 2 -> 1/(60+2)
    ]

    fused = reciprocal_rank_fusion(dense_results, bm25_results, rrf_k=60)
    # c2 has rank 2 in dense + rank 1 in bm25 -> highest RRF score!
    assert [r.chunk.id for r in fused] == ["c2", "c1", "c3"]
    assert all(r.retriever == "hybrid" for r in fused)

    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert fused[0].score == pytest.approx(expected_c2, rel=1e-6)
    assert fused[0].chunk.metadata["dense_score"] == pytest.approx(0.70)
    assert fused[0].chunk.metadata["bm25_score"] == pytest.approx(12.0)
    assert fused[0].chunk.metadata["dense_rank"] == 2
    assert fused[0].chunk.metadata["bm25_rank"] == 1
    assert fused[1].chunk.metadata["bm25_score"] is None
    assert fused[2].chunk.metadata["dense_score"] is None
    # Original input Chunk metadata must not be mutated
    assert "dense_score" not in c2.metadata


def test_reranker_batches_sorts_descending_and_caps_top_k() -> None:
    batches_seen: list[int] = []

    def fake_predict(pairs: list[tuple[str, str]]) -> list[float]:
        batches_seen.append(len(pairs))
        score_map = {"c1": 0.2, "c2": 4.8, "c3": 1.9, "c4": 3.1}
        return [score_map[doc_text.split()[0]] for _q, doc_text in pairs]

    candidates = [
        RetrievedChunk(
            chunk=_chunk(cid, f"{cid} passage body"),
            score=0.02,
            retriever="hybrid",
        )
        for cid in ("c1", "c2", "c3", "c4")
    ]
    for idx, cand in enumerate(candidates):
        cand.chunk.metadata["dense_score"] = 0.6 + idx * 0.01

    reranker = Reranker(model_name="fake-ce", predict_fn=fake_predict, batch_size=2)
    reranked = reranker.rerank("test query", candidates, top_k=2, max_candidates=4)
    assert batches_seen == [2, 2]
    assert [r.chunk.id for r in reranked] == ["c2", "c4"]
    assert all(r.retriever == "hybrid_rerank" for r in reranked)
    assert reranked[0].score == pytest.approx(4.8)
    assert reranked[0].chunk.metadata["rerank_score"] == pytest.approx(4.8)
    assert reranked[0].chunk.metadata["dense_score"] == pytest.approx(0.61)


def test_rewrite_skips_llm_on_empty_history_limits_to_4_turns_and_falls_back() -> None:
    llm = _FakeLLM(
        reply='{"rewritten_question": "What is the parent leave duration for employees?"}'
    )
    unchanged = rewrite("How long is it?", [], llm=llm)
    assert unchanged == "How long is it?"
    assert len(llm.calls) == 0

    history = [
        {"role": "user", "content": f"Turn {i} question"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"Turn {i} answer"}
        for i in range(6)
    ]
    rewritten = rewrite("And how do I apply?", history, llm=llm)
    assert rewritten == "What is the parent leave duration for employees?"
    assert len(llm.calls) == 1
    assert "Turn 0" not in llm.calls[0]
    assert "Turn 1" not in llm.calls[0]
    assert "Turn 2" in llm.calls[0]
    assert "Turn 5" in llm.calls[0]

    failing_llm = _FakeLLM(fail=True)
    assert rewrite("Original question?", history, llm=failing_llm) == "Original question?"


def test_dense_only_unchanged_and_refusal_gate_uses_dense_score_in_all_configs(
    tmp_path: Path,
) -> None:
    cfg = _corpus_cfg(tmp_path, threshold=0.55)
    chunks_path = tmp_path / "chunks.jsonl"
    pub_low_dense = _chunk("p_low", "onboarding buddy checklist", access_level="public")
    pub_high_dense = _chunk("p_high", "expense reimbursement procedure", access_level="public")
    _write_chunks_jsonl(chunks_path, [pub_low_dense, pub_high_dense])
    bm25 = BM25Index(chunks_path=chunks_path, cache_path=tmp_path / "bm25.pkl")

    # 1. Low dense cosine score (0.35 < 0.55), even with HUGE cross-encoder score (9.5) and BM25 score!
    store_low = _DummyVectorStore(
        [RetrievedChunk(chunk=pub_low_dense, score=0.35, retriever="dense")]
    )
    high_ce = Reranker(model_name="fake-ce", predict_fn=lambda pairs: [9.5 for _ in pairs])

    for config_name in SUPPORTED_PIPELINE_CONFIGS:
        gen_llm = _FakeLLM(
            reply='{"answer": "Should not run [1]", "cited": [1], "can_answer": true}'
        )
        pipeline = build_pipeline(
            config_name,
            corpus_config=cfg,
            vector_store=store_low,  # type: ignore[arg-type]
            bm25_index=bm25,
            reranker=high_ce if "rerank" in config_name else None,
            llm=gen_llm,  # type: ignore[arg-type]
            skip_auth=True,
        )
        resp = pipeline.query(
            QueryRequest.model_validate(
                {"question": "onboarding buddy checklist", "role": "employee"},
                context={"corpus_config": cfg},
            )
        )
        assert resp.refused is True, f"{config_name} must refuse on low dense score"
        assert "below refusal_score_threshold" in (resp.refusal_reason or "")
        assert resp.confidence == pytest.approx(0.35)
        assert len(gen_llm.calls) == 0, f"{config_name} should not call LLM when pre-refused"

    # 2. High dense cosine score (0.80 >= 0.55), even with NEGATIVE cross-encoder logit (-2.0):
    #    must NOT compare -2.0 against threshold 0.55!
    store_high = _DummyVectorStore(
        [RetrievedChunk(chunk=pub_high_dense, score=0.80, retriever="dense")]
    )
    neg_ce = Reranker(model_name="fake-ce", predict_fn=lambda pairs: [-2.0 for _ in pairs])
    gen_llm_ok = _FakeLLM(
        reply='{"answer": "Submit receipts in the portal [1].", "cited": [1], "can_answer": true}'
    )
    hybrid_rerank = build_pipeline(
        "hybrid_rerank",
        corpus_config=cfg,
        vector_store=store_high,  # type: ignore[arg-type]
        bm25_index=bm25,
        reranker=neg_ce,
        llm=gen_llm_ok,  # type: ignore[arg-type]
        skip_auth=True,
    )
    ok_resp = hybrid_rerank.query(
        QueryRequest.model_validate(
            {"question": "expense reimbursement procedure", "role": "employee"},
            context={"corpus_config": cfg},
        )
    )
    assert ok_resp.refused is False
    assert ok_resp.confidence == pytest.approx(0.80)
    assert len(ok_resp.citations) == 1

    # 3. Direct answer_question test: BM25-only result with no dense_score refuses cleanly
    bm25_only_ret = [RetrievedChunk(chunk=pub_high_dense, score=15.0, retriever="bm25")]
    req = QueryRequest.model_validate(
        {"question": "expense reimbursement", "role": "employee"},
        context={"corpus_config": cfg},
    )
    bm25_refused = answer_question(
        req,
        corpus_config=cfg,
        retriever=lambda _q, _k, _lvls: bm25_only_ret,
        llm=_FakeLLM(),  # type: ignore[arg-type]
    )
    assert bm25_refused.refused is True

    # 4. In hybrid_rerank, if CrossEncoder promotes BM25-only chunks (dense_score=None)
    #    above dense hits in fused_pool, the pipeline still passes the dense gate using
    #    the fused_pool max dense score!
    bm25_promoted = _chunk("p_sirt", "security incident reporting sirt runbook", access_level="public")
    dense_other = _chunk("p_other", "unrelated handbook overview", access_level="public")
    _write_chunks_jsonl(chunks_path, [bm25_promoted, dense_other])
    bm25_2 = BM25Index(chunks_path=chunks_path, cache_path=tmp_path / "bm25_2.pkl")
    store_2 = _DummyVectorStore(
        [RetrievedChunk(chunk=dense_other, score=0.6885, retriever="dense")]
    )
    rerank_sirt = Reranker(
        model_name="fake-ce",
        predict_fn=lambda pairs: [
            6.0 if "sirt runbook" in doc else 1.0 for _q, doc in pairs
        ],
    )
    ok_llm_2 = _FakeLLM(
        reply='{"answer": "Report via SIRT runbook [1].", "cited": [1], "can_answer": true}'
    )
    pipe_2 = build_pipeline(
        "hybrid_rerank",
        corpus_config=cfg,
        vector_store=store_2,  # type: ignore[arg-type]
        bm25_index=bm25_2,
        reranker=rerank_sirt,
        llm=ok_llm_2,  # type: ignore[arg-type]
        skip_auth=True,
        guardrails_enabled=False,
        top_k=1,
    )
    resp_2 = pipe_2.query(
        QueryRequest.model_validate(
            {"question": "security incident reporting sirt runbook", "role": "employee"},
            context={"corpus_config": cfg},
        )
    )
    assert resp_2.refused is False
    assert resp_2.confidence == pytest.approx(0.6885)
    assert resp_2.citations[0].chunk_id == "p_sirt"


def test_hybrid_rerank_rewrite_passes_history_when_present(tmp_path: Path) -> None:
    cfg = _corpus_cfg(tmp_path, threshold=0.55)
    chunks_path = tmp_path / "chunks.jsonl"
    ch = _chunk("p_leave", "Parental leave policy offers 16 weeks.", access_level="public")
    _write_chunks_jsonl(chunks_path, [ch])
    bm25 = BM25Index(chunks_path=chunks_path, cache_path=tmp_path / "bm25.pkl")
    store = _DummyVectorStore([RetrievedChunk(chunk=ch, score=0.82, retriever="dense")])
    reranker = Reranker(model_name="fake-ce", predict_fn=lambda pairs: [3.0 for _ in pairs])

    class _SeqLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate(
            self,
            prompt: str,
            *,
            model: str | None = None,
            temperature: float = 0.0,
            response_mime_type: str | None = None,
            use_cache: bool = True,
        ) -> str:
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return "Parental leave policy duration"
            return '{"answer": "It offers 16 weeks [1].", "cited": [1], "can_answer": true}'

    llm = _SeqLLM()
    pipeline = build_pipeline(
        "hybrid_rerank_rewrite",
        corpus_config=cfg,
        vector_store=store,  # type: ignore[arg-type]
        bm25_index=bm25,
        reranker=reranker,
        llm=llm,  # type: ignore[arg-type]
        skip_auth=True,
    )
    resp = pipeline.query(
        QueryRequest.model_validate(
            {
                "question": "How long is it?",
                "role": "employee",
                "history": [{"role": "user", "content": "Tell me about parental leave."}],
            },
            context={"corpus_config": cfg},
        )
    )
    assert resp.refused is False
    assert len(llm.prompts) == 2
    assert "parental leave" in llm.prompts[0].lower()
    assert retrieve_with_stages(
        "Parental leave", 5, ["public"], dense_fn=store.query, bm25_index=bm25
    ).results[0].chunk.id == "p_leave"
