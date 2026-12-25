"""Regression tests for RAG, Embeddings, and Chunking retroactive fixes (TASK-17890)."""

from __future__ import annotations

import asyncio
import gc
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.API_Deps import backpressure
from tldw_Server_API.app.core.Chunking.regex_safety import SearchRule
from tldw_Server_API.app.core.Chunking.security_logger import SecurityEventType, SecurityLogger
from tldw_Server_API.app.core.Embeddings import dlq_requeue, hyde
from tldw_Server_API.app.core.Embeddings.multi_tier_cache import (
    L1MemoryCache,
    L2DiskCache,
    L3RemoteCache,
    MultiTierCache,
    get_multi_tier_cache,
)
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.core.RAG.rag_service.evidence_accumulator import EvidenceAccumulator
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_evidence_accumulator_preserves_initial_docs_on_zero_budget_and_keeps_sufficient() -> None:
    """#4927: Zero budget keeps initial_results up to max_docs_total, and sufficient result is not clobbered."""
    doc_a = Document(id="a", content="alpha", metadata={})
    doc_b = Document(id="b", content="beta", metadata={})
    acc = EvidenceAccumulator(max_docs_total=5)
    acc._assess_evidence = AsyncMock(return_value=(True, "already enough", []))

    res_zero = await acc.accumulate("q", [doc_a, doc_b], AsyncMock(), time_budget_sec=0.0)
    assert res_zero.documents == [doc_a, doc_b]
    assert res_zero.metadata["stop_reason"] == "time_budget"
    acc._assess_evidence.assert_not_awaited()

    # Assessment completes with is_sufficient=True right as deadline expires -> must stay sufficient.
    async def slow_sufficient(_query: str, _docs: list[Document]) -> tuple[bool, str, list[str]]:
        await asyncio.sleep(0.03)
        return True, "complete", []

    acc2 = EvidenceAccumulator(max_docs_total=5)
    acc2._assess_evidence = slow_sufficient
    res_ok = await acc2.accumulate("q", [doc_a], AsyncMock(), time_budget_sec=0.05)
    assert res_ok.is_sufficient is True
    assert res_ok.sufficiency_reason == "complete"
    assert "stop_reason" not in res_ok.metadata


@pytest.mark.asyncio
async def test_run_evidence_accumulation_pipeline_preserves_documents_and_propagates_stop_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4927: Pipeline-level run_evidence_accumulation preserves initial documents & propagates stop_reason."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline import processing

    doc_a = Document(id="a", content="alpha", metadata={})
    state = SimpleNamespace(
        query="test query",
        result=SimpleNamespace(documents=[doc_a], metadata={}, timings={}, errors=[]),
        latency_budget_manager=None,
    )
    rcfg = SimpleNamespace(
        retrieval=SimpleNamespace(
            enable_evidence_accumulation=True,
            accumulation_max_rounds=2,
            accumulation_max_docs=5,
            accumulation_min_docs_per_round=1,
            accumulation_time_budget_sec=0.0,
            accumulation_model=None,
            accumulation_provider=None,
            top_k=5,
        ),
        runtime=SimpleNamespace(credential_runtime=None),
    )

    await processing.run_evidence_accumulation(rcfg, state)
    assert state.result.documents == [doc_a]
    assert state.result.metadata["evidence_accumulation"]["stop_reason"] == "time_budget"
    assert state.result.metadata["evidence_accumulation"]["final_docs"] == 1


@pytest.mark.asyncio
async def test_dlq_requeue_invalid_override_returns_clean_outcome_not_500() -> None:
    """#4915: Altered root_job_uuid/user_id overrides return conflict/blocked/invalid_override instead of ValueError."""
    client = InMemoryAsyncRedis()
    source = "embeddings:chunking:dlq"
    live = "embeddings:chunking"
    entry_id = await client.xadd(
        source,
        {
            "job_id": "j1",
            "user_id": "10",
            "root_job_uuid": "root-1",
            "failed_stage": "chunking",
            "error": "boom",
            "embedding_failure_token": "tok-1",
            "dlq_state": "quarantined",
            "media_id": "1",
        },
    )
    # Quarantined entry with altered user_id should return blocked:quarantined rather than raising ValueError.
    blocked = await dlq_requeue.requeue(
        client,
        source=source,
        live=live,
        sidecar=f"dlqstate:{source}:{entry_id}",
        entry_id=entry_id,
        stage="chunking",
        remove=False,
        overrides={"user_id": "999"},
        bulk=False,
    )
    assert blocked.status == "blocked:quarantined"

    # Approved entry with altered user_id returns invalid_override (mapped to 400 by endpoint).
    await client.hset(f"dlqstate:{source}:{entry_id}", mapping={"state": "approved_for_requeue"})
    invalid = await dlq_requeue.requeue(
        client,
        source=source,
        live=live,
        sidecar=f"dlqstate:{source}:{entry_id}",
        entry_id=entry_id,
        stage="chunking",
        remove=False,
        overrides={"user_id": "999"},
        bulk=False,
    )
    assert invalid.status == "invalid_override"
    assert "redis.acl_check_cmd" in dlq_requeue._PUBLISH.split("local function cleanup()", 1)[1].split("end", 1)[0]


@pytest.mark.asyncio
async def test_backpressure_uses_configured_stream_names_and_decodes_bytes_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4914: _orchestrator_depth_and_age reads load_queues().streams and handles bytes stream IDs."""
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_CHUNKING", "custom:chunking")
    seen_streams: list[str] = []
    old_ms = int((time.time() - 42.0) * 1000)

    class FakeRedis:
        async def xlen(self, name: str) -> int:
            seen_streams.append(name)
            return 7 if name == "custom:chunking" else 0

        async def xrange(self, name: str, *_args, **_kwargs):
            if name == "custom:chunking":
                return [(f"{old_ms}-0".encode("ascii"), {})]
            return []

    depth, age = await backpressure._orchestrator_depth_and_age(FakeRedis())
    assert "custom:chunking" in seen_streams
    assert depth == 7
    assert age >= 40.0


@pytest.mark.asyncio
async def test_multi_tier_cache_preflights_max_entries_skips_legacy_promotion_and_validates_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4906: Non-positive max_entries does not evict; legacy expires_at=0 skips L2/L1 promotion; bool policy rejected."""
    l1 = L1MemoryCache(max_entries=0)
    assert l1.set("k1", [1.0]) is False

    l2 = L2DiskCache(cache_dir=tmp_path / "l2", max_entries=0)
    assert l2.set("k1", [1.0]) is False

    # Legacy Redis hit (expires_at=0.0) must not trigger L2 disk write or L1 pickle work.
    cache = MultiTierCache({"l2_dir": tmp_path / "mt", "l3_enabled": True})
    l2_writes = 0
    real_l2_set = cache.l2.set

    def counting_l2_set(*args, **kwargs):
        nonlocal l2_writes
        l2_writes += 1
        return real_l2_set(*args, **kwargs)

    monkeypatch.setattr(cache.l2, "set", counting_l2_set)
    import pickle

    if cache.l3.enabled and cache.l3.redis_client is not None:
        raw_legacy = pickle.dumps([0.5, 0.5])
        key = f"{cache.l3.key_prefix}legacy_key"
        import base64

        val = base64.b64encode(raw_legacy).decode("ascii") if getattr(cache.l3.redis_client, "_tldw_is_stub", False) else raw_legacy
        cache.l3.redis_client.setex(key, 60, val)
        got = await cache.get_async("legacy_key")
        assert got == [0.5, 0.5]
        assert l2_writes == 0

    # Policy None/bool checks in get_multi_tier_cache.
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=True, max_size=10)) is None
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=60, max_size=True)) is None
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=None, max_size=10)) is None


def test_hyde_accepts_cjk_and_thai_questions_while_rejecting_single_english_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4905: HyDE accepts non-whitespace CJK/Thai questions while keeping single English tokens rejected."""
    fake_output = "\n".join([
        "Why?",
        "什么是机器学习？",
        "วิธีใช้งานระบบนี้คืออะไร?",
        "How does vector indexing work?",
    ])
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib.analyze",
        lambda *_a, **_kw: fake_output,
    )
    questions = hyde.generate_questions("sample text", n=5, provider="openai", model="gpt-4o-mini")
    assert "Why?" not in questions
    assert "什么是机器学习？" in questions
    assert "วิธีใช้งานระบบนี้คืออะไร?" in questions
    assert "How does vector indexing work?" in questions


def test_regex_safety_search_rule_enforces_cumulative_document_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4897: SearchRule enforces one cumulative deadline across lines rather than resetting per line."""
    from tldw_Server_API.app.core.Chunking import regex_safety

    monkeypatch.setattr(regex_safety, "_timeout_seconds", lambda: 0.05)
    rule = SearchRule(re.compile(r"needle"))
    assert rule.search("contains needle here") is True
    # Advance past cumulative deadline -> rule retires without calling matcher again.
    rule._deadline = time.monotonic() - 0.01
    assert rule.search("contains needle here") is False
    assert rule.matcher is None


def test_security_logger_context_manager_and_finalizer_cleanup(tmp_path: Path) -> None:
    """#4894: SecurityLogger cleans up rotating file sinks on context exit and GC finalization."""
    log_path = tmp_path / "sec.log"
    with SecurityLogger(log_file=log_path, enable_console=False) as sec:
        sec.log_event(SecurityEventType.INVALID_INPUT, "bad input")
        assert sec._file is not None
    assert sec._file is None
    assert log_path.is_file()

    # Finalizer cleans up even when close() is never called explicitly.
    removed: list[bool] = []
    sec2 = SecurityLogger(log_file=tmp_path / "sec2.log", enable_console=False)
    real_remove = sec2._file.remove
    sec2._file.remove = lambda: (removed.append(True), real_remove())
    del sec2
    gc.collect()
    assert removed == [True]
