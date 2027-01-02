"""Regression tests for RAG, Embeddings, and Chunking retroactive fixes (TASK-18664)."""

from __future__ import annotations

import base64
import builtins
import concurrent.futures
import gc
import pickle
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps import backpressure
from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as emb_ep
from tldw_Server_API.app.core.Chunking.regex_safety import SearchRule
from tldw_Server_API.app.core.Chunking.security_logger import SecurityEventType, SecurityLogger
from tldw_Server_API.app.core.Embeddings import dlq_requeue, hyde, multi_tier_cache
from tldw_Server_API.app.core.Embeddings.multi_tier_cache import (
    L1MemoryCache,
    L2DiskCache,
    MultiTierCache,
    get_multi_tier_cache,
)
from tldw_Server_API.app.core.Infrastructure.redis_factory import (
    InMemoryAsyncRedis,
    InMemorySyncRedis,
)
from tldw_Server_API.app.core.RAG.rag_service.evidence_accumulator import EvidenceAccumulator
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_evidence_accumulator_preserves_initial_docs_and_stop_reason_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4927: Zero budget keeps initial_results; sufficient result survives clock expiry; mid-round cap records stop_reason."""
    doc_a = Document(id="a", content="alpha", metadata={})
    doc_b = Document(id="b", content="beta", metadata={})
    acc = EvidenceAccumulator(max_docs_total=5)
    acc._assess_evidence = AsyncMock(return_value=(True, "already enough", []))

    res_zero = await acc.accumulate("q", [doc_a, doc_b], AsyncMock(), time_budget_sec=0.0)
    assert res_zero.documents == [doc_a, doc_b]
    assert res_zero.metadata["stop_reason"] == "time_budget"
    acc._assess_evidence.assert_not_awaited()

    # Deterministic clock anchored to the real loop clock that expires right as _assess_evidence returns is_sufficient=True.
    import asyncio

    real_get_loop = asyncio.get_running_loop
    base_time = real_get_loop().time()
    now = [base_time]

    class FakeLoop:
        def time(self) -> float:
            return now[0]

    fake_loop = FakeLoop()
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: fake_loop)
    try:
        async def expire_during_assess(_query: str, _docs: list[Document]) -> tuple[bool, str, list[str]]:
            now[0] = base_time + 65.0  # past deadline (base_time + 60.0)
            return True, "complete", []

        acc2 = EvidenceAccumulator(max_docs_total=5)
        acc2._assess_evidence = expire_during_assess
        res_ok = await acc2.accumulate("q", [doc_a], AsyncMock(), time_budget_sec=60.0)
        assert res_ok.is_sufficient is True
        assert res_ok.sufficiency_reason == "complete"
        assert "stop_reason" not in res_ok.metadata
    finally:
        monkeypatch.setattr(asyncio, "get_running_loop", real_get_loop)

    # Mid-round max_docs_total hit with min_docs_per_round=3 and 1 gap query must still record stop_reason.
    doc_c = Document(id="c", content="gamma", metadata={})
    acc3 = EvidenceAccumulator(max_rounds=2, max_docs_total=2, min_docs_per_round=3)
    acc3._assess_evidence = AsyncMock(return_value=(False, "need more", ["gap 1"]))
    res_capped = await acc3.accumulate(
        "q",
        [doc_a],
        AsyncMock(return_value=[doc_b, doc_c]),
        time_budget_sec=10.0,
    )
    assert [d.id for d in res_capped.documents] == ["a", "b"]
    assert res_capped.metadata["stop_reason"] == "max_docs_total"
    assert res_capped.sufficiency_reason == "Document limit reached"


@pytest.mark.asyncio
async def test_run_evidence_accumulation_pipeline_preserves_documents_and_propagates_stop_reason() -> None:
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
async def test_dlq_requeue_invalid_override_and_endpoint_and_non_stub_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4915: Altered overrides map cleanly across stub Redis, real Redis eval errors, and HTTP/bulk endpoints."""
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

    # Corrupt sidecar (hash missing "state") on InMemoryAsyncRedis must still raise ValueError.
    await client.hset(f"dlqstate:{source}:{entry_id}", mapping={"other": "corrupt"})
    with pytest.raises(ValueError, match="Invalid quarantine state"):
        await dlq_requeue.requeue(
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

    # Approved entry with altered user_id returns invalid_override.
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

    # Non-stub Redis raising ResponseError("Missing live fields") maps to invalid_override.
    class FakeNonStubRedis:
        async def xrange(self, _source: str, min: str, max: str, count: int = 1):
            return [
                (
                    entry_id,
                    {
                        "job_id": "j1",
                        "user_id": "10",
                        "root_job_uuid": "root-1",
                        "failed_stage": "chunking",
                        "error": "boom",
                        "embedding_failure_token": "tok-1",
                        "media_id": "1",
                    },
                )
            ]

        async def eval(self, *_args, **_kwargs):
            raise RuntimeError("Missing live fields")

    non_stub_out = await dlq_requeue.requeue(
        FakeNonStubRedis(),
        source=source,
        live=live,
        sidecar=f"dlqstate:{source}:{entry_id}",
        entry_id=entry_id,
        stage="chunking",
        remove=False,
        overrides={"user_id": "999"},
        bulk=False,
    )
    assert non_stub_out.status == "invalid_override"

    # Endpoint mapping: invalid_override -> HTTP 400, conflict -> HTTP 409, bulk audit counts invalid_override.
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.utils.embeddings_requests._get_redis_client",
        AsyncMock(return_value=client),
    )
    admin_user = SimpleNamespace(id="1", is_admin=True, role="admin")

    monkeypatch.setattr(dlq_requeue, "requeue", AsyncMock(return_value=dlq_requeue.Outcome("invalid_override")))
    with pytest.raises(HTTPException) as exc_400:
        await emb_ep.requeue_dlq_item(
            emb_ep.DLQRequeueRequest(stage="chunking", entry_id=entry_id, override_fields={"user_id": "999"}),
            current_user=admin_user,
        )
    assert exc_400.value.status_code == 400

    monkeypatch.setattr(dlq_requeue, "requeue", AsyncMock(return_value=dlq_requeue.Outcome("conflict")))
    with pytest.raises(HTTPException) as exc_409:
        await emb_ep.requeue_dlq_item(
            emb_ep.DLQRequeueRequest(stage="chunking", entry_id=entry_id),
            current_user=admin_user,
        )
    assert exc_409.value.status_code == 409

    # Bulk endpoint audit summary includes invalid_override count.
    audit_calls: list[dict[str, object]] = []

    class FakeAuditSvc:
        async def log_event(self, **kwargs: object) -> None:
            audit_calls.append(kwargs)

    monkeypatch.setattr(dlq_requeue, "requeue", AsyncMock(return_value=dlq_requeue.Outcome("invalid_override")))
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps.get_audit_service_for_user",
        AsyncMock(return_value=FakeAuditSvc()),
    )
    bulk_res = await emb_ep.requeue_dlq_bulk(
        emb_ep.DLQRequeueBulkRequest(stage="chunking", entry_ids=[entry_id], override_fields={"user_id": "999"}),
        current_user=admin_user,
    )
    assert bulk_res["results"][0]["status"] == "invalid_override"
    assert audit_calls and audit_calls[0]["metadata"]["invalid_override"] == 1


@pytest.mark.asyncio
async def test_backpressure_uses_configured_stream_names_and_decodes_ascii_bytes_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4914: _orchestrator_depth_and_age reads load_queues().streams and strictly ASCII-decodes bytes IDs."""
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
            if name == "embeddings:embedding":
                return [(b"\xff\xfe-0", {})]  # invalid ASCII must safely fall back to 0.0
            return []

    depth, age = await backpressure._orchestrator_depth_and_age(FakeRedis())
    assert "custom:chunking" in seen_streams
    assert depth == 7
    assert 40.0 <= age < 120.0


@pytest.mark.asyncio
async def test_multi_tier_cache_preflight_legacy_skip_l3_trim_invalidate_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4906: Non-positive max_entries, isolated L3 legacy skip (L1+L2), Lua trim, invalidate zrem, and registry lock."""
    l1 = L1MemoryCache(max_entries=0)
    assert l1.set("k1", [1.0]) is False

    l2 = L2DiskCache(cache_dir=tmp_path / "l2", max_entries=0)
    assert l2.set("k1", [1.0]) is False

    stub_redis = InMemorySyncRedis()
    stub_redis._tldw_is_stub = True
    monkeypatch.setattr(multi_tier_cache, "create_sync_redis_client", lambda **_kw: stub_redis)

    cache = MultiTierCache({"l2_dir": tmp_path / "mt", "max_entries": 2})
    assert cache.l3.enabled is True

    l1_writes = 0
    l2_writes = 0
    real_l1_set = cache.l1.set
    real_l2_set = cache.l2.set

    def counting_l1_set(*args, **kwargs):
        nonlocal l1_writes
        l1_writes += 1
        return real_l1_set(*args, **kwargs)

    def counting_l2_set(*args, **kwargs):
        nonlocal l2_writes
        l2_writes += 1
        return real_l2_set(*args, **kwargs)

    monkeypatch.setattr(cache.l1, "set", counting_l1_set)
    monkeypatch.setattr(cache.l2, "set", counting_l2_set)

    raw_legacy = pickle.dumps([0.5, 0.5])
    key = f"{cache.l3.key_prefix}legacy_key"
    stub_redis.setex(key, 60, base64.b64encode(raw_legacy).decode("ascii"))
    got = await cache.get_async("legacy_key")
    assert got == [0.5, 0.5]
    assert l2_writes == 0
    assert l1_writes == 0

    # L3 invalidate removes both value key and __writes index entry.
    assert cache.l3.set("tracked", [1.0], ttl=60) is True
    writes_index = f"{cache.l3.key_prefix}__writes"
    full_tracked = f"{cache.l3.key_prefix}tracked"
    assert full_tracked in stub_redis.zrange(writes_index, 0, -1)
    cache.invalidate("tracked")
    assert stub_redis.get(full_tracked) is None
    assert full_tracked not in stub_redis.zrange(writes_index, 0, -1)

    # Non-stub Redis client uses atomic _TRIM_LUA.
    eval_calls: list[tuple[object, ...]] = []

    class RecordingRedis:
        def setex(self, *_args, **_kwargs) -> bool:
            return True

        def eval(self, *args) -> int:
            eval_calls.append(args)
            return 1

    monkeypatch.setattr(multi_tier_cache, "create_sync_redis_client", lambda **_kw: RecordingRedis())
    lua_cache = MultiTierCache({"l2_dir": tmp_path / "mt_lua", "max_entries": 2})
    assert lua_cache.l3.set("k_lua", [2.0], ttl=60) is True
    assert len(eval_calls) == 1
    assert eval_calls[0][0] == lua_cache.l3._TRIM_LUA

    # Policy None/bool checks and thread-safe single instantiation in _ServiceCacheRegistry.
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=True, max_size=10)) is None
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=60, max_size=True)) is None
    assert get_multi_tier_cache(SimpleNamespace(enabled=True, ttl_seconds=None, max_size=10)) is None

    multi_tier_cache._service_cache.cache_clear()
    policy = SimpleNamespace(enabled=True, ttl_seconds=120, max_size=16)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        instances = list(pool.map(lambda _: get_multi_tier_cache(policy), range(8)))
    assert all(inst is instances[0] and inst is not None for inst in instances)
    multi_tier_cache._service_cache.cache_clear()


def test_hyde_accepts_cjk_mixed_and_thai_while_rejecting_single_latin_and_punctuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4905: HyDE accepts pure and mixed CJK/Japanese/Thai questions while rejecting single Latin tokens & punctuation."""
    fake_output = "\n".join([
        "Why?",
        "Café?",
        "¿Qué?",
        "。。。。？",
        "「」【】？",
        "什么是机器学习？",
        "什么是 RAG？",
        "Python の使い方は？",
        "วิธีใช้งานระบบนี้คืออะไร?",
        "How does vector indexing work?",
    ])
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib.analyze",
        lambda *_a, **_kw: fake_output,
    )
    questions = hyde.generate_questions("sample text", n=10, provider="openai", model="gpt-4o-mini")
    for rejected in ("Why?", "Café?", "¿Qué?", "。。。。？", "「」【】？"):
        assert rejected not in questions
    for accepted in (
        "什么是机器学习？",
        "什么是 RAG？",
        "Python の使い方は？",
        "วิธีใช้งานระบบนี้คืออะไร?",
        "How does vector indexing work?",
    ):
        assert accepted in questions


def test_regex_safety_search_rule_enforces_cumulative_document_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4897: SearchRule passes a strictly shrinking timeout and retires once cumulative deadline expires."""
    from tldw_Server_API.app.core.Chunking import regex_safety

    now = [1000.0]
    seen_timeouts: list[float] = []

    class RecordingMatcher:
        def search(self, text: str, timeout: float) -> object:
            seen_timeouts.append(timeout)
            return re.search(r"needle", text)

    monkeypatch.setattr(regex_safety, "_timeout_seconds", lambda: 2.0)
    monkeypatch.setattr(regex_safety.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(regex_safety, "_matcher", lambda _pat, _to: RecordingMatcher())
    rule = SearchRule(re.compile(r"needle"))

    assert rule.search("contains needle here") is True
    now[0] = 1001.25
    assert rule.search("contains needle here") is True
    assert seen_timeouts == [pytest.approx(2.0), pytest.approx(0.75)]

    now[0] = 1002.1
    assert rule.search("contains needle here") is False
    assert rule.matcher is None
    assert len(seen_timeouts) == 2


def test_security_logger_context_manager_finalizer_and_fallback_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4894: SecurityLogger cleans up on context exit/GC and _FallbackRotatingSink handles nested paths."""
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

    # Guarded loguru._logger fallback creates missing parent dirs, writes events, and closes cleanly.
    real_import = builtins.__import__

    def fail_private_loguru(name: str, *args, **kwargs):
        if name == "loguru._logger":
            raise ImportError("simulated loguru internal removal")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_private_loguru)
    nested_log = tmp_path / "nested" / "dir" / "fallback.log"
    with SecurityLogger(log_file=nested_log, enable_console=False) as sec3:
        sec3.log_event(SecurityEventType.INVALID_INPUT, "fallback test")
    assert nested_log.is_file()
    assert "fallback test" in nested_log.read_text(encoding="utf-8")
