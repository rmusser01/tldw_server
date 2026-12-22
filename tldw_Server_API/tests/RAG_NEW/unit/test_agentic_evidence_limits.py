"""Agentic retrieval must rank the requested goal and respect the evidence limits."""

import asyncio
import threading
import time

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.RAG.rag_service import agentic_execution as execution
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.unit


def doc(name, content):
    return Document(id=name, content=content, source=DataSource.MEDIA_DB, metadata={})


def settings(**kwargs):
    return execution.AgenticConfig(enable_metrics=False, adaptive_budgets=False, **kwargs)


@pytest.mark.parametrize("sep", ["\n", "\r\n", "\r"])
def test_sections_are_exact_original_slices(sep):
    source = sep.join(["# First", "body", "Second", "======", "words", "THIRD", "end"])
    sections, _ = execution._split_headings_and_paragraphs(source)
    assert [(title, source[start:end]) for title, start, end in sections] == [
        ("First", sep.join(["# First", "body", ""])),
        ("Second", sep.join(["Second", "======", "words", ""])),
        ("THIRD", sep.join(["THIRD", "end"])),
    ]


def test_numbered_fallback_stops_at_next_heading_with_exact_offsets():
    source = "preface\r\n1. First\r\na\n2) Second\r\nb\r\n# Last"
    item = doc("a", source)
    tb = execution.AgenticToolbox([item], settings(enable_section_index=False, enable_semantic_within=False))
    first = tb.open_section(item, "First")
    assert first is not None
    assert source[slice(*first)] == "1. First\r\na\n"


@pytest.mark.asyncio
async def test_provider_ranks_changed_subgoals_and_reuses_warm_paragraphs(monkeypatch):
    from tldw_Server_API.app.core import config

    document = doc("rank", "orchard " * 80 + "\n\n" + "ocean " * 80)
    calls = []
    monkeypatch.setitem(
        config.settings, "EMBEDDING_CONFIG", {"embedding_provider": "openai", "embedding_model": "rank-test"}
    )

    def fake_batch(texts, provider, model_id=None, dimensions=None, **_kwargs):
        assert (provider, model_id) == ("openai", "openai:rank-test")
        calls.append(list(texts))
        return [[0, 1, 0] if t.startswith(("ocean", "tides")) else [1, 0, 0] for t in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", fake_batch)
    execution._INTRA_DOC_VEC_CACHE.clear()
    cfg = settings(agentic_use_provider_embeddings_within=True, max_tool_calls=1, enable_query_decomposition=True)
    for goal, winner in [("fruit", "orchard"), ("tides", "ocean"), ("tides", "ocean")]:
        _, provenance, _ = await execution.tool_loop([document], goal + " and separate", cfg)
        start, end = provenance[0]["start"], provenance[0]["end"]
        assert winner in document.content[start:end][100:-100]
    assert sum(t.startswith(("orchard", "ocean")) for batch in calls for t in batch) == 2
    assert any("tides" in batch for batch in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [True, False])
async def test_clips_every_span_and_separator_to_budget(tools, monkeypatch):
    documents = [doc("big", "match " * 18000), doc("extra", "match " * 120)]
    searched = []

    def spans(item, query, **kwargs):
        searched.append(item.id)
        return [(0, 12), (12, len(item.content))]

    monkeypatch.setattr(
        execution,
        "make_default_registry",
        lambda tb: {"search_within": spans, "expand_window": lambda doc, s, e, delta: (s, e)},
    )
    monkeypatch.setattr(execution, "_find_spans", lambda text, terms, **kwargs: [(0, 12), (12, len(text))])
    cfg = settings(
        max_tokens_read=500,
        top_k_docs=2,
        max_tool_calls=8,
        enable_query_decomposition=True,
        enable_semantic_within=False,
    )
    if tools:
        content, provenance, _ = await execution.tool_loop(documents, "alpha and bravo", cfg)
        assert searched == ["big"]
    else:
        content, provenance = execution.assemble_ephemeral_chunk(documents, "alpha", cfg)
    assert len(content) <= 2000
    assert content == "\n\n---\n\n".join(documents[0].content[p["start"] : p["end"]].strip() for p in provenance)
    assert all(p["document_id"] == "big" for p in provenance)


@pytest.mark.asyncio
async def test_timed_out_index_leaves_event_loop_and_cache_available(monkeypatch):

    calls, loop_ran_while_held, setup_threads = [], [], []
    release, finished, ticked = threading.Event(), threading.Event(), threading.Event()
    embedding_setup = execution._embedding_setup

    def recorded_setup(*args, **kwargs):
        setup_threads.append(threading.get_ident())
        return embedding_setup(*args, **kwargs)

    def slow_batch(texts, *args, **kwargs):
        calls.append(list(texts))
        # Only a free event loop can tick while this call is held, at any runner speed.
        ticked.clear()
        loop_ran_while_held.append(ticked.wait(0.6))
        release.wait(0.6)
        finished.set()
        return [[1, 0, 0] for _ in texts]

    monkeypatch.setattr(execution, "_embedding_setup", recorded_setup)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", slow_batch)
    execution._INTRA_DOC_VEC_CACHE.clear()

    async def heartbeat():
        while True:
            await asyncio.sleep(0.01)
            ticked.set()

    cfg = settings(time_budget_sec=0.1, agentic_use_provider_embeddings_within=True, max_tokens_read=2, top_k_docs=1)
    # A cold provider import can use the whole budget, so the held call would never start.
    embedding_setup(cfg, False)
    pulse = asyncio.create_task(heartbeat())
    start = time.monotonic()
    try:
        content, _, _ = await execution.tool_loop(
            [doc("a", "first paragraph"), doc("b", "excluded paragraph")], "q", cfg
        )
        assert time.monotonic() - start < 0.35
        assert len(content) <= 8
    finally:
        release.set()
        completed = await asyncio.to_thread(finished.wait, 1)
        pulse.cancel()
        await asyncio.gather(pulse, return_exceptions=True)
    assert completed
    assert loop_ran_while_held and all(loop_ran_while_held)
    assert setup_threads and threading.get_ident() not in setup_threads
    assert all("excluded paragraph" not in batch for batch in calls)
    assert not execution._INTRA_DOC_VEC_CACHE


@pytest.mark.asyncio
async def test_started_planner_is_cancelled_at_deadline(monkeypatch):
    cancelled = asyncio.Event()

    class Planner:
        def __init__(self, **kwargs):
            pass

        async def generate(self, **kwargs):
            try:
                await asyncio.sleep(0.6)
            finally:
                cancelled.set()

    monkeypatch.setattr(execution, "AnswerGenerator", Planner)
    start = time.monotonic()
    content, provenance, _ = await execution.tool_loop(
        [doc("a", "abcdefghijklm")],
        "q",
        settings(time_budget_sec=0.1, use_llm_planner=True, enable_semantic_within=False, max_tokens_read=2),
    )
    assert time.monotonic() - start < 0.35
    assert await asyncio.wait_for(cancelled.wait(), 0.2)
    assert content == "abcdefgh" and provenance[0]["end"] == 8


@pytest.mark.asyncio
async def test_awaiting_planners_hold_bounded_admission_until_actual_exit(monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    class Planner:
        def __init__(self, **kwargs):
            pass

        async def generate(self, **kwargs):
            calls.append(kwargs["query"])
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return {}

    monkeypatch.setattr(execution, "AnswerGenerator", Planner)
    monkeypatch.setattr(execution, "_TOOL_ADMISSION", threading.BoundedSemaphore(1), raising=False)
    cfg = settings(time_budget_sec=0.1, max_tokens_read=2, use_llm_planner=True, enable_semantic_within=False)
    item = doc("a", "abcdefghijk")
    first = asyncio.create_task(execution.tool_loop([item], "first", cfg))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 0.3)
        state = {}
        chunk, _, _ = await execution.tool_loop([item], "second", cfg, stage_metadata=state)
        assert chunk == "abcdefgh"
        assert calls == ["first"]
        assert state["tool_status"] == "capacity_exhausted"
    finally:
        release.set()
        await asyncio.sleep(0.02)


def test_many_heading_boundaries_grow_linearly():
    import sys

    def count(n):
        visits = 0
        filename = execution.__file__

        def trace(frame, event, arg):
            nonlocal visits
            if frame.f_code.co_filename == filename and event == "line":
                visits += 1
            return trace

        source = "\r\n".join(f"# Catalog {i}\r\nitem" for i in range(n))
        old = sys.gettrace()
        try:
            sys.settrace(trace)
            sections, _ = execution._split_headings_and_paragraphs(source)
        finally:
            sys.settrace(old)
        assert len(sections) == n
        for i, (title, start, end) in enumerate(sections):
            assert title == f"Catalog {i}"
            assert source[start:end] == f"# Catalog {i}\r\nitem" + ("\r\n" if i + 1 < n else "")
        return visits

    assert count(2000) < 2.5 * count(1000)


@pytest.mark.asyncio
async def test_model_dimensions_change_cache_and_augmented_query_failure_falls_back(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as embeddings

    dim = 3
    calls = []

    def config():
        return {
            "embedding_config": {
                "default_model_id": "huggingface:rank",
                "models": {
                    "huggingface:rank": {"provider": "huggingface", "model_name_or_path": "rank", "dimensions": dim}
                },
            }
        }

    def batch(texts, config, override=None, **kwargs):
        calls.append((list(texts), dim))
        if texts == ["orchard"]:
            raise RuntimeError("unavailable")
        return [[1.0, *[0.0] * (dim - 1)] for _ in texts]

    monkeypatch.setattr(embeddings, "get_embedding_config", config)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", batch)
    cfg = settings(
        enable_query_decomposition=True, agentic_use_provider_embeddings_within=True, max_tool_calls=1, top_k_docs=1
    )
    documents = [doc("rank", "tide " * 100 + "\n\n" + "orchard " * 100), doc("unselected", "excluded")]
    execution._INTRA_DOC_VEC_CACHE.clear()
    for new_dimension in (3, 5):
        dim = new_dimension
        metadata = {}
        _, spans, _ = await execution.tool_loop(documents, "orchard and tide", cfg, stage_metadata=metadata)
        assert metadata["embedding_coverage"] == "degraded"
        assert "orchard" in documents[0].content[spans[0]["start"] : spans[0]["end"]][100:-100]
    assert len([batch for batch, _ in calls if len(batch) > 1]) == 2
    assert all("excluded" not in batch for batch, _ in calls)


@pytest.mark.asyncio
async def test_cancelled_cloud_index_never_dispatches_next_document_or_publishes_vectors(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as embeddings
    from tldw_Server_API.tests.RAG_NEW.unit.test_agentic_execution import _CredentialRuntime, _runtime_api_key

    entered, release = threading.Event(), threading.Event()
    calls = []

    def config():
        return {
            "embedding_config": {"default_model_id": "openai:one", "models": {"openai:one": {"provider": "openai"}}}
        }

    def block(texts, config, override=None, **kwargs):
        calls.append((list(texts), _runtime_api_key(kwargs)))
        entered.set()
        release.wait(1)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embeddings, "get_embedding_config", config)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", block)
    execution._INTRA_DOC_VEC_CACHE.clear()
    runtime = _CredentialRuntime("openai")
    task = asyncio.create_task(
        execution.tool_loop(
            [doc("a", "first"), doc("b", "unused")],
            "q",
            settings(agentic_use_provider_embeddings_within=True),
            credential_runtime=runtime,
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 0.3)
    finally:
        release.set()
    for _ in range(100):
        if runtime.marked:
            break
        await asyncio.sleep(0.005)
    assert calls == [(["q", "first"], "runtime-agentic-key")]
    assert runtime.marked == [runtime.handle]
    assert not execution._INTRA_DOC_VEC_CACHE


@pytest.mark.asyncio
async def test_missing_provider_setup_falls_back_to_local_ranking(monkeypatch):
    def unavailable(*args):
        raise ImportError("Optional provider dependency is unavailable")

    monkeypatch.setattr(execution, "_embedding_setup", unavailable)
    metadata = {}
    evidence, provenance, _ = await execution.tool_loop(
        [doc("local", "local evidence")],
        "local",
        settings(agentic_use_provider_embeddings_within=True),
        stage_metadata=metadata,
    )
    assert evidence == "local evidence"
    assert provenance[0]["document_id"] == "local"
    assert metadata["failure_code"] == "provider_unavailable"
