"""Sentence tail invariants for opt-in streaming verification."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service import stream_claims


@given(st.lists(st.text(alphabet="Aé界😀e\u0301.!? \n\t\u2003", max_size=20), max_size=60))
def test_incremental_claims_tail_matches_every_prefix(chunks):
    tail = stream_claims.StreamClaimsTail()
    prefix = ""
    for chunk in chunks:
        prefix += chunk
        tail.feed(chunk)
        parts = re.split(r"(?<=[.!?])\s+", prefix)
        assert tail.text() == (" ".join(parts[-2:]) if len(parts) >= 2 else None)  # nosec B101 - pytest assertion
        assert tail.characters == len(prefix)  # nosec B101 - pytest assertion


@pytest.mark.parametrize(
    "chunks", [["a"] * 1000 + [".", "\u2003", " ", "界"], ["界" * 100_000, "!", " ", "😀" * 99_999]]
)
def test_long_claims_fragments_have_bounded_suffixes(chunks, monkeypatch):
    from collections import deque

    class ObservedDeque(deque):
        appended = 0
        read_for_snapshots = 0

        def append(self, character):
            self.appended += 1
            return super().append(character)

        def __iter__(self):
            self.read_for_snapshots += len(self)
            return super().__iter__()

    monkeypatch.setattr(stream_claims, "deque", ObservedDeque)
    tail = stream_claims.StreamClaimsTail()
    for piece in chunks:
        tail.feed(piece)
        assert len(tail.current) <= tail.limit  # nosec B101 - pytest assertion
        assert len(tail.previous or "") <= tail.limit  # nosec B101 - pytest assertion
    parts = re.split(r"(?<=[.!?])\s+", "".join(chunks))
    assert tail.text() == parts[-2][-tail.limit :] + " " + parts[-1][-tail.limit :]  # nosec B101 - pytest assertion
    assert tail.characters == sum(map(len, chunks))  # nosec B101 - pytest assertion
    # Include the boundary snapshot and the explicit final snapshot in the work count.
    assert tail.current.appended + tail.current.read_for_snapshots <= 2 * tail.characters  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_slow_overlay_coalesces_to_latest_eligible_tail_and_uses_one_budget(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import generation

    pieces = [("A" * 205 + ". "), ("B" * 205 + "!\t"), ("C" * 205 + "?\u2003"), "e\u0301"]
    release = asyncio.Event()
    submitted, budgets = [], []

    class Engine:
        def __init__(self, _analyze):
            pass

        async def run(self, **options):
            submitted.append(options["answer"])
            budgets.append(options["job_budget"])
            if len(submitted) == 1:
                await release.wait()
            return {"claims": [{"text": options["answer"]}]}

    class Answers:
        async def generate_stream(self, *_args):
            for piece in pieces:
                yield piece
            release.set()

    now = iter([1.0, 1.5, 2.0, 2.5])
    monkeypatch.setattr(stream_claims, "monotonic", lambda: next(now))
    monkeypatch.setattr(generation, "ClaimsEngine", Engine)
    monkeypatch.setattr(generation, "create_generator", lambda *_: Answers())
    context = SimpleNamespace(config={"generation": {}}, query="q", documents=[], metadata={})
    result = await generation.generate_streaming_response(context, enable_claims=True, claims_budget_tokens=900)
    assert [piece async for piece in result.stream_generator] == pieces  # nosec B101 - pytest assertion
    assert submitted == [("A" * 205) + ". ", ("C" * 205) + "? "]  # nosec B101 - pytest assertion
    assert budgets[0] is budgets[1] and budgets[0].max_tokens == 900  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_optional_local_nli_cannot_block_the_next_delta(monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Claims_Extraction import claims_engine
    from tldw_Server_API.app.core.RAG.rag_service import generation
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    pieces = ["Repeated evidence with helpful details. " * 6, "last delta"]

    def nli(_pair):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(2), "local inference stalled answer delivery"  # nosec B101 - pytest assertion
        return [[{"label": "entailment", "score": 0.99}]]

    async def load_nli(self):
        return nli

    class Answer:
        async def generate_stream(self, *_args):
            yield pieces[0]
            await asyncio.wait_for(entered.wait(), 3)
            yield pieces[1]

    monkeypatch.setattr(generation, "create_generator", lambda _: Answer())
    monkeypatch.setattr(claims_engine.HybridClaimVerifier, "_get_nli", load_nli)
    context = SimpleNamespace(
        config={"generation": {}},
        query="q",
        metadata={},
        documents=[Document(id="d", content=pieces[0], metadata={}, source=DataSource.MEDIA_DB, score=0.95)],
    )
    response = await generation.generate_streaming_response(
        context,
        enable_claims=True,
        claim_extractor="heuristic",
        claim_verifier="nli",
        claims_max=1,
    )
    stream = response.stream_generator
    try:
        assert await stream.__anext__() == pieces[0]  # nosec B101 - pytest assertion
        assert await stream.__anext__() == pieces[1]  # nosec B101 - pytest assertion
        assert not release.is_set()  # nosec B101 - pytest assertion
    finally:
        release.set()
    assert [chunk async for chunk in stream] == []  # nosec B101 - pytest assertion
    assert context.metadata["claims_overlay"]["claims"][0]["status"] == "verified"  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_failed_attempt_advances_monotonic_and_character_thresholds(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import generation

    chunks = ["x" * 198 + ". ", "a", "z" * 200, "b", "c", "d" * 201]
    times = iter([0.0, 0.1, 0.3, 0.4, 0.49, 0.51])
    attempts = []

    class Engine:
        def __init__(self, _):
            pass

        async def run(self, **args):
            attempts.append(args["answer"])
            raise RuntimeError("private diagnostics")

    class Answer:
        async def generate_stream(self, *_args):
            for chunk in chunks:
                yield chunk

    monkeypatch.setattr(generation, "ClaimsEngine", Engine)
    monkeypatch.setattr(generation, "create_generator", lambda _: Answer())
    monkeypatch.setattr(stream_claims, "monotonic", lambda: next(times))
    context = SimpleNamespace(config={"generation": {}}, query="q", metadata={}, documents=[])
    response = await generation.generate_streaming_response(context, enable_claims=True)
    assert [piece async for piece in response.stream_generator] == chunks  # nosec B101 - pytest assertion
    assert attempts == ["".join(chunks[:2]), "".join(chunks)]  # nosec B101 - pytest assertion
    assert context.metadata["claims_overlay"]["failure_code"] == "claims_unavailable"  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_closing_claims_cancels_pending_owner_lookup_before_dispatch(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.Claims_Extraction import claims_engine, provider_adapter
    from tldw_Server_API.app.core.RAG.rag_service import generation

    entered = asyncio.Event()
    released = asyncio.Event()
    pieces = ["A detailed observation about the observatory. " * 6, "final delta"]

    async def resolve(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    class Answers:
        async def generate_stream(self, *_args, **_kwargs):
            yield pieces[0]
            await asyncio.wait_for(entered.wait(), 5)
            yield pieces[1]

    runtime = SimpleNamespace(resolve=AsyncMock(side_effect=resolve), mark_used=AsyncMock())
    gateway = Mock(side_effect=AssertionError("unresolved request attempted paid dispatch"))
    monkeypatch.setattr(provider_adapter, "claims_chat_call", gateway)
    monkeypatch.setattr(generation, "create_generator", lambda _: Answers())
    monkeypatch.setattr(stream_claims, "FINAL_OVERLAY_GRACE", 0.01)
    monkeypatch.setattr(claims_engine, "should_throttle_claims_provider", lambda **_: (False, None))
    context = SimpleNamespace(config={"generation": {}}, query="q", metadata={}, documents=[], credential_runtime=runtime)
    response = await generation.generate_streaming_response(context, enable_claims=True, claim_extractor="claimify")
    async with asyncio.timeout(6):
        assert [piece async for piece in response.stream_generator] == pieces  # nosec B101
    assert context.metadata["claims_overlay"]["failure_code"] == "claims_timeout"  # nosec B101
    assert released.is_set()  # nosec B101
    gateway.assert_not_called()
    runtime.mark_used.assert_not_awaited()


@pytest.mark.asyncio
async def test_unconfirmed_credential_usage_can_be_marked_on_a_later_overlay():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    handle = object()
    runtime = SimpleNamespace(mark_used=AsyncMock(side_effect=[False, True]))
    context = SimpleNamespace(query="q", documents=[], metadata={}, credential_runtime=runtime)
    engine = Mock(return_value=SimpleNamespace(run=AsyncMock(return_value={"claims": []})))
    claims = stream_claims.StreamClaims(context, engine, {})
    claims.handle = handle
    claims.used = True
    for text in ("first", "second", "third"):
        claims.pending = text
        await claims.run_pending()
    assert runtime.mark_used.await_count == 2  # nosec B101
    runtime.mark_used.assert_awaited_with(handle)


@pytest.mark.asyncio
async def test_cancelled_resolution_raises_asyncio_cancelled_without_marking_failed():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    entered = asyncio.Event()

    async def slow_resolve(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()

    runtime = SimpleNamespace(resolve=AsyncMock(side_effect=slow_resolve), mark_used=AsyncMock())
    context = SimpleNamespace(query="q", documents=[], metadata={}, credential_runtime=runtime)
    claims = stream_claims.StreamClaims(context, lambda _analyze: SimpleNamespace(), {})

    worker = asyncio.create_task(asyncio.to_thread(claims.analyze, prompt="verify this claim"))
    await asyncio.wait_for(entered.wait(), 5)
    assert claims._resolution is not None  # nosec B101
    claims._resolution.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, 5)
    assert claims.failed is False  # nosec B101
    assert claims.used is False  # nosec B101


@pytest.mark.asyncio
async def test_claims_budget_exhaustion_records_budget_event_without_polluting_provider_errors(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.Claims_Extraction import claims_engine, monitoring
    from tldw_Server_API.app.core.Claims_Extraction.budget_guard import ClaimsBudgetExhaustedError
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    provider, model = "budget-test-provider", "budget-test-model"
    monkeypatch.setitem(config.settings, "CLAIMS_LLM_PROVIDER", provider)
    monkeypatch.setitem(config.settings, "CLAIMS_LLM_MODEL", model)
    monkeypatch.setattr(claims_engine, "_claims_local_nli_enabled", lambda: False)
    monkeypatch.setattr(claims_engine, "should_throttle_claims_provider", lambda **_: (False, None))

    budget_events: list[dict[str, str]] = []
    provider_errors: list[dict[str, object]] = []
    orig_record_provider = claims_engine.record_claims_provider_request

    def track_budget(**kwargs):
        budget_events.append(kwargs)

    def track_provider(**kwargs):
        if kwargs.get("error"):
            provider_errors.append(kwargs)
        orig_record_provider(**kwargs)

    monkeypatch.setattr(claims_engine, "record_claims_budget_exhausted", track_budget)
    monkeypatch.setattr(claims_engine, "record_claims_provider_request", track_provider)

    stats_key = (provider, model)
    with monitoring._CLAIMS_PROVIDER_STATS_LOCK:
        monitoring._CLAIMS_PROVIDER_STATS.pop(stats_key, None)

    try:
        doc = Document(
            id="d1",
            content="The observatory stands on the northern ridge.",
            metadata={},
            source=DataSource.MEDIA_DB,
            score=0.95,
        )
        context = SimpleNamespace(query="Where is the observatory?", documents=[doc], metadata={}, user_id=1)
        claims = stream_claims.StreamClaims(
            context,
            claims_engine.ClaimsEngine,
            {"claims_budget_tokens": 1, "claim_extractor": "claimify", "claim_verifier": "llm"},
        )
        output = await claims.engine.run(
            answer="The observatory stands on the northern ridge.",
            query=context.query,
            documents=context.documents,
            claim_extractor="claimify",
            claim_verifier="llm",
            claims_max=1,
            job_context=claims.job,
            job_budget=claims.budget,
        )
        assert output["summary"]["budget"]["exhausted"] is True  # nosec B101
        assert claims.failed is False  # nosec B101
        assert {evt["mode"] for evt in budget_events} == {"extract", "verify"}  # nosec B101

        # Also verify direct ClaimsBudgetExhaustedError raised during verification itself.
        def deny_verify(*_args, **_kwargs):
            raise ClaimsBudgetExhaustedError("cost_usd", strict=False)

        verifier = claims_engine.HybridClaimVerifier(deny_verify)
        verdict = await verifier.verify(
            claim=claims_engine.Claim(id="c1", text="The observatory stands on the northern ridge."),
            query=context.query,
            base_documents=[doc],
            mode="llm",
            job_context=claims.job,
        )
        assert verdict.rationale == "Budget exhausted"  # nosec B101
        assert any(evt["mode"] == "verify" and evt["reason"] == "cost_usd" for evt in budget_events)  # nosec B101
        assert provider_errors == []  # nosec B101
        with monitoring._CLAIMS_PROVIDER_STATS_LOCK:
            stats = monitoring._CLAIMS_PROVIDER_STATS.get(stats_key)
        assert stats is None or stats.errors == 0  # nosec B101
    finally:
        with monitoring._CLAIMS_PROVIDER_STATS_LOCK:
            monitoring._CLAIMS_PROVIDER_STATS.pop(stats_key, None)
