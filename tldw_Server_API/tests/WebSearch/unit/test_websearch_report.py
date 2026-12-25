"""Exercise websearch report cancellation with offline, noncooperative providers."""

import asyncio
import threading
from typing import Any

import pytest

from tldw_Server_API.app.core.LLM_Calls import bounded_daemon
from tldw_Server_API.app.core.Web_Scraping.search import workflow

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def report_pool(monkeypatch: pytest.MonkeyPatch) -> bounded_daemon.BoundedDaemonPool:
    """Isolate one report slot and enough ordered evidence to require two calls."""
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "SYNC_ADAPTER_CALL_POOL", pool)

    async def relevance(*args: Any, **kwargs: Any) -> dict:
        return {"z": {"content": "A" * 6100}, "b": {"content": "B"}, "a": {"content": "C"}}

    monkeypatch.setattr(workflow, "search_result_relevance", relevance)
    return pool


async def _report(event: asyncio.Event | None = None, provider: str | None = "fake") -> dict:
    """Run the public async workflow with synthetic search results."""
    result = await workflow.analyze_and_aggregate(
        {"results": []}, {"main_goal": "query"}, {"final_answer_llm": provider}, cancel_event=event
    )
    return result["final_answer"]


@pytest.mark.parametrize(
    ("stop", "blocked_call"),
    [("disconnect", 1), ("disconnect", 2), ("disconnect", 3), ("cancel", 1), ("deadline", 1)],
)
async def test_late_provider_holds_capacity_and_never_starts_another_call(
    monkeypatch: pytest.MonkeyPatch,
    report_pool: bounded_daemon.BoundedDaemonPool,
    stop: str,
    blocked_call: int,
) -> None:
    """Stop the caller during a summary or the final report while the provider ignores cancellation."""
    event = asyncio.Event()
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []

    def slow_provider(**kwargs: Any) -> str:
        calls.append("summary" if "input_data" in kwargs else "final")
        if len(calls) < blocked_call:
            return "digest"
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            pytest.fail("event loop did not release the slow provider")
        return "late"

    monkeypatch.setattr(workflow, "summarize", slow_provider)
    monkeypatch.setattr(workflow, "chat_api_call", slow_provider)
    if stop == "deadline":
        monkeypatch.setattr(workflow, "_get_llm_timeouts", lambda: {"llm": 0.1})

    task = asyncio.create_task(_report(event))
    try:
        await asyncio.wait_for(started.wait(), 2)
        if stop == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        else:
            if stop == "disconnect":
                event.set()
            answer = await asyncio.wait_for(task, 1)
            assert [chunk["generated"] for chunk in answer["chunks"]] == [False, False]

        assert report_pool.active_count == 1
        preview = await asyncio.wait_for(_report(), 1)
        assert [chunk["result_ids"] for chunk in preview["chunks"]] == [["z"], ["b", "a"]]
    finally:
        release.set()
        async with asyncio.timeout(2):
            while report_pool.active_count:
                await asyncio.sleep(0.001)
    assert calls == ["summary", "summary", "final"][:blocked_call]


@pytest.mark.parametrize("mode", ["success", "failure", "no_provider", "disconnected"])
async def test_report_preserves_citation_order_and_previews(
    monkeypatch: pytest.MonkeyPatch, report_pool: bounded_daemon.BoundedDaemonPool, mode: str
) -> None:
    """The loop can respond to both summary and final calls, including failures."""
    event = asyncio.Event()
    if mode == "disconnected":
        event.set()
    loop = asyncio.get_running_loop()
    calls = []

    def provider(**kwargs: Any) -> str:
        heartbeat = threading.Event()
        loop.call_soon_threadsafe(heartbeat.set)
        if not heartbeat.wait(2):
            pytest.fail("report blocked the event loop")
        calls.append("summary" if "input_data" in kwargs else "final")
        if mode == "failure":
            raise RuntimeError("offline provider error")
        return "digest" if "input_data" in kwargs else "report[1][2]"

    monkeypatch.setattr(workflow, "summarize", provider)
    monkeypatch.setattr(workflow, "chat_api_call", provider)
    answer = await _report(event, None if mode == "no_provider" else "fake")
    assert report_pool.active_count == 0
    assert [(row["id"], row["chunk_index"]) for row in answer["evidence"]] == [("z", 1), ("b", 2), ("a", 2)]
    first, second = answer["chunks"]
    assert [first["result_ids"], second["result_ids"]] == [["z"], ["b", "a"]]
    assert first["truncated_source"] and first["source_characters"] == 6000
    assert calls == ([] if mode in {"no_provider", "disconnected"} else ["summary", "summary", "final"])
    if mode == "success":
        assert answer["text"] == "report[1][2]"
        assert first["generated"] and second["generated"]
    else:
        assert not first["generated"] and not second["generated"]
        assert len(first["summary"]) == 1500
        assert second["summary"] == "ID: b\nContent: B\nReasoning: \n\nID: a\nContent: C\nReasoning: "
        if mode == "failure":
            assert answer["text"] == "Could not create the report due to an error."
        else:
            assert answer["text"] == "A" * 6100 + "\n\nB\n\nC"


async def test_report_passes_remaining_deadline_timeout_and_avoids_to_thread_on_fallback(
    monkeypatch: pytest.MonkeyPatch, report_pool: bounded_daemon.BoundedDaemonPool
) -> None:
    """Provider calls receive the remaining budget timeout, and zero-I/O fallback skips asyncio.to_thread."""
    observed_timeouts: list[tuple[str, float | None]] = []

    def provider(**kwargs: Any) -> str:
        kind = "summary" if "input_data" in kwargs else "final"
        observed_timeouts.append((kind, kwargs.get("timeout")))
        return "digest" if kind == "summary" else "report[1][2]"

    monkeypatch.setattr(workflow, "summarize", provider)
    monkeypatch.setattr(workflow, "chat_api_call", provider)
    monkeypatch.setattr(workflow, "_get_llm_timeouts", lambda: {"llm": 12.0})

    answer = await _report(provider="fake")
    assert answer["text"] == "report[1][2]"
    assert len(observed_timeouts) == 3
    for _, timeout_val in observed_timeouts:
        assert timeout_val is not None and 0.1 <= timeout_val <= 12.0

    async def fail_to_thread(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("zero-I/O fallback must not hop onto asyncio.to_thread")

    monkeypatch.setattr(workflow.asyncio, "to_thread", fail_to_thread)
    fallback = await _report(provider=None)
    assert fallback["text"] == "A" * 6100 + "\n\nB\n\nC"
