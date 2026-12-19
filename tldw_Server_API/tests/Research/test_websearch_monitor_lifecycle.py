"""The websearch route must release its disconnect watcher on every aggregate exit."""

import asyncio

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import research
from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "cancel", "disconnect"])
async def test_disconnect_watcher_is_drained_before_return(monkeypatch, outcome):
    entered = asyncio.Event()
    stopped = asyncio.Event()
    aggregation_started = asyncio.Event()
    watcher = None
    signal = None

    class Request:
        async def is_disconnected(self) -> bool:
            nonlocal watcher
            watcher = asyncio.current_task()
            entered.set()
            try:
                if outcome == "disconnect":
                    return True
                await asyncio.Event().wait()
                return False
            finally:
                # Cancellation alone cannot finish this asynchronous cleanup.
                await asyncio.sleep(0)
                stopped.set()

    async def aggregate(results, questions, params, *, cancel_event):
        nonlocal signal
        signal = cancel_event
        await entered.wait()
        aggregation_started.set()
        if outcome == "error":
            raise RuntimeError("aggregation failed")
        if outcome in ("cancel", "disconnect"):
            await cancel_event.wait()
        return {"final_answer": "ok"}

    phase_one = {"web_search_results_dict": {"results": []}, "sub_query_dict": {"main_goal": "topic"}}
    monkeypatch.setattr(WebSearch_APIs, "generate_and_search", lambda *_: phase_one)
    monkeypatch.setattr(WebSearch_APIs, "analyze_and_aggregate", aggregate)
    payload = WebSearchRequest(query="topic", engine="google", aggregate=True, final_answer_llm="openai")

    async def invoke():
        try:
            return await research.websearch_endpoint(payload, request=Request(), current_user=None, db=None)
        finally:
            assert stopped.is_set()  # nosec B101
            assert watcher.done()  # nosec B101
            assert signal.is_set()  # nosec B101

    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(aggregation_started.wait(), timeout=3)
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "error":
            with pytest.raises(HTTPException) as exc:
                await task
            assert exc.value.status_code == 500  # nosec B101
            assert exc.value.detail == "Websearch failed"  # nosec B101
        else:
            result = await asyncio.wait_for(task, timeout=3)
            assert result == {"final_answer": "ok", "sub_query_dict": phase_one["sub_query_dict"]}  # nosec B101
    finally:
        for pending in (task, watcher):
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        research.shutdown_websearch_executor(wait=True, cancel_futures=True)
