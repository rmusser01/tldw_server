"""Isolation, retention, and progress contracts for worker-local public RAG batches."""

from typing import Any

import pytest

from tldw_Server_API.app.core.RAG.rag_service import batch_activity

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def test_process_reset_drops_inherited_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the prefork hook without starting another interpreter in the test runner."""
    parent = batch_activity.BatchActivity()
    monkeypatch.setattr(batch_activity, "_activity", parent)

    async def execute(**kwargs: Any) -> list[Any]:
        assert parent.snapshot()["active_jobs"] == ["running"]
        batch_activity._reset_worker()
        child = batch_activity.get_batch_activity()
        assert child.worker_id != parent.worker_id
        assert not child.snapshot()["active_jobs"]
        assert not child.snapshot()["jobs"]
        return [{}]

    await parent.run(execute, job_id="running", queries=["private"], on_query_done=None)
    assert parent.get_statistics()["job_success_rate"] == 1.0
    assert batch_activity.get_batch_activity().snapshot()["total_jobs"] == 0


async def test_repeated_progress_and_missing_callbacks() -> None:
    """Only count each original index once, even when an executor omits another callback."""
    activity = batch_activity.BatchActivity()
    forwarded = []

    async def execute(**kwargs: Any) -> list[Any]:
        for _ in range(2):
            await kwargs["on_query_done"](7, "one", {}, None)
        assert activity.snapshot()["jobs"][0]["completed_queries"] == 1
        return [{}, {"error": "private"}]

    await activity.run(
        execute,
        job_id="resume",
        queries=["one", "two"],
        on_query_done=lambda *args: forwarded.append(args),
        query_indices=[7, 10],
    )
    assert forwarded == [(7, "one", {}, None)] * 2
    row = activity.snapshot()["jobs"][0]
    assert row["status"] == "partial"
    assert row["completed_queries"] == 2
    assert row["success_rate"] == 0.5


async def test_completion_history_is_bounded_even_after_peak_concurrency() -> None:
    """Retire attempts into bounded storage without losing lifetime counters."""
    activity = batch_activity.BatchActivity()

    async def execute(**kwargs: Any) -> list[Any]:
        return [{}]

    for i in range(50):
        await activity.run(execute, job_id=str(i), queries=["private"], on_query_done=None)
    assert len(activity._history) == 20
    assert activity.snapshot()["total_jobs"] == 50
    assert activity.get_statistics()["active_jobs"] == 0
