"""RAG checkpoint settlement at the real daily-ledger boundary."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Billing import enforcement
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.RAG.rag_service import batch_usage

pytestmark = pytest.mark.asyncio


async def test_partial_callbacks_and_retries_use_stable_ledger_keys(tmp_path, monkeypatch):
    """Retry both per-index settlement and a whole attempt, including a partial insert."""
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'ledger.db'}"})
    pool = DatabasePool(settings)
    real = ResourceDailyLedger(pool)
    monkeypatch.setattr(batch_usage, "ResourceDailyLedger", lambda: ResourceDailyLedger(pool))
    meter = Mock()
    monkeypatch.setattr(enforcement, "get_billing_enforcer", lambda: meter)
    add = ResourceDailyLedger.add
    failed = False

    async def fail_once(ledger, entry):
        nonlocal failed
        if entry.entity_scope == "org" and not failed:
            failed = True
            raise RuntimeError("transient org insert failure")
        return await add(ledger, entry)

    monkeypatch.setattr(ResourceDailyLedger, "add", fail_once)

    async def dispatch(*, on_query_done, **kwargs):
        await on_query_done(7, "first", None, RuntimeError("query failed"))
        return [None, None]

    try:
        await real.initialize()
        for _ in range(2):
            await batch_usage.run_metered_batch(
                dispatch,
                SimpleNamespace(state=SimpleNamespace(rag_billing_org_id=22)),
                SimpleNamespace(id=1),
                "rag_batch_first",
                queries=["first", "next"],
                query_indices=[7, 10],
                on_query_done=AsyncMock(),
            )
            assert await real.total_for_day("user", "1", "rag_queries") == 2
            assert await real.total_for_day("org", "22", "rag_queries") == 2
            assert meter.apply_usage_delta.call_count == 2
    finally:
        await pool.close()


async def test_cancellation_drains_accounting_and_progress(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    progress = AsyncMock()

    async def log(**kwargs):
        started.set()
        await release.wait()
        return True

    async def dispatch(*, on_query_done, **kwargs):
        await on_query_done(7, "first", None, None)
        pytest.fail("cancellation must stop dispatch")

    monkeypatch.setattr(batch_usage, "log_rag_queries_for_org_context", log)
    task = asyncio.create_task(
        batch_usage.run_metered_batch(
            dispatch,
            SimpleNamespace(state=SimpleNamespace(rag_billing_org_id=22)),
            SimpleNamespace(id=1),
            "rag_batch_first",
            queries=["first"],
            query_indices=[7],
            on_query_done=progress,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=3)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    progress.assert_awaited_once_with(7, "first", None, None)
