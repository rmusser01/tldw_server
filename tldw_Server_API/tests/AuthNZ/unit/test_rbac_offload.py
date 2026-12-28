"""Admission and cancellation behavior for synchronous RBAC work."""

import asyncio
import threading
from weakref import WeakKeyDictionary

import pytest

from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as auth


@pytest.mark.asyncio
async def test_cancelled_lookup_holds_capacity_until_actual_read_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled request cannot free a worker that is still querying."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []
    second_started = threading.Event()

    def lookup(user_id, user_data, *, pii_redact_logs):
        calls.append(user_id)
        if user_id == 2:
            second_started.set()
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release the database worker")
        return [], [], False

    monkeypatch.setattr(auth, "_RBAC_WORKERS", 1)
    monkeypatch.setattr(auth, "_rbac_slots", WeakKeyDictionary())
    monkeypatch.setattr(auth, "_enrich_user_with_rbac", lookup)
    first = asyncio.create_task(auth._load_request_rbac(1, {}, pii_redact_logs=False))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(auth._load_request_rbac(2, {}, pii_redact_logs=True))
        assert not await asyncio.to_thread(second_started.wait, 0.2)
        assert calls == [1]
    finally:
        release.set()
    assert await asyncio.wait_for(second, timeout=3) == ([], [], False)
    assert calls == [1, 2]


@pytest.mark.asyncio
async def test_no_assigned_roles_or_permissions_remains_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offloading must preserve an explicitly empty projection."""
    monkeypatch.setattr(auth.AuthnzRbacRepo, "get_user_roles", lambda self, user_id: [])
    monkeypatch.setattr(auth, "get_effective_permissions", lambda user_id: [])
    assert await auth._load_request_rbac(1, {}, pii_redact_logs=False) == ([], [], False)
