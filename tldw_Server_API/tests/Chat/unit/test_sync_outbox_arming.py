"""Which completion saves go into the Sync v2 outbox (#3182, Wave 12 lane 12C).

``arm_completion_save`` decides once per request, before the first write, and
sets ``current_sync_outbox_arming`` for the writers. ``drain_after_completion_save``
publishes the request's rows after its last save, best effort and bounded. The
end-to-end behaviour is in ``tests/Sync/test_sync_v2_unversioned_completion_save.py``
and ``tests/Sync/test_sync_v2_completion_outbox_end_to_end.py``.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat import sync_outbox_arming
from tldw_Server_API.app.core.Chat.sync_outbox_arming import (
    INLINE_DRAIN_LIMIT,
    SyncOutboxArming,
    arm_completion_save,
    current_sync_outbox_arming,
    drain_after_completion_save,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

pytestmark = pytest.mark.unit

_SAVE = {"owner_id": "7", "persists": True, "scope_type": "global", "media_analysis": False, "versioned": False}


@pytest.fixture(autouse=True)
def _isolated_context() -> Any:
    """Each test reads and writes the variable as one request would; restore it afterwards."""
    token = current_sync_outbox_arming.set(None)
    yield
    current_sync_outbox_arming.reset(token)


class _Lookup:
    def __init__(self, result: object | None = None, error: BaseException | None = None) -> None:
        self.result, self.error, self.calls = result, error, 0

    def __call__(self) -> object | None:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


async def test_a_global_save_by_an_owner_with_an_active_profile_is_armed() -> None:
    lookup = _Lookup(result=object())
    arming = await arm_completion_save(**_SAVE, lookup_active_profile=lookup)
    assert arming == SyncOutboxArming("7")
    assert current_sync_outbox_arming.get() == arming
    assert lookup.calls == 1


async def test_an_owner_without_an_active_profile_is_not_armed() -> None:
    lookup = _Lookup(result=None)
    assert await arm_completion_save(**_SAVE, lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 1


@pytest.mark.parametrize("error", [RuntimeError("store down"), OSError("disk"), KeyError("dataset")])
async def test_a_failed_lookup_arms_so_the_drain_decides(error: BaseException) -> None:
    lookup = _Lookup(error=error)
    assert await arm_completion_save(**_SAVE, lookup_active_profile=lookup) == SyncOutboxArming("7")
    assert current_sync_outbox_arming.get() == SyncOutboxArming("7")


@pytest.mark.parametrize(
    "change",
    [
        {"persists": False},
        {"scope_type": "workspace"},
        {"media_analysis": True},
        {"versioned": True},
        {"owner_id": None},
        {"owner_id": ""},
    ],
)
async def test_saves_that_cannot_be_armed_never_look_the_profile_up(change: dict[str, Any]) -> None:
    lookup = _Lookup(result=object())
    assert await arm_completion_save(**{**_SAVE, **change}, lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 0


async def test_every_request_replaces_a_value_left_in_its_context() -> None:
    """A value left by an earlier request in the same task can never reach this request's saves."""
    current_sync_outbox_arming.set(SyncOutboxArming("earlier-owner"))
    assert await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=None)) is None
    assert current_sync_outbox_arming.get() is None


class _RecordingOutbox:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def enqueue(self, conn: Any, **kwargs: Any) -> bool:
        self.calls.append((conn, kwargs))
        return True


class _Db:
    def __init__(self) -> None:
        self.sync_outbox = _RecordingOutbox()


def test_the_arming_enqueues_in_the_callers_transaction() -> None:
    db, conn = _Db(), object()
    arming = SyncOutboxArming("7")
    arming.enqueue_conversation(db, conn, "chat-1")
    arming.enqueue_messages(db, conn, "chat-1", ["m-1", "m-2"])
    assert db.sync_outbox.calls == [
        (conn, {"owner_id": "7", "domain": "chat.conversation", "object_id": "chat-1"}),
        (conn, {"owner_id": "7", "domain": "chat.message", "object_id": "m-1", "conversation_id": "chat-1"}),
        (conn, {"owner_id": "7", "domain": "chat.message", "object_id": "m-2", "conversation_id": "chat-1"}),
    ]


# ---------------------------------------------------------------------------
# The tenant guard
# ---------------------------------------------------------------------------


async def test_a_database_bound_to_another_tenant_is_not_armed() -> None:
    """On PostgreSQL an outbox row whose owner is not the session's tenant fails RLS and would take the save with it."""
    lookup = _Lookup(result=object())
    assert await arm_completion_save(**_SAVE, tenant_id="8", lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 0


async def test_a_database_bound_to_the_owner_is_armed() -> None:
    arming = await arm_completion_save(**_SAVE, tenant_id="7", lookup_active_profile=_Lookup(result=object()))
    assert arming == SyncOutboxArming("7")


# ---------------------------------------------------------------------------
# The inline drain, after the request's last save
# ---------------------------------------------------------------------------


class _FakeDrain:
    """Stands in for ``drain_sync_outbox``; records each call and what ChaCha operation it ran in."""

    def __init__(self, result: object = "drained", error: BaseException | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.release.set()

    def __call__(self, db: Any, *, user_id: str, sync_service: Any, limit: int) -> object:
        with chacha_operation() as operation:  # joins whatever operation the drain runs in
            self.calls.append({"db": db, "user_id": user_id, "sync_service": sync_service, "limit": limit,
                               "operation": operation})
        self.release.wait(5)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def drain(monkeypatch: pytest.MonkeyPatch) -> _FakeDrain:
    fake = _FakeDrain()
    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.outbox.drain_sync_outbox", fake)
    return fake


async def test_an_armed_save_drains_its_owner_with_the_service_the_arming_found(drain: _FakeDrain) -> None:
    service, db = object(), object()
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=service))

    assert await drain_after_completion_save(db) == "drained"

    [call] = drain.calls
    assert (call["db"], call["user_id"], call["sync_service"]) == (db, "7", service)
    assert call["limit"] == INLINE_DRAIN_LIMIT


async def test_an_unarmed_request_drains_nothing(drain: _FakeDrain) -> None:
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=None))
    assert await drain_after_completion_save(object()) is None
    assert drain.calls == []


async def test_a_failed_lookup_is_not_drained_inline(drain: _FakeDrain) -> None:
    """A drain given no service would drop the rows; with no answer from the lookup, the sweep decides."""
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=RuntimeError("store down")))
    assert await drain_after_completion_save(object()) is None
    assert drain.calls == []


@pytest.mark.parametrize("error", [CharactersRAGDBError("outbox unreadable"), RuntimeError("unexpected")])
async def test_a_failing_drain_never_fails_the_reply(drain: _FakeDrain, error: BaseException) -> None:
    drain.error = error
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    assert await drain_after_completion_save(object()) is None
    assert len(drain.calls) == 1


async def test_a_slow_drain_is_left_behind_after_the_bound(
    drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy fence can make a drain wait for seconds; the reply does not wait past the bound."""
    monkeypatch.setattr(sync_outbox_arming, "INLINE_DRAIN_TIMEOUT_SECONDS", 0.05)
    drain.release.clear()
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    started = time.monotonic()
    try:
        assert await drain_after_completion_save(object()) is None
        assert time.monotonic() - started < 2
    finally:
        drain.release.set()
    assert len(drain.calls) == 1


async def test_the_drain_runs_in_a_chacha_operation_of_its_own(drain: _FakeDrain) -> None:
    """The request's operation shares one connection between its threads; a drain left behind must not use it."""
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    with chacha_operation(independent=True) as request_operation:
        await drain_after_completion_save(object())
    [call] = drain.calls
    assert call["operation"] is not request_operation
