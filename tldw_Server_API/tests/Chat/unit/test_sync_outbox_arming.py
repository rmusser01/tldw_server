"""Which completion saves go into the Sync v2 outbox (#3182, Wave 12 lane 12C).

``arm_completion_save`` decides once per request, before the first write, and
sets ``current_sync_outbox_arming`` for the writers. ``drain_after_completion_save``
starts the drain of the request's rows after its last save, in the background:
the reply never waits for it. The end-to-end behaviour is in
``tests/Sync/test_sync_v2_unversioned_completion_save.py`` and
``tests/Sync/test_sync_v2_completion_outbox_end_to_end.py``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat.sync_outbox_arming import (
    SyncOutboxArming,
    arm_completion_save,
    current_sync_outbox_arming,
    drain_after_completion_save,
)
from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import release_owner_drain, try_claim_owner_drain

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
    """Stands in for ``drain_sync_outbox``; records each call, its thread and what ChaCha operation it ran in."""

    def __init__(self, result: object = "drained", error: BaseException | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.release.set()

    def __call__(self, db: Any, *, user_id: str, sync_service: Any, limit: int) -> object:
        with chacha_operation() as operation:  # joins whatever operation the drain runs in
            self.calls.append({"db": db, "user_id": user_id, "sync_service": sync_service, "limit": limit,
                               "operation": operation, "thread": threading.current_thread().name})
        self.release.wait(10)
        if self.error is not None:
            raise self.error
        return self.result


class _Outbox:
    def __init__(self, pending: bool) -> None:
        self.pending = pending

    def has_pending(self, _owner_id: str) -> bool:
        return self.pending


class _OwnerDb:
    """The owner's ChaChaNotes handle, as far as the drainer reads it."""

    backend_type = BackendType.SQLITE

    def __init__(self, *, pending: bool = True) -> None:
        self.sync_outbox = _Outbox(pending)


@pytest.fixture
def drain(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeDrain]:
    fake = _FakeDrain()
    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.outbox_drainer.drain_sync_outbox", fake)
    for name in ("SYNC_V2_OUTBOX_DRAIN_BATCH", "SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC"):
        monkeypatch.delenv(name, raising=False)
    yield fake
    fake.release.set()
    _wait_until_released("7")


def _wait_until_released(owner_id: str) -> None:
    """Wait for a drain left running to finish and release the owner; fail if it never does."""
    deadline = time.monotonic() + 15
    while not try_claim_owner_drain(owner_id):
        assert time.monotonic() < deadline, f"owner {owner_id} is still claimed"
        time.sleep(0.01)
    release_owner_drain(owner_id)


async def _drained(db: Any) -> None:
    """Start the inline drain, then wait for it to end (the reply itself does not wait)."""
    await drain_after_completion_save(db)
    _wait_until_released("7")


async def test_an_armed_save_drains_its_owner_with_the_service_the_arming_found(drain: _FakeDrain) -> None:
    service, db = object(), _OwnerDb()
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=service))

    await _drained(db)

    [call] = drain.calls
    assert (call["db"], call["user_id"], call["sync_service"]) == (db, "7", service)
    assert call["limit"] == load_sync_outbox_drain_config().batch_size


async def test_the_inline_drain_takes_its_rows_bound_from_the_drain_settings(
    drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SYNC_V2_OUTBOX_DRAIN_BATCH`` bounds its rows."""
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_BATCH", "7")
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))

    await _drained(_OwnerDb())

    [call] = drain.calls
    assert call["limit"] == 7


async def test_the_reply_never_waits_for_its_drain(drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch) -> None:
    """The drain is started and left to run: not even ``..._REQUEST_WAIT_SEC``, a push's or pull's bound, holds the reply."""
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", "5")
    drain.release.clear()
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    started = time.monotonic()

    await drain_after_completion_save(_OwnerDb())

    assert time.monotonic() - started < 1
    assert not try_claim_owner_drain("7"), "the drain still running holds the owner"
    drain.release.set()
    _wait_until_released("7")
    assert len(drain.calls) == 1
    assert drain.calls[0]["thread"].startswith("sync-outbox-drain")


async def test_the_inline_drain_holds_no_default_executor_thread(
    drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Message saves run on the default executor; a drain the reply started must not take one of its threads."""
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", "5")
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    drain.release.clear()
    loop = asyncio.get_running_loop()
    default_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="default-executor")
    loop.set_default_executor(default_executor)
    try:
        reply = asyncio.create_task(drain_after_completion_save(_OwnerDb()))
        deadline = time.monotonic() + 5
        while not drain.calls:
            assert time.monotonic() < deadline, "the drain never started"
            await asyncio.sleep(0.01)
        # The drain is held at its gate: the default executor's one thread is still free.
        assert await asyncio.wait_for(loop.run_in_executor(None, lambda: "free"), timeout=1) == "free"
        drain.release.set()
        await reply
        _wait_until_released("7")
    finally:
        drain.release.set()
        default_executor.shutdown(wait=False, cancel_futures=True)


async def test_an_unarmed_request_drains_nothing(drain: _FakeDrain) -> None:
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=None))
    await _drained(_OwnerDb())
    assert drain.calls == []


async def test_a_failed_lookup_is_not_drained_inline(drain: _FakeDrain) -> None:
    """A drain given no service would drop the rows; with no answer from the lookup, the sweep decides."""
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=RuntimeError("store down")))
    await _drained(_OwnerDb())
    assert drain.calls == []


async def test_an_owner_with_nothing_pending_is_not_drained(drain: _FakeDrain) -> None:
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    await _drained(_OwnerDb(pending=False))
    assert drain.calls == []


async def test_a_drain_settings_error_never_fails_the_reply(drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the settings is part of the drain: if it raises, the reply still goes out."""

    def broken_settings() -> Any:
        raise RuntimeError("settings unreadable")

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.sync_outbox_arming.load_sync_outbox_drain_config", broken_settings)
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    await _drained(_OwnerDb())
    assert drain.calls == []


async def test_an_owner_another_drain_holds_is_neither_drained_nor_waited_for(drain: _FakeDrain) -> None:
    """The drain holding the claim publishes the rows; the reply does not wait on its fence."""
    drain.release.clear()  # a drain started here would block until the end of the test
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    assert try_claim_owner_drain("7")
    try:
        started = time.monotonic()
        await drain_after_completion_save(_OwnerDb())
        assert time.monotonic() - started < 1
        assert drain.calls == []
    finally:
        release_owner_drain("7")

    drain.release.set()
    await _drained(_OwnerDb())  # once the owner is free, the same call drains
    assert len(drain.calls) == 1


@pytest.mark.parametrize("error", [None, CharactersRAGDBError("outbox unreadable"), RuntimeError("unexpected")])
async def test_the_owner_is_released_after_its_drain(drain: _FakeDrain, error: BaseException | None) -> None:
    """Finished or failed, the drain releases the owner, and nothing it raises reaches the reply."""
    drain.error = error
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))

    await _drained(_OwnerDb())

    assert len(drain.calls) == 1
    assert try_claim_owner_drain("7"), "the owner is still claimed"
    release_owner_drain("7")


async def test_a_failing_outbox_read_never_fails_the_reply(drain: _FakeDrain) -> None:
    class _Unreadable(_Outbox):
        def has_pending(self, _owner_id: str) -> bool:
            raise CharactersRAGDBError("outbox unreadable")

    db = _OwnerDb()
    db.sync_outbox = _Unreadable(True)
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    await _drained(db)
    assert drain.calls == []


async def test_the_drain_runs_in_a_chacha_operation_of_its_own(drain: _FakeDrain) -> None:
    """The request's operation shares one connection between its threads; a drain left behind must not use it."""
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=object()))
    with chacha_operation(independent=True) as request_operation:
        await _drained(_OwnerDb())
    [call] = drain.calls
    assert call["operation"] is not request_operation
