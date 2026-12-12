"""Which completion saves go into the Sync v2 outbox (#3182, Wave 12 lane 12C).

``arm_completion_save`` decides once per request, before the first write, and
sets ``current_sync_outbox_arming`` for the writers. The end-to-end behaviour
is in ``tests/Sync/test_sync_v2_unversioned_completion_save.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from tldw_Server_API.app.core.Chat.sync_outbox_arming import (
    SyncOutboxArming,
    arm_completion_save,
    current_sync_outbox_arming,
)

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
