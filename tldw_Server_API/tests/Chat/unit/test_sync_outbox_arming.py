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
import contextlib
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.core.Chat.sync_outbox_arming import (
    PROFILE_LOOKUP_THREADS,
    SyncOutboxArming,
    arm_completion_save,
    current_sync_outbox_arming,
    current_sync_outbox_fork_arming,
    drain_after_completion_save,
    record_existing_conversation,
)
from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config
from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    BackendType,
    DatabaseError,
    TransientContentionError,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import (
    SyncMaterializationBusyError,
    SyncStoreConfigurationError,
    SyncStoreError,
)
from tldw_Server_API.app.core.Sync.v2.models import M1_SYNC_DOMAINS, SyncDataset
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import release_owner_drain, try_claim_owner_drain

pytestmark = pytest.mark.unit

_SAVE = {"owner_id": "7", "persists": True, "scope_type": "global", "media_analysis": False, "versioned": False}


@pytest.fixture(autouse=True)
def _isolated_context() -> Any:
    """Each test reads and writes the variable as one request would; restore it afterwards."""
    token = current_sync_outbox_arming.set(None)
    fork_token = current_sync_outbox_fork_arming.set(None)
    yield
    current_sync_outbox_fork_arming.reset(fork_token)
    current_sync_outbox_arming.reset(token)


class _Lookup:
    def __init__(self, result: object | None = None, error: BaseException | None = None, delay: float = 0) -> None:
        self.result, self.error, self.delay, self.calls = result, error, delay, 0

    def __call__(self) -> object | None:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.result


_CHAT = ("chat.conversation", "chat.message")


def _service(*, policy: str = "server_trusted_v1", domains: tuple[str, ...] = _CHAT, default: bool = True) -> Any:
    """The owner's active Sync service, as far as the arming reads it: the default dataset and the adapters."""
    dataset = SyncDataset(
        dataset_id="ds-default",
        owner_user_id="7",
        scope_type="personal",
        encryption_policy=policy,
        domains=list(domains),
        workspace_id=None,
        metadata={"default_personal": default, "client_family": "chatbook"},
        created_at="2026-12-11T00:00:00Z",
        updated_at="2026-12-11T00:00:00Z",
    )
    return SimpleNamespace(
        store=SimpleNamespace(list_datasets_for_user=lambda _owner: [dataset]),
        adapters=SyncAdapterRegistry(
            [StaticSyncAdapter(domain=domain, supported_adapter_versions={1}) for domain in M1_SYNC_DOMAINS]
        ),
    )


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink)


async def test_a_global_save_by_an_owner_with_an_active_profile_is_armed() -> None:
    service = _service()
    lookup = _Lookup(result=service)
    arming = await arm_completion_save(**_SAVE, lookup_active_profile=lookup)
    assert arming == SyncOutboxArming("7")
    assert arming is not None and arming.sync_service is service
    assert current_sync_outbox_arming.get() == arming
    assert lookup.calls == 1


async def test_an_owner_without_an_active_profile_is_not_armed() -> None:
    lookup = _Lookup(result=None)
    assert await arm_completion_save(**_SAVE, lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 1


# ---------------------------------------------------------------------------
# Only owners whose rows can publish are armed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "service",
    [
        pytest.param(_service(policy="client_private_v1"), id="client-private"),
        pytest.param(_service(domains=("chat.message",)), id="chat-conversation-not-enrolled"),
        pytest.param(_service(domains=("chat.conversation",)), id="chat-message-not-enrolled"),
        pytest.param(_service(domains=("notes.note",)), id="no-chat-domain-enrolled"),
        pytest.param(_service(default=False), id="no-default-dataset"),
    ],
)
async def test_an_owner_whose_dataset_can_never_take_the_rows_is_not_armed(service: Any) -> None:
    """Rows the drain could only mark failed are never written: they would pile up for good."""
    assert await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=service)) is None
    assert current_sync_outbox_arming.get() is None


async def test_a_lookup_past_its_bound_counts_as_a_failed_lookup() -> None:
    """A slow Sync store never holds the completion: past the bound the save is armed for the sweep."""
    began = time.monotonic()
    arming = await arm_completion_save(
        **_SAVE, lookup_active_profile=_Lookup(result=_service(), delay=2), lookup_timeout_sec=0.1
    )
    assert time.monotonic() - began < 1.5
    assert arming == SyncOutboxArming("7")
    assert arming is not None and arming.sync_service is None


class _HungLookup:
    """A lookup that never answers until the test lets it, recording the thread it ran on."""

    def __init__(self) -> None:
        self.answer = threading.Event()
        self.threads: list[str] = []

    def __call__(self) -> object | None:
        self.threads.append(threading.current_thread().name)
        self.answer.wait(timeout=10)
        return None


async def test_a_lookup_past_its_bound_holds_no_default_executor_thread() -> None:
    """The message saves run on the default executor; a lookup that never answers must not keep one of its threads."""
    hung = _HungLookup()
    loop = asyncio.get_running_loop()
    default_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="default-executor")
    loop.set_default_executor(default_executor)
    try:
        arming = await arm_completion_save(**_SAVE, lookup_active_profile=hung, lookup_timeout_sec=0.1)

        assert arming == SyncOutboxArming("7")
        assert hung.threads and not hung.threads[0].startswith("default-executor"), hung.threads
        assert await asyncio.wait_for(loop.run_in_executor(None, lambda: "free"), timeout=1) == "free"
    finally:
        hung.answer.set()
        default_executor.shutdown(wait=False, cancel_futures=True)


async def test_a_lookup_queued_behind_hung_ones_still_counts_as_failed_at_its_bound() -> None:
    """The lookups' own threads are few; one that waits for a thread is bounded like one that runs."""
    hung = _HungLookup()
    # Long bounds, so a thread that starts late (a loaded machine, or one still freeing from the last test)
    # still takes its hung lookup instead of the lookup being cancelled while queued.
    holders = [
        asyncio.ensure_future(arm_completion_save(**_SAVE, lookup_active_profile=hung, lookup_timeout_sec=5))
        for _ in range(PROFILE_LOOKUP_THREADS)
    ]
    try:
        deadline = time.monotonic() + 5
        while len(hung.threads) < PROFILE_LOOKUP_THREADS and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert len(hung.threads) == PROFILE_LOOKUP_THREADS
        queued = _Lookup(result=_service())
        began = time.monotonic()

        arming = await arm_completion_save(**_SAVE, lookup_active_profile=queued, lookup_timeout_sec=0.2)

        assert time.monotonic() - began < 1.5
        assert arming == SyncOutboxArming("7")
        assert arming is not None and arming.sync_service is None
    finally:
        hung.answer.set()
        await asyncio.gather(*holders, return_exceptions=True)
    await asyncio.sleep(0.2)
    assert queued.calls == 0, "a lookup that timed out while queued must not run later"


@pytest.mark.parametrize(
    "error",
    [
        SyncStoreError("sync store unavailable"),
        SyncMaterializationBusyError(),
        DatabaseError("PostgreSQL checkout unavailable"),
        TransientContentionError("PostgreSQL query execution failed"),
        sqlite3.OperationalError("database is locked"),
        ConnectionError("connection refused"),
        TimeoutError("timed out"),
    ],
)
async def test_a_lookup_that_failed_for_now_arms_so_the_sweep_decides(error: BaseException) -> None:
    """A transient failure may clear: the rows are enqueued, and the sweep publishes them once it does."""
    arming = await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=error))
    assert arming == SyncOutboxArming("7")
    assert arming is not None and arming.sync_service is None
    assert current_sync_outbox_arming.get() == arming


@pytest.mark.parametrize(
    "error",
    [
        SyncStoreConfigurationError("Sync v2 is configured with a shared store while running in multi-user mode."),
        AuthorizationDeniedError("PostgreSQL refused the statement"),
        RuntimeError("Personal Context Sync domain has no strict adapter"),
        ValueError("Sync v2 user path escapes base directory"),
        KeyError("dataset"),
    ],
)
async def test_a_lookup_that_can_never_succeed_does_not_arm(error: BaseException, warnings_logged: list[str]) -> None:
    """A refused configuration fails every lookup, the sweep's too, so armed rows would never drain."""
    assert await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=error)) is None
    assert current_sync_outbox_arming.get() is None
    assert any("owner 7" in message for message in warnings_logged), warnings_logged


async def test_a_failed_lookup_names_its_owner(warnings_logged: list[str]) -> None:
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=SyncStoreError("sync store unavailable")))
    assert any("owner 7" in message for message in warnings_logged), warnings_logged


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
    lookup = _Lookup(result=_service())
    assert await arm_completion_save(**{**_SAVE, **change}, lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 0


async def test_a_workspace_save_is_armed_only_when_it_forks_a_new_global_chat() -> None:
    """A workspace chat is never routed, but a save that forks it writes a new global chat, which Sync must get.

    Nothing is looked up unless the fork happens; then the new chat's save is
    armed as any global save is, for the rest of the request.
    """
    workspace_lookup, global_lookup = _Lookup(result=_service()), _Lookup(result=_service())
    save = {**_SAVE, "scope_type": "workspace"}

    assert await arm_completion_save(
        **save, lookup_active_profile=workspace_lookup, lookup_global_profile=global_lookup
    ) is None
    assert current_sync_outbox_arming.get() is None
    assert (workspace_lookup.calls, global_lookup.calls) == (0, 0)

    arm_fork = current_sync_outbox_fork_arming.get()
    assert arm_fork is not None
    arming = await arm_fork()
    assert arming == SyncOutboxArming("7")
    assert current_sync_outbox_arming.get() == arming
    assert (workspace_lookup.calls, global_lookup.calls) == (0, 1)
    assert current_sync_outbox_fork_arming.get() is None


@pytest.mark.parametrize(
    "change",
    [{"scope_type": "global"}, {"persists": False}, {"media_analysis": True}, {"versioned": True}],
)
async def test_only_a_saving_workspace_completion_can_arm_a_fork(change: dict[str, Any]) -> None:
    current_sync_outbox_fork_arming.set(lambda: None)  # left by an earlier request
    await arm_completion_save(
        **{**_SAVE, "scope_type": "workspace", **change},
        lookup_active_profile=_Lookup(result=None),
        lookup_global_profile=_Lookup(result=_service()),
    )
    assert current_sync_outbox_fork_arming.get() is None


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
    """A ChaChaNotes stand-in: its transactions, and the savepoints opened in the caller's transaction, by kind."""

    def __init__(self) -> None:
        self.sync_outbox = _RecordingOutbox()
        self.transactions: list[object] = []
        self.savepoints: list[str] = []

    @contextlib.contextmanager
    def transaction(self) -> Iterator[object]:
        conn = object()
        self.transactions.append(conn)
        yield conn

    @contextlib.contextmanager
    def savepoint_transaction(self) -> Iterator[object]:
        try:
            yield _CALLERS_TRANSACTION
        except BaseException:
            self.savepoints.append("rolled back")
            raise
        self.savepoints.append("released")


_CALLERS_TRANSACTION = object()
_CHAT_ROW = {"owner_id": "7", "domain": "chat.conversation", "object_id": "chat-1"}


def _message_row(message_id: str, chat_id: str = "chat-1") -> dict[str, Any]:
    return {"owner_id": "7", "domain": "chat.message", "object_id": message_id, "conversation_id": chat_id}


async def test_an_existing_chat_is_enqueued_with_the_first_message_in_its_transaction() -> None:
    """A chat the save writes into but did not create may never have been published; it goes in before its messages.

    It writes nothing of its own: the chat's row goes into the transaction
    of the save's first message, ahead of the message's row.
    """
    db = _Db()
    arming = SyncOutboxArming("7")
    current_sync_outbox_arming.set(arming)

    await record_existing_conversation(db, "chat-1", created=False, persists=True)
    assert (db.transactions, db.sync_outbox.calls) == ([], [])

    arming.enqueue_messages(db, _CALLERS_TRANSACTION, "chat-1", ["m-1"])

    assert db.sync_outbox.calls == [(_CALLERS_TRANSACTION, _CHAT_ROW), (_CALLERS_TRANSACTION, _message_row("m-1"))]
    assert (db.transactions, db.savepoints) == ([], ["released"])


async def test_every_message_transaction_of_the_save_enqueues_the_chat_it_found_first() -> None:
    """An enqueue of a chat that has a row does nothing, so a rolled-back first save cannot leave later ones without it."""
    db = _Db()
    arming = SyncOutboxArming("7")
    current_sync_outbox_arming.set(arming)
    await record_existing_conversation(db, "chat-1", created=False, persists=True)

    arming.enqueue_messages(db, _CALLERS_TRANSACTION, "chat-1", ["m-1"])
    arming.enqueue_messages(db, _CALLERS_TRANSACTION, "chat-1", ["m-2", "m-3"])
    arming.enqueue_messages(db, _CALLERS_TRANSACTION, "chat-2", ["m-4"])

    assert [kwargs for _, kwargs in db.sync_outbox.calls] == [
        _CHAT_ROW,
        _message_row("m-1"),
        _CHAT_ROW,
        _message_row("m-2"),
        _message_row("m-3"),
        _message_row("m-4", "chat-2"),
    ]


@pytest.mark.parametrize(
    ("armed", "created", "persists"),
    [(False, False, True), (True, True, True), (True, False, False)],
    ids=["unarmed", "created-by-this-save", "not-saved"],
)
async def test_a_chat_is_recorded_only_for_an_armed_save_into_a_chat_it_found(
    armed: bool, created: bool, persists: bool
) -> None:
    """A chat this save created is recorded in its create transaction already."""
    db = _Db()
    arming = SyncOutboxArming("7")
    current_sync_outbox_arming.set(arming if armed else None)
    await record_existing_conversation(db, "chat-1", created=created, persists=persists)
    arming.enqueue_messages(db, _CALLERS_TRANSACTION, "chat-1", ["m-1"])
    assert [kwargs for _, kwargs in db.sync_outbox.calls] == [_message_row("m-1")]


@pytest.fixture
def outbox_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[CharactersRAGDB]:
    """Exercise real SQLite writes and savepoints in a private database."""
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    db = CharactersRAGDB(db_path=str(tmp_path / "ChaChaNotes.db"), client_id="7")
    try:
        assert db.backend_type == BackendType.SQLITE
        yield db
    finally:
        db.close_all_connections()


def _refuse_conversation(db: CharactersRAGDB) -> None:
    # FAIL after insertion leaves the row for the caller's savepoint to undo.
    with db.transaction() as conn:
        conn.execute(
            "CREATE TEMP TRIGGER refuse_conversation AFTER INSERT ON sync_outbox "
            "WHEN NEW.object_domain = 'chat.conversation' BEGIN SELECT RAISE(FAIL, 'disk full'); END"
        )


async def test_a_chat_that_cannot_be_recorded_never_fails_its_message(
    outbox_db: CharactersRAGDB,
    warnings_logged: list[str],
) -> None:
    """Only the message survives the failed conversation write, in the original transaction."""
    _refuse_conversation(outbox_db)
    arming = SyncOutboxArming("7")
    current_sync_outbox_arming.set(arming)
    await record_existing_conversation(outbox_db, "chat-1", created=False, persists=True)

    with outbox_db.transaction() as conn:
        arming.enqueue_messages(outbox_db, conn, "chat-1", ["m-1"])
        assert conn.in_transaction
        with contextlib.closing(sqlite3.connect(outbox_db.db_path_str)) as reader:
            assert reader.execute("SELECT count(*) FROM sync_outbox").fetchone()[0] == 0

    [row] = outbox_db.sync_outbox.list_pending("7", 10)
    assert (row["domain"], row["object_id"], row["conversation_id"]) == ("chat.message", "m-1", "chat-1")
    assert any("chat-1" in message and "owner 7" in message for message in warnings_logged), warnings_logged


async def test_a_chat_row_whose_failure_ended_the_transaction_fails_the_message_too(
    outbox_db: CharactersRAGDB,
) -> None:
    """After a transaction ends the message must never be queued on its own."""
    _refuse_conversation(outbox_db)
    arming = SyncOutboxArming("7")
    current_sync_outbox_arming.set(arming)
    await record_existing_conversation(outbox_db, "chat-1", created=False, persists=True)
    ended = outbox_db.get_connection()
    assert not ended.in_transaction

    with pytest.raises(CharactersRAGDBError, match="disk full"):
        arming.enqueue_messages(outbox_db, ended, "chat-1", ["m-1"])
    assert not ended.in_transaction
    assert not outbox_db.sync_outbox.has_pending("7")


def test_the_arming_enqueues_in_the_callers_transaction() -> None:
    db, conn = _Db(), object()
    arming = SyncOutboxArming("7")
    arming.enqueue_conversation(db, conn, "chat-1")
    arming.enqueue_messages(db, conn, "chat-1", ["m-1", "m-2"])
    assert db.sync_outbox.calls == [(conn, _CHAT_ROW), (conn, _message_row("m-1")), (conn, _message_row("m-2"))]


# ---------------------------------------------------------------------------
# The tenant guard
# ---------------------------------------------------------------------------


async def test_a_database_bound_to_another_tenant_is_not_armed() -> None:
    """On PostgreSQL an outbox row whose owner is not the session's tenant fails RLS and would take the save with it."""
    lookup = _Lookup(result=_service())
    assert await arm_completion_save(**_SAVE, tenant_id="8", lookup_active_profile=lookup) is None
    assert current_sync_outbox_arming.get() is None
    assert lookup.calls == 0


async def test_a_database_bound_to_the_owner_is_armed() -> None:
    arming = await arm_completion_save(**_SAVE, tenant_id="7", lookup_active_profile=_Lookup(result=_service()))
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
    service, db = _service(), _OwnerDb()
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
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))

    await _drained(_OwnerDb())

    [call] = drain.calls
    assert call["limit"] == 7


async def test_the_reply_never_waits_for_its_drain(drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch) -> None:
    """The drain is started and left to run: not even ``..._REQUEST_WAIT_SEC``, a push's or pull's bound, holds the reply."""
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", "5")
    drain.release.clear()
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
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
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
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
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(error=SyncStoreError("store down")))
    await _drained(_OwnerDb())
    assert drain.calls == []


async def test_an_owner_with_nothing_pending_is_not_drained(drain: _FakeDrain) -> None:
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
    await _drained(_OwnerDb(pending=False))
    assert drain.calls == []


async def test_a_drain_settings_error_never_fails_the_reply(drain: _FakeDrain, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the settings is part of the drain: if it raises, the reply still goes out."""

    def broken_settings() -> Any:
        raise RuntimeError("settings unreadable")

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.sync_outbox_arming.load_sync_outbox_drain_config", broken_settings)
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
    await _drained(_OwnerDb())
    assert drain.calls == []


async def test_an_owner_another_drain_holds_is_neither_drained_nor_waited_for(drain: _FakeDrain) -> None:
    """The drain holding the claim publishes the rows; the reply does not wait on its fence."""
    drain.release.clear()  # a drain started here would block until the end of the test
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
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
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))

    await _drained(_OwnerDb())

    assert len(drain.calls) == 1
    assert try_claim_owner_drain("7"), "the owner is still claimed"
    release_owner_drain("7")


async def test_a_failing_outbox_read_never_fails_the_reply(
    drain: _FakeDrain,
    outbox_db: CharactersRAGDB,
    warnings_logged: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha import sync_outbox_store

    # Exercise the driver's missing-table path without modifying the schema.
    monkeypatch.setattr(sync_outbox_store, "_HAS_PENDING", "SELECT 1 FROM unavailable_outbox WHERE owner_id = ?")
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
    await _drained(outbox_db)
    assert drain.calls == []
    assert any("a drain failed for owner 7" in message for message in warnings_logged)


async def test_the_drain_runs_in_a_chacha_operation_of_its_own(drain: _FakeDrain) -> None:
    """The request's operation shares one connection between its threads; a drain left behind must not use it."""
    await arm_completion_save(**_SAVE, lookup_active_profile=_Lookup(result=_service()))
    with chacha_operation(independent=True) as request_operation:
        await _drained(_OwnerDb())
    [call] = drain.calls
    assert call["operation"] is not request_operation
