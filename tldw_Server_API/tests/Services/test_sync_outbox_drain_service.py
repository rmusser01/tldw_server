"""The Sync v2 outbox sweep (#3182, Wave 12 lane 12D; sync doc §4.2).

A completion saved outside the Sync log leaves outbox rows in the owner's
ChaChaNotes. They are published by an inline drain, by the next push or pull of
the owner's device, or, when neither happens, by this periodic sweep. The sweep
walks owners as the Notes Trash job does, passes over owners without an active
Sync profile before opening their database, drains at most
``SYNC_V2_OUTBOX_DRAIN_BATCH`` rows per owner per pass, and never lets one
owner's failure stop the others. A lookup that fails never drops rows: the
drain is not called and the rows wait for the next pass.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreConfigurationError
from tldw_Server_API.app.core.Sync.v2.materializers import ChatConversationMaterializer, ChatMessageMaterializer
from tldw_Server_API.app.core.Sync.v2.models import M1_SYNC_DOMAINS, M1_SYNC_OPERATIONS, SyncDomain
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import release_owner_drain, try_claim_owner_drain
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.app.services import chacha_owner_sweep
from tldw_Server_API.app.services import sync_outbox_drain_service as drain_service
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _ready_encryption

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
CHAT_DOMAINS: list[SyncDomain] = ["chat.conversation", "chat.message"]


# ---------------------------------------------------------------------------
# Helpers: owners with an active profile, and what a completion save leaves
# ---------------------------------------------------------------------------


@dataclass
class _Owner:
    """One owner's ChaChaNotes, the Sync materializers' own handle on it, and an active profile."""

    db: CharactersRAGDB
    projection: CharactersRAGDB
    service: SyncV2Service


def _active_profile_for(
    owner_id: str,
    sync_database: SyncDatabase,
    projection: CharactersRAGDB,
    *,
    requested_domains: list[SyncDomain] | None = None,
) -> SyncV2Service:
    """The server front end plus one registered Chatbook device, for ``owner_id``."""
    service = SyncV2Service(
        store=SyncV2Store(sync_database),
        adapters=SyncAdapterRegistry(
            [StaticSyncAdapter(domain=domain, supported_adapter_versions={1}) for domain in M1_SYNC_DOMAINS]
        ),
        materializers={
            "chat.conversation": ChatConversationMaterializer(projection),
            "chat.message": ChatMessageMaterializer(projection),
        },
        settings=SyncV2Settings(
            supported_domains=list(M1_SYNC_DOMAINS),
            operations={domain: list(operations) for domain, operations in M1_SYNC_OPERATIONS.items()},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    if requested_domains is not None:
        service.store.get_or_create_default_personal_dataset(owner_id, reading_only=True)
    service.bootstrap_profile(
        user_id=owner_id,
        mode="server_frontend",
        device_id="frontend-device",
        device_name="Server frontend",
        requested_domains=requested_domains,
    )
    service.register_device(
        user_id=owner_id, display_name="Offline laptop", client_type="chatbook", device_id="offline-device"
    )
    return service


@pytest.fixture()
def make_owner(tmp_path: Path) -> Iterator[Callable[[int], _Owner]]:
    made: list[_Owner] = []

    def make(owner: int) -> _Owner:
        root = tmp_path / f"owner-{owner}"
        db = CharactersRAGDB(db_path=str(root / "ChaChaNotes.db"), client_id=str(owner))
        projection = CharactersRAGDB(db_path=db.db_path_str, client_id=str(owner))
        created = _Owner(
            db, projection, _active_profile_for(str(owner), SyncDatabase(sqlite_path=root / "Sync_v2.db"), projection)
        )
        made.append(created)
        return created

    yield make
    for owner in made:
        owner.projection.close_all_connections()
        owner.db.close_all_connections()


def _save_turn(db: CharactersRAGDB, chat_id: str = "chat") -> list[str]:
    """A chat, a question and an answer, each saved with its outbox row, as the completion save does."""
    owner = str(db.client_id)
    with db.transaction() as conn:
        db.add_conversation({"id": chat_id, "title": "Saved by a completion", "client_id": owner}, conn=conn)
        db.sync_outbox.enqueue(conn, owner_id=owner, domain="chat.conversation", object_id=chat_id)
    saved = [chat_id]
    parent: str | None = None
    for sender in ("user", "assistant"):
        message_id = f"{chat_id}-{sender}"
        with db.transaction() as conn:
            db.add_message(
                {
                    "id": message_id,
                    "conversation_id": chat_id,
                    "sender": sender,
                    "content": f"{sender} text",
                    "parent_message_id": parent,
                },
                conn=conn,
            )
            db.sync_outbox.enqueue(
                conn, owner_id=owner, domain="chat.message", object_id=message_id, conversation_id=chat_id
            )
        saved.append(message_id)
        parent = message_id
    return saved


def _published(owner: _Owner) -> list[str]:
    owner_id = str(owner.db.client_id)
    dataset_id = owner.service.profile(user_id=owner_id).active_dataset_id or ""
    envelopes = owner.service.store.list_envelopes_after(dataset_id, 0, domains=CHAT_DOMAINS, limit=100)
    return [envelope.object_id for envelope in envelopes]


def _outbox(db: CharactersRAGDB) -> list[tuple[str, int, str | None]]:
    rows = db.execute_query(
        "SELECT object_id, attempts, last_error_code FROM sync_outbox WHERE owner_id = ? ORDER BY seq",
        (str(db.client_id),),
    ).fetchall()
    return [(row["object_id"], int(row["attempts"]), row["last_error_code"]) for row in rows]


def _owner_pages(owners: list[int]):
    ordered = sorted(owners)

    async def page(after_id: int | None, limit: int) -> list[int]:
        return [owner for owner in ordered if after_id is None or owner > after_id][:limit]

    return page


async def _pass(
    dbs: dict[int, Any],
    services: dict[int, Any],
    *,
    opened: list[int] | None = None,
    **overrides: Any,
) -> drain_service.SyncOutboxDrainPassResult:
    """One pass over ``dbs``' owners; a value that is an exception is raised by the open or the lookup."""
    seen = opened if opened is not None else []

    async def open_owner_db(owner: int) -> Any:
        seen.append(owner)
        value = dbs[owner]
        if isinstance(value, Exception):
            raise value
        return value

    def resolve_sync_service(owner_id: str) -> Any:
        value = services.get(int(owner_id))
        if isinstance(value, Exception):
            raise value
        return value

    options: dict[str, Any] = {
        "batch_size": 200,
        "list_owner_page": _owner_pages(list(dbs)),
        "open_owner_db": open_owner_db,
        "resolve_sync_service": resolve_sync_service,
    }
    options.update(overrides)
    return await drain_service.run_sync_outbox_drain_pass(**options)


class _BrokenSyncService:
    """An active Sync service whose every call fails, as an unreachable Sync database does."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("sync store unavailable")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_defaults_sweep_every_five_minutes_in_batches_of_200() -> None:
    config = load_sync_outbox_drain_config(env={})

    assert (config.enabled, config.interval_sec, config.batch_size) == (None, 300, 200)
    assert (config.request_wait_sec, config.stale_warn_sec) == (2.0, 86400)
    assert config.job_enabled(default=True) is True
    assert config.job_enabled(default=False) is False


def test_the_enabled_flag_overrides_the_default() -> None:
    off = load_sync_outbox_drain_config(env={"SYNC_V2_OUTBOX_DRAIN_ENABLED": "false"})
    on = load_sync_outbox_drain_config(env={"SYNC_V2_OUTBOX_DRAIN_ENABLED": "1"})

    assert off.job_enabled(default=True) is False
    assert on.job_enabled(default=False) is True


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC": "5"}, {"interval_sec": 30}),
        ({"SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC": "soon"}, {"interval_sec": 300}),
        ({"SYNC_V2_OUTBOX_DRAIN_BATCH": "0"}, {"batch_size": 1}),
        ({"SYNC_V2_OUTBOX_DRAIN_BATCH": "5000"}, {"batch_size": 1000}),
        ({"SYNC_V2_OUTBOX_DRAIN_BATCH": "many"}, {"batch_size": 200}),
        ({"SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC": "-1"}, {"request_wait_sec": 0.0}),
        ({"SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC": "0.5"}, {"request_wait_sec": 0.5}),
        ({"SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC": "120"}, {"request_wait_sec": 30.0}),
        ({"SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC": "nan"}, {"request_wait_sec": 2.0}),
        ({"SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC": "later"}, {"request_wait_sec": 2.0}),
        ({"SYNC_V2_OUTBOX_STALE_WARN_SEC": "1"}, {"stale_warn_sec": 60}),
        ({"SYNC_V2_OUTBOX_STALE_WARN_SEC": "99999999999"}, {"stale_warn_sec": 365 * 86400}),
        ({"SYNC_V2_OUTBOX_STALE_WARN_SEC": "?"}, {"stale_warn_sec": 86400}),
    ],
)
def test_unparsable_numbers_fall_back_to_defaults_and_values_are_clamped(
    env: dict[str, str], expected: dict[str, Any]
) -> None:
    config = load_sync_outbox_drain_config(env=env)

    assert {key: getattr(config, key) for key in expected} == expected


# ---------------------------------------------------------------------------
# A pass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_pass_drains_each_owner_with_pending_rows(make_owner: Callable[[int], _Owner]) -> None:
    first, second = make_owner(1), make_owner(2)
    first_turn = _save_turn(first.db, "chat-one")
    second_turn = _save_turn(second.db, "chat-two")

    result = await _pass({1: first.db, 2: second.db}, {1: first.service, 2: second.service})

    assert (result.owners, result.published, result.failed_owners) == (2, 6, 0)
    assert _published(first) == first_turn
    assert _published(second) == second_turn
    assert _outbox(first.db) == _outbox(second.db) == []


@pytest.mark.asyncio
async def test_the_largest_stale_threshold_still_lets_a_pass_drain(make_owner: Callable[[int], _Owner]) -> None:
    """A huge ``SYNC_V2_OUTBOX_STALE_WARN_SEC`` is clamped, so the pass's threshold never overflows a date."""
    owner = make_owner(1)
    turn = _save_turn(owner.db)
    config = load_sync_outbox_drain_config(env={"SYNC_V2_OUTBOX_STALE_WARN_SEC": "99999999999"})

    result = await _pass({1: owner.db}, {1: owner.service}, stale_warn_sec=config.stale_warn_sec, now=NOW)

    assert (result.published, result.failed_owners) == (3, 0)
    assert _published(owner) == turn


@pytest.mark.asyncio
async def test_a_pass_drains_at_most_a_batch_per_owner(make_owner: Callable[[int], _Owner]) -> None:
    """The rest waits for the next pass, or for the owner's device to push or pull."""
    owner = make_owner(1)
    turn = _save_turn(owner.db)

    first = await _pass({1: owner.db}, {1: owner.service}, batch_size=2)
    second = await _pass({1: owner.db}, {1: owner.service}, batch_size=2)

    assert (first.published, second.published) == (2, 1)
    assert _published(owner) == turn


@pytest.mark.asyncio
async def test_owners_without_an_active_sync_profile_are_passed_over_without_opening_their_database(
    make_owner: Callable[[int], _Owner],
) -> None:
    """No Sync storage or no active profile: the lookup answers ``None`` and ChaChaNotes is never opened."""
    synced, unsynced = make_owner(1), make_owner(2)
    _save_turn(synced.db)
    waiting = _save_turn(unsynced.db, "kept")
    opened: list[int] = []

    result = await _pass({1: synced.db, 2: unsynced.db}, {1: synced.service, 2: None}, opened=opened)

    assert opened == [1]
    assert (result.owners, result.published, result.dropped) == (1, 3, 0)
    assert [row[0] for row in _outbox(unsynced.db)] == waiting


@pytest.mark.asyncio
async def test_an_owner_without_a_chacha_database_is_passed_over(make_owner: Callable[[int], _Owner]) -> None:
    owner = make_owner(1)
    _save_turn(owner.db)

    result = await _pass({1: owner.db, 2: None}, {1: owner.service, 2: make_owner(2).service})

    assert (result.owners, result.published, result.failed_owners) == (1, 3, 0)


@pytest.mark.asyncio
async def test_one_owners_failure_does_not_stop_the_others(
    make_owner: Callable[[int], _Owner], monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup_fails, open_fails, drain_fails, healthy = (make_owner(owner) for owner in (1, 2, 3, 4))
    kept = _save_turn(lookup_fails.db, "lookup-fails")
    _save_turn(drain_fails.db, "drain-fails")
    turn = _save_turn(healthy.db, "healthy")

    def unreadable(*_args: Any, **_kwargs: Any) -> Any:
        raise CharactersRAGDBError("outbox unreadable")

    monkeypatch.setattr(drain_fails.db.sync_outbox, "list_pending", unreadable)

    result = await _pass(
        {1: lookup_fails.db, 2: RuntimeError("database unavailable"), 3: drain_fails.db, 4: healthy.db},
        {1: RuntimeError("sync store unavailable"), 2: open_fails.service, 3: drain_fails.service, 4: healthy.service},
    )

    assert result.failed_owners == 3
    assert result.published == 3
    assert _published(healthy) == turn
    # A lookup that failed never calls the drain, so nothing is dropped and no attempt is counted.
    assert _outbox(lookup_fails.db) == [(object_id, 0, None) for object_id in kept]


@pytest.fixture()
def warnings_logged() -> Iterator[list[str]]:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(str(message)), format="{message}", level="WARNING")
    yield logged
    logger.remove(sink)


@pytest.mark.asyncio
async def test_a_skipped_owner_is_named_in_its_warning(
    make_owner: Callable[[int], _Owner], warnings_logged: list[str]
) -> None:
    owner = make_owner(7)
    _save_turn(owner.db)

    await _pass({7: owner.db, 8: RuntimeError("database unavailable")}, {7: RuntimeError("sync store unavailable"), 8: owner.service})

    skipped = [message for message in warnings_logged if "skipped" in message]
    assert len(skipped) == 2
    assert "owner 7" in skipped[0] and "owner 8" in skipped[1]


@pytest.mark.asyncio
async def test_a_configuration_refusal_ends_the_pass_with_one_warning(
    make_owner: Callable[[int], _Owner], warnings_logged: list[str]
) -> None:
    """A shared Sync store in multi-user mode refuses every owner alike, until the configuration changes."""
    owners = {number: make_owner(number) for number in (1, 2, 3)}
    looked_up: list[str] = []
    opened: list[int] = []

    def refused(owner_id: str) -> Any:
        looked_up.append(owner_id)
        raise SyncStoreConfigurationError("Sync v2 is configured with a shared store")

    result = await _pass(
        {number: owner.db for number, owner in owners.items()}, {}, opened=opened, resolve_sync_service=refused
    )

    assert (looked_up, opened) == (["1"], [])
    assert (result.owners, result.failed_owners) == (0, 1)
    refusals = [message for message in warnings_logged if "sync_outbox_drain" in message]
    assert len(refusals) == 1
    assert "configuration" in refusals[0] and "owner 1" in refusals[0]


@pytest.mark.asyncio
async def test_a_sync_failure_leaves_the_rows_pending_for_the_next_pass(make_owner: Callable[[int], _Owner]) -> None:
    owner = make_owner(1)
    turn = _save_turn(owner.db)

    result = await _pass({1: owner.db}, {1: _BrokenSyncService()})

    assert (result.owners, result.published, result.pending, result.failed_owners) == (1, 0, 3, 0)
    assert [row[0] for row in _outbox(owner.db)] == turn


@pytest.mark.asyncio
async def test_a_pass_stops_between_owners_when_asked(make_owner: Callable[[int], _Owner]) -> None:
    """Shutdown is checked before every owner, so a pass does not outlast the worker's stop timeout."""
    first, second = make_owner(1), make_owner(2)
    _save_turn(first.db)
    kept = _save_turn(second.db, "kept")
    stop = asyncio.Event()

    def resolve(owner_id: str) -> Any:
        if owner_id == "1":
            stop.set()
            return first.service
        return second.service

    result = await _pass({1: first.db, 2: second.db}, {}, resolve_sync_service=resolve, stop_event=stop)

    assert (result.owners, result.published) == (1, 3)
    assert [row[0] for row in _outbox(second.db)] == kept


@pytest.mark.asyncio
async def test_an_owner_another_drain_of_this_process_is_draining_is_left_to_it(
    make_owner: Callable[[int], _Owner],
) -> None:
    """A device's push or pull may be draining the owner; the sweep does not contend for the fence."""
    owner = make_owner(1)
    turn = _save_turn(owner.db)
    assert try_claim_owner_drain("1") is True
    try:
        result = await _pass({1: owner.db}, {1: owner.service})
    finally:
        release_owner_drain("1")

    assert (result.owners, result.busy_owners, result.published) == (1, 1, 0)
    assert [row[0] for row in _outbox(owner.db)] == turn
    assert (await _pass({1: owner.db}, {1: owner.service})).published == 3


@pytest.mark.asyncio
async def test_a_row_pending_past_the_stale_threshold_is_warned_about_once(make_owner: Callable[[int], _Owner]) -> None:
    stuck, fresh = make_owner(1), make_owner(2)
    _save_turn(stuck.db, "stuck")
    _save_turn(fresh.db, "fresh")
    with stuck.db.transaction() as conn:
        conn.execute("UPDATE sync_outbox SET created_at = ?", ("2026-12-01T00:00:00.000Z",))
    warned: set[tuple[str, int]] = set()
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(str(message)), format="{message}", level="WARNING")
    try:
        for _ in range(2):
            await _pass(
                {1: stuck.db, 2: fresh.db},
                {1: _BrokenSyncService(), 2: _BrokenSyncService()},
                now=NOW,
                stale_warn_sec=86400,
                stale_warned=warned,
            )
    finally:
        logger.remove(sink)

    stale = [message for message in warnings if "still waits to be published" in message]
    assert len(stale) == 1
    assert "owner 1" in stale[0] and "stuck" in stale[0]


@pytest.mark.asyncio
async def test_stale_warning_never_decodes_or_fails_a_deferred_notes_tombstone(
    make_owner: Callable[[int], _Owner], monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = make_owner(1)
    db = owner.db
    with db.transaction() as conn:
        db.sync_outbox.enqueue(
            conn, owner_id="1", domain="notes.note", object_id="deferred-note", tombstone_payload={"deleted_at": "then"}
        )
        conn.execute(
            "UPDATE sync_outbox SET tombstone_payload_json = ?, created_at = ? WHERE owner_id = ?",
            ("{invalid", "2026-12-01T00:00:00.000Z", "1"),
        )
    # Defer Notes via a mismatched restore barrier so drain_sync_outbox returns an empty result while pending rows remain.
    def mismatched(*_args: Any) -> None:
        raise RuntimeError("restored Notes home does not match")

    monkeypatch.setattr(owner.service, "notes_deletion_home", SimpleNamespace(require_default_selection=mismatched))
    warned: set[tuple[str, int]] = set()
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(str(message)), format="{message}", level="WARNING")
    try:
        for _ in range(2):
            result = await _pass(
                {1: db},
                {1: owner.service},
                now=NOW,
                stale_warn_sec=86400,
                stale_warned=warned,
            )
            assert result.published == 0
    finally:
        logger.remove(sink)
    stale = [message for message in warnings if "still waits to be published" in message]
    assert len(stale) == 1
    assert "deferred-note" in stale[0]
    assert _outbox(db) == [("deferred-note", 0, None)]


@pytest.mark.asyncio
async def test_a_stale_check_that_fails_keeps_the_owners_drain_counts(
    make_owner: Callable[[int], _Owner], monkeypatch: pytest.MonkeyPatch, warnings_logged: list[str]
) -> None:
    """The rows were published before the check: the pass counts them, and the owner is not a failure."""
    owner = make_owner(1)
    turn = _save_turn(owner.db)

    def unreadable(*_args: Any, **_kwargs: Any) -> None:
        raise CharactersRAGDBError("outbox unreadable")

    monkeypatch.setattr(drain_service, "_warn_if_stale", unreadable)

    result = await _pass({1: owner.db}, {1: owner.service}, now=NOW, stale_warn_sec=86400)

    assert (result.owners, result.published, result.failed_owners) == (1, 3, 0)
    assert _published(owner) == turn
    assert any("owner 1" in message and "stale" in message for message in warnings_logged)


# ---------------------------------------------------------------------------
# Opening owners
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_sweep_opens_each_owner_with_that_owner_as_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """On PostgreSQL the client id scopes the session to the owner's rows (row-level security)."""
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    monkeypatch.setattr(DB_Manager, "content_db_settings", SimpleNamespace(backend_type=BackendType.POSTGRESQL))
    opened: list[tuple[int, str | None]] = []

    async def provider(user_id: int, client_id: str | None = None) -> str:
        opened.append((user_id, client_id))
        return f"db-{user_id}"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.chacha_db_provider.get_chacha_db_for_user_id", provider
    )

    assert await chacha_owner_sweep.open_owner_chacha_database(7) == "db-7"
    assert opened == [(7, "7")]
    assert drain_service._open_owner_database is chacha_owner_sweep.open_owner_chacha_database


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sweep_publishes_a_chat_only_turn_before_any_device_pulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit Chat selection on a reserved home needs no Notes enrollment (#3182)."""
    db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id="1")
    try:
        service = _active_profile_for(
            "1", SyncDatabase(sqlite_path=tmp_path / "Sync.db"), db, requested_domains=CHAT_DOMAINS
        )
        saved = _save_turn(db)
        stop = asyncio.Event()
        waits = 0

        async def wait(_stop: asyncio.Event, _seconds: float) -> None:
            nonlocal waits
            waits += 1
            if waits == 3:  # startup jitter, then two real passes
                stop.set()

        async def owner_page_source() -> Any:
            return _owner_pages([1])

        async def open_db(owner: int) -> CharactersRAGDB:
            assert owner == 1
            return db

        monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.factory.existing_sync_v2_service_for_user", lambda _: service)
        monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
        monkeypatch.setattr(drain_service, "_open_owner_database", open_db)
        monkeypatch.setattr(drain_service, "_wait_for_next_pass", wait)
        await drain_service.run_sync_outbox_drain_loop(stop)
        assert _outbox(db) == []
        dataset = service.store.list_datasets_for_user("1")[0]
        envelopes = service.store.list_envelopes_after(dataset.dataset_id, 0, domains=CHAT_DOMAINS, limit=100)
        assert [item.object_id for item in envelopes] == saved
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_the_loop_wires_authnz_owners_the_owner_open_and_the_profile_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_outbox_sync_service_for_user

    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_BATCH", "50")
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC", "45")
    monkeypatch.setenv("SYNC_V2_OUTBOX_STALE_WARN_SEC", "600")
    stop = asyncio.Event()
    passes: list[dict[str, Any]] = []
    waits: list[float] = []
    pager = _owner_pages([])

    async def owner_page_source() -> Any:
        return pager

    async def fake_pass(**kwargs: Any) -> drain_service.SyncOutboxDrainPassResult:
        passes.append(kwargs)
        stop.set()
        return drain_service.SyncOutboxDrainPassResult()

    async def no_wait(_stop: asyncio.Event, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(drain_service, "run_sync_outbox_drain_pass", fake_pass)
    monkeypatch.setattr(drain_service, "_wait_for_next_pass", no_wait)

    await asyncio.wait_for(drain_service.run_sync_outbox_drain_loop(stop), timeout=5)

    (options,) = passes
    assert options["list_owner_page"] is pager
    assert options["open_owner_db"] is chacha_owner_sweep.open_owner_chacha_database
    assert options["resolve_sync_service"] is get_active_outbox_sync_service_for_user
    assert (options["batch_size"], options["stale_warn_sec"], options["stop_event"]) == (50, 600, stop)
    assert waits[1:] == [45]


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt", range(5))
async def test_the_loop_waits_a_random_part_of_the_interval_before_its_first_pass(
    monkeypatch: pytest.MonkeyPatch, attempt: int
) -> None:
    """Every process runs the sweep; started together, their drains of each owner would queue on one fence."""
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC", "400")
    stop = asyncio.Event()
    events: list[Any] = []

    async def owner_page_source() -> Any:
        return _owner_pages([])

    async def fake_pass(**_kwargs: Any) -> drain_service.SyncOutboxDrainPassResult:
        events.append("pass")
        stop.set()
        return drain_service.SyncOutboxDrainPassResult()

    async def record_wait(_stop: asyncio.Event, seconds: float) -> None:
        events.append(seconds)

    monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(drain_service, "run_sync_outbox_drain_pass", fake_pass)
    monkeypatch.setattr(drain_service, "_wait_for_next_pass", record_wait)

    await asyncio.wait_for(drain_service.run_sync_outbox_drain_loop(stop), timeout=5)

    first_wait, *rest = events
    assert 0 <= first_wait <= 400 * drain_service.START_JITTER_FRACTION
    assert rest == ["pass", 400]


@pytest.mark.asyncio
async def test_a_stop_during_the_start_jitter_runs_no_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = asyncio.Event()
    passes: list[dict[str, Any]] = []

    async def fake_pass(**kwargs: Any) -> drain_service.SyncOutboxDrainPassResult:
        passes.append(kwargs)
        return drain_service.SyncOutboxDrainPassResult()

    async def stopped_while_waiting(stop_event: asyncio.Event, _seconds: float) -> None:
        stop_event.set()

    async def owner_page_source() -> Any:
        return _owner_pages([])

    monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(drain_service, "run_sync_outbox_drain_pass", fake_pass)
    monkeypatch.setattr(drain_service, "_wait_for_next_pass", stopped_while_waiting)

    await asyncio.wait_for(drain_service.run_sync_outbox_drain_loop(stop), timeout=5)

    assert passes == []


@pytest.mark.asyncio
async def test_the_loop_retries_on_the_next_pass_when_authnz_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = asyncio.Event()
    attempts: list[int] = []
    passes: list[dict[str, Any]] = []

    async def owner_page_source() -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("AuthNZ database pool is not initialized")
        return _owner_pages([])

    async def fake_pass(**kwargs: Any) -> drain_service.SyncOutboxDrainPassResult:
        passes.append(kwargs)
        stop.set()
        return drain_service.SyncOutboxDrainPassResult()

    async def no_wait(_stop: asyncio.Event, _seconds: float) -> None:
        return None

    monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(drain_service, "run_sync_outbox_drain_pass", fake_pass)
    monkeypatch.setattr(drain_service, "_wait_for_next_pass", no_wait)

    await asyncio.wait_for(drain_service.run_sync_outbox_drain_loop(stop), timeout=5)

    assert (len(attempts), len(passes)) == (2, 1)


@pytest.mark.asyncio
async def test_the_loop_keeps_the_stale_warnings_it_gave_across_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = asyncio.Event()
    seen: list[set[tuple[str, int]]] = []

    async def owner_page_source() -> Any:
        return _owner_pages([])

    async def fake_pass(**kwargs: Any) -> drain_service.SyncOutboxDrainPassResult:
        kwargs["stale_warned"].add(("1", len(seen)))
        seen.append(kwargs["stale_warned"])
        if len(seen) == 2:
            stop.set()
        return drain_service.SyncOutboxDrainPassResult()

    async def no_wait(_stop: asyncio.Event, _seconds: float) -> None:
        return None

    monkeypatch.setattr(drain_service, "_authnz_owner_page", owner_page_source)
    monkeypatch.setattr(drain_service, "run_sync_outbox_drain_pass", fake_pass)
    monkeypatch.setattr(drain_service, "_wait_for_next_pass", no_wait)

    await asyncio.wait_for(drain_service.run_sync_outbox_drain_loop(stop), timeout=5)

    assert seen[0] is seen[1]
    assert seen[1] == {("1", 0), ("1", 1)}


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------


@pytest.mark.postgres
@pytest.mark.owner_isolation
@pytest.mark.asyncio
async def test_postgres_a_pass_drains_each_owner_through_their_own_rls_scoped_session(
    tmp_path: Path, pg_restricted_backend: Any
) -> None:
    """Under a role without BYPASSRLS, each owner's session sees and settles only that owner's rows."""
    handles: list[CharactersRAGDB] = []

    def session(owner: int) -> CharactersRAGDB:
        handle = CharactersRAGDB(
            ":memory:", client_id=str(owner), owner_user_id=str(owner), backend=pg_restricted_backend
        )
        handles.append(handle)
        return handle

    try:
        owners = {owner: session(owner) for owner in (1, 2)}
        services = {
            owner: _active_profile_for(
                str(owner), SyncDatabase(sqlite_path=tmp_path / f"Sync-{owner}.db"), session(owner)
            )
            for owner in (1, 2)
        }
        turns = {owner: _save_turn(db, f"chat-{owner}") for owner, db in owners.items()}
        # Each owner's session sees only its own rows.
        assert owners[1].sync_outbox.has_pending("2") is False
        assert owners[2].sync_outbox.has_pending("1") is False

        result = await _pass(owners, services)

        assert (result.owners, result.published, result.failed_owners) == (2, 6, 0)
        for owner, db in owners.items():
            assert _published(_Owner(db, db, services[owner])) == turns[owner]
            # Read through a new session: the drain's outbox deletes are committed, not just visible to it.
            assert session(owner).sync_outbox.has_pending(str(owner)) is False
    finally:
        for handle in handles:
            handle.close_all_connections()
