"""Mounted create contracts with independently connected Notes and Sync PostgreSQL writers."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar
from threading import Barrier, Event
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.endpoints import notes as endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.domain_adapters.notes import NotesDomainAdapter
from tldw_Server_API.app.core.Sync.v2.domain_adapters.notes_organization import NotesOrganizationDomainAdapter
from tldw_Server_API.app.core.Sync.v2.materializers import (
    ChatConversationMaterializer,
    NotesMaterializer,
    NotesOrganizationMaterializer,
)
from tldw_Server_API.app.core.Sync.v2.models import M1_SYNC_DOMAINS, NOTES_ORGANIZATION_DOMAINS
from tldw_Server_API.app.core.Sync.v2.notes_organization_bootstrap import NotesOrganizationBootstrapper
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_server_origin_capture import _notes_app, _ready_encryption

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
OWNER = "user-1"
BASE = "/api/v1/notes/"


@pytest.fixture
def open_writer(pg_database_config: DatabaseConfig) -> Iterator[Callable[[], tuple[CharactersRAGDB, SyncV2Service]]]:
    """Open independent app writers on one disposable native database."""
    with ExitStack() as resources:

        def backend():
            result = DatabaseBackendFactory.create_backend(pg_database_config)
            resources.callback(result.get_pool().close_all)
            return result

        def connect():
            db = CharactersRAGDB(":memory:", client_id=OWNER, backend=backend())
            resources.callback(db.close_all_connections)
            adapters = [
                NotesDomainAdapter() if domain == "notes.note" else StaticSyncAdapter(domain, {1})
                for domain in M1_SYNC_DOMAINS
            ]
            adapters.extend(NotesOrganizationDomainAdapter(domain) for domain in NOTES_ORGANIZATION_DOMAINS)
            service = SyncV2Service(
                store=SyncV2Store(SyncDatabase(user_id=OWNER, backend=backend())),
                adapters=SyncAdapterRegistry(adapters),
                materializers={
                    "chat.conversation": ChatConversationMaterializer(db),
                    "notes.note": NotesMaterializer(db),
                    **{domain: NotesOrganizationMaterializer(db, domain) for domain in NOTES_ORGANIZATION_DOMAINS},
                },
                dataset_bootstrapper=NotesOrganizationBootstrapper(db),
                settings=SyncV2Settings(server_trusted_encryption=_ready_encryption()),
            )
            service.bootstrap_profile(
                user_id=OWNER,
                mode="server_frontend",
                device_id="frontend-device",
                requested_domains=[*M1_SYNC_DOMAINS, *NOTES_ORGANIZATION_DOMAINS],
            )
            return db, service

        yield connect


@pytest.mark.parametrize("organized", [False, True])
def test_replay_pre_marker_journal_after_edit(open_writer, monkeypatch, organized):
    db, service = open_writer()
    client = _notes_app(monkeypatch, chacha_db=db, sync_service=service)
    payload = {"id": str(uuid4()), "title": "First", "content": "Acknowledged"}
    if organized:
        payload["keywords"] = ["Tag"]
    key = {"Idempotency-Key": "historical-record"}
    with monkeypatch.context() as old:
        if organized:
            plan = endpoint._organization_capture.plan_compound_note

            def historical_plan(*args, **kwargs):
                kwargs.pop("create_only", None)
                kwargs.pop("note_client_envelope_id", None)
                return plan(*args, **kwargs)

            old.setattr(endpoint._organization_capture, "plan_compound_note", historical_plan)
        else:
            capture = endpoint.capture_server_origin_mutation

            def historical_capture(*args, **kwargs):
                kwargs.pop("routing_metadata", None)
                return capture(*args, **kwargs)

            old.setattr(endpoint, "capture_server_origin_mutation", historical_capture)
        created = client.post(BASE, json=payload, headers=key)
    assert created.status_code == 201, created.text
    dataset = service.profile(user_id=OWNER).active_dataset_id
    history = service.store.list_envelopes_after(dataset, 0)
    assert all("notes_create_only" not in event.routing_metadata for event in history)
    assert all("notes_create_request_fingerprint" not in event.routing_metadata for event in history)
    assert client.post(BASE, json=payload, headers=key).json() == created.json()
    changed = client.post(BASE, json={**payload, "content": "Different"}, headers=key)
    assert changed.status_code == 409, changed.text
    assert history == service.store.list_envelopes_after(dataset, 0)
    edited = client.put(BASE + payload["id"], json={"content": "Updated"}, headers={"expected-version": "1"})
    assert edited.status_code == 200, edited.text
    assert client.post(BASE, json=payload, headers=key).json() == created.json()


@pytest.mark.parametrize("route", ["single", "bulk"])
@pytest.mark.parametrize("first_organized", [False, True])
def test_create_key_spans_plain_and_organized_requests(open_writer, monkeypatch, route, first_organized):
    db, service = open_writer()
    client = _notes_app(monkeypatch, chacha_db=db, sync_service=service)
    key = {"Idempotency-Key": "one-create"}
    plain = {"title": "Initial", "content": "Retained"}
    grouped = {**plain, "keywords": ["Tag"]}
    first, other = (grouped, plain) if first_organized else (plain, grouped)

    def create(body):
        if route == "bulk":
            return client.post(BASE + "bulk", json={"notes": [body]}, headers=key)
        return client.post(BASE, json=body, headers=key)

    created = create(first)
    assert created.status_code == (200 if route == "bulk" else 201), created.text
    assert create(first).json() == created.json()
    dataset = service.profile(user_id=OWNER).active_dataset_id
    history = service.store.list_envelopes_after(dataset, 0)
    conflict = create(other)
    assert conflict.status_code == (207 if route == "bulk" else 409), conflict.text
    if route == "bulk":
        assert conflict.json()["results"][0]["success"] is False
    assert service.store.list_envelopes_after(dataset, 0) == history


@pytest.mark.parametrize(
    ("modes", "keyed", "same", "expected"),
    [
        (("direct", "direct"), False, False, [201, 409]),
        (("plain", "plain"), False, False, [201, 409]),
        (("group", "group"), False, False, [201, 409]),
        (("plain", "plain"), True, True, [201, 201]),
        (("group", "group"), True, True, [201, 201]),
        (("plain", "plain"), True, False, [201, 409]),
        (("group", "group"), True, False, [201, 409]),
        (("plain", "group"), True, True, [201, 409]),
    ],
)
def test_concurrent_create_at_append(open_writer, monkeypatch, modes, keyed, same, expected):
    writers = [open_writer(), open_writer()]
    clients = [_notes_app(monkeypatch, chacha_db=db, sync_service=service) for db, service in writers]
    current = ContextVar("active_create_service", default=None)
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: current.get())
    gate = Barrier(2, timeout=20)
    note_id = str(uuid4())

    def at_append(method):
        def wait(*args, **kwargs):
            gate.wait()
            return method(*args, **kwargs)

        return wait

    def create(index, mode):
        db, service = writers[index]
        current.set(None if mode == "direct" else service)
        content = "First" if same or not index else "Second"
        payload = {"title": content, "content": content}
        if not keyed:
            payload["id"] = note_id
        if mode == "group":
            payload["keywords"] = [content]
        return clients[index].post(BASE, json=payload, headers={"Idempotency-Key": "simultaneous"} if keyed else {})

    for mode, (db, service) in zip(modes, writers, strict=True):
        target, method = {
            "plain": (service.store, "insert_envelope"),
            "group": (service.store, "insert_envelopes_atomic"),
            "direct": (db, "add_note"),
        }[mode]
        monkeypatch.setattr(target, method, at_append(getattr(target, method)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(create, i, mode) for i, mode in enumerate(modes)]
        replies = [f.result(timeout=30) for f in attempts]
    assert sorted(r.status_code for r in replies) == expected, [r.text for r in replies]
    accepted = [r.json() for r in replies if r.status_code == 201]
    first = accepted[0]
    assert all(note == first for note in accepted)
    db, service = writers[0]
    row = db.get_note_by_id(first["id"])
    assert (row["title"], row["content"], row["version"]) == (first["title"], first["content"], 1)
    dataset = service.profile(user_id=OWNER).active_dataset_id
    count = 0 if modes[0] == "direct" else 3 if first["keywords"] else 1
    assert len(service.store.list_envelopes_after(dataset, 0)) == count


@pytest.mark.parametrize("keyed", [False, True])
def test_competing_create_after_state_read(open_writer, monkeypatch, keyed):
    writers = [open_writer(), open_writer()]
    clients = [_notes_app(monkeypatch, chacha_db=db, sync_service=service) for db, service in writers]
    current = ContextVar("create_writer")
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: current.get())
    evaluating, committed = Event(), Event()
    evaluate = writers[0][1]._evaluate_envelope

    def after_state_read(*args, **kwargs):
        evaluating.set()
        assert committed.wait(timeout=15)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(writers[0][1], "_evaluate_envelope", after_state_read)
    payload = {"id": str(uuid4()), "title": "Note", "content": "Losing bytes"}
    key = {"Idempotency-Key": "state-read"} if keyed else {}

    def lose():
        current.set(writers[0][1])
        return clients[0].post(BASE, json=payload, headers=key)

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(lose)
        try:
            assert evaluating.wait(timeout=15)
            current.set(writers[1][1])
            winner = clients[1].post(BASE, json={**payload, "content": "Winner"}, headers=key)
        finally:
            committed.set()
        loser = result.result(timeout=20)
    assert winner.status_code == 201, winner.text
    assert loser.status_code == 409, loser.text
    assert writers[0][0].get_note_by_id(payload["id"])["content"] == "Winner"


@pytest.mark.parametrize("deleted", [False, True], ids=["updated", "soft-deleted"])
def test_new_plain_receipt_returns_immutable_acknowledgement(open_writer, monkeypatch, deleted):
    db, service = open_writer()
    client = _notes_app(monkeypatch, chacha_db=db, sync_service=service)
    payload = {"title": "Original", "content": "Acknowledged"}
    key = {"Idempotency-Key": "original-ack"}
    created = client.post(BASE, json=payload, headers=key)
    assert created.status_code == 201, created.text
    first = created.json()
    assert first["folders"] == [] and first["keywords"] == []
    # A changed raw request can project the same bytes when the title is explicit.
    changed = client.post(BASE, json={**payload, "auto_title": True}, headers=key)
    assert changed.status_code == 409, changed.text
    path = BASE + first["id"]
    later = (
        client.delete(path, headers={"expected-version": "1"})
        if deleted
        else client.put(path, json={"content": "Revised"}, headers={"expected-version": "1"})
    )
    assert later.is_success, later.text
    replay = client.post(BASE, json=payload, headers=key)
    assert replay.status_code == 201, replay.text
    assert replay.json() == first


def test_first_server_upsert_requires_adoption_of_an_existing_note(open_writer):
    """An unmarked server write today cannot claim a Note created before Sync."""
    db, service = open_writer()
    note_id = str(uuid4())
    db.add_note(note_id=note_id, title="Original", content="Keep")
    before = db.get_note_by_id(note_id)
    with pytest.raises(server_origin.SyncServerOriginMaterializationError) as refused:
        server_origin.capture_server_origin_mutation(
            service,
            user_id=OWNER,
            domain="notes.note",
            operation="upsert",
            object_id=note_id,
            payload={"title": "Replacement", "content": "Losing"},
            source="server_api",
        )
    event = refused.value.envelope
    assert (event.apply_status, event.apply_error_code) == ("conflict", "notes_adoption_required")
    assert service.store.get_object_state(event.dataset_id, "notes.note", note_id) is None
    assert db.get_note_by_id(note_id) == before


@pytest.mark.parametrize("prejournal", [False, True], ids=["journaled", "pre-journal"])
@pytest.mark.parametrize("retained", ["current", "later-version", "same-version-different-bytes"])
def test_legacy_keyed_overwrite_replays_projection_time_when_retained(open_writer, monkeypatch, prejournal, retained):
    """Before create-only capture, even the first journal revision could overwrite an older product."""
    from tldw_Server_API.app.core.DB_Management import Sync_DB
    from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

    db, service = open_writer()
    client = _notes_app(monkeypatch, chacha_db=db, sync_service=service)
    note_id = str(uuid4())
    key = "historic-overwrite"
    original_time = "2026-02-01T01:00:00.000Z"
    event_time = "2026-02-02T02:00:00.000Z"
    projection_time = "2026-02-02T02:00:01.000Z"
    first = {"title": "First", "content": "Before overwrite", "conversation_id": None, "message_id": None}
    old = {**first, "content": "Bytes acknowledged by the historical POST"}
    with monkeypatch.context() as clocks:
        clocks.setattr(db.ctx, "utc_now_iso", lambda: original_time)
        if prejournal:
            db.add_note(note_id=note_id, **first)
            # The old materializer issued no first-create receipt. Reproduce that
            # history only while seeding the overwrite, before the live retry.
            clocks.setattr(NotesMaterializer, "first_create_receipt", lambda *_: None)
        else:
            server_origin.capture_server_origin_mutation(
                service,
                user_id=OWNER,
                domain="notes.note",
                operation="upsert",
                object_id=note_id,
                payload=first,
                source="server_api",
            )
        clocks.setattr(Sync_DB, "utcnow_iso", lambda: event_time)
        clocks.setattr(db.ctx, "utc_now_iso", lambda: projection_time)
        capture = server_origin.capture_server_origin_mutation(
            service,
            user_id=OWNER,
            domain="notes.note",
            operation="upsert",
            object_id=note_id,
            payload=old,
            source="server_api",
            stable_key=server_origin.server_origin_stable_key(
                source="server_api", domain="notes.note", operation="upsert", idempotency_key=key
            ),
        )
    revision = capture.envelope.object_revision
    assert revision == (1 if prejournal else 2)
    row = db.get_note_by_id(note_id)
    assert parse_iso_utc(row["created_at"]) == parse_iso_utc(original_time)
    assert parse_iso_utc(row["last_modified"]) == parse_iso_utc(projection_time)
    if retained == "later-version":
        changed = client.put(
            BASE + note_id, json={"content": "Later edit"}, headers={"expected-version": str(revision)}
        )
        assert changed.status_code == 200, changed.text
    elif retained == "same-version-different-bytes":
        db.upsert_note_from_sync(
            note_id=note_id,
            title=old["title"],
            content="Different bytes at that revision",
            conversation_id=None,
            message_id=None,
            sync_client_id=OWNER,
            object_revision=revision,
            object_hash="replacement",
        )
    before_replay = db.get_note_by_id(note_id)
    replay = client.post(BASE, json={"id": note_id, **old}, headers={"Idempotency-Key": key})
    assert replay.status_code == 201, replay.text
    assert db.get_note_by_id(note_id) == before_replay
    ack = replay.json()
    assert (ack["content"], ack["version"]) == (old["content"], revision)
    assert parse_iso_utc(ack["created_at"]) == parse_iso_utc(original_time)
    assert parse_iso_utc(ack["last_modified"]) == parse_iso_utc(
        projection_time if retained == "current" else event_time
    )
