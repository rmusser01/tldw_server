"""Data-subject erasure must remove the subject's Sync v2 copies and unlink their devices (ADR-373)."""

import json
import sqlite3
from contextlib import closing, nullcontext

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management import content_backend, subject_sync
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.subject_sync import erase_sync_state_in_notes, erase_sync_store
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore
from tldw_Server_API.app.core.Sync.v2.chat_h4_continuity import ChatSyncH4Service, SyncH4Error
from tldw_Server_API.app.core.Sync.v2.factory import _sync_v2_blob_store_for_user
from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate, SyncDeviceUpsert, SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import READING_ONLY_DATASET
from tldw_Server_API.app.services import admin_data_subject_requests_service as service
from tldw_Server_API.tests.Sync import test_sync_v2_retention as retention

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

MARKER = "private-literature-marker"
# Handled by name instead of through a dataset_id column, or holding no subject data.
UNSCOPED = {
    "sync_datasets",
    "sync_devices",
    "sync_personal_context_activation_acks",
    "sync_notes_purge_replicas",
    "sync_schema_migrations",
}


@pytest.fixture(params=["sqlite", "postgresql"])
def sync(request, tmp_path):
    """One store holding two owners, as a shared single-user installation can."""
    if request.param == "sqlite":
        yield SyncDatabase(sqlite_path=tmp_path / "sync.db")
        return
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        yield SyncDatabase(backend=backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def user_dbs(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    for name in ("SYNC_V2_DATABASE_URL", "SYNC_V2_SQLITE_PATH", "SYNC_V2_BLOB_STORE_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: None)
    _sync_v2_blob_store_for_user.cache_clear()
    yield tmp_path
    _sync_v2_blob_store_for_user.cache_clear()


def _columns(db):
    if db.backend_type == BackendType.POSTGRESQL:
        sql = (
            "SELECT table_name AS t, column_name AS c, data_type AS k FROM information_schema.columns "
            "WHERE table_schema=current_schema() AND table_name LIKE 'sync_%'"
        )
    else:
        sql = "SELECT m.name AS t, c.name AS c, c.type AS k FROM sqlite_master m JOIN pragma_table_info(m.name) c WHERE m.type='table' AND m.name LIKE 'sync_%'"
    tables = {}
    for row in db.execute(sql).rows:
        tables.setdefault(row["t"], {})[row["c"]] = row["k"].lower()
    return tables


def _fill_every_table(db, owner):
    """Insert one linked row per table. Only row ownership matters, so value checks are off."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    tables = _columns(db)
    with db.backend.transaction() as conn:
        if postgres:
            db.execute("SET LOCAL session_replication_role = replica", connection=conn)
            for row in db.execute(
                "SELECT conrelid::regclass::text AS t, conname AS c FROM pg_constraint "
                "WHERE contype='c' AND connamespace=current_schema()::regnamespace",
                connection=conn,
            ).rows:
                db.execute(f'ALTER TABLE {row["t"]} DROP CONSTRAINT "{row["c"]}"', connection=conn)
        else:
            db.execute("PRAGMA ignore_check_constraints=ON", connection=conn)
            db.execute("PRAGMA defer_foreign_keys=ON", connection=conn)
        for table, columns in tables.items():
            if table == "sync_schema_migrations":
                continue
            values = {}
            for name, kind in columns.items():
                if name in {"owner_user_id", "user_id", "owner_id"}:
                    values[name] = owner
                elif "int" in kind:
                    values[name] = int(owner)
                elif kind == "boolean":
                    values[name] = False
                elif kind.startswith("timestamp"):
                    values[name] = "2026-12-28T00:00:00+00:00"
                elif name.endswith("_json"):
                    values[name] = json.dumps({"text": f"{MARKER}-{owner}"})
                elif name == "storage_namespace_id":
                    values[name] = owner * 32
                elif name == "storage_key":
                    values[name] = f"blobs/v2/{owner * 32}/file"
                elif name == "resolved_blob_id":
                    values[name] = f"{owner}-blob_id"
                elif name in {"archived_at", "revoked_at", "retention_released_at"}:
                    values[name] = None
                else:
                    values[name] = f"{owner}-{name}"
            db.execute(
                f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
                tuple(values.values()),
                connection=conn,
            )
    if not postgres:
        db.execute("PRAGMA ignore_check_constraints=OFF")


def _rows_of(db, owner):
    """Every table's rows for one owner, whichever column names the owner."""
    found = {}
    for table, columns in _columns(db).items():
        key = next((c for c in ("owner_user_id", "user_id", "owner_id", "dataset_id", "activation_id") if c in columns), None)
        if key is not None:
            value = owner if key in {"owner_user_id", "user_id", "owner_id"} else f"{owner}-{key}"
            found[table] = [dict(row) for row in db.execute(f"SELECT * FROM {table} WHERE {key}=?", (value,)).rows]
    return found


def _link(db, owner, dataset_id="home", device_id="laptop"):
    db.upsert_device(
        SyncDeviceUpsert(device_id=device_id, user_id=owner, display_name="Ana's laptop", client_type="chatbook")
    )
    db.enroll_dataset(
        SyncDatasetCreate(dataset_id=dataset_id, owner_user_id=owner, scope_type="personal", domains=["notes.note"])
    )


def _push(db, entity_id, dataset_id="home", device_id="laptop"):
    return db.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=dataset_id,
            client_envelope_id=f"env-{entity_id}",
            domain="notes.note",
            operation="upsert",
            entity_id=entity_id,
            device_id=device_id,
            payload={"title": "Plan", "content": MARKER},
            payload_hash="sha256:plan",
        )
    )


NOTE_ID = "11111111-1111-4111-8111-111111111111"


def _attach(notes, owner, attachment_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", note_id=NOTE_ID):
    """A note with a registered file, which restricts deletion of the note."""
    notes.add_note("Plan", MARKER, note_id=note_id)
    notes.note_attachment_store.create(
        dataset_id="home", attachment_id=attachment_id, note_id=note_id, file_name="plan.txt",
        original_file_name="plan.txt", content_type="text/plain", size_bytes=42, blob_hash="sha256:" + "1" * 64,
        object_hash="sha256:" + "2" * 64, created_at="2026-09-10T12:00:00+00:00",
        last_modified="2026-09-10T12:00:00+00:00", created_by=owner, source_kind="sync",
    )


def _add_blob(db, owner, storage_key, dataset_id="home"):
    db.execute(
        "INSERT INTO sync_blob_objects (blob_id,dataset_id,owner_user_id,attachment_id,payload_hash,content_type,"
        "size_bytes,encryption_policy,storage_backend,storage_key,status,created_at,updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f"blob-{owner}", dataset_id, owner, "a1", "sha256:x", "text/plain", 1, "server_trusted_v1", "local_fs",
         storage_key, "available", "now", "now"),
    )


async def test_every_sync_table_has_an_erasure_rule(sync):
    """A new Sync table must be keyed by dataset or be classified here and in subject_sync."""
    tables = _columns(sync)
    unscoped = {name for name, columns in tables.items() if "dataset_id" not in columns}
    assert unscoped <= UNSCOPED
    assert tables.keys() >= subject_sync._KEPT


async def test_every_table_is_emptied_for_the_subject_only(sync, tmp_path):
    for owner in ("7", "8"):
        _fill_every_table(sync, owner)
    before = _rows_of(sync, "8")
    assert all(_rows_of(sync, "7").values()) and all(before.values())
    files = LocalSyncBlobStore(tmp_path / "blobs")
    for owner in ("7", "8"):
        path = files.resolve_storage_key(f"blobs/v2/{owner * 32}/file")
        path.parent.mkdir(parents=True)
        path.write_text(MARKER)

    assert erase_sync_store(sync, "7", files, []) == 1

    left = {table for table, rows in _rows_of(sync, "7").items() if rows}
    assert left == subject_sync._KEPT | {"sync_datasets", "sync_devices", "sync_notes_purge_replicas"}
    assert f"{MARKER}-7" not in str(_rows_of(sync, "7"))
    assert _rows_of(sync, "8") == before
    assert not files.resolve_storage_key(f"blobs/v2/{'7' * 32}").exists()
    assert files.resolve_storage_key(f"blobs/v2/{'8' * 32}/file").exists()
    assert erase_sync_store(sync, "7", files, []) == 0


async def test_unlinked_device_is_refused_and_linking_again_starts_empty(sync, tmp_path):
    _link(sync, "7")
    first = _push(sync, "note-1")

    erase_sync_store(sync, "7", LocalSyncBlobStore(tmp_path / "blobs"), [])

    with pytest.raises(Exception, match="not found|not registered|revoked|enrolled"):
        _push(sync, "note-2")
    device = sync.execute("SELECT * FROM sync_devices WHERE device_id='laptop'").rows[0]
    assert (device["status"], device["revoked_reason"]) == ("revoked", "data_erasure")
    assert "Ana" not in str(dict(device))
    again = sync.upsert_device(
        SyncDeviceUpsert(device_id="laptop", user_id="7", display_name="Laptop", client_type="chatbook")
    )
    assert again.status == "revoked"

    home = sync.get_or_create_default_personal_dataset("7")
    assert sync.execute("SELECT COUNT(*) AS n FROM sync_envelopes").rows[0]["n"] == 0
    _link(sync, "7", home.dataset_id, "phone")
    assert _push(sync, "note-3", home.dataset_id, "phone").server_sequence > first.server_sequence


async def test_deletion_ledger_dataset_returns_to_the_reserved_state(sync, tmp_path):
    home = sync.get_or_create_default_personal_dataset("7").dataset_id
    sync.execute(
        "INSERT INTO sync_notes_deletion_home (owner_id,dataset_id,generation,authority_id,ledger_id,sequence,"
        "stamp_mac,default_personal,quarantined,genesis_mac) VALUES ('7',?,'original','home-1','ledger',0,'mac',1,0,'mac')",
        (home,),
    )

    erase_sync_store(sync, "7", LocalSyncBlobStore(tmp_path / "blobs"), [])

    dataset = sync.get_dataset(home)
    assert dataset.domains == []
    assert dataset.metadata == {"default_personal": True, "client_family": "chatbook", READING_ONLY_DATASET: True}
    assert sync.execute("SELECT COUNT(*) AS n FROM sync_notes_deletion_home").rows[0]["n"] == 1
    assert sync.get_or_create_default_personal_dataset("7").dataset_id == home


async def test_interrupted_erasure_keeps_its_rows_and_can_run_again(sync, tmp_path, monkeypatch):
    _link(sync, "7")
    _push(sync, "note-1")
    files = LocalSyncBlobStore(tmp_path / "blobs")
    namespace = sync.get_or_create_storage_namespace("home", owner_user_id="7").storage_namespace_id
    stored = files.resolve_storage_key(f"blobs/v2/{namespace}/file")
    stored.parent.mkdir(parents=True)
    stored.write_text(MARKER)
    legacy = files.resolve_storage_key("blobs/sha256/aa/shared.blob")
    legacy.parent.mkdir(parents=True)
    legacy.write_text(MARKER)
    _add_blob(sync, "7", "blobs/sha256/aa/shared.blob")

    monkeypatch.setattr(subject_sync, "_dataset_tables", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        erase_sync_store(sync, "7", files, [])
    assert not stored.exists() and not legacy.exists()
    assert subject_sync.count_sync_history(sync, "7") == 1
    assert sync.get_dataset("home") is not None

    monkeypatch.undo()
    assert erase_sync_store(sync, "7", files, []) == 1
    assert sync.get_dataset("home") is None
    assert sync.execute("SELECT COUNT(*) AS n FROM sync_blob_objects").rows[0]["n"] == 0


async def test_shared_file_survives_a_reference_added_during_the_check(tmp_path):
    files = LocalSyncBlobStore(tmp_path / "blobs")
    key = "blobs/sha256/aa/shared.blob"
    path = files.resolve_storage_key(key)
    path.parent.mkdir(parents=True)
    path.write_text(MARKER)
    answers = iter([set(), {key}])
    files.delete_shared_blobs({key}, lambda keys: next(answers))
    assert path.read_text() == MARKER

    # A crash after the file was set aside leaves it there for the next run.
    def crash(keys):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        files.delete_shared_blobs({key}, crash)
    assert path.read_text() == MARKER
    files.delete_shared_blobs({key}, lambda keys: set())
    assert not path.exists()
    assert not list(files.resolve_storage_key("_erasing").iterdir())


async def test_file_shared_with_another_users_store_is_kept(user_dbs):
    key = "blobs/sha256/aa/shared.blob"
    for owner in ("7", "8"):
        db = SyncDatabase(user_id=owner)
        _link(db, owner)
        _add_blob(db, owner, key)
    path = _sync_v2_blob_store_for_user("7").resolve_storage_key(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MARKER)

    await service._ERASURE_HANDLERS["sync_history"](7)
    assert path.read_text() == MARKER
    await service._ERASURE_HANDLERS["sync_history"](8)
    assert not path.exists()


async def test_handler_clears_the_store_chat_continuity_and_unsent_queue(user_dbs):
    notes = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(7)), client_id="7")
    with closing(sqlite3.connect(DatabasePaths.get_chacha_db_path(7))) as conn, conn:
        for owner in ("7", "8"):
            conn.execute(
                "INSERT INTO sync_outbox (owner_id,object_domain,object_id,kind,tombstone_payload_json,created_at) "
                "VALUES (?,'notes.note','n1','tombstone',?,'now')",
                (owner, MARKER),
            )
    db = SyncDatabase(user_id="7")
    _link(db, "7")
    _push(db, "note-1")
    state = DatabasePaths.get_user_base_directory(7) / "sync_v2_chat_h4.db"
    chats = ChatSyncH4Service(state, notes, "7")
    chats.register_device(device_id="laptop")
    revision = chats.get_consent().consent_revision
    (chats._blobs_dir / "file").write_text(MARKER)
    with closing(sqlite3.connect(state)) as conn, conn:
        columns = [row[1:4] for row in conn.execute("PRAGMA table_info(sync_h4_envelopes)")]
        required = [(name, kind) for name, kind, notnull in columns if notnull]
        values = ["7" if name == "user_id" else 1 if "INT" in kind.upper() else MARKER for name, kind in required]
        conn.execute("PRAGMA ignore_check_constraints=ON")
        conn.execute(
            f"INSERT INTO sync_h4_envelopes ({','.join(n for n, _ in required)}) VALUES ({','.join('?' * len(values))})",
            values,
        )

    assert await service._count_sync_history(7) == 2
    assert await service._ERASURE_HANDLERS["sync_history"](7) == 2
    assert await service._count_sync_history(7) == 0
    assert await service._ERASURE_HANDLERS["sync_history"](7) == 0

    assert not list(chats._blobs_dir.iterdir())
    consent = chats.get_consent()
    assert consent.sync_enabled is False and consent.consent_revision > revision
    with pytest.raises(SyncH4Error, match="revoked"):
        chats.register_device(device_id="laptop")
    with closing(sqlite3.connect(DatabasePaths.get_chacha_db_path(7))) as conn:
        assert conn.execute("SELECT owner_id FROM sync_outbox").fetchall() == [("8",)]
    for path in (state, DatabasePaths.get_user_base_directory(7) / "Sync_v2.db"):
        assert MARKER.encode() not in path.read_bytes()


async def test_user_without_sync_data_gets_no_store(user_dbs):
    assert await service._count_sync_history(9) == 0
    assert await service._ERASURE_HANDLERS["sync_history"](9) == 0
    assert not list(user_dbs.rglob("*.db"))


async def test_notes_with_registered_files_can_be_erased_after_sync(user_dbs):
    notes = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(7)), client_id="7")
    _attach(notes, "7")
    for category in ("sync_history", "notes"):
        await service._ERASURE_HANDLERS[category](7)
    assert notes.execute_query("SELECT * FROM notes").fetchall() == []


async def test_postgres_content_store_is_cleared_for_the_subject_only(tmp_path, monkeypatch, pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: backend)
    try:
        for owner in ("7", "8"):
            with scoped_context(user_id=owner):
                notes = CharactersRAGDB(str(tmp_path / f"{owner}.db"), client_id=owner, backend=backend)
                _attach(notes, owner, f"{owner * 8}-aaaa-4aaa-8aaa-aaaaaaaaaaaa", f"{owner * 8}-1111-4111-8111-111111111111")
                backend.execute(
                    "INSERT INTO sync_outbox (owner_id,object_domain,object_id,kind,tombstone_payload_json,created_at) "
                    "VALUES (?,'notes.note','n1','tombstone',?,'now')",
                    (owner, MARKER),
                )
        erase_sync_state_in_notes(7, tmp_path / "absent.db")
        for owner, column, table in (
            (owner, column, table)
            for owner in ("7", "8")
            for column, table in (("owner_id", "sync_outbox"), ("client_id", "note_attachments"))
        ):
            with scoped_context(user_id=owner):
                found = backend.execute(f"SELECT COUNT(*) AS n FROM {table} WHERE {column}=?", (owner,)).rows[0]["n"]
            assert found == (owner == "8"), (owner, table)
    finally:
        backend.get_pool().close_all()


async def test_erasure_adds_sync_history_first():
    normalize = service._normalize_requested_categories
    for chosen in (["notes"], ["chat_messages"], ["media_records"], ["notes", "sync_history"]):
        content = [key for key in chosen if key != "sync_history"]
        assert normalize(request_type="erasure", categories=chosen) == ["sync_history", *content]
    assert normalize(request_type="erasure", categories=["audit_events"]) == ["audit_events"]
    assert normalize(request_type="access", categories=["notes"]) == ["notes"]


class _Requests:
    """Keeps checkpoints as the real repository does, without a database."""

    def __init__(self):
        self.completed = {}
        self.status = None

    def erasure_guard(self, request_id):
        return nullcontext()

    async def update_request_status(self, request_id, status, *, completed=None, **_):
        self.status = status
        self.completed = dict(completed if completed is not None else self.completed)
        return dict(self.completed)


async def test_note_files_held_only_in_sync_require_notes(user_dbs):
    db = SyncDatabase(user_id="7")
    _fill_every_table(db, "7")
    requests = _Requests()
    for categories in (["sync_history", "chat_messages"], ["sync_history"]):
        with pytest.raises(HTTPException) as refused:
            await service.execute_dsr_erasure(
                request_id=1, user_id=7, selected_categories=categories, dsr_repo=requests
            )
        assert refused.value.status_code == 409
        assert "Include Notes" in refused.value.detail
    assert requests.status is None
    assert subject_sync.count_sync_history(db, "7") == 1
    await service._require_note_files_covered(7, ["sync_history", "notes"])
    await service._require_note_files_covered(7, ["audit_events"])


async def test_only_uploaded_note_files_count_as_held_in_sync(tmp_path):
    """The same check against bindings written by a real attachment push."""
    note_sync = retention._v2_retention_service(tmp_path)
    db = note_sync.store.db
    digest = "sha256:" + "a" * 64
    attachment = retention._v2_attachment_envelope(digest)
    assert subject_sync.has_note_files(db, "user-1") is False
    retention._store_v2_blob(note_sync, blob_id="blob-1", blob_hash=digest)
    note_sync.push(
        user_id="user-1", dataset_id="dataset-v2", device_id="device-v2", envelopes=[attachment]
    )
    assert subject_sync.has_note_files(db, "user-1") is True
    assert subject_sync.has_note_files(db, "user-2") is False


async def test_content_is_kept_until_sync_erasure_succeeds(user_dbs, monkeypatch):
    calls = []
    fail = True

    async def erase_sync(user_id):
        calls.append("sync")
        if fail:
            raise RuntimeError("temporary")
        return 1

    async def erase_notes(user_id):
        calls.append("notes")
        return 2

    monkeypatch.setitem(service._ERASURE_HANDLERS, "sync_history", erase_sync)
    monkeypatch.setitem(service._ERASURE_HANDLERS, "notes", erase_notes)
    requests = _Requests()
    request = {"request_id": 1, "user_id": 7, "selected_categories": ["sync_history", "notes"], "dsr_repo": requests}

    assert (await service.execute_dsr_erasure(**request))["status"] == "failed"
    assert calls == ["sync"] and requests.completed == {}
    fail = False
    assert (await service.execute_dsr_erasure(**request))["status"] == "completed"
    assert calls == ["sync", "sync", "notes"]
    assert requests.completed == {"sync_history": 1, "notes": 2}
