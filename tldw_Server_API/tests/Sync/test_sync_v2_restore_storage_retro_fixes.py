"""Regression tests for retro Sync v2 storage, projection, and restore fixes (TASK-17899)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    _existing_owner_rows,
    _ledger,
)
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.DB_Management.sync_restore_attachments import (
    list_restore_attachment_heads,
    resolve_restore_attachment_parser,
    restore_attachment_statuses,
)
from tldw_Server_API.app.core.DB_Management.sync_storage_target import (
    SyncStorageTarget,
    is_sqlite_memory_location,
    parse_sync_storage_target,
    sqlite_file_path,
)
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError

pytestmark = pytest.mark.unit


# --- PR #4648: sync_storage_target & notes_deletion_home URI handling ---


def test_storage_target_unquotes_file_uri_and_preserves_query_params(tmp_path: Path) -> None:
    db_file = tmp_path / "dir with spaces" / "my sync.db"
    db_file.parent.mkdir(parents=True)
    db_file.write_bytes(b"")
    default = tmp_path / "default" / "Sync_v2.db"

    target = parse_sync_storage_target(f"{db_file.as_uri()}?mode=ro", "", default)
    assert target.backend == BackendType.SQLITE
    assert "?mode=ro" in target.location
    assert target.available() is True
    assert sqlite_file_path(target.location) == db_file.resolve()

    # Direct SyncStorageTarget.database_config() canonicalizes uppercase file: URIs, fragments, and duplicate keys.
    raw_uri = f"FILE://{db_file.as_uri()[5:]}?MODE=RO&mode=ro#frag"
    direct_target = SyncStorageTarget(BackendType.SQLITE, raw_uri, True)
    assert direct_target.database_config().sqlite_path == f"file://{db_file.as_uri()[5:]}?mode=ro&mode=ro#frag"
    assert is_sqlite_memory_location("FILE:dup?MODE=MEMORY&mode=ro") is True

    # Plain file: URI without query unquotes to a plain filesystem path.
    plain = parse_sync_storage_target(db_file.as_uri(), "", default)
    assert plain.location == str(db_file)
    assert plain.available() is True


@pytest.mark.parametrize(
    "uri",
    [
        "FILE:mem_case?MODE=MEMORY&CACHE=SHARED",
        "file:mem_case?MODE=MEMORY&CACHE=SHARED",
        "file:?mode=memory&cache=shared",
        "file:/:memory:?cache=shared",
        "file::memory:?cache=shared",
    ],
)
def test_memory_uri_detection_is_case_insensitive_and_isolates_anonymous_shared_uris(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    uri: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert is_sqlite_memory_location(uri) is True
    assert sqlite_file_path(uri) is None
    target = SyncStorageTarget(BackendType.SQLITE, uri, True)
    assert target.in_memory is True
    backend = target.open_backend()
    try:
        actual = str(backend.config.sqlite_path)
        if "mem_case" in uri:
            assert actual == "file:mem_case?mode=memory&cache=shared"
        else:
            # Anonymous and /:memory: shared URIs are rewritten to unique private memory URIs.
            assert actual.startswith("file:sync_v2_")
            assert actual.endswith("?mode=memory&cache=shared")
        # Confirm SQLite truly opened an in-memory database and wrote zero files to CWD.
        db_list = backend.execute("PRAGMA database_list").rows
        assert db_list and db_list[0]["file"] == ""
        assert list(tmp_path.iterdir()) == []
    finally:
        backend.get_pool().close_all()


def test_notes_deletion_home_handles_memory_and_file_uris_without_cwd_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Set up isolated dirs so LedgerLocation's co-location guard validates cleanly.
    user_base = tmp_path / "users"
    backup_base = tmp_path / "backups"
    ledger_dir = tmp_path / "independent_ledger"
    sync_dir = tmp_path / "sync_store"
    for d in (user_base, backup_base, ledger_dir, sync_dir):
        d.mkdir(parents=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_base))
    monkeypatch.chdir(ledger_dir)

    import base64

    binding = {
        "path": str(ledger_dir / "ledger.db"),
        "authority_id": "auth-1",
        "ledger_id": "led-1",
        "key": base64.b64encode(b"0" * 32).decode("ascii"),
    }

    # Rewritten memory URI must NOT add CWD (ledger_dir) to backup roots!
    ledger = _ledger(binding, "file:sync_v2_deadbeef?mode=memory&cache=shared")
    assert ledger is not None

    # Persistent file: URI with ?mode=ro must resolve to sync_dir (not CWD/file:/...).
    sync_file = sync_dir / "Sync_v2.db"
    db = SyncDatabase(sqlite_path=sync_file)
    try:
        db.execute(
            """
            INSERT INTO sync_notes_deletion_home (
                owner_id, dataset_id, generation, genesis_mac, ledger_id, authority_id,
                sequence, stamp_mac, default_personal, quarantined
            ) VALUES ('u1', 'ds1', 1, 'gmac', 'led-1', 'auth-1', 1, 'smac', 1, 0)
            """
        )
    finally:
        db.backend.get_pool().close_all()

    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=f"{sync_file.as_uri()}?mode=ro")
    rows = _existing_owner_rows("u1", config)
    assert len(rows) == 1
    assert rows[0]["dataset_id"] == "ds1"

    # Memory URI returns [] without touching filesystem.
    mem_config = DatabaseConfig(
        backend_type=BackendType.SQLITE, sqlite_path="file:sync_v2_deadbeef?mode=memory&cache=shared"
    )
    assert _existing_owner_rows("u1", mem_config) == []


# --- PR #4646: attachment_projection_counts excludes non-accepted / seq<=0 envelopes ---


def test_attachment_projection_counts_filters_to_accepted_positive_sequence(tmp_path: Path) -> None:
    db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        db.execute(
            """
            INSERT INTO sync_datasets (dataset_id, owner_user_id, scope_type, encryption_policy, created_at, updated_at)
            VALUES ('ds1', 'u1', 'personal', 'server_trusted_v1', '2026-12-01', '2026-12-01')
            """
        )
        # Accepted positive-sequence pending & failed envelopes (SHOULD count)
        for idx, (status, seq, apply_status) in enumerate(
            [
                ("accepted", 1, "pending"),
                ("accepted", 2, "failed"),
                ("conflict", 3, "pending"),
                ("rejected", 4, "failed"),
                ("accepted", 0, "pending"),
            ],
            start=1,
        ):
            db.execute(
                """
                INSERT INTO sync_envelopes (
                    server_sequence, dataset_id, device_id, domain, entity_id, operation,
                    client_envelope_id, server_timestamp, status, apply_status, adapter_version, schema_version
                ) VALUES (?, 'ds1', 'dev1', 'attachment.ref', ?, 'upsert', ?, '2026-12-01', ?, ?, 2, 1)
                """,
                (seq, f"att-{idx}", f"cid-{idx}", status, apply_status),
            )
        counts = db.attachment_projection_counts("ds1")
        assert counts == {"pending": 1, "failed": 1}
    finally:
        db.backend.get_pool().close_all()


# --- PR #4643: restore_attachment_statuses, restore_candidate_ranges, max_cursor, initialize=False ---


def test_restore_attachment_statuses_deleted_at_null_blob_id_and_upload_id_tiebreaker(tmp_path: Path) -> None:
    db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        db.execute(
            """
            INSERT INTO sync_datasets (dataset_id, owner_user_id, scope_type, encryption_policy, created_at, updated_at)
            VALUES ('ds1', 'u1', 'personal', 'server_trusted_v1', '2026-12-01', '2026-12-01')
            """
        )
        # Case 1: soft-deleted blob (deleted_at IS NOT NULL) must NOT be reported available.
        db.execute(
            """
            INSERT INTO sync_blob_objects (
                blob_id, dataset_id, owner_user_id, attachment_id, payload_hash, content_type, size_bytes,
                encryption_policy, storage_backend, storage_key, status, created_at, updated_at, deleted_at
            ) VALUES ('blob-del', 'ds1', 'u1', 'att-del', 'hash-del', 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-del', 'available',
                      '2026-12-01', '2026-12-01', '2026-12-02T00:00:00Z')
            """
        )
        # Case 2: completed upload session with blob_id IS NULL must NOT fall back to legacy alias.
        db.execute(
            """
            INSERT INTO sync_blob_objects (
                blob_id, dataset_id, owner_user_id, attachment_id, payload_hash, content_type, size_bytes,
                encryption_policy, storage_backend, storage_key, status, created_at, updated_at
            ) VALUES ('blob-legacy', 'ds1', 'u1', 'att-null', 'hash-null', 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-legacy', 'available', '2026-12-01', '2026-12-01')
            """
        )
        db.execute(
            """
            INSERT INTO sync_blob_upload_sessions (
                upload_id, dataset_id, owner_user_id, device_id, attachment_id, domain, entity_id,
                content_type, size_bytes, payload_hash, chunk_size, chunk_count, reserved_quota_bytes,
                status, blob_id, created_at, updated_at
            ) VALUES ('u-null', 'ds1', 'u1', 'dev1', 'att-null', 'chat.message', 'e-null',
                      'image/png', 10, 'hash-null', 10, 1, 10,
                      'complete', NULL, '2026-12-01', '2026-12-01')
            """
        )
        # Case 3: tie-breaker upload_id DESC when updated_at matches.
        db.execute(
            """
            INSERT INTO sync_blob_objects (
                blob_id, dataset_id, owner_user_id, attachment_id, payload_hash, content_type, size_bytes,
                encryption_policy, storage_backend, storage_key, status, created_at, updated_at
            ) VALUES ('blob-a', 'ds1', 'u1', 'att-tie', 'hash-a', 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-a', 'available', '2026-12-01', '2026-12-01'),
                     ('blob-z', 'ds1', 'u1', 'att-tie', 'hash-z', 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-z', 'available', '2026-12-01', '2026-12-01')
            """
        )
        db.execute(
            """
            INSERT INTO sync_blob_upload_sessions (
                upload_id, dataset_id, owner_user_id, device_id, attachment_id, domain, entity_id,
                content_type, size_bytes, payload_hash, chunk_size, chunk_count, reserved_quota_bytes,
                status, blob_id, created_at, updated_at
            ) VALUES ('u-001', 'ds1', 'u1', 'dev1', 'att-tie', 'chat.message', 'e-tie',
                      'image/png', 10, 'hash-a', 10, 1, 10,
                      'complete', 'blob-a', '2026-12-01', '2026-12-01'),
                     ('u-002', 'ds1', 'u1', 'dev1', 'att-tie', 'chat.message', 'e-tie',
                      'image/png', 10, 'hash-z', 10, 1, 10,
                      'complete', 'blob-z', '2026-12-01', '2026-12-01')
            """
        )

        # Case 4: v2 revision-bound finalized-deleted blob (status='deleted', deleted_at IS NOT NULL)
        # still reports 'deleted', while stale status='available' with deleted_at IS NOT NULL is excluded.
        aid_v2_del = "a1111111-1111-4111-8111-111111111111"
        aid_v2_stale = "a2222222-2222-4222-8222-222222222222"
        hash_v2_del = "sha256:" + "d" * 64
        hash_v2_stale = "sha256:" + "e" * 64
        db.execute(
            """
            INSERT INTO sync_blob_objects (
                blob_id, dataset_id, owner_user_id, attachment_id, payload_hash, content_type, size_bytes,
                encryption_policy, storage_backend, storage_key, status, created_at, updated_at, deleted_at
            ) VALUES ('blob-v2-del', 'ds1', 'u1', ?, ?, 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-v2-del', 'deleted',
                      '2026-12-01', '2026-12-01', '2026-12-02T00:00:00Z'),
                     ('blob-v2-stale', 'ds1', 'u1', ?, ?, 'image/png', 10,
                      'server_trusted_v1', 'local_fs', 'k-v2-stale', 'available',
                      '2026-12-01', '2026-12-01', '2026-12-02T00:00:00Z')
            """,
            (aid_v2_del, hash_v2_del, aid_v2_stale, hash_v2_stale),
        )
        db.execute(
            """
            INSERT INTO sync_attachment_revision_bindings (
                dataset_id, attachment_id, attachment_revision, blob_hash, size_bytes,
                establishing_server_cursor, availability_at_acceptance, resolved_blob_id, created_at
            ) VALUES ('ds1', ?, 1, ?, 10, 1, 'available', 'blob-v2-del', '2026-12-01'),
                     ('ds1', ?, 1, ?, 10, 2, 'available', 'blob-v2-stale', '2026-12-01')
            """,
            (aid_v2_del, hash_v2_del, aid_v2_stale, hash_v2_stale),
        )

        statuses = restore_attachment_statuses(
            db,
            "ds1",
            dataset_owner="u1",
            blob_owner="u1",
            requests=[
                ("att-del", "hash-del", None),
                ("att-null", "hash-null", None),
                ("att-tie", "hash-a", None),
                ("att-tie", "hash-z", None),
                (aid_v2_del, hash_v2_del, 1),
                (aid_v2_stale, hash_v2_stale, 1),
            ],
        )
        assert ("att-del", "hash-del", None) not in statuses
        assert ("att-null", "hash-null", None) not in statuses
        # upload_id DESC selects u-002 -> blob-z (hash-z), not blob-a (hash-a).
        assert ("att-tie", "hash-a", None) not in statuses
        assert statuses[("att-tie", "hash-z", None)] == "available"
        assert statuses[(aid_v2_del, hash_v2_del, 1)] == "deleted"
        assert (aid_v2_stale, hash_v2_stale, 1) not in statuses
    finally:
        db.backend.get_pool().close_all()


def test_restore_candidate_ranges_handles_malformed_json_and_null_apply_status_and_cursor_bound(
    tmp_path: Path,
) -> None:
    db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        db.execute(
            """
            INSERT INTO sync_datasets (dataset_id, owner_user_id, scope_type, encryption_policy, created_at, updated_at)
            VALUES ('ds1', 'u1', 'personal', 'server_trusted_v1', '2026-12-01', '2026-12-01')
            """
        )
        # Historical pending row with malformed routing_metadata_json must evaluate json_valid without crashing.
        db.execute(
            """
            INSERT INTO sync_envelopes (
                server_sequence, dataset_id, device_id, domain, entity_id, operation,
                client_envelope_id, server_timestamp, status, apply_status, adapter_version, schema_version,
                mutation_group_id, mutation_step, mutation_step_count, mutation_plan_hash, routing_metadata_json
            ) VALUES (1, 'ds1', 'server-origin', 'notes.note', 'n1', 'upsert',
                      'cid-1', '2026-12-01', 'accepted', 'pending', 1, 1, 'mg-1', 0, 1, ?, '{not-json')
            """,
            ("a" * 64,),
        )
        ranges = db.restore_candidate_ranges("ds1", {"notes.note": [1]})
        assert ranges["notes.note"].last_cursor == 1

        # Pending server-origin placement envelope must trip research_note_placement_pending.
        db.execute(
            """
            INSERT INTO sync_envelopes (
                server_sequence, dataset_id, device_id, domain, entity_id, operation,
                client_envelope_id, server_timestamp, status, apply_status, adapter_version, schema_version,
                mutation_group_id, routing_metadata_json
            ) VALUES (2, 'ds1', 'server-origin', 'notes.note', 'n2', 'upsert',
                      'cid-2', '2026-12-01', 'accepted', 'pending', 1, 1, 'mg-2', ?)
            """,
            (json.dumps({"_research_note_placement_v1": True, "source": "notes-api"}),),
        )
        with pytest.raises(SyncStoreError, match="research_note_placement_pending"):
            db.restore_candidate_ranges("ds1", {"notes.note": [1]})

        # max_cursor bounds list_restore_object_heads to cursor <= 1 so concurrent writes > 1 are excluded.
        heads = db.list_restore_object_heads("ds1", {"notes.note": [1]}, set(), limit=10, max_cursor=1)
        assert [h.entity_id for h in heads] == ["n1"]

        # Per-domain max_cursors fences domain A at cursor 1 even while domain B advances past cursor 2.
        db.execute(
            """
            INSERT INTO sync_envelopes (
                server_sequence, dataset_id, device_id, domain, entity_id, operation,
                client_envelope_id, server_timestamp, status, apply_status, adapter_version, schema_version
            ) VALUES (5, 'ds1', 'dev1', 'chat.conversation', 'c1', 'upsert',
                      'cid-chat-5', '2026-12-01', 'accepted', 'applied', 1, 1)
            """
        )
        fenced = db.list_restore_object_heads(
            "ds1",
            {"notes.note": [1], "chat.conversation": [1]},
            set(),
            limit=10,
            max_cursor=5,
            max_cursors={"notes.note": 1, "chat.conversation": 5},
        )
        assert [(h.domain, h.entity_id) for h in fenced] == [
            ("notes.note", "n1"),
            ("chat.conversation", "c1"),
        ]

        # Seed attachment.ref envelopes at cursors 3 and 4 to verify max_cursor bounds attachment heads too.
        for seq, eid in ((3, "att-1"), (4, "att-2")):
            db.execute(
                """
                INSERT INTO sync_envelopes (
                    server_sequence, dataset_id, device_id, domain, entity_id, operation,
                    client_envelope_id, server_timestamp, status, apply_status, adapter_version, schema_version,
                    payload_json
                ) VALUES (?, 'ds1', 'dev1', 'attachment.ref', ?, 'upsert', ?, '2026-12-01',
                          'accepted', 'applied', 2, 1, ?)
                """,
                (seq, eid, f"cid-att-{seq}", json.dumps({"attachment_id": eid, "blob_hash": "h", "parent_object_id": "n1"})),
            )

        # initialize=False initializes _restore_attachment_parser_sql safely without AttributeError.
        lazy_db = SyncDatabase(sqlite_path=tmp_path / "sync.db", initialize=False)
        try:
            assert lazy_db._restore_attachment_parser_sql is None
            assert lazy_db._restore_attachment_parser_checked is False
            bounded_atts = list_restore_attachment_heads(lazy_db, "ds1", [2], set(), set(), max_cursor=3)
            assert [att.entity_id for att in bounded_atts] == ["att-1"]
        finally:
            lazy_db.backend.get_pool().close_all()
    finally:
        db.backend.get_pool().close_all()

    # Legacy-migrated SQLite DB with nullable apply_status must still trip the placement fence.
    legacy_path = tmp_path / "legacy_nullable_apply.db"
    conn = sqlite3.connect(legacy_path)
    try:
        conn.execute(
            """
            CREATE TABLE sync_envelopes (
                server_sequence INTEGER PRIMARY KEY,
                dataset_id TEXT,
                domain TEXT,
                entity_id TEXT,
                operation TEXT,
                client_envelope_id TEXT,
                device_id TEXT,
                mutation_group_id TEXT,
                routing_metadata_json TEXT,
                payload_size_bytes INTEGER,
                adapter_version INTEGER,
                status TEXT,
                apply_status TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO sync_envelopes VALUES (
                1, 'ds1', 'notes.note', 'n-null', 'upsert', 'cid-null',
                'server-origin', 'mg-null', ?, 12, 1, 'accepted', NULL
            )
            """,
            (json.dumps({"_research_note_placement_v1": True, "source": "notes-api"}),),
        )
        conn.commit()
    finally:
        conn.close()

    legacy_db = SyncDatabase(sqlite_path=legacy_path, initialize=False)
    try:
        with pytest.raises(SyncStoreError, match="research_note_placement_pending"):
            legacy_db.restore_candidate_ranges("ds1", {"notes.note": [1]})
    finally:
        legacy_db.backend.get_pool().close_all()


def test_resolve_restore_attachment_parser_handles_pg16_and_legacy_modes() -> None:
    from types import SimpleNamespace

    class _FakePgDB:
        def __init__(self, responses: list[list[dict]]) -> None:
            self._responses = list(responses)
            self._restore_attachment_parser_sql: str | None = None
            self._restore_attachment_parser_checked = False

        def execute(self, _sql: str, *_args, **_kwargs):
            return SimpleNamespace(rows=self._responses.pop(0))

    # PG16+ native pg_input_is_valid supported -> caches None.
    pg16 = _FakePgDB([[{"supported": True}]])
    assert resolve_restore_attachment_parser(pg16) is None  # type: ignore[arg-type]  # test stub DB
    assert pg16._restore_attachment_parser_checked is True

    # PG13-15 legacy function installed -> caches schema-qualified name.
    pg15_ok = _FakePgDB([[{"supported": False}], [{"schema_name": "public", "installed": True}]])
    assert resolve_restore_attachment_parser(pg15_ok) == "public.sync_restore_attachment_json"  # type: ignore[arg-type]  # test stub DB
    assert pg15_ok._restore_attachment_parser_checked is True

    # PG13-15 legacy function absent -> raises SyncStoreError without poisoning cache.
    pg15_missing = _FakePgDB([[{"supported": False}], [{"schema_name": "public", "installed": False}]])
    with pytest.raises(SyncStoreError, match="sync_restore_attachment_parser_missing"):
        resolve_restore_attachment_parser(pg15_missing)  # type: ignore[arg-type]  # test stub DB
    assert pg15_missing._restore_attachment_parser_checked is False
