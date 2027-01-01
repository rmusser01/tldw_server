"""Native persistence contracts for selective restore attachment reads."""

import json
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.DB_Management.sync_restore_attachments import (
    _install_legacy_attachment_parser,
    list_restore_attachment_heads,
    restore_attachment_statuses,
)
from tldw_Server_API.app.core.Sync_Contracts.errors import SyncDatasetNotFoundError


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=pytest.mark.postgres),
        pytest.param("postgres_legacy", marks=pytest.mark.postgres),
    ]
)
def db(request: pytest.FixtureRequest, tmp_path: Path) -> SyncDatabase:
    """Use a fresh schema for each supported backend."""
    if request.param.startswith("postgres"):
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(backend.get_pool().close_all)
        native = SyncDatabase(user_id="owner", backend=backend)
        if request.param == "postgres_legacy":
            # Exercise the PG13–15 parser on the same fixtures when CI runs a newer release.
            with backend.transaction() as conn:
                native._restore_attachment_parser_sql = _install_legacy_attachment_parser(native, connection=conn)
        return native
    return SyncDatabase(sqlite_path=tmp_path / "restore.db")


def test_attachment_selection_runs_after_eligible_heads_and_matches_clear_metadata(db, monkeypatch):
    def add(row, object_id, payload, *, clear="{}", version=1, status="accepted", op="upsert"):
        db.execute(
            """INSERT INTO sync_envelopes
               (dataset_id, domain, entity_id, client_envelope_id, operation, server_timestamp,
                adapter_version, status, payload_json, payload_clear_json)
               VALUES ('scope','attachment.ref',?,?,?,'2026-12-01',?,?,?,?)""",
            (object_id, row, op, version, status, payload, clear),
        )

    def data(parent, aid, **extra):
        return json.dumps({"parent_object_id": parent, "attachment_id": aid, "payload_hash": "digest", **extra})

    wanted = data("\tchosen\u00a0", "chosen-ref")
    add("old", "moved", wanted)
    add("new", "moved", data("other", "moved"))
    add("alive", "gone", wanted)
    add("removed", "gone", wanted, op="tombstone")
    add("clear", "chosen-ref", "broken [", clear=wanted)
    add("rejected", "chosen-ref", data("other", "chosen-ref"), status="rejected")
    add("malformed", "malformed", "not JSON")
    add("empty", "empty", "{  }", clear=data("chosen", "empty", payload_hash="fallback"))
    for index, empty_json in enumerate(("[]", "0", "false", '""', "0.00", "null")):
        aid = f"fallback-{index}"
        add(aid, aid, empty_json, clear=data("chosen", aid, payload_hash=aid))
    add(
        "v2", "v2", json.dumps({"attachment_id": "v2", "blob_hash": "v2-hash", "parent_object_id": "chosen"}), version=2
    )
    add("unrelated", "unrelated", data("other", "unrelated", ignored="x" * 100_000))
    fallback = [f"fallback-{n}" for n in range(6)]
    seen = []
    execute = db.execute

    def capture(*args, **kwargs):
        result = execute(*args, **kwargs)
        seen.append([r.get("entity_id") for r in result.rows])
        return result

    monkeypatch.setattr(db, "execute", capture)
    heads = list_restore_attachment_heads(db, "scope", [1, 2], {"chosen"}, set())
    assert [head.client_envelope_id for head in heads] == ["clear", "empty", *fallback, "v2"]
    assert seen == [["chosen-ref", "empty", *fallback, "v2"]]
    assert [h.object_id for h in list_restore_attachment_heads(db, "scope", [1], {"other"}, {"fallback"})] == ["empty"]
    assert [h.object_id for h in list_restore_attachment_heads(db, "scope", [1, 2], set(), {"v2-hash"})] == ["v2"]
    assert list_restore_attachment_heads(db, "scope", [1], set(), {"v2-hash"}) == []


def test_blob_statuses_preserve_owner_revision_and_legacy_alias_in_constant_queries(db, monkeypatch):
    aid = "a1111111-1111-4111-8111-111111111111"
    digest = "sha256:" + "a" * 64
    db.execute("""INSERT INTO sync_datasets
                 (dataset_id,owner_user_id,scope_type,encryption_policy,created_at,updated_at)
                 VALUES ('scope','owner','workspace','server_trusted_v1','2026-12-01','2026-12-01')""")
    db.execute(
        """INSERT INTO sync_blob_objects
                 (blob_id,dataset_id,owner_user_id,attachment_id,payload_hash,content_type,size_bytes,
                  encryption_policy,storage_backend,storage_key,status,created_at,updated_at)
                 VALUES ('blob','scope','member','direct',?,'image/png',11,'server_trusted_v1','local_fs',
                         'local-test','available','2026-12-01','2026-12-01')""",
        (digest,),
    )
    db.execute(
        """INSERT INTO sync_attachments
                 (dataset_id,attachment_id,domain,entity_id,content_type,size_bytes,payload_ciphertext,
                  payload_hash,encryption_policy,created_at) VALUES ('scope','alias','notes.note','p',
                  'image/png',11,'',?,'server_trusted_v1','2026-12-01')""",
        (digest,),
    )
    db.execute(
        """INSERT INTO sync_attachment_revision_bindings
                 (dataset_id,attachment_id,attachment_revision,blob_hash,size_bytes,establishing_server_cursor,
                  availability_at_acceptance,resolved_blob_id,created_at)
                 VALUES ('scope',?,3,?,11,1,'available','blob','2026-12-01')""",
        (aid, digest),
    )

    requests = [
        ("direct", digest, None),
        ("alias", digest, None),
        ("unbound", digest, None),
        ("alias", "wrong", None),
        (aid, digest, 3),
        (aid, digest, 4),
    ]
    expected = {requests[n]: "available" for n in (0, 1, 4)}
    calls = []
    execute = db.execute

    def capture(sql, *args, **kwargs):
        calls.append(sql)
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db, "execute", capture)

    def statuses(requests, *, blob_owner=None, dataset_owner="owner"):
        return restore_attachment_statuses(
            db,
            "scope",
            dataset_owner=dataset_owner,
            blob_owner=blob_owner,
            requests=requests,
        )

    assert statuses(requests) == expected
    count = len(calls)
    calls.clear()
    assert statuses(requests + [(str(n), digest, None) for n in range(60)]) == expected
    assert len(calls) == count <= 2
    assert statuses(requests, blob_owner="member") == expected
    assert statuses(requests, blob_owner="other") == {}
    with pytest.raises(SyncDatasetNotFoundError):
        statuses(requests, dataset_owner="wrong")
    db.execute("UPDATE sync_blob_objects SET status='quarantined' WHERE blob_id='blob'")
    assert statuses(requests) == {requests[4]: "quarantined"}
    db.execute("UPDATE sync_blob_objects SET size_bytes=12 WHERE blob_id='blob'")
    assert statuses(requests) == {}


@pytest.mark.postgres
def test_legacy_postgres_parser_uses_table_schema_and_is_idempotent(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        native = SyncDatabase(backend=backend)
        with backend.transaction() as conn:
            native.execute('CREATE SCHEMA "Restore scope"', connection=conn)
            native.execute('CREATE TABLE "Restore scope".sync_envelopes (id integer)', connection=conn)
            native.execute('SET LOCAL search_path TO "Restore scope", public', connection=conn)
            parser = _install_legacy_attachment_parser(native, connection=conn)
            assert parser == '"Restore scope".sync_restore_attachment_json'
            assert _install_legacy_attachment_parser(native, connection=conn) == parser
            parsed = native.execute(
                """SELECT "Restore scope".sync_restore_attachment_json(?) IS NULL AS bad,
                          "Restore scope".sync_restore_attachment_json(?)->>'value' AS value""",
                ("bad JSON", '{"value":"ok"}'),
                connection=conn,
            ).rows[0]
            assert parsed == {"bad": True, "value": "ok"}
    finally:
        backend.get_pool().close_all()


def test_selection_keeps_python_decodable_metadata_with_duplicate_keys_or_nul(db):
    """Historical payload text may include JSONB-incompatible values in unrelated metadata."""
    server_fields = """INSERT INTO sync_envelopes
        (dataset_id,domain,entity_id,client_envelope_id,operation,server_timestamp,adapter_version,status,payload_json)
        VALUES ('scope','attachment.ref',?,?,'upsert','2026-12-01',1,'accepted',?)"""
    duplicate = '{"parent_object_id":"old","parent_object_id":"chosen","attachment_id":"duplicate"}'
    odd = json.dumps({"parent_object_id": "chosen", "attachment_id": "odd", "extra": "\0"})
    odd_parent = json.dumps({"parent_object_id": "a\0b", "attachment_id": "odd-parent"})
    for aid, doc in (("duplicate", duplicate), ("odd", odd), ("odd-parent", odd_parent)):
        db.execute(server_fields, (aid, aid, doc))

    def selected(parent):
        # The service validates the decoded metadata after storage selects candidates.
        candidates = list_restore_attachment_heads(db, "scope", [1], {parent}, set())
        return [item.object_id for item in candidates if item.payload["parent_object_id"] == parent]

    assert selected("chosen") == ["duplicate", "odd"]
    assert selected("a\0b") == ["odd-parent"]
    assert selected("old") == []


def test_v1_blob_statuses_respect_notes_purge_reservations_and_logical_upload_aliases(db):
    digest = "sha256:" + "b" * 64
    purged_digest = "sha256:" + "c" * 64
    db.execute("""INSERT INTO sync_datasets
                 (dataset_id,owner_user_id,scope_type,encryption_policy,created_at,updated_at)
                 VALUES ('scope','owner','workspace','server_trusted_v1','2026-12-01','2026-12-01')""")
    db.execute(
        """INSERT INTO sync_blob_objects
                 (blob_id,dataset_id,owner_user_id,attachment_id,payload_hash,content_type,size_bytes,
                  encryption_policy,storage_backend,storage_key,status,created_at,updated_at)
                 VALUES ('blob-shared','scope','member','primary-att',?,'image/png',11,'server_trusted_v1',
                         'local_fs','local-shared','available','2026-12-01','2026-12-01')""",
        (digest,),
    )
    db.execute(
        """INSERT INTO sync_blob_objects
                 (blob_id,dataset_id,owner_user_id,attachment_id,payload_hash,content_type,size_bytes,
                  encryption_policy,storage_backend,storage_key,status,created_at,updated_at)
                 VALUES ('blob-purged','scope','member','purged-att',?,'image/png',11,'server_trusted_v1',
                         'local_fs','local-purged','available','2026-12-01','2026-12-01')""",
        (purged_digest,),
    )
    db.execute(
        """INSERT INTO sync_notes_purge_attachment_ids
                 (dataset_id,attachment_id,owner_id,note_id,incarnation,purge_id,managed_bytes)
                 VALUES ('scope','purged-att','owner','note-1','inc-1','purge-1','none')"""
    )
    db.execute(
        """INSERT INTO sync_blob_upload_sessions
                 (upload_id,dataset_id,owner_user_id,domain,entity_id,attachment_id,payload_hash,
                  content_type,size_bytes,chunk_size,chunk_count,reserved_quota_bytes,
                  status,blob_id,created_at,updated_at)
                 VALUES ('up-chat','scope','member','chat.message','msg-1','chat-alias',?,'image/png',
                         11,11,1,11,'complete','blob-shared','2026-12-01','2026-12-01')""",
        (digest,),
    )
    db.execute(
        """INSERT INTO sync_blob_upload_sessions
                 (upload_id,dataset_id,owner_user_id,domain,entity_id,attachment_id,payload_hash,
                  content_type,size_bytes,chunk_size,chunk_count,reserved_quota_bytes,
                  status,blob_id,created_at,updated_at)
                 VALUES ('up-media','scope','member','media.item','med-1','media-alias',?,'image/png',
                         11,11,1,11,'complete','blob-shared','2026-12-01','2026-12-01')""",
        (digest,),
    )

    statuses = restore_attachment_statuses(
        db,
        "scope",
        dataset_owner="owner",
        blob_owner="member",
        requests=[
            ("purged-att", purged_digest, None),
            ("chat-alias", digest, None),
            ("media-alias", digest, None),
            ("primary-att", digest, None),
        ],
    )
    assert statuses == {
        ("chat-alias", digest, None): "available",
        ("media-alias", digest, None): "available",
        ("primary-att", digest, None): "available",
    }
