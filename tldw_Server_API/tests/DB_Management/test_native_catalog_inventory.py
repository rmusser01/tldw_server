"""Verify the exact read-only inventory used by private root qualification."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeCatalogDescriptor
from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import owner, reserve
from tldw_Server_API.tests.DB_Management.test_native_retention_candidates import reserve as reserve_candidate
from tldw_Server_API.tests.DB_Management.test_native_retention_candidates import setup
from tldw_Server_API.tests.DB_Management.test_native_retention_receipts import request

pytestmark = pytest.mark.integration


@pytest.fixture
def inventory_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "chat.sqlite"), client_id="alice")
    try:
        yield db
    finally:
        db.close_connection()


def inspect_sqlite(path: Path, **kwargs):
    from tldw_Server_API.app.core.DB_Management.chacha.native_catalog_inventory import _inspect_sqlite_catalog

    path = path.resolve()
    descriptor = NativeCatalogDescriptor(str(path), "sqlite", None, None)
    return _inspect_sqlite_catalog(path, descriptor, **kwargs)


def test_sqlite_binds_expected_owner_and_leaves_closed_catalog_unchanged(inventory_db):
    admission = inventory_db.capture_chat_write_admission()
    path = inventory_db.db_path.resolve()
    inventory_db.close_connection()
    before = {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}
    result = inspect_sqlite(path, expected_owner=(admission.client_id, admission.owner_namespace_id))
    assert result["native_table_counts"]["native_chat_owner_lifecycle"] == 1
    assert result["unqualified_file_count"] == 0
    assert result["non_file_count"] == 0
    assert result["chains"] == []
    assert {p: p.read_bytes() for p in path.parent.iterdir() if p.is_file()} == before
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        inspect_sqlite(path, expected_owner=(admission.client_id, uuid4().hex))


def test_sqlite_unavailable_only_request_has_no_file_dependency(inventory_db):
    value, _generation = setup(inventory_db, unavailable=True)
    raw = value.model_dump(mode="json")
    raw["asset_manifest"] = raw["asset_manifest"][:1]
    raw["operation_id"] = str(uuid4())
    value = request(raw)
    admission = inventory_db.capture_chat_write_admission()
    with inventory_db.transaction() as conn:
        inventory_db.native_forks.reserve_retention_operation(owner(), value, admission=admission, conn=conn)
    result = inspect_sqlite(inventory_db.db_path)
    assert result["native_table_counts"]["native_chat_operations"] == 2
    # The other operation advertises a retained candidate. Its manifest remains unknown.
    assert result["unqualified_file_count"] == 1
    assert result["non_file_count"] == 1


def _reserve_captured_inline_image(db):
    from tldw_Server_API.app.core.Chat.native_fork_projection import capture_native_fork, native_fork_request_digest
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeForkRequestV1
    from tldw_Server_API.tests.Chat.unit.test_native_fork_projection import capture_request

    cid = db.add_conversation({"character_id": None, "title": "Inline source"})
    mid = db.add_message({
        "conversation_id": cid, "sender": "user", "content": "Inline image",
        "images": [{"data": b"owned image fixture", "mime": "image/png"}],
    })
    captured = capture_native_fork(db, owner(), capture_request(cid, mid))
    candidate = NativeForkRequestV1.model_validate({
        **captured.model_dump(mode="json", exclude={"required_effects", "reasons"}),
        "operation_id": str(uuid4()), "child_title": "Inline fork", "request_digest": "0" * 64,
    })
    value = candidate.model_copy(update={"request_digest": native_fork_request_digest(candidate)})
    admission = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            owner(), "native_fork_v1", value.operation_id, value.request_digest, value.model_dump(mode="json"),
            source_conversation_id=cid, admission=admission, conn=conn,
        )
    return mid


def test_sqlite_captured_inline_image_stops_qualifying_if_original_bytes_change(inventory_db):
    db = inventory_db
    mid = _reserve_captured_inline_image(db)
    initial = inspect_sqlite(db.db_path)
    assert initial["non_file_count"] == 1 and initial["unqualified_file_count"] == 0
    with db.transaction() as conn:
        conn.execute("UPDATE message_images SET image_data=? WHERE message_id=?", (b"changed inline bytes", mid))
    changed = inspect_sqlite(db.db_path)
    assert changed["non_file_count"] == 0 and changed["unqualified_file_count"] == 1


def test_sqlite_candidate_and_orphaned_evidence_are_unknown(inventory_db):
    value, generation = setup(inventory_db)
    reserve_candidate(inventory_db, value, generation)
    path = inventory_db.db_path
    inventory_db.close_connection()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            "INSERT INTO native_chat_quota_intents "
            "(client_id,candidate_id,intent_kind,owner_key,size_bytes,state,created_at,updated_at) "
            "VALUES ('alice','missing-candidate','reserve','native:alice',7,'pending','now','now')"
        )
        conn.execute(
            "INSERT INTO native_chat_asset_claims "
            "(client_id,claim_id,owner_key,conversation_id,candidate_id,asset_id,asset_revision,content_hash,"
            "size_bytes,mime_type,representation,state,created_at,updated_at) "
            "VALUES ('alice','orphan','native:alice','missing-chat','missing-candidate','asset',1,?,7,"
            "'application/pdf','document_original_v1','live','now','now')",
            ("a" * 64,),
        )
        conn.execute(
            """INSERT INTO native_chat_transfers (
                client_id,candidate_id,attempt_generation,quota_user_id,quota_user_pool_id,physical_authority_id,
                root_generation,host_id,storage_namespace_id,upload_id,storage_key,transfer_json,transfer_digest,
                quota_reservation_key,authority_snapshot_json,authority_snapshot_digest,updated_at,reserve_ack_json,
                physical_registration_json,physical_registration_digest
            ) VALUES ('alice','candidate-one',?,1,'pool','authority','generation','host',?,'upload-one','key',
                '{}',?,'candidate-one','{}',?,'now','{}','{}',?)""",
            (generation, "a" * 32, "b" * 64, "c" * 64, "d" * 64),
        )
    result = inspect_sqlite(path)
    assert result["native_table_counts"]["native_chat_asset_candidates"] == 1
    assert result["native_table_counts"]["native_chat_asset_claims"] == 1
    assert result["native_table_counts"]["native_chat_quota_intents"] == 1
    assert result["native_table_counts"]["native_chat_transfers"] == 1
    assert result["unqualified_file_count"] == 5
    assert result["chains"] == []


def test_sqlite_unknown_native_relation_cannot_report_empty(inventory_db):
    path = inventory_db.db_path
    inventory_db.close_connection()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE native_chat_unrecognized (id INTEGER)")
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        inspect_sqlite(path)


def test_sqlite_overflow_is_refused_before_reporting_partial_inventory(inventory_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import native_catalog_inventory

    reserve(inventory_db, operation_id="first")
    reserve(inventory_db, operation_id="second")
    monkeypatch.setattr(native_catalog_inventory, "_MAX_ROWS", 1)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        inspect_sqlite(inventory_db.db_path)


def test_sqlite_elapsed_budget_stops_before_next_operation(inventory_db, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.chacha import native_catalog_inventory

    reserve(inventory_db, operation_id="first")
    reserve(inventory_db, operation_id="second")
    elapsed = 0.0
    inspected = []
    inspect_operation = native_catalog_inventory._operation_is_non_file

    def advance_after_read(conn, row, **options):
        nonlocal elapsed
        result = inspect_operation(conn, row, **options)
        inspected.append(row["operation_id"])
        elapsed = 6.0
        return result

    monkeypatch.setattr(native_catalog_inventory, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(native_catalog_inventory, "_operation_is_non_file", advance_after_read)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        inspect_sqlite(inventory_db.db_path)
    assert len(inspected) == 1


def install_inventory_policy(conn, name, role):
    """Install the exact SELECT policy in a disposable PostgreSQL fixture."""
    from psycopg import sql

    conn.execute(
        sql.SQL("CREATE POLICY {} ON public.{} FOR SELECT TO {} USING ((CURRENT_USER)::text={})").format(
            sql.Identifier(name + "_inventory"), sql.Identifier(name), sql.Identifier(role), sql.Literal(role),
        )
    )


@contextmanager
def configured_pg_inventory_role(admin, backend, monkeypatch, *, omit_policy=None):
    """Provide a disposable explicit inventory role on the normal fixture pool."""
    from psycopg import sql

    role = "inventory_" + uuid4().hex
    try:
        with admin.transaction() as conn:
            conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN NOSUPERUSER NOBYPASSRLS").format(sql.Identifier(role)))
            conn.execute(
                sql.SQL("GRANT {} TO {}").format(sql.Identifier(role), sql.Identifier(backend.config.pg_user))
            )
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role)))
            tables = conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname='public' AND left(tablename,12)='native_chat_'"
                " AND tablename NOT IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')"
            ).fetchall()
            for table in tables:
                name = table["tablename"]
                conn.execute(
                    sql.SQL("GRANT SELECT ON TABLE public.{} TO {}").format(
                        sql.Identifier(name), sql.Identifier(role),
                    )
                )
                if name != omit_policy:
                    install_inventory_policy(conn, name, role)
        with monkeypatch.context() as env:
            env.setenv("TLDW_CONTENT_PG_ROLE_SWITCH", "1")
            env.setenv("TLDW_CONTENT_PG_ROLE_WHITELIST", role)
            yield role
    finally:
        with admin.transaction() as conn:
            conn.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            conn.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_postgres_inventories_owned_rows_only_under_exact_read_policy(
    pg_database_config, pg_restricted_backend, tmp_path, monkeypatch,
):
    from psycopg import sql

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.native_catalog_inventory import _inspect_postgres_catalogs
    from tldw_Server_API.app.core.DB_Management.chacha.native_storage_schema import _require_native_owner_policy

    backend = pg_restricted_backend
    admin = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(str(tmp_path / "chat"), client_id="alice", backend=backend)
    try:
        admission = db.capture_chat_write_admission()
        value, generation = setup(db)
        with db.transaction() as conn:
            db.native_assets.reserve_candidate(
                owner(), value.operation_kind, value.operation_id, value.request_digest, generation,
                "candidate", "a" * 32, "upload", "b" * 64, 7, "application/pdf", "document_original_v1",
                now=datetime.now(timezone.utc), conn=conn,
            )
        db.close_connection()
        with backend.transaction() as conn:
            conn.execute("CREATE TABLE public.native_chat_quota_reservations (id INTEGER)")
            conn.execute("CREATE TABLE public.native_chat_quota_erased_reservations (id INTEGER)")
        with configured_pg_inventory_role(admin, backend, monkeypatch, omit_policy="native_chat_asset_candidates") as role:
            options = {"inventory_role": role, "expected_owner": (admission.client_id, admission.owner_namespace_id)}
            with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
                _inspect_postgres_catalogs(backend, **options)
            with admin.transaction() as conn:
                install_inventory_policy(conn, "native_chat_asset_candidates", role)
            results = _inspect_postgres_catalogs(backend, **options)
            assert len(results) == 1
            assert results[0]["descriptor"]["catalog_identity"].startswith("postgres:sha256:")
            assert results[0]["native_table_counts"]["native_chat_asset_candidates"] == 1
            assert "native_chat_quota_reservations" not in results[0]["native_table_counts"]
            assert "native_chat_quota_erased_reservations" not in results[0]["native_table_counts"]
            assert results[0]["unqualified_file_count"] >= 1
            assert results[0]["chains"] == []
            assert db.capture_chat_write_admission() == admission
            reserve(db, operation_id="ordinary-after-inventory")
            db.close_connection()
            with backend.transaction() as conn:
                assert conn.execute("SELECT current_user AS name").fetchone()["name"] == backend.config.pg_user
                assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_asset_candidates").fetchone()["n"] == 0
                conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(role)))
                oid = conn.execute("SELECT 'public.native_chat_transfers'::regclass::oid AS oid").fetchone()["oid"]
                with pytest.raises(ValueError, match="native_file_lifecycle_unqualified"):
                    _require_native_owner_policy(conn, oid, "native_chat_transfers")
    finally:
        db.close_connection()
        admin.get_pool().close_all()


def test_postgres_captured_inline_image_requires_unchanged_original_under_owner_scope(
    pg_database_config, pg_restricted_backend, tmp_path, monkeypatch,
):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.native_catalog_inventory import _inspect_postgres_catalogs

    backend = pg_restricted_backend
    admin = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(str(tmp_path / "chat"), client_id="alice", backend=backend)
    try:
        mid = _reserve_captured_inline_image(db)
        admission = db.capture_chat_write_admission()
        db.close_connection()
        with configured_pg_inventory_role(admin, backend, monkeypatch) as role:
            with admin.transaction() as conn:
                for name in ("conversations", "messages", "message_images"):
                    assert not conn.execute(
                        "SELECT has_table_privilege(%s, %s, 'SELECT') AS readable", (role, f"public.{name}"),
                    ).fetchone()["readable"]
            options = {"inventory_role": role, "expected_owner": (admission.client_id, admission.owner_namespace_id)}
            initial, = _inspect_postgres_catalogs(backend, **options)
            assert (initial["non_file_count"], initial["unqualified_file_count"]) == (1, 0)
            with db.transaction() as conn:
                conn.execute("UPDATE message_images SET image_data=? WHERE message_id=?", (b"changed inline bytes", mid))
            changed, = _inspect_postgres_catalogs(backend, **options)
            assert (changed["non_file_count"], changed["unqualified_file_count"]) == (0, 1)
            assert db.capture_chat_write_admission() == admission
            reserve(db, operation_id="ordinary-after-inline-inventory")
    finally:
        db.close_connection()
        admin.get_pool().close_all()
