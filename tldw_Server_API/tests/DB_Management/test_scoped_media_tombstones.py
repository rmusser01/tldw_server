"""Real content-store checks for authorized invisible Media tombstones."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.media_db.api import search_media
from tldw_Server_API.app.core.DB_Management.media_db.claims_cluster_rebuild_types import ClusterCalculation
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, SchemaError
from tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts import upsert_transcript
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import MediaFilesRepository
from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_cluster_rebuild_publication import _replace_output
from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_cluster_rebuild_snapshot import (
    lock_claim_cluster_cleanup,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.row_security_scope import hidden_rows_visible
from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_runtime_validation import (
    validate_postgres_schema_catalog,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@contextmanager
def open_as(backend, path, user_id, **scope):
    with scoped_context(user_id=user_id, **scope):
        db = MediaDatabase(path, client_id=str(user_id), backend=backend)
        try:
            yield db
        finally:
            db.close_connection()


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def content(request, tmp_path):
    path = str(tmp_path / "owned-media.sqlite")
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
    else:
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))

    try:
        yield partial(open_as, backend, path)
    finally:
        if request.param == "sqlite":
            backend.get_pool().close_all()


def add_source(db, visibility="personal"):
    media_id, _, _ = db.add_media_with_keywords(
        title="Observatory notes",
        media_type="document",
        content="The observatory opens at noon.",
        keywords=["schedule"],
        visibility=visibility,
        owner_user_id=401,
    )
    return media_id


def deletion_events(db):
    return [
        (row["entity"], row["operation"], row["version"], row["client_id"])
        for row in db.get_sync_log_entries()
        if row["operation"] in {"delete", "unlink"}
    ]


@pytest.mark.parametrize("cascade", [False, True])
def test_owner_deletes_once_and_commits_expected_children_and_sync(content, cascade):
    with content(401) as owner:
        media_id = add_source(owner)
        original = owner.get_media_by_id(media_id)
        assert search_media(owner, "Observatory", search_fields=["title"])[1] == 1  # nosec B101
        with owner.transaction():
            assert owner.soft_delete_media(media_id, cascade=cascade)  # nosec B101
            assert not owner.soft_delete_media(media_id)  # nosec B101
        assert owner.get_media_by_id(media_id) is None  # nosec B101
        assert search_media(owner, "Observatory", search_fields=["title"])[1] == 0  # nosec B101
        if owner.backend_type == BackendType.POSTGRESQL:
            assert owner.get_media_by_id(media_id, include_deleted=True) is None  # nosec B101
            assert owner.execute_query("SELECT id FROM Media WHERE id=?", (media_id,)).fetchone() is None  # nosec B101

    with content(498, is_admin=True) as admin:
        stored = admin.get_media_by_id(media_id, include_deleted=True)
        assert (stored["uuid"], stored["version"], bool(stored["deleted"])) == (  # nosec B101
            original["uuid"],
            original["version"] + 1,
            True,
        )
        assert admin.get_media_by_id(media_id) is None  # nosec B101
        linked = admin.execute_query("SELECT keyword_id FROM MediaKeywords WHERE media_id=?", (media_id,)).fetchall()
        doc = admin.execute_query("SELECT deleted FROM DocumentVersions WHERE media_id=?", (media_id,)).fetchone()
        assert bool(linked) is not cascade  # nosec B101
        assert bool(doc["deleted"]) is cascade  # nosec B101
        expected = [("Media", "delete", original["version"] + 1, "401")]
        if cascade:
            expected.extend([("MediaKeywords", "unlink", 1, "401"), ("DocumentVersions", "delete", 2, "401")])
        assert deletion_events(admin) == expected  # nosec B101
        (event,) = (
            row for row in admin.get_sync_log_entries() if row["entity"] == "Media" and row["operation"] == "delete"
        )
        assert event["entity_uuid"] == original["uuid"] == event["payload"]["uuid"]  # nosec B101
        assert event["payload"]["version"] == stored["version"] and event["payload"]["deleted"]  # nosec B101


def test_failed_sync_rolls_back_the_tombstone_and_allows_retry(content, monkeypatch):
    with content(401) as owner:
        media_id = add_source(owner)
        before = owner.get_media_by_id(media_id)
        log = owner._log_sync_event

        def fail_unlink(conn, entity, *args):
            if entity == "MediaKeywords":
                raise DatabaseError("simulated unlink logging failure")
            return log(conn, entity, *args)

        with monkeypatch.context() as patch:
            patch.setattr(owner, "_log_sync_event", fail_unlink)
            with pytest.raises(DatabaseError, match="simulated unlink logging failure"):
                owner.soft_delete_media(media_id)
        assert owner.get_media_by_id(media_id) == before  # nosec B101
        assert not deletion_events(owner)  # nosec B101
        assert owner.soft_delete_media(media_id)  # nosec B101


def test_connector_deletes_the_message_and_keeps_it_out_of_queries(content):
    with content(401) as owner:
        media_id = add_source(owner)
        identity = {"provider": "gmail", "source_key": "mailbox", "source_message_id": "m1", "tenant_id": "401"}
        mapped = owner.upsert_email_message_graph(
            media_id=media_id,
            metadata={"title": "Observatory notes"},
            body_text="Noon.",
            **identity,
        )
        result = owner.reconcile_email_message_state(**identity, deleted=True)
        assert (result["applied"], result["reason"], result["media_id"]) == (True, "deleted", media_id)  # nosec B101
        assert owner.get_email_message_detail(email_message_id=mapped["email_message_id"], tenant_id="401") is None  # nosec B101
        assert not owner.reconcile_email_message_state(**identity, deleted=True)["applied"]  # nosec B101
        assert sum(entity == "Media" for entity, *_ in deletion_events(owner)) == 1  # nosec B101


@pytest.mark.postgres
@pytest.mark.parametrize(
    "visibility,member,scope",
    [
        ("personal", 401, {}),
        ("team", 402, {"team_ids": [12]}),
        ("org", 402, {"org_ids": [23]}),
        ("personal", 498, {"is_admin": True}),
    ],
)
def test_native_scope_authorizes_only_visible_active_rows(pg_restricted_backend, visibility, member, scope):
    actor = partial(open_as, pg_restricted_backend, ":memory:")
    with actor(401, team_ids=[12], org_ids=[23]) as owner:
        media_id = add_source(owner, visibility)
    with actor(499, team_ids=[89], org_ids=[90]) as outsider:
        assert outsider.get_media_by_id(media_id, include_deleted=True) is None  # nosec B101
        assert not outsider.soft_delete_media(media_id)  # nosec B101
    with actor(member, **scope) as member_db:
        assert member_db.get_media_by_id(media_id)["version"] == 1  # nosec B101
        assert member_db.soft_delete_media(media_id)  # nosec B101
        assert member_db.get_media_by_id(media_id) is None  # nosec B101
        assert bool(member_db.get_media_by_id(media_id, include_deleted=True)) == bool(scope.get("is_admin"))  # nosec B101


@pytest.mark.postgres
def test_personal_legacy_row_keeps_its_client_owner_fallback(pg_restricted_backend):
    with open_as(pg_restricted_backend, ":memory:", 401) as owner:
        media_id = add_source(owner)
        owner.execute_query("UPDATE Media SET owner_user_id=NULL WHERE id=?", (media_id,), commit=True)
        assert owner.get_media_by_id(media_id) is not None  # nosec B101
        assert owner.soft_delete_media(media_id)  # nosec B101
        assert owner.get_media_by_id(media_id, include_deleted=True) is None  # nosec B101


def test_competing_owner_deletes_commit_one_transition(content):
    with content(401) as owner:
        media_id = add_source(owner)
    barrier = Barrier(2, timeout=10)

    def delete_from_new_session():
        with content(401) as session:
            barrier.wait()
            return session.soft_delete_media(media_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        contenders = [pool.submit(delete_from_new_session) for _ in range(2)]
        assert sorted(future.result(timeout=15) for future in contenders) == [False, True]  # nosec B101
    with content(401) as owner:
        assert sum(entity == "Media" for entity, *_ in deletion_events(owner)) == 1  # nosec B101


@pytest.mark.postgres
def test_owner_reopen_repairs_missing_write_policy(pg_restricted_backend):
    with scoped_context(user_id=401):
        db = MediaDatabase(":memory:", client_id="401", backend=pg_restricted_backend)
        try:
            media_id = add_source(db)
            with db.transaction() as conn:
                db._execute_with_connection(conn, "DROP POLICY IF EXISTS media_tombstone_update ON Media")
            with db.transaction() as conn, pytest.raises(SchemaError, match="RLS policy"):
                validate_postgres_schema_catalog(db, conn)
        finally:
            db.close_connection()
        reopened = MediaDatabase(":memory:", client_id="401", backend=pg_restricted_backend)
        try:
            assert reopened.soft_delete_media(media_id)  # nosec B101
            assert reopened.get_media_by_id(media_id, include_deleted=True) is None  # nosec B101
        finally:
            reopened.close_connection()


def test_cascade_leaves_no_wider_visibility_inside_the_transaction(content):
    with content(401) as owner:
        media_id = add_source(owner)
        with owner.transaction() as conn:
            assert owner.soft_delete_media(media_id)  # nosec B101
            if owner.backend_type == BackendType.POSTGRESQL:
                scope = owner._fetchone_with_connection(conn, "SELECT current_setting('app.is_admin', true) AS admin")
                assert scope["admin"] == "0"  # nosec B101
                for query in ("SELECT id FROM Media WHERE id = ?", "SELECT id FROM DocumentVersions WHERE media_id = ?"):
                    assert owner._fetchone_with_connection(conn, query, (media_id,)) is None  # nosec B101


def test_visibility_is_restored_when_the_caller_handles_an_error(content):
    with content(401) as owner, owner.transaction() as conn:
        with pytest.raises(ValueError, match="handled"), hidden_rows_visible(owner, conn):
            raise ValueError("handled")
        if owner.backend_type == BackendType.POSTGRESQL:
            scope = owner._fetchone_with_connection(conn, "SELECT current_setting('app.is_admin', true) AS admin")
            assert scope["admin"] == "0"  # nosec B101


def test_file_of_hidden_media_still_protects_a_shared_path(content):
    with content(402) as other:
        hidden, _, _ = other.add_media_with_keywords(
            title="Another owner's notes", media_type="document", content="Private.", keywords=[], owner_user_id=402
        )
        MediaFilesRepository(other).insert(hidden, "original", "shared.txt")
    with content(401) as owner:
        media_id = add_source(owner)
        repository = MediaFilesRepository(owner)
        repository.insert(media_id, "original", "shared.txt")
        mine = repository.get_for_media(media_id)["id"]
        assert repository.has_retained_references("shared.txt", {mine})  # nosec B101
        assert not repository.has_retained_references("other.txt", set())  # nosec B101


def _claim(db, media_id, text="The observatory opens at noon."):
    db.upsert_claims(
        [
            {
                "media_id": media_id,
                "chunk_index": 0,
                "claim_text": text,
                "extractor": "heuristic",
                "extractor_version": "v1",
                "chunk_hash": "synthetic",
            }
        ]
    )
    return db.execute_query("SELECT id FROM Claims WHERE media_id = ?", (media_id,)).fetchone()["id"]


@pytest.mark.parametrize("path", ["exact", "assignments", "publication"])
def test_cluster_rebuild_releases_claims_of_deleted_media(content, path):
    with content(401) as owner:
        media_id = add_source(owner)
        claim_id = _claim(owner, media_id)
        cluster = owner.create_claim_cluster(user_id="401", representative_claim_id=claim_id)
        owner.add_claim_to_cluster(cluster_id=cluster["id"], claim_id=claim_id, similarity_score=1.0)
        assert owner.soft_delete_media(media_id)  # nosec B101
        if path == "exact":
            owner.rebuild_claim_clusters_exact(user_id="401")
        elif path == "assignments":
            owner.rebuild_claim_clusters_from_assignments(user_id="401", clusters=[])
        else:
            with owner.transaction() as conn:
                ids = lock_claim_cluster_cleanup(owner, conn, owner_user_id="401", limit=10)
                assert ids == (claim_id,)  # nosec B101
                _replace_output(
                    owner,
                    conn,
                    owner="401",
                    cluster_ids=(cluster["id"],),
                    claim_ids=ids,
                    calculation=ClusterCalculation((), "ok", None, 0),
                )
        assert not owner.get_claim_cluster(cluster["id"])  # nosec B101
    with content(498, is_admin=True) as admin:
        row = admin.execute_query("SELECT claim_cluster_id FROM Claims WHERE id = ?", (claim_id,)).fetchone()
        assert row["claim_cluster_id"] is None  # nosec B101


def test_owner_file_totals_and_inventory_keep_deleted_media(content):
    """Files stay on disk after a delete, so they still count and are still registered."""
    with content(401) as owner:
        media_id = add_source(owner)
        repository = MediaFilesRepository(owner)
        repository.insert(media_id, "original", "401/media/1/kept.txt", file_size=13)
        assert repository.original_usage_bytes(401, media_id) == (13, 13)  # nosec B101
        assert owner.soft_delete_media(media_id)  # nosec B101
        assert repository.original_usage_bytes(401, media_id) == (13, 13)  # nosec B101
        shared = 401 if owner.backend_type == BackendType.POSTGRESQL else None
        with owner.transaction() as conn:
            paths = repository.storage_references(conn, shared_owner=shared, for_removal=False)
        assert paths == {"401/media/1/kept.txt"}  # nosec B101


def test_shared_path_check_refuses_an_unknown_policy(content):
    with content(401) as owner:
        if owner.backend_type != BackendType.POSTGRESQL:
            pytest.skip("SQLite has no row security")
        owner.execute_query("CREATE POLICY extra ON mediafiles AS RESTRICTIVE USING (false)", commit=True)
        with pytest.raises(DatabaseError, match="registrations unavailable"):
            MediaFilesRepository(owner).has_retained_references("shared.txt", set())


def test_shared_path_check_does_not_wait_for_a_writer(content):
    with content(401) as owner, content(401) as writer:
        with writer.transaction() as conn:
            writer._execute_with_connection(conn, "UPDATE Media SET title = title WHERE id = 0")
            assert not MediaFilesRepository(owner).has_retained_references("shared.txt", set())  # nosec B101


def test_nested_visibility_restores_each_level(content):
    with content(401, is_admin=True) as admin, admin.transaction() as conn:
        with hidden_rows_visible(admin, conn), hidden_rows_visible(admin, conn):
            pass
        if admin.backend_type == BackendType.POSTGRESQL:
            scope = admin._fetchone_with_connection(conn, "SELECT current_setting('app.is_admin', true) AS admin")
            assert scope["admin"] == "1"  # nosec B101


def test_cascade_deletes_transcripts_too(content):
    with content(401) as owner:
        media_id = add_source(owner)
        upsert_transcript(owner, media_id, "The observatory opens.", "synthetic-model")
        assert owner.soft_delete_media(media_id)  # nosec B101
    with content(498, is_admin=True) as admin:
        row = admin.execute_query("SELECT deleted FROM Transcripts WHERE media_id = ?", (media_id,)).fetchone()
        assert row["deleted"]  # nosec B101


def test_upgrade_numbers_existing_transcripts_despite_row_security(content):
    """Row security is refreshed before the upgrade fills in run numbers, and an upgrade has no user."""
    with content(401) as owner:
        if owner.backend_type != BackendType.POSTGRESQL:
            pytest.skip("SQLite has no row security")
        media_id = add_source(owner)
        upsert_transcript(owner, media_id, "The observatory opens.", "synthetic-model")
        owner.execute_query("UPDATE Transcripts SET transcription_run_id = NULL, version = version + 1", commit=True)
        owner.execute_query("UPDATE schema_version SET version = 22", commit=True)
    with content(None) as upgraded:
        upgraded.initialize_db()
    with content(401) as owner:
        row = owner.execute_query("SELECT transcription_run_id AS run FROM Transcripts").fetchone()
        assert row["run"] == 1  # nosec B101
        row = owner.execute_query("SELECT latest_transcription_run_id AS run FROM Media").fetchone()
        assert row["run"] == 1  # nosec B101


def test_startup_repairs_stale_claim_search_despite_row_security(content):
    with content(401) as owner:
        if owner.backend_type != BackendType.POSTGRESQL:
            pytest.skip("SQLite has no row security")
        claim_id = _claim(owner, add_source(owner))
        with owner.transaction() as conn:
            for statement in (
                "ALTER TABLE claims DISABLE TRIGGER USER",
                "UPDATE claims SET claims_fts_tsv = NULL",
                "ALTER TABLE claims ENABLE TRIGGER USER",
            ):
                owner._execute_with_connection(conn, statement)
        owner.backend._all_rows_checked = False  # As in a newly started server.
    with content(None) as reopened:
        # Read before any user opens the database: that alone would repair their own rows.
        with reopened.transaction() as conn, hidden_rows_visible(reopened, conn):
            row = reopened._fetchone_with_connection(
                conn, "SELECT claims_fts_tsv AS vector FROM Claims WHERE id = ?", (claim_id,)
            )
        assert row["vector"]  # nosec B101
