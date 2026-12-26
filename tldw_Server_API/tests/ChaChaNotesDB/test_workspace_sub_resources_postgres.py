from __future__ import annotations

import re

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = [pytest.mark.integration, pytest.mark.timeout(30, func_only=True)]


@pytest.fixture
def migrated_workspace_db(pg_database_config: DatabaseConfig) -> CharactersRAGDB:
    """Provision the full native schema before timing the source review workflow."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    return CharactersRAGDB(db_path=":memory:", client_id="workspace-source-pg-test", backend=backend)


def test_postgres_repeated_source_edits_preserve_unchanged_versions(
    migrated_workspace_db: CharactersRAGDB,
) -> None:
    """Exercise native Boolean comparisons, revision checks and partial reorder on PostgreSQL."""
    db = migrated_workspace_db
    store = db.workspace_store
    try:
        store.upsert_workspace("ws", "Workspace")
        for index, name in enumerate("abc"):
            store.add_workspace_source(
                "ws",
                {"id": name, "media_id": index + 1, "title": name, "source_type": "video", "position": index},
            )
        store.update_workspace_source_selection("ws", selected_ids=["b", "c"])
        store.reorder_workspace_sources("ws", ["b", "a"])
        revision = store.get_workspace("ws")["source_revision"]
        store.update_workspace_source_selection("ws", selected_ids=["c", "b"], expected_revision=revision)
        store.reorder_workspace_sources("ws", ["b", "a"])
        assert store.get_workspace("ws")["source_revision"] == revision
        assert [(row["id"], row["version"]) for row in store.list_workspace_sources("ws")] == [
            ("b", 2),
            ("a", 3),
            ("c", 1),
        ]
    finally:
        db.close_all_connections()


def test_postgres_workspace_source_review_schema_backfill_and_batch_transition(
    migrated_workspace_db: CharactersRAGDB,
) -> None:
    db = migrated_workspace_db
    backend = db.backend

    try:
        db.workspace_store.upsert_workspace("ws-pg", "Postgres Workspace")
        db.close_connection()
        with backend.transaction() as conn:
            backend.execute("DROP TABLE workspace_sources", connection=conn)
            backend.execute(
                """
                CREATE TABLE workspace_sources (
                    id            TEXT NOT NULL,
                    workspace_id  TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    media_id      INTEGER NOT NULL,
                    title         TEXT NOT NULL,
                    source_type   TEXT NOT NULL,
                    url           TEXT,
                    position      INTEGER NOT NULL DEFAULT 0,
                    selected      BOOLEAN NOT NULL DEFAULT true,
                    added_at      TEXT NOT NULL,
                    version       INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (workspace_id, id)
                )
                """,
                connection=conn,
            )
            backend.execute(
                """
                INSERT INTO workspace_sources (
                    id, workspace_id, media_id, title, source_type, added_at
                ) VALUES
                    ('src-a', 'ws-pg', 1, 'A', 'pdf', '2026-01-02T03:04:05.000Z'),
                    ('src-b', 'ws-pg', 2, 'B', 'pdf', '   '),
                    ('src-c', 'ws-pg', 3, 'C', 'pdf', '2026-01-03T03:04:05.000Z')
                """,
                connection=conn,
            )

        with db.transaction() as conn:
            postgres_schema._ensure_workspace_subresource_schema_postgres(db.ctx, conn)

        column_rows = list(
            backend.execute(
                """
                SELECT column_name
                  FROM information_schema.columns
                 WHERE table_schema = current_schema()
                   AND table_name = 'workspace_sources'
                """
            )
        )
        columns = {row["column_name"] for row in column_rows}
        assert {
            "review_state",
            "review_state_updated_at",
            "reviewed_at",
            "reviewed_by_user_id",
        } <= columns

        migrated_rows = list(
            backend.execute(
                "SELECT * FROM workspace_sources WHERE workspace_id = ? ORDER BY id",
                ("ws-pg",),
            )
        )
        migrated_by_id = {row["id"]: row for row in migrated_rows}
        assert all(row["review_state"] == "unset" for row in migrated_rows)
        assert migrated_by_id["src-a"]["review_state_updated_at"] == migrated_by_id["src-a"]["added_at"]
        assert migrated_by_id["src-b"]["review_state_updated_at"].strip()
        assert migrated_by_id["src-b"]["review_state_updated_at"] != migrated_by_id["src-b"]["added_at"]
        iso_utc_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        assert all(
            iso_utc_pattern.fullmatch(row["review_state_updated_at"])
            for row in migrated_rows
        )

        fallback_age_rows = list(
            backend.execute(
                """
                SELECT ABS(EXTRACT(EPOCH FROM (
                    (CURRENT_TIMESTAMP AT TIME ZONE 'UTC') - CAST(? AS TIMESTAMP)
                ))) AS age_seconds
                """,
                (migrated_by_id["src-b"]["review_state_updated_at"],),
            )
        )
        assert float(fallback_age_rows[0]["age_seconds"]) < 30

        backend.execute(
            """
            UPDATE workspace_sources
               SET review_state = 'needs_review',
                   reviewed_at = '2026-01-04T03:04:05.000Z',
                   reviewed_by_user_id = 'stale-reviewer'
             WHERE workspace_id = 'ws-pg' AND id = 'src-c'
            """
        )
        with db.transaction() as conn:
            postgres_schema._ensure_workspace_subresource_schema_postgres(db.ctx, conn)

        cleaned = list(
            backend.execute(
                """
                SELECT reviewed_at, reviewed_by_user_id
                  FROM workspace_sources
                 WHERE workspace_id = 'ws-pg' AND id = 'src-c'
                """
            )
        )[0]
        assert cleaned["reviewed_at"] is None
        assert cleaned["reviewed_by_user_id"] is None

        updated = db.workspace_store.update_workspace_source_review_states(
            "ws-pg",
            ["src-a", "src-a", "src-b"],
            "reviewed",
            "reviewer-pg",
        )

        assert [row["id"] for row in updated] == ["src-a", "src-b"]
        assert all(row["review_state"] == "reviewed" for row in updated)
        assert all(row["reviewed_by_user_id"] == "reviewer-pg" for row in updated)
        assert all(row["version"] == 2 for row in updated)
        unrelated = db.workspace_store.get_workspace_source("ws-pg", "src-c")
        assert unrelated["review_state"] == "needs_review"
        assert unrelated["version"] == 1
    finally:
        db.close_all_connections()


def test_postgres_workspace_artifact_provenance_and_replacement_guard(
    migrated_workspace_db: CharactersRAGDB,
) -> None:
    """Promotions read nominated headers and must not replace a recreated version one."""
    db = migrated_workspace_db
    store = db.workspace_store
    try:
        store.upsert_workspace("ws-pg", "Postgres Workspace")
        item = {"id": "brief", "artifact_type": "workspace_brief", "title": "brief", "content": "before"}
        store.add_workspace_artifact("ws-pg", {**item, "producer_metadata": {"producer_id": "1"}})
        store.add_workspace_artifact("ws-pg", {**item, "id": "other"})
        headers = store.get_workspace_artifact_provenance("ws-pg", ["brief", "missing", "brief"])
        assert list(headers) == ["brief"]
        assert "content" not in headers["brief"]
        assert headers["brief"]["producer_metadata"] == {"producer_id": "1"}
        guard = headers["brief"]["producer_metadata_json"]
        updated = store.update_workspace_artifact(
            "ws-pg", "brief", {"content": "after"}, expected_version=1, expected_producer_metadata_json=guard
        )
        assert updated["version"] == 2
        store.delete_workspace_artifact("ws-pg", "brief")
        store.add_workspace_artifact("ws-pg", item)
        with pytest.raises(ConflictError):
            store.update_workspace_artifact(
                "ws-pg", "brief", {"content": "stale"}, expected_version=1, expected_producer_metadata_json=guard
            )
        assert store.get_workspace_artifact("ws-pg", "brief")["content"] == "before"
    finally:
        db.close_all_connections()
