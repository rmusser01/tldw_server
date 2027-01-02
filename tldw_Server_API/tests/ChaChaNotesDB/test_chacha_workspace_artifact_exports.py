"""Workspace artifact exports retain snapshot identities and append-only receipts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError


@pytest.fixture
def artifact_db(request, tmp_path):
    """Use the project databases and connection fixtures on both backends."""
    if getattr(request, "param", "sqlite") == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = CharactersRAGDB(db_path=":memory:", client_id="export-owner", backend=backend)
    else:
        db = CharactersRAGDB(db_path=str(tmp_path / "exports.db"), client_id="export-owner")
    try:
        db.workspace_store.upsert_workspace("w", "Exports")
        db.workspace_store.add_workspace_artifact(
            "w",
            {
                "id": "a",
                "artifact_type": "brief",
                "title": "First",
                "content": "Old",
                "content_type": "text/plain",
                "schema_version": 3,
                "review_state": "accepted",
                "export_refs": [{"legacy": 1}],
            },
        )
        yield db
    finally:
        db.close_all_connections()


@pytest.mark.parametrize("artifact_db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_receipts_follow_version_and_survive_update(artifact_db):
    store = artifact_db.workspace_store
    store.append_workspace_artifact_export_ref("w", "a", {"seq": 1})
    store.update_workspace_artifact(
        "w", "a", {"content_type": "text/markdown", "schema_version": 5, "title": "Second"}, expected_version=1
    )
    second = {"seq": 2, "artifact_version_id": "a:v1"}
    store.append_workspace_artifact_export_ref("w", "a", second)
    store.append_workspace_artifact_export_ref("w", "a", {"seq": 3})
    with pytest.raises(ConflictError):
        store.append_workspace_artifact_export_ref("w", "a", {"artifact_version_id": "a:v4"})
    expected = [{"legacy": 1}, {"seq": 1}, second, {"seq": 3}]
    assert store.get_workspace_artifact("w", "a")["export_refs"] == expected
    assert store.list_workspace_artifacts("w")[0]["export_refs"] == expected
    first, latest = store.list_workspace_artifact_versions("w", "a")
    assert first["export_refs"] == expected[:-1]
    assert latest["export_refs"] == [{"legacy": 1}, {"seq": 3}]
    assert (first["content_type"], first["schema_version"]) == ("text/plain", 3)
    assert (latest["content_type"], latest["schema_version"]) == ("text/markdown", 5)
    assert store.get_workspace_artifact_version("w", "a", "a:v1") == first
    store.delete_workspace_artifact("w", "a")
    store.add_workspace_artifact("w", {"id": "a", "artifact_type": "brief", "title": "New"})
    assert store.get_workspace_artifact("w", "a")["export_refs"] == []


def test_export_cost_does_not_grow_with_prior_receipts(artifact_db):
    db = artifact_db
    conn = db.get_connection()
    for n in range(100):
        db.workspace_store.append_workspace_artifact_export_ref("w", "a", {"prior": n})
    for version_id in (None, "a:v1"):
        statements = []
        conn.set_trace_callback(statements.append)
        try:
            db.workspace_store.get_workspace_artifact_for_export("w", "a", version_id)
            db.workspace_store.append_workspace_artifact_export_ref("w", "a", {"fresh": True})
        finally:
            conn.set_trace_callback(None)
        statements = [" ".join(sql.lower().split()) for sql in statements if "workspace_artifact" in sql]
        assert not any("prior" in sql or "export_refs_json" in sql or "select *" in sql for sql in statements)
        assert len([sql for sql in statements if sql.startswith("insert into workspace_artifact_export")]) == 1
        assert not any(sql.startswith("update") or "from workspace_artifact_export" in sql for sql in statements)


def test_legacy_snapshot_uses_current_defaults_after_upgrade(tmp_path):
    db_path = tmp_path / "legacy-exports.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="export-owner")
    try:
        db.workspace_store.upsert_workspace("w", "Exports")
        db.workspace_store.add_workspace_artifact(
            "w",
            {
                "id": "a",
                "artifact_type": "brief",
                "title": "First",
                "content": "Old",
                "content_type": "text/plain",
                "schema_version": 3,
                "review_state": "accepted",
                "export_refs": [{"legacy": 1}],
            },
        )
        with db.transaction() as txn:
            txn.execute("DROP TABLE IF EXISTS workspace_artifact_export_receipts")
            columns = {r[1] for r in txn.execute("PRAGMA table_info(workspace_artifact_versions)")}
            if "content_type" in columns:
                txn.execute("ALTER TABLE workspace_artifact_versions DROP COLUMN content_type")
                txn.execute("ALTER TABLE workspace_artifact_versions DROP COLUMN schema_version")
            # Simulate a pre-upgrade DB whose repair cookie already matched the old schema.
            cookie = txn.execute("PRAGMA main.schema_version").fetchone()[0]
            txn.execute(
                "INSERT OR REPLACE INTO db_schema_version (schema_name, version) VALUES ('chacha_sqlite_repairs_v1', ?)",
                (cookie,),
            )
    finally:
        db.close_all_connections()

    reopened = CharactersRAGDB(db_path=str(db_path), client_id="export-owner")
    try:
        conn = reopened.get_connection()
        version = reopened.workspace_store.get_workspace_artifact_for_export("w", "a", "a:v1")
        assert version is not None
        assert (version["content_type"], version["schema_version"]) == ("text/plain", 3)
        assert {r[1] for r in conn.execute("PRAGMA table_info(workspace_artifact_versions)")} >= {
            "content_type",
            "schema_version",
        }
        reopened.workspace_store.append_workspace_artifact_export_ref("w", "a", {"after": True})
        assert reopened.workspace_store.get_workspace_artifact("w", "a")["export_refs"] == [
            {"legacy": 1},
            {"after": True},
        ]
    finally:
        reopened.close_all_connections()


@pytest.mark.parametrize("artifact_db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_concurrent_receipts_do_not_overwrite_another_export(artifact_db):
    store = artifact_db.workspace_store
    start = Barrier(4)

    def export(index):
        try:
            start.wait(timeout=15)
            store.append_workspace_artifact_export_ref("w", "a", {"seq": index})
        finally:
            artifact_db.close_connection()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(export, range(4)))
    refs = store.get_workspace_artifact("w", "a")["export_refs"]
    assert sorted(r["seq"] for r in refs[1:]) == list(range(4))
    assert store.get_workspace_artifact_version("w", "a", "a:v1")["export_refs"] == refs


def test_returned_refs_can_be_submitted_without_copying_receipts(artifact_db):
    store = artifact_db.workspace_store
    store.append_workspace_artifact_export_ref("w", "a", {"format": "md", "artifact_version_id": "a:v1"})
    original = store.get_workspace_artifact("w", "a")["export_refs"]
    store.append_workspace_artifact_export_ref("w", "a", {"later": 1})
    updated = store.update_workspace_artifact("w", "a", {"export_refs": original}, expected_version=1)
    assert updated["export_refs"] == [*original, {"later": 1}]
    assert store.get_workspace_artifact_version("w", "a", "a:v2")["export_refs"] == [{"legacy": 1}]

    fetched = store.get_workspace_artifact("w", "a")["export_refs"]
    appended = store.update_workspace_artifact(
        "w",
        "a",
        {"export_refs": [*fetched, {"manual": "v3"}]},
        expected_version=2,
    )
    assert appended["export_refs"] == [
        {"legacy": 1},
        {"manual": "v3"},
        {"format": "md", "artifact_version_id": "a:v1"},
        {"later": 1},
    ]
    assert store.get_workspace_artifact_version("w", "a", "a:v3")["export_refs"] == [
        {"legacy": 1},
        {"manual": "v3"},
    ]


def test_update_workspace_artifact_normalizes_null_identity_fields(artifact_db):
    store = artifact_db.workspace_store
    updated = store.update_workspace_artifact(
        "w",
        "a",
        {"title": "Kept", "content_type": None, "schema_version": None},
        expected_version=1,
    )
    assert (updated["content_type"], updated["schema_version"]) == ("text/plain", 3)
    v2 = store.get_workspace_artifact_version("w", "a", "a:v2")
    assert v2 is not None
    assert (v2["content_type"], v2["schema_version"]) == ("text/plain", 3)
    with pytest.raises(InputError):
        store.update_workspace_artifact("w", "a", {"schema_version": -1}, expected_version=2)


def test_receipts_blocked_on_staged_clone_workspace(artifact_db):
    store = artifact_db.workspace_store
    with artifact_db.transaction() as conn:
        conn.execute(
            "UPDATE workspaces SET system_operation_state = 'staged' WHERE id = ?",
            ("w",),
        )
    with pytest.raises(ConflictError, match="Workspace artifact version missing or unavailable"):
        store.append_workspace_artifact_export_ref("w", "a", {"seq": 99})


def test_clone_snapshot_has_ordered_receipts_and_no_cross_artifact_leakage(artifact_db):
    store = artifact_db.workspace_store
    store.add_workspace_artifact("w", {"id": "other", "artifact_type": "brief", "title": "Other"})
    store.append_workspace_artifact_export_ref("w", "a", {"seq": 2})
    store.append_workspace_artifact_export_ref("w", "other", {"seq": 3})
    store.append_workspace_artifact_export_ref("w", "a", {"seq": 4})
    snapshot = store.read_workspace_clone_snapshot("w")
    by_id = {item["id"]: list(item["export_refs"]) for item in snapshot.artifacts}
    assert by_id == {"a": [{"legacy": 1}, {"seq": 2}, {"seq": 4}], "other": [{"seq": 3}]}


@pytest.mark.parametrize("artifact_db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("deleted", [False, True])
def test_receipts_respect_workspace_deletion_fence(artifact_db: CharactersRAGDB, deleted: bool) -> None:
    """A snapshot selected before closure cannot gain a receipt after admission closes."""
    store = artifact_db.workspace_store
    receipt = {"seq": 1, "artifact_version_id": "a:v1"}
    store.append_workspace_artifact_export_ref("w", "a", receipt)
    if deleted:
        assert store.delete_workspace("w", expected_version=1)
    else:
        assert store._begin_native_workspace_delete("w", expected_version=1, hard=False)
    with pytest.raises(ConflictError, match="Workspace artifact version missing or unavailable"):
        store.append_workspace_artifact_export_ref("w", "a", {**receipt, "seq": 2})
    with artifact_db.transaction() as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM workspace_artifact_export_receipts WHERE workspace_id=? AND artifact_id=?",
            ("w", "a"),
        ).fetchone()
        assert count["n"] == 1
