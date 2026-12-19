"""Visible manuscript counts and sync revisions across both native stores."""

import json
from contextlib import contextmanager

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.tests.Writing import test_manuscript_reorder_contract as contract

editor = contract.editor
PREFIX = contract.PREFIX

pytestmark = pytest.mark.integration


def _rows(store, project):
    with store.db.transaction() as conn:
        return {
            row["id"]: (int(row["word_count"]), int(row["version"]), bool(row["deleted"]))
            for table, column in (
                ("projects", "id"),
                ("parts", "project_id"),
                ("chapters", "project_id"),
                ("scenes", "project_id"),
            )
            for row in conn.execute(
                f"SELECT id, word_count, version, deleted FROM manuscript_{table} WHERE {column} = ?",  # nosec B608
                (project,),
            ).fetchall()
        }


def _assert_sync(store, previous, current):
    with store.db.transaction() as conn:
        for entity_id, row in current.items():
            prior = previous[entity_id]
            if (prior[0], prior[2]) != (row[0], row[2]):
                assert row[1] > prior[1]
            logs = conn.execute(
                "SELECT version, operation, payload FROM sync_log WHERE entity_id = ? ORDER BY change_id", (entity_id,)
            ).fetchall()
            revisions = [entry["version"] for entry in logs]
            assert revisions, f"No sync records for entity {entity_id}"
            assert revisions == sorted(set(revisions))
            assert revisions[-1] == row[1]
            assert logs[0]["operation"] == "create"
            if prior[2] != row[2]:
                assert logs[-1]["operation"] == ("delete" if row[2] else "update")
            payload = json.loads(logs[-1]["payload"])
            assert (payload["id"], bool(payload["deleted"]), payload["version"]) == (entity_id, row[2], row[1])
            if logs[-1]["operation"] == "delete":
                assert set(payload) == {"id", "deleted", "last_modified", "version", "client_id"}
            else:
                assert payload["word_count"] == row[0]


@pytest.mark.parametrize("layout", ["missing", "ambiguous"])
def test_postgres_rejects_unknown_manuscript_sync_identity(pg_restricted_backend, layout):
    """An unsupported shared log must not receive a completed repair marker."""
    from tldw_Server_API.app.core.DB_Management.chacha import manuscript_word_counts
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, SchemaError

    db = CharactersRAGDB(":memory:", client_id="101", backend=pg_restricted_backend)
    try:
        with db.transaction() as conn:
            conn.execute("DELETE FROM db_schema_version WHERE schema_name = 'manuscript_hierarchy_counts_postgres'")
            if layout == "ambiguous":
                conn.execute("ALTER TABLE sync_log ADD COLUMN entity_uuid TEXT")
            else:
                conn.execute("ALTER TABLE sync_log RENAME COLUMN entity_id TO old_identifier")
        with pytest.raises(SchemaError, match="identifier"):
            manuscript_word_counts.ensure_manuscript_word_counts(db)
        with db.transaction() as conn:
            row = conn.execute(
                "SELECT 1 FROM db_schema_version WHERE schema_name = 'manuscript_hierarchy_counts_postgres'"
            ).fetchone()
            assert row is None
    finally:
        db.close_connection()


def test_media_first_postgres_preserves_manuscript_sync(pg_restricted_backend):
    """Boot after Media and use its entity_uuid column for writes and repairs."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = pg_restricted_backend
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        media = MediaDatabase(":memory:", client_id="101", backend=backend)
        media.close_connection()
        columns = {col["name"] for col in backend.get_table_info("sync_log")}
        assert "entity_uuid" in columns and "entity_id" not in columns

        db = CharactersRAGDB(":memory:", client_id="101", backend=backend)
        try:
            store = ManuscriptDBHelper(db)
            project = store.create_project("Shared")
            chapter = store.create_chapter(project, "Chapter")
            scene = store.create_scene(chapter, project, content_plain="two words")
            store.soft_delete_scene(scene, 1)
            assert store.get_project(project)["word_count"] == 0
            with db.transaction() as conn:
                events = conn.execute(
                    "SELECT operation, version, payload FROM sync_log WHERE entity_uuid = ? ORDER BY change_id",
                    (scene,),
                ).fetchall()
            assert [(row["operation"], row["version"]) for row in events] == [("create", 1), ("delete", 2)]
            assert json.loads(events[-1]["payload"])["id"] == scene
        finally:
            db.close_connection()


def test_moves_cascades_and_individual_restores(editor):
    client, store = editor
    project = store.create_project("Novel")
    left = store.create_part(project, "Left")
    right = store.create_part(project, "Right")
    chapter = store.create_chapter(project, "Moving", part_id=left)
    scene = store.create_scene(chapter, project, content_plain="one two")
    other = store.create_chapter(project, "Fixed", part_id=right)
    store.create_scene(other, project, content_plain="three")
    previous = _rows(store, project)

    def check(counts):
        nonlocal previous
        current = _rows(store, project)
        assert [current[key][0] for key in (project, left, right, chapter)] == counts
        _assert_sync(store, previous, current)
        previous = current

    moved = client.patch(
        f"{PREFIX}/chapters/{chapter}",
        headers={"expected-version": str(previous[chapter][1])},
        json={"part_id": right},
    )
    assert moved.status_code == 200, moved.text
    check([3, 0, 3, 2])
    reordered = contract._reorder(
        client,
        project,
        "chapters",
        [
            {"id": chapter, "sort_order": 1, "new_parent_id": None},
            {"id": chapter, "sort_order": 2, "new_parent_id": left},
        ],
    )
    assert reordered.status_code == 204, reordered.text
    check([3, 2, 1, 2])
    for entity, parent in (("chapter", chapter), ("part", left)):
        getattr(store, f"soft_delete_{entity}")(parent, previous[parent][1])
        check([1, 0, 1, 0])
        store.restore_trash(entity, parent, expected_version=previous[parent][1])
        check([1, 0, 1, 0])
        if entity == "part":
            store.restore_trash("chapter", chapter, expected_version=previous[chapter][1])
            check([1, 0, 1, 0])
        store.restore_trash("scene", scene, expected_version=previous[scene][1])
        check([3, 2, 1, 2])
    conflict = contract._reorder(
        client,
        project,
        "chapters",
        [
            {"id": chapter, "sort_order": 9, "new_parent_id": right},
            {"id": other, "sort_order": 10, "version": previous[other][1] - 1},
        ],
    )
    assert conflict.status_code == 409
    assert _rows(store, project) == previous
    store.update_scene(scene, {"content_plain": "last"}, previous[scene][1])
    check([2, 1, 1, 1])
    with pytest.raises(ConflictError):
        store.update_scene(scene, {"content_plain": "more words here"}, previous[scene][1] - 1)
    assert _rows(store, project) == previous
    _assert_sync(store, previous, previous)

    store.soft_delete_scene(scene, previous[scene][1])
    hidden = _rows(store, project)
    store.soft_delete_project(project, hidden[project][1])
    with pytest.raises(ConflictError):
        store.restore_trash("scene", scene, expected_version=hidden[scene][1])
    assert _rows(store, project)[scene] == hidden[scene]
    store.restore_trash("project", project)
    store.restore_trash("scene", scene, expected_version=hidden[scene][1])
    check([2, 1, 1, 1])


@pytest.mark.parametrize("size", [1, 18])
def test_regular_scene_writes_do_not_scan_project_or_siblings(editor, size, monkeypatch):
    _, store = editor
    project = store.create_project("Novel")
    chapter = store.create_chapter(project, "Chapter")
    for _ in range(size):
        scene = store.create_scene(chapter, project, content_plain="one")
    operations = []
    transaction = store.db.transaction

    class Recorder:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, statement, *parameters):
            operations.append(statement.lower())
            return self.conn.execute(statement, *parameters)

    @contextmanager
    def recording(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            yield Recorder(conn)

    monkeypatch.setattr(store.db, "transaction", recording)
    store.update_scene(scene, {"content_plain": "two words"}, 1)
    store.create_scene(chapter, project, content_plain="another")
    assert not any("sum(" in query for query in operations)
    scene_reads = [
        query for query in operations if query.lstrip().startswith("select") and "from manuscript_scenes" in query
    ]
    assert scene_reads
    assert all("where id = ?" in query for query in scene_reads)
    assert store.get_project(project)["word_count"] == size + 2


def test_schema_reconciliation_repairs_only_inconsistent_rows_once(editor, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import manuscript_word_counts

    _, store = editor
    project = store.create_project("Old book")
    part = store.create_part(project, "Part")
    chapter = store.create_chapter(project, "Chapter", part_id=part)
    scene = store.create_scene(chapter, project, content_plain="two words")
    empty = store.create_chapter(project, "Empty")
    trashed = store.create_chapter(project, "Trashed")
    store.soft_delete_chapter(trashed, 1)
    with store.db.transaction() as conn:
        conn.execute("DELETE FROM db_schema_version WHERE schema_name LIKE 'manuscript_hierarchy_counts%'")
        if store.db.backend_type.value == "postgresql":
            # The released PostgreSQL schema had these four tables and no sync triggers.
            for table in ("manuscript_projects", "manuscript_parts", "manuscript_chapters", "manuscript_scenes"):
                conn.execute(f"DROP TRIGGER {table}_hierarchy_sync ON {table}")
        for table, entity in (("projects", project), ("parts", part), ("chapters", chapter), ("chapters", trashed)):
            conn.execute(
                f"UPDATE manuscript_{table} SET word_count = 20, version = version + 1 WHERE id = ?",  # nosec B608
                (entity,),
            )
    before = _rows(store, project)
    repair = manuscript_word_counts._repair

    def interrupted(*args):
        repair(*args)
        raise RuntimeError("interrupted before migration commit")

    with monkeypatch.context() as patch:
        patch.setattr(manuscript_word_counts, "_repair", interrupted)
        with pytest.raises(RuntimeError, match="interrupted before migration commit"):
            store.db._initialize_schema()
    assert _rows(store, project) == before
    store.db._initialize_schema()
    after = _rows(store, project)
    for entity, expected in ((chapter, 2), (part, 2), (project, 2), (trashed, 0)):
        assert after[entity] == (expected, before[entity][1] + 1, before[entity][2])
    assert after[scene] == before[scene]
    assert after[empty] == before[empty]
    _assert_sync(store, before, after)
    monkeypatch.setattr(manuscript_word_counts, "_repair", lambda *_: pytest.fail("warm open rescanned the hierarchy"))
    store.db._initialize_schema()
    assert _rows(store, project) == after


def test_independent_scene_writers_keep_both_changes(editor):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

    _, store = editor
    project = store.create_project("Concurrent edits")
    part = store.create_part(project, "One part")
    chapter = store.create_chapter(project, "One chapter", part_id=part)
    scenes = [store.create_scene(chapter, project, content_plain="draft") for _ in range(2)]
    ready = Barrier(2)
    other_db = type(store.db)(store.db.db_path_str, client_id=store.db.client_id, backend=store.db.backend)
    try:
        other = ManuscriptDBHelper(other_db)

        def edit(helper, scene):
            ready.wait(timeout=10)
            helper.update_scene(scene, {"content_plain": "updated scene text"}, 1)

        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [
                workers.submit(edit, helper, scene) for helper, scene in zip((store, other), scenes, strict=True)
            ]
            for future in futures:
                future.result(timeout=20)
        final = _rows(store, project)
        assert [final[item][0] for item in (chapter, part, project)] == [6, 6, 6]
        assert [final[scene][1] for scene in scenes] == [2, 2]
    finally:
        other_db.close_connection()


@pytest.mark.parametrize("first", ["move", "edit"])
@pytest.mark.parametrize("expected", [False, True], ids=["unversioned", "versioned"])
def test_overlapping_chapter_move_and_scene_edit(editor, monkeypatch, first, expected):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

    _, store = editor
    project = store.create_project("Moves")
    old = store.create_part(project, "Old")
    new = store.create_part(project, "New")
    chapter = store.create_chapter(project, "Moving chapter", part_id=old)
    scene = store.create_scene(chapter, project, content_plain="draft")
    before = _rows(store, project)
    item = {"id": chapter, "sort_order": 1, "part_id": new}
    if expected:
        item["version"] = before[chapter][1]

    def move(helper):
        helper.reorder_items("chapter", [item], project_id=project)

    def edit(helper):
        helper.update_scene(scene, {"content_plain": "two words"}, 1)

    first_write, second_write = (move, edit) if first == "move" else (edit, move)
    other_db = type(store.db)(store.db.db_path_str, client_id=store.db.client_id, backend=store.db.backend)
    try:
        other = ManuscriptDBHelper(other_db)
        entering = Event()
        if other_db.backend_type.value == "postgresql":
            lock = other._lock_project_in_txn

            def acquire(conn, owner):
                entering.set()
                lock(conn, owner)

            monkeypatch.setattr(other, "_lock_project_in_txn", acquire)
        else:
            transaction = other_db.transaction

            @contextmanager
            def acquire_transaction(*args, **kwargs):
                entering.set()
                with transaction(*args, **kwargs) as conn:
                    yield conn

            monkeypatch.setattr(other_db, "transaction", acquire_transaction)

        with ThreadPoolExecutor(max_workers=1) as worker:
            with store.db.transaction():
                first_write(store)
                competing = worker.submit(second_write, other)
                assert entering.wait(timeout=10)
                assert not competing.done()
            stale = first == "edit" and expected
            if stale:
                with pytest.raises(ConflictError):
                    competing.result(timeout=10)
            else:
                competing.result(timeout=10)
        after = _rows(store, project)
        assert [after[i][0] for i in (old, new, chapter, project)] == ([2, 0, 2, 2] if stale else [0, 2, 2, 2])
        _assert_sync(store, before, after)
    finally:
        other_db.close_connection()


def test_historical_duplicate_tombstones_publish_a_new_delete_once(editor):
    _, store = editor
    project = store.create_project("Archive")
    chapter = store.create_chapter(project, "Chapter")
    scene = store.create_scene(chapter, project, content_plain="draft")
    with store.db.transaction() as conn:
        conn.execute("DELETE FROM db_schema_version WHERE schema_name LIKE 'manuscript_hierarchy_counts%'")
        # Released cascade wrote both tombstones with the previous visible version.
        conn.execute("UPDATE manuscript_scenes SET deleted = 1 WHERE id = ?", (scene,))
        conn.execute("UPDATE manuscript_chapters SET deleted = 1 WHERE id = ?", (chapter,))
    before = _rows(store, project)
    store.db._initialize_schema()
    repaired = _rows(store, project)
    for key in (chapter, scene):
        assert repaired[key][1] == before[key][1] + 1
        with store.db.transaction() as conn:
            rows = conn.execute(
                "SELECT operation, version, payload FROM sync_log WHERE entity_id = ? ORDER BY change_id", (key,)
            ).fetchall()
        assert [r["version"] for r in rows[-3:]] == [before[key][1], before[key][1], repaired[key][1]]
        assert rows[-1]["operation"] == "delete"
        assert set(json.loads(rows[-1]["payload"])) == {"id", "deleted", "last_modified", "version", "client_id"}
    store.db._initialize_schema()
    assert _rows(store, project) == repaired


@pytest.mark.parametrize("older_target", [True, False], ids=["imported-sqlite-marker", "existing-pg-marker"])
def test_sqlite_import_preserves_history_and_reconciles_native_storage(tmp_path, pg_database_config, older_target):
    from tldw_Server_API.app.core.DB_Management import migration_tools
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

    path = tmp_path / "source.db"
    source_db = CharactersRAGDB(path, client_id="author")
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    target_db = CharactersRAGDB(tmp_path / "target", client_id="author", backend=backend)
    try:
        source = ManuscriptDBHelper(source_db)
        target = ManuscriptDBHelper(target_db)
        project = source.create_project("Moved")
        chapter = source.create_chapter(project, "Chapter")
        scene = source.create_scene(chapter, project, content_plain="two words")
        tables = {"manuscript_projects", "manuscript_parts", "manuscript_chapters", "manuscript_scenes", "sync_log"}
        with source_db.transaction() as conn:
            conn.execute("INSERT INTO db_schema_version(schema_name, version) VALUES ('portable_history', 2)")
        with target_db.transaction() as conn:
            conn.execute("INSERT INTO db_schema_version(schema_name, version) VALUES ('portable_history', 1)")
            conn.execute("INSERT INTO db_schema_version(schema_name, version) VALUES ('destination_only', 1)")
        if older_target:
            tables.add("db_schema_version")
            with target_db.transaction() as conn:
                conn.execute("DELETE FROM db_schema_version WHERE schema_name LIKE 'manuscript_hierarchy_counts%'")
                for table in sorted(tables - {"sync_log", "db_schema_version"}):
                    conn.execute(f"DROP TRIGGER IF EXISTS {table}_hierarchy_sync ON {table}")
        else:
            with source_db.transaction() as conn:
                conn.execute("DELETE FROM db_schema_version WHERE schema_name LIKE 'manuscript_hierarchy_counts%'")
                conn.execute(
                    "UPDATE manuscript_projects SET word_count = 40, version = version + 1 WHERE id = ?", (project,)
                )
        with source_db.transaction() as conn:
            names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            history = [
                (r["entity_id"], r["operation"], r["version"])
                for r in conn.execute(
                    "SELECT entity_id, operation, version FROM sync_log ORDER BY change_id"
                ).fetchall()
            ]
        migration_tools.migrate_sqlite_to_postgres(path, pg_database_config, label="chacha", skip_tables=names - tables)
        assert target.get_project(project)["word_count"] == 2
        with target_db.transaction() as conn:
            registry = {
                r["schema_name"]: r["version"]
                for r in conn.execute("SELECT schema_name, version FROM db_schema_version").fetchall()
            }
        assert registry["rag_char_chat_schema"] == target_db._POSTGRES_SCHEMA_VERSION
        assert registry["portable_history"] == (2 if older_target else 1)
        assert ("destination_only" in registry) is (not older_target)
        target_db._initialize_schema()
        target.update_scene(scene, {"content_plain": "three fresh words"}, 1)
        assert target.get_project(project)["word_count"] == 3
        with target_db.transaction() as conn:
            actual = [
                (r["entity_id"], r["operation"], r["version"])
                for r in conn.execute(
                    "SELECT entity_id, operation, version FROM sync_log ORDER BY change_id"
                ).fetchall()
            ]
        assert actual[: len(history)] == history
        new_entries = actual[len(history) :]
        assert len(new_entries) == (3 if older_target else 4)
        assert (scene, "update", 2) in new_entries
    finally:
        source_db.close_connection()
        target_db.close_connection()
        backend.get_pool().close_all()
