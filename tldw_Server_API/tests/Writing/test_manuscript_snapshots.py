"""Transaction, visibility and transfer contracts for manuscript snapshots."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(tmp_path, request):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "book.db", client_id="21", backend=backend)
    try:
        yield ManuscriptDBHelper(db)
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _book(store):
    project = store.create_project("Book")
    part = store.create_part(project, "Opening")
    chapter = store.create_chapter(project, "Chapter", part_id=part)
    scene = store.create_scene(chapter, project, title="Scene", content_plain="old")
    return project, part, chapter, scene


@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
def test_readers_do_not_reserve_the_writer_slot(store):
    project, _, _, scene = _book(store)
    conn = store.db.get_connection()
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.execute("PRAGMA busy_timeout=50")
    with closing(sqlite3.connect(store.db.db_path, timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE manuscript_scenes SET title = 'Pending' WHERE id = ?", (scene,))
        assert store.get_scene(scene)["title"] == "Scene"
        assert store.get_project_structure(project)["parts"][0]["chapters"][0]["scenes"][0]["title"] == "Scene"
        assert store.search_scenes(project, "old")[0]["title"] == "Scene"
        writer.commit()
    assert store.get_scene(scene)["title"] == "Pending"
    assert not conn.in_transaction


def test_multi_statement_read_keeps_snapshot_and_releases_it(store, monkeypatch):
    project, part, _, _ = _book(store)
    original = store._project_is_active

    def insert_part():
        try:
            if store.db.backend_type == BackendType.SQLITE:
                store.db.get_connection().execute("PRAGMA busy_timeout=50")
            store.create_part(project, "New")
        finally:
            store.db.close_connection()

    def after_first_read(conn, project_id):
        active = original(conn, project_id)
        monkeypatch.setattr(store, "_project_is_active", original)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(insert_part).result(timeout=10)
        return active

    monkeypatch.setattr(store, "_project_is_active", after_first_read)
    assert [p["id"] for p in store.list_parts(project)] == [part]
    assert len(store.list_parts(project)) == 2


def test_nested_reader_does_not_commit_caller_changes(store):
    _, _, _, scene = _book(store)
    with pytest.raises(RuntimeError, match="cancel"):
        with store.db.transaction() as conn:
            conn.execute("UPDATE manuscript_scenes SET title = 'Pending' WHERE id = ?", (scene,))
            assert store.get_scene(scene)["title"] == "Pending"
            raise RuntimeError("cancel")
    assert store.get_scene(scene)["title"] == "Scene"


def test_deleted_ancestors_block_snapshots_and_restores_without_side_effects(store):
    project, part, chapter, scene = _book(store)
    trashed = store.create_scene(chapter, project, content_plain="second scene")
    store.soft_delete_scene(trashed, 1)
    store.create_analysis(project, "scene", scene, "pacing", {})

    def state():
        with store.db.transaction() as conn:
            return [
                dict(row)
                for sql in (
                    "SELECT * FROM manuscript_versions",
                    "SELECT * FROM manuscript_ai_analyses",
                    "SELECT * FROM manuscript_projects",
                    "SELECT * FROM manuscript_parts",
                    "SELECT * FROM manuscript_chapters",
                    "SELECT * FROM manuscript_scenes ORDER BY id",
                )
                for row in conn.execute(sql).fetchall()
            ]

    # Model legacy rows left active underneath a hidden ancestor.
    for ancestor, key, sql, descendants in (
        ("project", project, "UPDATE manuscript_projects SET deleted=1", [("part", part), ("chapter", chapter)]),
        ("part", part, "UPDATE manuscript_parts SET deleted=1", [("chapter", chapter)]),
        ("chapter", chapter, "UPDATE manuscript_chapters SET deleted=1", []),
    ):
        with store.db.transaction() as conn:
            conn.execute(sql)
        before = state()
        for entity, identifier in [*descendants, ("scene", scene)]:
            with pytest.raises(ConflictError):
                store.create_version(entity, identifier)
        with pytest.raises(ConflictError):
            store.restore_trash("scene", trashed)
        assert state() == before
        store.restore_trash(ancestor, key)
    store.restore_trash("scene", trashed)
    assert store.create_version("scene", trashed)["payload"]["content_plain"] == "second scene"


@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
def test_outline_and_search_transfer_only_summary_fields(store):
    project, _, chapter, first = _book(store)
    unassigned = store.create_chapter(project, "Separate")
    plain = "dragon " + "word " * 20000
    rich = json.dumps({"text": "x" * 100000})
    scene = store.create_scene(chapter, project, title="Large", content_plain=plain, content_json=rich)
    conn = store.db.get_connection()
    factory = conn.row_factory
    sizes = []

    def measure(cursor, row):
        sizes.append(sum(len(value.encode()) for value in row if isinstance(value, str)))
        return factory(cursor, row)

    conn.row_factory = measure
    try:
        outline = store.get_project_structure(project)
        results = store.search_scenes(project, "dragon")
    finally:
        conn.row_factory = factory
    assert max(sizes) < 1024
    assert [c["id"] for c in outline["unassigned_chapters"]] == [unassigned]
    scenes = outline["parts"][0]["chapters"][0]["scenes"]
    assert [s["id"] for s in scenes] == [first, scene]
    assert scenes[1] == {
        "id": scene,
        "title": "Large",
        "chapter_id": chapter,
        "sort_order": 0,
        "word_count": 20001,
        "status": "draft",
        "version": 1,
    }
    assert results == [
        {
            "id": scene,
            "title": "Large",
            "chapter_id": chapter,
            "word_count": 20001,
            "status": "draft",
            "snippet": "<b>dragon</b> " + "word " * 30 + "word...",
        }
    ]
    assert store.get_scene(scene)["content_plain"] == plain
    assert store.get_scene(scene)["content_json"] == rich


@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
def test_container_snapshots_use_fixed_queries_and_skip_rich_documents(store):
    project, part, chapter, scene = _book(store)
    conn = store.db.get_connection()
    queries = []

    def capture(kind, key):
        queries.clear()
        conn.set_trace_callback(queries.append)
        try:
            payload = store.create_version(kind, key)["payload"]
        finally:
            conn.set_trace_callback(None)
        reads = [sql for sql in queries if sql.lstrip().upper().startswith("SELECT")]
        assert all("* FROM MANUSCRIPT_SCENES" not in sql.upper() and "content_json" not in sql for sql in reads)
        return len(reads), payload

    count, _ = capture("part", part)
    chapter_count, _ = capture("chapter", chapter)
    chapters, scenes = [chapter], [scene]
    rich = json.dumps({"text": "x" * 50000})
    for i in range(1, 9):
        chapters.append(store.create_chapter(project, str(i), part_id=part, sort_order=i))
        if i != 3:
            scenes.append(store.create_scene(chapters[-1], project, content_plain=str(i), content_json=rich))
    extra = store.create_scene(chapter, project, sort_order=1, content_plain="more", content_json=rich)
    assert capture("chapter", chapter)[0] == chapter_count
    many, payload = capture("part", part)
    assert count == many
    assert payload["chapter_ids"] == chapters
    assert payload["scene_ids"] == [scene, extra, *scenes[1:]]
    assert payload["rendered_plain"] == "old\n\nmore\n\n1\n\n2\n\n4\n\n5\n\n6\n\n7\n\n8"
    assert store.create_version("scene", extra)["payload"]["content"] == json.loads(rich)


def test_overlapping_edit_and_version_requests_are_serialized(store, monkeypatch):
    _, part, _, scene = _book(store)
    original = store._next_version_number
    allocated, resume = Event(), Event()

    def pause_first(conn, kind, key):
        number = original(conn, kind, key)
        if not allocated.is_set():
            allocated.set()
            assert resume.wait(10)
        return number

    def capture(edit=False):
        try:
            if edit:
                store.update_scene(scene, {"content_plain": "new draft"}, 1)
            return store.create_version("part", part)
        finally:
            store.db.close_connection()

    monkeypatch.setattr(store, "_next_version_number", pause_first)
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(capture)
        assert allocated.wait(10)
        second = pool.submit(capture)
        edited = pool.submit(capture, True)
        try:
            if store.db.backend_type == BackendType.POSTGRESQL:
                with store.db.transaction() as conn:
                    lock = conn.execute(
                        "SELECT pg_try_advisory_xact_lock(hashtextextended(?, 0)) AS acquired",
                        (f"manuscript_project:{store.get_part(part)['project_id']}",),
                    ).fetchone()
                    assert not lock["acquired"]
        finally:
            resume.set()
        results = [job.result(timeout=10) for job in (first, second, edited)]
    assert sorted(row["version_number"] for row in results) == [1, 2, 3]
    assert results[0]["payload"]["rendered_plain"] == "old"
    assert results[2]["payload"]["rendered_plain"] == "new draft"
    for row in results:
        payload = row["payload"]
        assert (payload["rendered_plain"], payload["word_count"]) in {("old", 1), ("new draft", 2)}
        assert store.get_version("part", part, row["version_number"]) == row
