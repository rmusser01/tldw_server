# test_manuscript_analysis_db.py
# Tests for manuscript AI analysis CRUD.
#
from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
)
from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper


@pytest.fixture()
def mdb(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "test.db"), client_id="test_client")
    return ManuscriptDBHelper(db)


def _analysis_row(mdb, analysis_id):
    return mdb.db.execute_query(
        "SELECT * FROM manuscript_ai_analyses WHERE id = ?",
        (analysis_id,),
    ).fetchone()


class TestAnalysisCRUD:
    def test_create_and_get(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        scene_id = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        aid = mdb.create_analysis(pid, "scene", scene_id, "pacing",
                                  {"pacing": 0.7, "tension": 0.5}, score=0.7)
        analysis = mdb.get_analysis(aid)
        assert analysis is not None
        assert analysis["analysis_type"] == "pacing"
        assert analysis["result"]["pacing"] == 0.7
        assert analysis["score"] == 0.7
        assert analysis["stale"] == 0

    def test_create_with_provider_and_model(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(
            pid, "project", pid, "consistency", {"ok": True},
            provider="openai", model="gpt-4o",
        )
        analysis = mdb.get_analysis(aid)
        assert analysis["provider"] == "openai"
        assert analysis["model"] == "gpt-4o"

    def test_analysis_sync_payload_includes_result_json(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(
            pid,
            "project",
            pid,
            "consistency",
            {"ok": True, "score": 0.9},
        )

        row = mdb.db.execute_query(
            "SELECT payload FROM sync_log WHERE entity = ? AND entity_id = ? "
            "ORDER BY change_id DESC LIMIT 1",
            ("manuscript_ai_analyses", aid),
        ).fetchone()

        payload = json.loads(row["payload"])
        assert payload["result_json"] == json.dumps({"ok": True, "score": 0.9})

    def test_get_missing_returns_none(self, mdb):
        assert mdb.get_analysis("nonexistent") is None

    def test_list_by_project(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        mdb.create_analysis(pid, "scene", sid, "pacing", {"pacing": 0.5})
        mdb.create_analysis(pid, "scene", sid, "tension", {"tension": 0.8})
        analyses = mdb.list_analyses(pid)
        assert len(analyses) == 2

    def test_list_filter_by_type(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        mdb.create_analysis(pid, "scene", sid, "pacing", {})
        mdb.create_analysis(pid, "scene", sid, "tension", {})
        analyses = mdb.list_analyses(pid, analysis_type="pacing")
        assert len(analyses) == 1

    def test_list_filter_by_scope(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        s1 = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="a")
        s2 = mdb.create_scene(ch_id, pid, title="S2", content_json="{}", content_plain="b")
        mdb.create_analysis(pid, "scene", s1, "pacing", {})
        mdb.create_analysis(pid, "scene", s2, "pacing", {})
        analyses = mdb.list_analyses(pid, scope_type="scene", scope_id=s1)
        assert len(analyses) == 1

    def test_list_excludes_stale_by_default(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        mdb.create_analysis(pid, "scene", sid, "pacing", {})
        mdb.mark_analyses_stale("scene", sid)
        analyses = mdb.list_analyses(pid)
        assert len(analyses) == 0
        analyses_with_stale = mdb.list_analyses(pid, include_stale=True)
        assert len(analyses_with_stale) == 1

    def test_list_excludes_deleted(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(pid, "project", pid, "consistency", {})
        mdb.soft_delete_analysis(aid, expected_version=1)
        analyses = mdb.list_analyses(pid)
        assert len(analyses) == 0

    def test_deleted_project_hides_cached_analysis_reads(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(pid, "project", pid, "consistency", {})

        mdb.soft_delete_project(pid, expected_version=1)

        assert mdb.get_analysis(aid) is None
        assert mdb.list_analyses(pid) == []

    def test_active_part_scope_analysis_remains_visible(self, mdb):
        pid = mdb.create_project("Novel")
        part_id = mdb.create_part(pid, "Part I")
        aid = mdb.create_analysis(pid, "part", part_id, "structure", {"notes": []})

        analysis = mdb.get_analysis(aid)

        assert analysis is not None
        assert analysis["scope_type"] == "part"
        assert [item["id"] for item in mdb.list_analyses(pid)] == [aid]

    def test_deleted_scene_scope_hides_cached_analysis_reads(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", {"pacing": 0.5})

        mdb.soft_delete_scene(sid, expected_version=1)

        assert mdb.get_analysis(aid) is None
        assert mdb.list_analyses(pid) == []

    def test_deleted_part_scope_hides_cached_analysis_reads(self, mdb):
        pid = mdb.create_project("Novel")
        part_id = mdb.create_part(pid, "Part I")
        aid = mdb.create_analysis(pid, "part", part_id, "structure", {"notes": []})

        mdb.soft_delete_part(part_id, expected_version=1)

        assert mdb.get_analysis(aid) is None
        assert mdb.list_analyses(pid, include_stale=True) == []

    def test_mark_stale(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", {})
        count = mdb.mark_analyses_stale("scene", sid)
        assert count == 1
        analysis = mdb.get_analysis(aid)
        assert analysis["stale"] == 1
        assert analysis["version"] == 2

    def test_mark_stale_idempotent(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        mdb.create_analysis(pid, "scene", sid, "pacing", {})
        assert mdb.mark_analyses_stale("scene", sid) == 1
        # Second call should find no fresh rows to mark
        assert mdb.mark_analyses_stale("scene", sid) == 0

    def test_soft_delete(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(pid, "project", pid, "consistency", {})
        mdb.soft_delete_analysis(aid, expected_version=1)
        assert mdb.get_analysis(aid) is None

    def test_soft_delete_version_conflict(self, mdb):
        pid = mdb.create_project("Novel")
        aid = mdb.create_analysis(pid, "project", pid, "consistency", {})
        with pytest.raises(ConflictError):
            mdb.soft_delete_analysis(aid, expected_version=99)

    def test_scene_update_marks_analyses_stale(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="old text")
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", {"pacing": 0.5})
        # Verify not stale initially
        assert mdb.get_analysis(aid)["stale"] == 0
        # Update scene content
        mdb.update_scene(sid, {"content_plain": "new text entirely different"}, expected_version=1)
        # Verify analysis is now stale
        analysis = mdb.get_analysis(aid)
        assert analysis["stale"] == 1

    def test_scene_content_json_update_marks_analyses_stale(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json='{"type":"doc"}', content_plain="old text")
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", {"pacing": 0.5})
        assert mdb.get_analysis(aid)["stale"] == 0

        mdb.update_scene(
            sid,
            {"content_json": '{"type":"doc","content":[{"type":"paragraph"}]}'},
            expected_version=1,
        )

        assert mdb.get_analysis(aid)["stale"] == 1

    def test_scene_update_non_content_does_not_mark_stale(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", {"pacing": 0.5})
        # Update only the title, not content
        mdb.update_scene(sid, {"title": "S1 Renamed"}, expected_version=1)
        # Analysis should still be fresh
        assert mdb.get_analysis(aid)["stale"] == 0

    def test_project_analyses_stale_after_character_role_and_world_kind_changes(self, mdb):
        pid = mdb.create_project("Novel")
        character_id = mdb.create_character(pid, "Alice", role="supporting")
        world_info_id = mdb.create_world_info(pid, "location", "Town")

        character_analysis_id = mdb.create_analysis(pid, "project", pid, "consistency", {})
        mdb.update_character(character_id, {"role": "protagonist"}, expected_version=1)
        assert mdb.get_analysis(character_analysis_id)["stale"] == 1

        world_analysis_id = mdb.create_analysis(pid, "project", pid, "consistency", {})
        mdb.update_world_info(world_info_id, {"kind": "faction"}, expected_version=1)
        assert mdb.get_analysis(world_analysis_id)["stale"] == 1

    def test_part_delete_stales_project_analysis(self, mdb):
        pid = mdb.create_project("Novel")
        part_id = mdb.create_part(pid, "Part I")
        chapter_one = mdb.create_chapter(pid, "Chapter 1", part_id=part_id)
        chapter_two = mdb.create_chapter(pid, "Chapter 2", part_id=part_id)
        project_analysis_id = mdb.create_analysis(pid, "project", pid, "consistency", {})
        chapter_analysis_one_id = mdb.create_analysis(pid, "chapter", chapter_one, "structure", {})
        chapter_analysis_two_id = mdb.create_analysis(pid, "chapter", chapter_two, "structure", {})

        mdb.soft_delete_part(part_id, expected_version=1)

        assert mdb.get_analysis(project_analysis_id)["stale"] == 1
        assert _analysis_row(mdb, chapter_analysis_one_id)["stale"] == 1
        assert _analysis_row(mdb, chapter_analysis_two_id)["stale"] == 1

    def test_chapter_delete_stales_chapter_and_project_analyses(self, mdb):
        pid = mdb.create_project("Novel")
        chapter_id = mdb.create_chapter(pid, "Chapter 1")
        project_analysis_id = mdb.create_analysis(pid, "project", pid, "consistency", {})
        chapter_analysis_one_id = mdb.create_analysis(pid, "chapter", chapter_id, "structure", {})
        chapter_analysis_two_id = mdb.create_analysis(pid, "chapter", chapter_id, "pacing", {})

        mdb.soft_delete_chapter(chapter_id, expected_version=1)

        assert mdb.get_analysis(project_analysis_id)["stale"] == 1
        assert _analysis_row(mdb, chapter_analysis_one_id)["stale"] == 1
        assert _analysis_row(mdb, chapter_analysis_two_id)["stale"] == 1

    def test_chapter_reparent_stales_project_analysis(self, mdb):
        pid = mdb.create_project("Novel")
        part_a = mdb.create_part(pid, "Part A")
        part_b = mdb.create_part(pid, "Part B")
        chapter_id = mdb.create_chapter(pid, "Chapter 1", part_id=part_a)
        analysis_id = mdb.create_analysis(pid, "project", pid, "consistency", {})

        mdb.reorder_items(
            "chapter",
            [{"id": chapter_id, "sort_order": 0, "part_id": part_b}],
            project_id=pid,
        )

        assert mdb.get_analysis(analysis_id)["stale"] == 1

    def test_analysis_sync_log_includes_result_json_on_create_and_update(self, mdb):
        pid = mdb.create_project("Novel")
        ch_id = mdb.create_chapter(pid, "Ch1")
        sid = mdb.create_scene(ch_id, pid, title="S1", content_json="{}", content_plain="text")
        result = {"pacing": 0.8, "assessment": "Fast"}
        aid = mdb.create_analysis(pid, "scene", sid, "pacing", result)

        with mdb.db.transaction() as conn:
            create_row = conn.execute(
                "SELECT operation, payload FROM sync_log WHERE entity = ? AND entity_id = ? ORDER BY change_id ASC LIMIT 1",
                ("manuscript_ai_analyses", aid),
            ).fetchone()
        assert create_row is not None
        create_payload = json.loads(create_row["payload"])
        assert create_row["operation"] == "create"
        assert json.loads(create_payload["result_json"]) == result

        assert mdb.mark_analyses_stale("scene", sid) == 1

        with mdb.db.transaction() as conn:
            update_row = conn.execute(
                "SELECT operation, payload FROM sync_log WHERE entity = ? AND entity_id = ? ORDER BY change_id DESC LIMIT 1",
                ("manuscript_ai_analyses", aid),
            ).fetchone()
        assert update_row is not None
        update_payload = json.loads(update_row["payload"])
        assert update_row["operation"] == "update"
        assert json.loads(update_payload["result_json"]) == result


@pytest.mark.parametrize("scope", ["scene", "chapter", "project"])
def test_non_input_edits_during_generation_can_still_publish(mdb, scope):
    project = mdb.create_project("Example")
    chapter = mdb.create_chapter(project, "Start")
    scene = mdb.create_scene(chapter, project, title="Initial", content_plain="Same story", content_json="{}")
    target = {"scene": scene, "chapter": chapter, "project": project}[scope]
    context = mdb.get_analysis_context(scope, target)
    scene_version = mdb.get_scene(scene)["version"]
    mdb.update_scene(scene, {"title": "Cosmetic scene title"}, scene_version)
    mdb.update_project(project, {"title": "Cosmetic project title"}, mdb.get_project(project)["version"])
    saved = mdb.publish_analyses(context, [("pacing", {"pacing": 0.5}, 0.5)], provider="mock", model="fixture")
    assert len(saved) == 1 and not saved[0]["stale"]


def test_default_sort_order_context_uses_id_tiebreakers_across_cosmetic_edits(mdb):
    project = mdb.create_project("Example")
    part_b = mdb.create_part(project, "Part B", part_id="part-b")
    part_a = mdb.create_part(project, "Part A", part_id="part-a")
    chapter_b = mdb.create_chapter(project, "Chapter B", part_id=part_b, chapter_id="chapter-b")
    chapter_a = mdb.create_chapter(project, "Chapter A", part_id=part_a, chapter_id="chapter-a")
    scene_b = mdb.create_scene(
        chapter_a, project, title="Scene B", content_plain="Beta scene", content_json="{}", scene_id="scene-b"
    )
    scene_a = mdb.create_scene(
        chapter_a, project, title="Scene A", content_plain="Alpha scene", content_json="{}", scene_id="scene-a"
    )
    scene_c = mdb.create_scene(
        chapter_b, project, title="Scene C", content_plain="Gamma scene", content_json="{}", scene_id="scene-c"
    )
    char_b = mdb.create_character(project, "Zoe", role="supporting", character_id="char-b")
    char_a = mdb.create_character(project, "Ada", role="protagonist", character_id="char-a")
    world_b = mdb.create_world_info(project, "faction", "Zephyr", world_info_id="world-b")
    world_a = mdb.create_world_info(project, "location", "Atlas", world_info_id="world-a")

    chapter_context = mdb.get_analysis_context("chapter", chapter_a)
    project_context = mdb.get_analysis_context("project", project)

    assert chapter_context is not None
    assert project_context is not None
    assert chapter_context.text == "Alpha scene\n\nBeta scene"
    assert project_context.text == "Alpha scene\n\nBeta scene\n\nGamma scene"
    assert project_context.characters == "Ada (protagonist), Zoe (supporting)"
    assert project_context.world == "Atlas (location), Zephyr (faction)"

    # Cosmetic edits on default-sort_order rows must not reorder context or trigger 409 conflicts.
    mdb.update_scene(scene_a, {"title": "Scene A Revised"}, mdb.get_scene(scene_a)["version"])
    mdb.update_scene(scene_b, {"title": "Scene B Revised"}, mdb.get_scene(scene_b)["version"])
    mdb.update_scene(scene_c, {"title": "Scene C Revised"}, mdb.get_scene(scene_c)["version"])
    mdb.update_character(char_a, {"notes": "Cosmetic note"}, mdb.get_character(char_a)["version"])
    mdb.update_character(char_b, {"notes": "Cosmetic note"}, mdb.get_character(char_b)["version"])
    mdb.update_world_info(world_a, {"description": "Cosmetic description"}, mdb.get_world_info(world_a)["version"])
    mdb.update_world_info(world_b, {"description": "Cosmetic description"}, mdb.get_world_info(world_b)["version"])

    chapter_saved = mdb.publish_analyses(
        chapter_context, [("pacing", {"pacing": 0.6}, 0.6)], provider="mock", model="fixture"
    )
    project_saved = mdb.publish_analyses(
        project_context, [("consistency", {"overall_score": 0.9}, 0.9)], provider="mock", model="fixture"
    )
    assert len(chapter_saved) == 1 and not chapter_saved[0]["stale"]
    assert len(project_saved) == 1 and not project_saved[0]["stale"]


@pytest.mark.parametrize("store", ["sqlite", "postgresql"])
def test_publication_keeps_writer_exclusion_between_context_check_and_insert(tmp_path, request, monkeypatch, store):
    import sqlite3
    import threading
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    other_backend = None
    config = None
    if store == "postgresql":
        config = request.getfixturevalue("pg_database_config")
        backend = DatabaseBackendFactory.create_backend(config)
        other_backend = DatabaseBackendFactory.create_backend(config)
    path = tmp_path / "publication.db"
    db = CharactersRAGDB(str(path), client_id="writer-exclusion", backend=backend)
    other_db = CharactersRAGDB(str(path), client_id="writer-exclusion", backend=other_backend)
    writer_thread: threading.Thread | None = None
    try:
        helper = ManuscriptDBHelper(db)
        other_helper = ManuscriptDBHelper(other_db)
        project = helper.create_project("Example")
        other_project = helper.create_project("Independent")
        chapter = helper.create_chapter(project, "Start")
        scene = helper.create_scene(chapter, project, title="Scene", content_plain="Story", content_json="{}")
        scene_version = helper.get_scene(scene)["version"]
        capture = helper.get_analysis_context
        context = capture("scene", scene)

        writer_started = threading.Event()
        writer_finished = threading.Event()
        writer_errors: list[BaseException] = []

        def competing_writer(scope, target):
            nonlocal writer_thread
            saved = capture(scope, target)
            if store == "sqlite":
                with closing(sqlite3.connect(path, timeout=0)) as other, pytest.raises(
                    sqlite3.OperationalError, match="locked"
                ):
                    other.execute("BEGIN IMMEDIATE")
            else:
                import psycopg

                with psycopg.connect(config.postgres_connection_string()) as probe:
                    with probe.transaction():
                        locked_target = probe.execute(
                            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
                            (f"manuscript_project:{project}",),
                        ).fetchone()
                        assert locked_target is not None and not locked_target[0]
                        locked_other = probe.execute(
                            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
                            (f"manuscript_project:{other_project}",),
                        ).fetchone()
                        assert locked_other is not None and locked_other[0]
                        # Table-wide SHARE locks must not be held during publication.
                        probe.execute("LOCK TABLE manuscript_scenes IN ROW EXCLUSIVE MODE NOWAIT")

            def _run_writer() -> None:
                writer_started.set()
                try:
                    other_helper.update_scene(scene, {"content_plain": "Changed"}, scene_version)
                except BaseException as exc:  # pragma: no cover - surfaced in main thread
                    writer_errors.append(exc)
                finally:
                    other_db.close_connection()
                    writer_finished.set()

            writer_thread = threading.Thread(target=_run_writer)
            writer_thread.start()
            assert writer_started.wait(timeout=5)
            assert not writer_finished.wait(timeout=0.15)
            return saved

        monkeypatch.setattr(helper, "get_analysis_context", competing_writer)
        rows = helper.publish_analyses(context, [("pacing", {"pacing": 0.5}, 0.5)], provider=None, model=None)
        assert writer_thread is not None
        writer_thread.join(timeout=10)
        assert not writer_thread.is_alive()
        assert not writer_errors
        assert writer_finished.is_set()
        assert len(rows) == 1 and helper.get_analysis(rows[0]["id"])["stale"]
    finally:
        if writer_thread is not None and writer_thread.is_alive():
            writer_thread.join(timeout=5)
        db.close_connection()
        other_db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()
        if other_backend is not None:
            other_backend.get_pool().close_all()


@pytest.mark.parametrize("scope", ["chapter", "project"])
@pytest.mark.parametrize("body_field", ["content_json", "content_plain"])
def test_analysis_reads_bounded_prefix_twice_and_rejects_content_change(mdb, scope, body_field):
    project = mdb.create_project("Novel")
    chapter = mdb.create_chapter(project, "Opening")
    scene = mdb.create_scene(chapter, project, title="Long", content_plain="雪" * 50000, content_json="{}")
    mdb.create_scene(chapter, project, title="Later", content_plain="TAIL", sort_order=2)
    target = chapter if scope == "chapter" else project
    queries: list[str] = []
    conn = mdb.db.get_connection()
    conn.set_trace_callback(queries.append)
    try:
        context = mdb.get_analysis_context(scope, target)
        assert context.text == "雪" * 12001
        mdb.publish_analyses(context, [("pacing", {"pacing": 0.3}, 0.3)], provider=None, model=None)
    finally:
        conn.set_trace_callback(None)
    reads = [sql.lower() for sql in queries if "from manuscript_scenes" in sql.lower()]
    assert len([sql for sql in reads if "substr(" in sql]) == 2
    assert not any("content_json" in sql or "select *" in sql for sql in reads)
    # The edited text is beyond the prompt prefix. Both edits preserve the word count.
    new_body = '{"type":"doc"}' if body_field == "content_json" else "雪" * 49999 + "雨"
    mdb.update_scene(scene, {body_field: new_body}, mdb.get_scene(scene)["version"])
    with pytest.raises(ConflictError):
        mdb.publish_analyses(context, [("pacing", {}, None)], provider=None, model=None)


def test_project_analysis_bounds_reference_reads_and_preserves_empty_scene_rules(mdb):
    project = mdb.create_project("Novel")
    chapter = mdb.create_chapter(project, "First")
    mdb.create_scene(chapter, project, title="Blank", content_plain="", sort_order=0)
    mdb.create_scene(chapter, project, title="Start", content_plain="Text", sort_order=1)
    mdb.create_character(project, "X" * 3000, role="supporting")
    mdb.create_world_info(project, "location", "Y" * 3000)
    context = mdb.get_analysis_context("project", project)
    assert context.text == "Text"
    assert context.characters == "X" * 2001
    assert context.world == "Y" * 2001
    assert mdb.get_analysis_context("chapter", chapter).text == "\n\nText"


def test_analysis_discloses_only_clipped_inputs(mdb):
    project = mdb.create_project("Novel")
    chapter = mdb.create_chapter(project, "Chapter")
    mdb.create_scene(chapter, project, title="Exact", content_plain="A" * 8000)
    mdb.create_character(project, "C" * 3000)
    context = mdb.get_analysis_context("project", project)
    assert context.coverage("pacing") == {}
    assert context.coverage("consistency") == {
        "partial": True,
        "text_prefix_chars": 8000,
        "character_prefix_chars": 2000,
    }
    assert mdb.get_analysis_context("chapter", chapter).coverage("plot_holes") == {}


def test_analysis_preserves_order_across_scene_batches(mdb):
    project = mdb.create_project("Novel")
    chapter = mdb.create_chapter(project, "Chapter")
    texts = [str(index) * 400 for index in range(30)]
    for index in reversed(range(len(texts))):
        mdb.create_scene(chapter, project, title=str(index), content_plain=texts[index], sort_order=index)
    expected = "\n\n".join(texts)[:12001]
    assert mdb.get_analysis_context("chapter", chapter).text == expected
    assert mdb.get_analysis_context("project", project).text == expected
