"""Mounted manuscript edit contracts on the supported native stores."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import writing_manuscripts
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

pytestmark = pytest.mark.integration
PREFIX = "/api/v1/writing/manuscripts"


@pytest.fixture(params=["sqlite", "postgres"])
def editor(tmp_path, request):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "manuscript.db", client_id="21", backend=backend)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(writing_manuscripts.router, prefix=PREFIX)
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(id=21, username="author", is_active=True)
    try:
        with TestClient(app) as client:
            yield client, ManuscriptDBHelper(db)
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _reorder(client, project, entity_type, items):
    return client.post(f"{PREFIX}/projects/{project}/reorder", json={"entity_type": entity_type, "items": items})


def test_reordering_distinguishes_omitted_null_and_new_part(editor):
    client, store = editor
    project = store.create_project("Book")
    original = store.create_part(project, "Original")
    destination = store.create_part(project, "New part")
    chapter = store.create_chapter(project, "Chapter", part_id=original)

    for order, parent_fields, expected_parent in (
        (1, {}, original),
        (2, {"new_parent_id": None}, None),
        (3, {"new_parent_id": destination}, destination),
    ):
        item = {"id": chapter, "sort_order": order, **parent_fields}
        if order > 1:
            item["version"] = order
        response = _reorder(client, project, "chapters", [item])
        assert response.status_code == 204, response.text
        stored = store.get_chapter(chapter)
        assert (stored["part_id"], stored["sort_order"], stored["version"]) == (expected_parent, order, order + 1)
        tree = client.get(f"{PREFIX}/projects/{project}/structure")
        assert tree.status_code == 200, tree.text
        structure = tree.json()
        children = (
            structure["unassigned_chapters"]
            if expected_parent is None
            else next(part["chapters"] for part in structure["parts"] if part["id"] == expected_parent)
        )
        assert [entry["id"] for entry in children] == [chapter]


@pytest.mark.parametrize("entity_type", ["parts", "chapters", "scenes"])
@pytest.mark.parametrize("bad_target,expected", [("missing", 404), ("wrong_project", 409), ("stale", 409)])
def test_rejected_reorder_preserves_the_whole_batch(editor, entity_type, bad_target, expected):
    client, store = editor
    project = store.create_project("Book")
    other = store.create_project("Another book") if bad_target == "wrong_project" else project

    def create(project_id):
        if entity_type == "parts":
            return store.create_part(project_id, "Part")
        chapter = store.create_chapter(project_id, "Chapter")
        if entity_type == "chapters":
            return chapter
        return store.create_scene(chapter, project_id, title="Scene")

    first = create(project)
    second = "missing" if bad_target == "missing" else create(other)
    before = store.get_project_structure(project)
    other_before = store.get_project_structure(other) if project != other else None
    result = _reorder(
        client,
        project,
        entity_type,
        [
            {"id": first, "sort_order": 7, "version": 1},
            {"id": second, "sort_order": 9, "version": 12 if bad_target == "stale" else 1},
        ],
    )
    assert result.status_code == expected, result.text
    assert store.get_project_structure(project) == before
    if other_before is not None:
        assert store.get_project_structure(other) == other_before


@pytest.mark.parametrize("restore", [False, True])
def test_missing_snapshot_is_not_found_and_keeps_the_existing_revision(editor, restore):
    client, store = editor
    project = store.create_project("Book")
    chapter = store.create_chapter(project, "Chapter")
    snapshot = store.create_version("chapter", chapter)
    before = store.get_chapter(chapter)
    path = f"{PREFIX}/chapter/{chapter}/versions"
    response = client.post(f"{path}/99/restore") if restore else client.get(f"{path}/99")
    assert response.status_code == 404, response.text
    assert store.get_chapter(chapter) == before
    valid = client.get(f"{path}/{snapshot['version_number']}")
    assert valid.status_code == 200, valid.text
    assert valid.json()["payload"] == snapshot["payload"]


def test_repeated_reorder_item_uses_each_expected_version(editor):
    client, store = editor
    project = store.create_project("Book")
    part = store.create_part(project, "Part")
    response = _reorder(
        client,
        project,
        "parts",
        [
            {"id": part, "sort_order": 1, "version": 1},
            {"id": part, "sort_order": 2, "version": 2},
        ],
    )
    assert response.status_code == 204, response.text
    row = store.get_part(part)
    assert (row["sort_order"], row["version"]) == (2, 3)


def test_stale_duplicate_is_rejected_before_writing_in_an_outer_transaction(editor):
    _, store = editor
    project = store.create_project("Book")
    part = store.create_part(project, "Part")
    before = store.get_part(part)
    with store.db.transaction():
        with pytest.raises(ConflictError):
            store.reorder_items(
                "part",
                [
                    {"id": part, "sort_order": 1, "version": 1},
                    {"id": part, "sort_order": 2, "version": 1},
                ],
                project_id=project,
            )
    assert store.get_part(part) == before


def test_target_disappearing_during_a_legacy_reorder_rolls_back_the_batch(editor):
    client, store = editor
    project = store.create_project("Book")
    first = store.create_part(project, "First")
    second = store.create_part(project, "Second")
    before = store.get_project_structure(project)
    # A native trigger removes the second target between validation and its update.
    with store.db.transaction() as conn:
        if store.db.backend_type.value == "sqlite":
            conn.execute("""
                CREATE TRIGGER remove_second_part AFTER UPDATE OF sort_order ON manuscript_parts
                WHEN NEW.title = 'First' BEGIN
                    DELETE FROM manuscript_parts WHERE title = 'Second' AND project_id = NEW.project_id;
                END
            """)
        else:
            conn.execute("""
                CREATE FUNCTION remove_second_part() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    DELETE FROM manuscript_parts WHERE title = 'Second' AND project_id = NEW.project_id;
                    RETURN NEW;
                END $$
            """)
            conn.execute("""
                CREATE TRIGGER remove_second_part AFTER UPDATE OF sort_order ON manuscript_parts
                FOR EACH ROW WHEN (NEW.title = 'First') EXECUTE FUNCTION remove_second_part()
            """)
    response = _reorder(
        client,
        project,
        "parts",
        [
            {"id": first, "sort_order": 3},
            {"id": second, "sort_order": 4},
        ],
    )
    assert response.status_code == 404, response.text
    assert store.get_project_structure(project) == before


@pytest.mark.parametrize("destination", ["missing", "deleted", "other_project"])
def test_rejected_chapter_destination_preserves_the_batch(editor, destination):
    client, store = editor
    project = store.create_project("Book")
    original = store.create_part(project, "Part")
    first = store.create_chapter(project, "First", part_id=original)
    second = store.create_chapter(project, "Second", part_id=original)
    target = "absent"
    if destination == "deleted":
        target = store.create_part(project, "Deleted")
        store.soft_delete_part(target, expected_version=1)
    elif destination == "other_project":
        target = store.create_part(store.create_project("Second book"), "Foreign")
    before = store.get_project_structure(project)
    response = _reorder(
        client,
        project,
        "chapters",
        [
            {"id": first, "sort_order": 5, "new_parent_id": None, "version": 1},
            {"id": second, "sort_order": 6, "new_parent_id": target, "version": 1},
        ],
    )
    assert response.status_code == (409 if destination == "other_project" else 404), response.text
    assert store.get_project_structure(project) == before


def test_reorder_and_explicit_analysis_invalidation_agree(editor):
    client, store = editor
    project = store.create_project("Book")
    part = store.create_part(project, "First part")
    overview = store.create_analysis(project, "project", project, "consistency", {})
    outline = store.create_analysis(project, "part", part, "structure", {})
    result = _reorder(client, project, "parts", [{"id": part, "sort_order": 3, "version": 1}])
    assert result.status_code == 204, result.text
    path = f"{PREFIX}/projects/{project}/analyses"
    available = client.get(path)
    assert available.status_code == 200, available.text
    assert [entry["id"] for entry in available.json()["analyses"]] == [outline]
    assert store.mark_analyses_stale("part", part) == 1
    assert store.mark_analyses_stale("part", part) == 0
    assert client.get(path).json()["analyses"] == []
    filtered = client.get(path, params={"include_stale": True, "scope_type": "project"})
    assert filtered.status_code == 200, filtered.text
    assert [(entry["id"], entry["stale"]) for entry in filtered.json()["analyses"]] == [(overview, True)]
