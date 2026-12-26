"""Endpoints that catch database errors themselves still answer 503 when no PostgreSQL connection was available.

Each request runs twice through the handlers the real app registers: once without a connection, and once with another
database error, which must keep the endpoint's own status and detail (TASK-18006).
"""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app import main as app_main
from tldw_Server_API.app.api.v1.API_Deps import DB_Deps, auth_deps
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints import (
    character_chat_sessions,
    character_messages,
    chunking_templates,
    data_tables,
    media,
    notes,
    notes_graph,
    outputs,
    reading,
    reading_highlights,
    sync,
    watchlists,
    workspace_study_outputs,
)
from tldw_Server_API.app.api.v1.endpoints.audio import audio_studio, audiobooks
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_auth, evaluations_unified
from tldw_Server_API.app.api.v1.endpoints.media import document_figures, document_outline
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    ConnectionUnavailableError,
    DatabaseConfig,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import wrapper_type
from tldw_Server_API.app.core.DB_Management.media_db.repositories.chunking_templates import ChunkingTemplateStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit

DRIVER_TEXT = "couldn't get a connection after 2.00 sec host=db.internal"
UNAVAILABLE = (503, {"detail": "database_unavailable"})
MEDIA = "/api/v1/media"
STUDIO = "/api/v1/audio-studio/projects"
ANNOTATION = {"location": "1", "text": "t", "color": "yellow"}


@pytest.fixture(params=[ConnectionUnavailableError, DatabaseError], ids=["no-connection", "other-error"])
def error(request):
    return request.param(DRIVER_TEXT)


def _assert_answer(response, error, detail, status=500):
    """No connection answers 503; any other database error keeps the endpoint's own answer."""
    expected = UNAVAILABLE if isinstance(error, ConnectionUnavailableError) else (status, {"detail": detail})
    assert (response.status_code, response.json()) == expected
    assert DRIVER_TEXT not in response.text


def _raiser(error):
    def fail(*_args, **_kwargs):
        raise error

    return fail


class _DeadPool:
    """A pool whose every checkout fails with the given error."""

    def __init__(self, error):
        self._fail = _raiser(error)

    def __getattr__(self, _name):
        return self._fail


def _dead_backend(error):
    pytest.importorskip("psycopg")
    backend = PostgreSQLBackend(
        DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string="postgresql://nobody@127.0.0.1:1/none")
    )
    backend._pool = _DeadPool(error)
    return backend


@pytest.fixture(scope="module")
def routed_app():
    """Registering these routers takes seconds, so the tests share one app."""
    app = FastAPI(exception_handlers=dict(app_main.app.exception_handlers))
    app.include_router(chunking_templates.router, prefix="/api/v1")
    app.include_router(notes_graph.router, prefix="/api/v1/notes")
    for module in (audio_studio, audiobooks, data_tables, evaluations_unified, outputs, reading, reading_highlights):
        app.include_router(module.router, prefix="/api/v1")
    app.include_router(watchlists.router, prefix="/api/v1")
    app.include_router(sync.router, prefix="/api/v1/sync")
    app.include_router(workspace_study_outputs.router, prefix="/api/v1/workspaces")
    app.include_router(media.router, prefix=MEDIA)
    return app


@pytest.fixture
def app(routed_app, monkeypatch):
    app = routed_app
    monkeypatch.setattr(app, "dependency_overrides", {})
    app.dependency_overrides[get_request_user] = lambda: User(
        id=1, username="owner", is_active=True, is_admin=True, roles=["admin"], permissions=["*"]
    )
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], permissions=["*"], is_admin=True
    )
    return app


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def collections(app, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    with CollectionsDatabase(1) as db:
        app.dependency_overrides[get_collections_db_for_user] = lambda: db
        yield db


# --- Media DB: a real store on a pool that has no connection ---------------------------------------------------------

_MEDIA_LOOKUP = "Database error while fetching media item"
TEMPLATES = "/api/v1/chunking/templates"
MEDIA_REQUESTS = [
    ("GET", MEDIA, None, "Failed to list media"),
    ("GET", f"{MEDIA}/trash", None, "Failed to list trashed media"),
    ("POST", f"{MEDIA}/trash/empty", None, "Failed to empty media trash"),
    ("GET", f"{MEDIA}/metadata-search?field=title&value=x", None, "Error performing metadata search"),
    ("GET", f"{MEDIA}/by-identifier?doi=10.1000/xyz123", None, "Error in identifier lookup"),
    ("PATCH", f"{MEDIA}/1/keywords", {"keywords": ["a"]}, "Failed to update keywords"),
    ("POST", f"{MEDIA}/1/versions/rollback", {"version_number": 1}, "Internal server error during rollback"),
    ("PATCH", f"{MEDIA}/1/metadata", {"safe_metadata": {"a": "b"}}, "Failed to update metadata"),
    ("PUT", f"{MEDIA}/1/versions/1/metadata", {"safe_metadata": {"a": "b"}}, "Failed to update version metadata"),
    (
        "POST",
        f"{MEDIA}/1/versions/advanced",
        {"content": "c", "prompt": "p", "analysis_content": "a", "safe_metadata": {"a": "b"}},
        "Failed to upsert version",
    ),
    ("GET", f"{MEDIA}/1/navigation", None, _MEDIA_LOOKUP),
    ("GET", f"{MEDIA}/1/navigation/n/content", None, _MEDIA_LOOKUP),
    ("GET", f"{MEDIA}/1/figures", None, _MEDIA_LOOKUP),
    ("GET", f"{MEDIA}/1/outline", None, _MEDIA_LOOKUP),
    ("POST", f"{MEDIA}/1/insights", {}, _MEDIA_LOOKUP),
    ("GET", f"{MEDIA}/1/references", None, _MEDIA_LOOKUP),
    ("GET", f"{MEDIA}/debug/schema", None, "Internal error while reading media schema."),
    ("GET", f"{MEDIA}/annotations", None, "Failed to fetch annotations"),
    ("PUT", f"{MEDIA}/1/annotations/a", {"text": "z"}, "Failed to fetch annotation"),
    ("DELETE", f"{MEDIA}/1/annotations/a", None, "Failed to delete annotation"),
    ("POST", f"{MEDIA}/progress/batch", {"media_ids": [1]}, "Failed to fetch batch reading progress"),
    (
        "POST",
        "/api/v1/data-tables/generate",
        {"name": "n", "prompt": "p", "sources": [{"source_type": "rag_query", "source_id": "q", "title": "t"}]},
        "Failed to submit data table job",
    ),
    ("GET", TEMPLATES, None, "Failed to list chunking templates"),
    ("GET", f"{TEMPLATES}/t", None, "Failed to get chunking template"),
    ("POST", f"{TEMPLATES}/apply", {"template_name": "t", "text": "x"}, "Failed to get chunking template"),
    ("POST", f"{TEMPLATES}/match", None, "Failed to match chunking templates"),
    (
        "PUT",
        f"{TEMPLATES}/t",
        {"description": "d"},
        {"success": False, "error": "Failed to update template", "error_code": "SERVER_ERROR"},
    ),
    (
        "DELETE",
        f"{TEMPLATES}/t",
        None,
        {"success": False, "error": "Failed to delete template", "error_code": "SERVER_ERROR"},
    ),
]


def _use_media_db(app, tmp_path, error=None):
    db = create_media_database("1", db_path=str(tmp_path / "media.db"))
    if error is not None:
        db.close_connection()
        db.backend, db.backend_type = _dead_backend(error), BackendType.POSTGRESQL
    app.dependency_overrides[DB_Deps.get_media_db_for_user] = lambda: db
    app.dependency_overrides[DB_Deps.try_get_media_db_for_user] = lambda: db
    return db


@pytest.mark.parametrize(("method", "url", "body", "detail"), MEDIA_REQUESTS)
def test_media_request(app, client, tmp_path, error, method, url, body, detail):
    _use_media_db(app, tmp_path, error)

    _assert_answer(client.request(method, url, json=body), error, detail)


def test_media_search_in_a_collection(app, client, tmp_path, monkeypatch, error):
    """The collection lives in another store, whose error is not the Media DB's own type."""
    _use_media_db(app, tmp_path)
    monkeypatch.setattr(CollectionsDatabase, "for_user", _raiser(error))

    response = client.post(f"{MEDIA}/search", json={"query": "x", "collection_id": 1})

    _assert_answer(response, error, "An unexpected internal server error occurred.")


@pytest.mark.parametrize("route", ["create", "learn"])
def test_chunking_template_save(app, client, tmp_path, monkeypatch, error, route):
    _use_media_db(app, tmp_path)
    monkeypatch.setattr(ChunkingTemplateStore, "create", _raiser(wrapper_type(error)(DRIVER_TEXT)))
    template = {"chunking": {"method": "words", "config": {}}}
    body = {"name": "t", "template": template}
    if route == "learn":
        body = {"name": "t", "example_text": "One. Two.", "save": True}

    response = client.post(TEMPLATES if route == "create" else f"{TEMPLATES}/learn", json=body)

    detail = "Failed to learn chunking template"
    if route == "create":
        detail = {"success": False, "error": "Failed to create template", "error_code": "SERVER_ERROR"}
    _assert_answer(response, error, detail)


@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("GET", f"{MEDIA}/1/annotations"),
        ("GET", f"{MEDIA}/1/progress"),
        ("DELETE", f"{MEDIA}/1/progress"),
        ("POST", f"{MEDIA}/1/reprocess"),
    ],
)
def test_media_lookup_that_no_endpoint_catches(app, client, tmp_path, method, url):
    """The lookup wraps the outage in the store's own error, which must stay recognisable to the app's handler."""
    _use_media_db(app, tmp_path, ConnectionUnavailableError(DRIVER_TEXT))

    response = client.request(method, url, json={} if method == "POST" else None)

    assert (response.status_code, response.json()) == UNAVAILABLE


@pytest.mark.parametrize(
    ("method", "path", "body", "repo_method", "detail"),
    [
        ("GET", "annotations", None, "list_annotations", "Failed to fetch annotations"),
        ("POST", "annotations", ANNOTATION, "create_annotation", "Failed to create annotation"),
        ("PUT", "annotations/a", {"text": "z"}, "update_annotation", "Failed to update annotation"),
        ("POST", "annotations/sync", {"annotations": [ANNOTATION]}, "sync_annotations", "Failed to sync annotations"),
        ("GET", "progress", None, "get_reading_progress", "Failed to fetch reading progress"),
        (
            "PUT",
            "progress",
            {"current_page": 1, "total_pages": 2},
            "upsert_reading_progress",
            "Failed to update reading progress",
        ),
        ("DELETE", "progress", None, "delete_reading_progress", "Failed to delete reading progress"),
    ],
)
def test_document_request_that_loses_the_connection_after_the_media_lookup(
    app, client, tmp_path, monkeypatch, error, method, path, body, repo_method, detail
):
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_workspace_repository import (
        DocumentWorkspaceRepository,
    )

    db = _use_media_db(app, tmp_path)
    media_id, _, _ = db.add_media_with_keywords(title="Doc", media_type="document", content="text", keywords=[])
    monkeypatch.setattr(DocumentWorkspaceRepository, "get_annotation", lambda *_a, **_k: {"id": "a"})
    monkeypatch.setattr(DocumentWorkspaceRepository, repo_method, _raiser(error))

    _assert_answer(client.request(method, f"{MEDIA}/{media_id}/{path}", json=body), error, detail)


@pytest.mark.integration
@pytest.mark.postgres
def test_media_requests_that_lose_the_connection_at_any_checkout(app, client, monkeypatch, pg_database_config):
    """Fail each pool checkout of a request in turn: it answers 503, or succeeds where the read was optional."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = create_media_database("1", db_path=":memory:", backend=backend)
    app.dependency_overrides[DB_Deps.get_media_db_for_user] = lambda: db
    app.dependency_overrides[DB_Deps.try_get_media_db_for_user] = lambda: db
    for module in (document_figures, document_outline):
        monkeypatch.setattr(module, "_check_pymupdf_available", lambda: True)
    pool = backend.get_pool()
    checkout, state = pool.get_connection, {"count": 0, "fail_from": None}

    def get_connection(**kwargs):
        state["count"] += 1
        if state["fail_from"] and state["count"] >= state["fail_from"]:
            raise ConnectionUnavailableError(DRIVER_TEXT)
        return checkout(**kwargs)

    monkeypatch.setattr(pool, "get_connection", get_connection)

    def send(method, path, body, fail_from, number):
        state["fail_from"] = None
        media_id, _, _ = db.add_media_with_keywords(
            title="Doc", media_type="document", content=f"{method} {path} {number}", keywords=[], url=None
        )
        db.create_document_version(media_id=media_id, content="v2", prompt="p", analysis_content="a")
        if path == "trash/empty":
            db.mark_as_trash(media_id)
        db.close_connection()
        state.update(count=0, fail_from=fail_from)
        response = client.request(method, f"{MEDIA}/{path.format(id=media_id)}", json=body)
        state["fail_from"] = None
        return response, state["count"]

    metadata = {"safe_metadata": {"a": "b"}}
    version = {"content": "c", "prompt": "p", "analysis_content": "a"}
    try:
        for method, path, body in (
            ("POST", "trash/empty", None),
            ("PATCH", "{id}/keywords", {"keywords": ["a"]}),
            ("POST", "{id}/versions", version),
            ("DELETE", "{id}/versions/1", None),
            ("PATCH", "{id}/metadata", metadata),
            ("PUT", "{id}/versions/1/metadata", metadata),
            ("POST", "{id}/versions/advanced", {**version, **metadata}),
            ("GET", "{id}/figures", None),
            ("GET", "{id}/outline", None),
            ("POST", "{id}/annotations", ANNOTATION),
            ("PUT", "{id}/progress", {"current_page": 1, "total_pages": 2}),
        ):
            normal, checkouts = send(method, path, body, None, 0)
            assert normal.is_success, (path, normal.text)
            for number in range(1, checkouts + 1):
                response, _ = send(method, path, body, number, number)
                if number == 1 or not response.is_success:
                    assert (response.status_code, response.json()) == UNAVAILABLE, (method, path, number)
    finally:
        pool.close_all()


# --- Collections DB: real rows, then one store call loses its connection ----------------------------------------------


def _studio_project(client):
    response = client.post(STUDIO, json={"title": "Narration", "workflow": "narration"})
    assert response.status_code == 200, response.text
    return response.json()


STUDIO_JOB = {"target_resource_kind": "render", "target_resource_id": "r1", "idempotency_key": "key-1234567890123456"}
STUDIO_REQUESTS = [
    ("PATCH", "", {"title": "New"}, "mutate_audio_studio_project", "audio_studio_project_update_failed"),
    ("DELETE", "", {}, "archive_audio_studio_project", "audio_studio_project_archive_failed"),
    (
        "PUT",
        "/sections/s1",
        {"title": "S", "body_text": "Hi", "order_index": 0},
        "upsert_audio_studio_section",
        "audio_studio_section_upsert_failed",
    ),
    (
        "PUT",
        "/tracks/t1",
        {"name": "T", "kind": "speech", "order_index": 0},
        "upsert_audio_studio_track",
        "audio_studio_track_upsert_failed",
    ),
    (
        "PUT",
        "/clips/c1",
        {"track_id": "t1", "clip_type": "speech", "start_ms": 0, "duration_ms": 10},
        "upsert_audio_studio_clip",
        "audio_studio_clip_upsert_failed",
    ),
]


def test_audio_studio_project_create(client, collections, monkeypatch, error):
    monkeypatch.setattr(collections, "create_audio_studio_project", _raiser(error))

    response = client.post(STUDIO, json={"title": "Narration", "workflow": "narration"})

    _assert_answer(response, error, "audio_studio_project_create_failed")


@pytest.mark.parametrize(("method", "path", "body", "store_method", "detail"), STUDIO_REQUESTS)
def test_audio_studio_edit(client, collections, monkeypatch, error, method, path, body, store_method, detail):
    project = _studio_project(client)
    monkeypatch.setattr(collections, store_method, _raiser(error))

    response = client.request(
        method,
        f"{STUDIO}/{project['project_id']}{path}",
        json={"base_revision_id": project["current_revision_id"], **body},
    )

    _assert_answer(response, error, detail)


@pytest.mark.parametrize(
    ("path", "body", "step", "detail"),
    [
        (
            "generations",
            {"kind": "speech", "provider": "tts", "target_resource_kind": "section", "target_resource_id": "s1"},
            "enqueue_audio_studio_generation_job",
            "audio_studio_generation_create_failed",
        ),
        ("renders", {"render_type": "preview_mix"}, "build_render_plan", "audio_studio_render_create_failed"),
        (
            "exports",
            {"export_type": "project_zip", "target_resource_kind": "export"},
            "create_audio_studio_export_manifest",
            "audio_studio_export_create_failed",
        ),
    ],
)
def test_audio_studio_job(client, collections, monkeypatch, error, path, body, step, detail):
    project = _studio_project(client)
    section = client.put(
        f"{STUDIO}/{project['project_id']}/sections/s1",
        json={"base_revision_id": project["current_revision_id"], "title": "S", "body_text": "Hi", "order_index": 0},
    ).json()
    revision = section["current_revision_id"] if path == "generations" else project["current_revision_id"]
    monkeypatch.setattr(audio_studio, step, _raiser(error))

    response = client.post(
        f"{STUDIO}/{project['project_id']}/{path}",
        json={**STUDIO_JOB, "target_revision_id": revision, "options": {}, **body},
    )

    _assert_answer(response, error, detail)


VOICE_PROFILE = {"name": "Narrator", "default_voice": "af_heart", "default_speed": 1.0}


@pytest.mark.parametrize(
    ("method", "path", "body", "store_method", "detail"),
    [
        ("GET", "projects", None, "list_audiobook_projects", "audiobook_project_list_failed"),
        ("GET", "projects/book", None, "get_audiobook_project_by_project_id", "audiobook_project_fetch_failed"),
        ("GET", "projects/book/chapters", None, "list_audiobook_chapters", "audiobook_chapters_list_failed"),
        ("GET", "projects/book/artifacts", None, "list_audiobook_artifacts", "audiobook_artifacts_list_failed"),
        ("POST", "voices/profiles", VOICE_PROFILE, "create_voice_profile", "voice_profile_create_failed"),
        ("GET", "voices/profiles", None, "list_voice_profiles", "voice_profile_list_failed"),
        ("DELETE", "voices/profiles/p1", None, "delete_voice_profile", "voice_profile_delete_failed"),
    ],
)
def test_audiobook_request(client, collections, monkeypatch, error, method, path, body, store_method, detail):
    collections.create_audiobook_project(
        project_id="book", title="Book", source_ref=None, status="ready", settings_json=None
    )
    monkeypatch.setattr(collections, store_method, _raiser(error))

    _assert_answer(client.request(method, f"/api/v1/audiobooks/{path}", json=body), error, detail)


SUBTITLES = {
    "format": "srt",
    "mode": "sentence",
    "variant": "wide",
    "persist": True,
    "alignment": {
        "engine": "kokoro",
        "sample_rate": 24000,
        "words": [{"word": "Reused.", "start_ms": 0, "end_ms": 300}],
    },
}


def test_subtitle_publication(client, collections, monkeypatch, error):
    monkeypatch.setattr(audiobooks, "publish_audiobook_output", _raiser(error))

    _assert_answer(client.post("/api/v1/audiobooks/subtitles", json=SUBTITLES), error, "subtitle_publication_failed")


def test_subtitle_cache_prune(client, collections, monkeypatch, error):
    assert client.post("/api/v1/audiobooks/subtitles", json=SUBTITLES).status_code == 200
    for path in audiobooks.DatabasePaths.get_user_outputs_dir(1).glob("*.srt"):
        path.unlink()
    monkeypatch.setattr(collections, "delete_output_artifact", _raiser(error))

    _assert_answer(client.post("/api/v1/audiobooks/subtitles", json=SUBTITLES), error, "subtitle_publication_failed")


def _reading_item(db):
    return db.upsert_content_item(
        origin="reading",
        url="https://example.org/notes",
        canonical_url="https://example.org/notes",
        domain="example.org",
        title="Field notes",
        summary="Some notes",
        content_hash=None,
        word_count=2,
        published_at=None,
        metadata={"text": "Some notes"},
    )


@pytest.mark.parametrize(
    ("method", "path", "body", "store_method", "detail"),
    [
        ("PATCH", "", {"title": "New"}, "update_content_item", "reading_update_failed"),
        ("POST", "/archive", {"format": "md"}, "create_output_artifact", "reading_archive_db_failed"),
        ("POST", "/highlight", {"quote": "Some"}, "create_highlight", "highlight_create_failed"),
    ],
)
def test_reading_request(client, collections, monkeypatch, error, method, path, body, store_method, detail):
    item = _reading_item(collections)
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda _cls, user_id: collections))
    monkeypatch.setattr(collections, store_method, _raiser(error))
    if path == "/highlight":
        body = {"item_id": item.id, **body}

    _assert_answer(client.request(method, f"/api/v1/reading/items/{item.id}{path}", json=body), error, detail)


# --- Outputs: the files and rows this request already made are still removed -----------------------------------------


def _fail_insert(db, monkeypatch, error, nth):
    """Let output inserts succeed until the ``nth`` one."""
    insert, calls = db.create_output_artifact, []

    def create(**kwargs):
        calls.append(kwargs["type_"])
        if len(calls) == nth:
            raise error
        return insert(**kwargs)

    monkeypatch.setattr(db, "create_output_artifact", create)


def _left_behind(db):
    files = [path.name for path in audiobooks.DatabasePaths.get_user_outputs_dir(1).rglob("*") if path.is_file()]
    return db.list_output_artifacts()[1], files


@pytest.mark.parametrize("nth", [1, 2], ids=["first-output", "variant"])
def test_output_create_removes_what_it_wrote(app, client, collections, tmp_path, monkeypatch, error, nth):
    _use_media_db(app, tmp_path)
    main = collections.create_output_template("Notes", "briefing_markdown", "md", "{{ note }}", None, False)
    mece = collections.create_output_template("MECE", "mece_markdown", "md", "{{ note }}", None, False)
    _fail_insert(collections, monkeypatch, error, nth)

    response = client.post(
        "/api/v1/outputs",
        json={
            "template_id": main.id,
            "title": "Daily",
            "data": {"note": "x"},
            "generate_mece": True,
            "mece_template_id": mece.id,
        },
    )

    _assert_answer(response, error, "db_insert_failed")
    assert _left_behind(collections) == (0, [])


def test_output_create_cleans_up_when_a_later_step_loses_the_connection(
    app, client, collections, tmp_path, monkeypatch, error
):
    _use_media_db(app, tmp_path)
    main = collections.create_output_template("Notes", "briefing_markdown", "md", "{{ note }}", None, False)
    monkeypatch.setattr(collections, "get_default_output_template_by_type", _raiser(error))

    response = client.post(
        "/api/v1/outputs",
        json={"template_id": main.id, "title": "Daily", "data": {"note": "x"}, "generate_mece": True},
    )

    _assert_answer(response, error, "output_create_failed")
    assert _left_behind(collections) == (0, [])


def test_output_create_cleans_up_when_the_media_ingest_loses_the_connection(app, client, collections, tmp_path, error):
    _use_media_db(app, tmp_path, error)
    main = collections.create_output_template("Notes", "briefing_markdown", "md", "{{ note }}", None, False)

    response = client.post(
        "/api/v1/outputs",
        json={"template_id": main.id, "title": "Daily", "data": {"note": "x"}, "ingest_to_media_db": True},
    )

    _assert_answer(response, error, "media_ingest_failed")
    assert _left_behind(collections) == (0, [])


@pytest.fixture
def run_id(app, collections, tmp_path):
    _use_media_db(app, tmp_path)
    db = WatchlistsDatabase.for_user(1)
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    source = db.create_source(
        name="Feed",
        url="https://example.org/rss.xml",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
    )
    job = db.create_job(
        name="Monitor",
        description=None,
        scope_json=json.dumps({"sources": [source.id]}),
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = db.create_run(job.id, status="finished")
    db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url="https://example.org/a",
        title="A",
        summary="S",
        published_at=None,
        tags=[],
        status="ingested",
    )
    return run.id


@pytest.mark.parametrize("nth", [1, 2], ids=["first-output", "variant"])
def test_watchlist_output_create_removes_what_it_wrote(client, collections, run_id, monkeypatch, error, nth):
    collections.create_output_template("MECE", "mece_markdown", "md", "{{ title }}", None, True)
    _fail_insert(collections, monkeypatch, error, nth)

    response = client.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "generate_mece": True})

    _assert_answer(response, error, "db_insert_failed")
    assert _left_behind(collections) == (0, [])


def test_watchlist_output_create_cleans_up_when_a_later_step_loses_the_connection(
    client, collections, run_id, monkeypatch, error
):
    monkeypatch.setattr(collections, "get_output_template_by_name", _raiser(error))

    response = client.post(
        "/api/v1/watchlists/outputs",
        json={"run_id": run_id, "generate_mece": True, "mece_template_name": "MECE"},
    )

    _assert_answer(response, error, "output_create_failed")
    assert _left_behind(collections) == (0, [])


def test_watchlist_request_for_another_user_whose_collections_cannot_open(client, run_id, monkeypatch, error):
    monkeypatch.setattr(CollectionsDatabase, "for_user", _raiser(error))

    response = client.get("/api/v1/watchlists/overview", params={"target_user_id": 2})

    _assert_answer(response, error, "collections_db_unavailable")


# --- Evaluations, Sync and Study outputs ------------------------------------------------------------------------------


@pytest.fixture
def failing_evaluations(app, monkeypatch, error):
    store = _DeadPool(error)
    service = SimpleNamespace(db=store, webhook_manager=store, normalize_definition=lambda *definition: definition)
    app.dependency_overrides[evaluations_auth.verify_api_key] = lambda: "user_1"
    app.dependency_overrides[evaluations_auth.get_eval_request_user] = lambda: User(
        id=1, username="o", is_active=True, is_admin=True, roles=["admin"], permissions=["*", "evals.manage"]
    )
    app.dependency_overrides[evaluations_auth.check_evaluation_rate_limit] = lambda: None
    monkeypatch.setattr(
        evaluations_unified._unified_evaluation_service,
        "get_unified_evaluation_service_for_user",
        lambda _user_id: service,
    )


@pytest.mark.usefixtures("failing_evaluations")
def test_abtest_delete(client, error):
    _assert_answer(client.delete("/api/v1/evaluations/embeddings/abtest/t1"), error, "Failed to delete A/B test")


@pytest.mark.usefixtures("failing_evaluations")
@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "",
            {
                "name": "e",
                "eval_type": "exact_match",
                "eval_spec": {"metrics": ["accuracy"]},
                "dataset": [{"input": "a", "expected": "b"}],
            },
        ),
        ("/datasets", {"name": "d", "samples": [{"input": "a", "expected": "b"}]}),
    ],
)
def test_keyed_evaluation_create(client, error, path, body):
    response = client.post(f"/api/v1/evaluations{path}", json=body, headers={"Idempotency-Key": "k" * 16})

    message = "Evaluation idempotency storage unavailable"
    detail = {"error": {"message": message, "type": "server_error", "param": None, "code": None}}
    _assert_answer(response, error, detail)


HOOK = "https://example.org/hook"


@pytest.mark.usefixtures("failing_evaluations")
@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "webhooks", {"url": HOOK, "events": ["evaluation.completed"], "secret": "s" * 32}),
        ("GET", "webhooks", None),
        ("DELETE", f"webhooks?url={HOOK}", None),
        ("POST", "webhooks/test", {"url": HOOK}),
    ],
)
def test_evaluation_webhook_request(client, error, method, path, body):
    response = client.request(method, f"/api/v1/evaluations/{path}", json=body)

    if isinstance(error, ConnectionUnavailableError):
        assert (response.status_code, response.json()) == UNAVAILABLE
    else:
        assert response.status_code == 500
        assert response.json()["detail"].startswith("Failed to ")
        assert DRIVER_TEXT not in response.text


@pytest.mark.parametrize("path", ["capabilities", "devices"])
def test_sync_request(app, client, error, path):
    app.dependency_overrides[sync.get_sync_v2_service] = lambda: _DeadPool(error)

    _assert_answer(
        client.get(f"/api/v1/sync/{path}"),
        error,
        {
            "error_code": "sync_internal_error",
            "message": "Internal server error while processing sync request.",
        },
    )


def test_study_outputs(app, client, tmp_path, error):
    """ChaChaNotes raises its own error from the failed checkout, so only the shared mapper recognises it."""
    db = CharactersRAGDB(str(tmp_path / "notes.db"), "1")
    db.close_connection()
    db._backend = _dead_backend(error)
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db

    _assert_answer(client.get("/api/v1/workspaces/w1/study-outputs"), error, "Study output storage failed")


@pytest.mark.parametrize("path", ["graph?center_note_id=n1", "n1/neighbors"])
def test_notes_graph(app, client, tmp_path, monkeypatch, error, path):
    app.dependency_overrides[get_chacha_db_for_user] = lambda: CharactersRAGDB(str(tmp_path / "notes.db"), "1")
    monkeypatch.setattr(notes_graph, "_generate_graph_off_loop", _raiser(error))

    _assert_answer(client.get(f"/api/v1/notes/{path}"), error, "Graph fetch failed")


def _generic_notes_error(error):
    with pytest.raises(HTTPException) as raised:
        notes.handle_db_errors(error, "note")
    return raised.value


@pytest.mark.parametrize(
    "to_http",
    [
        character_chat_sessions._chat_sync_http_error,
        character_messages._message_sync_http_error,
        notes._note_sync_http_error,
        notes._notes_attachment_http_error,
        notes_graph._link_error,
        _generic_notes_error,
    ],
)
def test_writes_recorded_through_sync(error, to_http):
    """The Sync store raises the backend error as it is; these handlers turn it into the response."""
    answer = to_http(error)

    if isinstance(error, ConnectionUnavailableError):
        assert (answer.status_code, {"detail": answer.detail}) == UNAVAILABLE
    else:
        assert answer.status_code == 500
        assert DRIVER_TEXT not in str(answer.detail)
