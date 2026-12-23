import json
import os
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints.audio.audiobooks import router as audiobooks_router
from tldw_Server_API.app.api.v1.endpoints.outputs import router as outputs_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.services.output_cleanup import purge_candidates

pytestmark = pytest.mark.integration


def _post_subtitles(client, payload):
    return client.post("/api/v1/audiobooks/subtitles", json=payload)


@pytest.fixture()
def client_user_only(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "false")
    existing_enable = (os.getenv("ROUTES_ENABLE") or "").strip()
    enable_parts = [p for p in existing_enable.replace(" ", ",").split(",") if p]
    if "audiobooks" not in [p.lower() for p in enable_parts]:
        enable_parts.append("audiobooks")
    monkeypatch.setenv("ROUTES_ENABLE", ",".join(enable_parts))

    fastapi_app = FastAPI()
    fastapi_app.include_router(audiobooks_router, prefix="/api/v1")
    fastapi_app.include_router(outputs_router, prefix="/api/v1")

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    fastapi_app.dependency_overrides[get_request_user] = override_user
    with TestClient(fastapi_app) as client:
        yield client
    fastapi_app.dependency_overrides.clear()


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def subtitle_db(client_user_only, request):
    """Exercise both supported Collections backends through the HTTP routes."""
    if request.param == "sqlite":
        with CollectionsDatabase(1) as db:
            yield db
        return
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        db = CollectionsDatabase.from_backend(user_id="1", backend=backend)
        client_user_only.app.dependency_overrides[get_collections_db_for_user] = lambda: db
        yield db
    finally:
        backend.get_pool().close_all()


def _project(db, ref):
    return db.create_audiobook_project(project_id=ref, title=ref, source_ref=None, status="ready", settings_json=None)


def _render(client, **options):
    response = _post_subtitles(client, {
        "format": "srt",
        "mode": "sentence",
        "variant": "wide",
        "persist": True,
        "alignment": {
            "engine": "kokoro",
            "sample_rate": 24000,
            "words": [{"word": "Reused.", "start_ms": 0, "end_ms": 300}],
        },
        **options,
    })
    assert response.status_code == 200, response.text
    return response


def test_shared_render_retains_distinct_project_and_chapter_links(client_user_only, subtitle_db):
    client = client_user_only
    db = subtitle_db
    first = _project(db, "book-one")
    second = _project(db, "book-two")
    initial = _render(client, project_id="book-one", chapter_id="intro", metadata={"speaker": "a"})
    assert initial.headers["X-Subtitle-Cache-Hit"] == "0"
    output_id = int(initial.headers["X-Subtitle-Output-Id"])
    url = initial.headers["X-Subtitle-Download-Url"]
    second_ids = {}
    for chapter, speaker in [("intro", "b"), ("outro", "c"), ("intro", "updated")]:
        cached = _render(client, project_id="book-two", chapter_id=chapter, metadata={"speaker": speaker})
        assert cached.headers["X-Subtitle-Cache-Hit"] == "1"
        assert cached.headers["X-Subtitle-Cache-Key"] == initial.headers["X-Subtitle-Cache-Key"]
        new_id = int(cached.headers["X-Subtitle-Output-Id"])
        assert new_id != output_id
        assert second_ids.setdefault(chapter, new_id) == new_id
        assert cached.headers["X-Subtitle-Download-Url"] == f"/api/v1/outputs/{new_id}/download"
        assert client.get(cached.headers["X-Subtitle-Download-Url"]).content == initial.content

    assert client.get(url).content == initial.content
    assert len(set(second_ids.values())) == 2
    assert db.get_audiobook_output_usage() == 3 * len(initial.content)
    assert json.loads(db.get_output_artifact(output_id).metadata_json)["project_id"] == "book-one"
    for project, expected in [(first, [("intro", "a")]), (second, [("intro", "updated"), ("outro", "c")])]:
        links = db.list_audiobook_artifacts(project_id=project.id)
        metas = [json.loads(link.metadata_json) for link in links]
        assert [(meta["chapter_id"], meta["speaker"]) for meta in metas] == expected
        assert all(meta["project_id"] == project.project_id for meta in metas)
        assert [json.loads(db.get_output_artifact(link.output_id).metadata_json) for link in links] == metas
        artifacts = client.get(f"/api/v1/audiobooks/projects/{project.project_id}/artifacts").json()["artifacts"]
        assert [(a["chapter_id"], a["output_id"], a["download_url"]) for a in artifacts] == [
            (chapter, link.output_id, f"/api/v1/outputs/{link.output_id}/download")
            for (chapter, _), link in zip(expected, links, strict=True)
        ]


def test_reused_subtitle_honors_changed_ttl_and_survives_purge_of_another_link(client_user_only, subtitle_db):
    now = datetime.now(timezone.utc)
    db = subtitle_db
    _project(db, "book-short")
    _project(db, "book-long")
    initial = _render(client_user_only, project_id="book-short", cache_ttl_hours=12)
    second = _render(client_user_only, project_id="book-long", cache_ttl_hours=12)
    short = _render(client_user_only, project_id="book-short", cache_ttl_hours=1)
    assert initial.headers["X-Subtitle-Output-Id"] == short.headers["X-Subtitle-Output-Id"]
    soon = (now + timedelta(hours=2)).isoformat()
    due = db.list_due_output_paths(now_iso=soon)
    assert set(due) == {int(short.headers["X-Subtitle-Output-Id"])}
    assert purge_candidates(
        db, due, now_iso=soon, grace_days=30, include_retention=True, delete_files=True,
    ) == (1, 1)
    assert client_user_only.get(second.headers["X-Subtitle-Download-Url"]).content == second.content
    assert db.get_audiobook_output_usage() == len(second.content)


def test_retry_renews_subtitle_lifetime_without_another_output(client_user_only, subtitle_db):
    now = datetime.now(timezone.utc)
    db = subtitle_db
    first = _render(client_user_only, cache_ttl_hours=1)
    again = _render(client_user_only, cache_ttl_hours=12)
    output_id = int(first.headers["X-Subtitle-Output-Id"])
    assert again.headers["X-Subtitle-Output-Id"] == str(output_id)
    assert output_id not in db.list_due_output_paths(now_iso=(now + timedelta(hours=2)).isoformat())
    assert output_id in db.list_due_output_paths(now_iso=(now + timedelta(hours=13)).isoformat())


def test_cached_alignment_uses_explicit_coordinates_and_preserves_original_links(client_user_only, subtitle_db):
    db = subtitle_db
    old = _project(db, "original")
    new = _project(db, "new")
    payload = {
        "engine": "kokoro", "sample_rate": 24000,
        "words": [{"word": "Moved.", "start_ms": 0, "end_ms": 300}],
    }
    path = DatabasePaths.get_user_outputs_dir(1) / "source.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    source = db.create_output_artifact(
        type_="audiobook_alignment", title="test-alignment", format_="json", storage_path=path.name,
        metadata_json=json.dumps({"project_id": old.project_id, "chapter_id": "origin", "chapter_index": 3}),
    )
    _render(client_user_only, alignment=None, alignment_output_id=source.id)
    for item in (0, 1, 1):
        _render(
            client_user_only, alignment=None, alignment_output_id=source.id, project_id=new.project_id,
            chapter_id="here", chapter_index=0, item_index=item, metadata={"project_id": "unrelated"},
        )
    assert len(db.list_audiobook_artifacts(project_id=old.id)) == 1
    metas = [json.loads(r.metadata_json) for r in db.list_audiobook_artifacts(project_id=new.id)]
    assert [(m["chapter_id"], m["chapter_index"], m["item_index"]) for m in metas] == [
        ("here", 0, 0), ("here", 0, 1),
    ]


def test_cache_hit_links_a_destination_that_now_exists(client_user_only, subtitle_db):
    client = client_user_only
    first = _render(client, project_id="late-project", chapter_index=0)
    project = _project(subtitle_db, "late-project")
    for _ in range(2):
        _render(client, project_id="late-project", chapter_index=0)
    links = subtitle_db.list_audiobook_artifacts(project_id=project.id)
    assert [link.output_id for link in links] == [int(first.headers["X-Subtitle-Output-Id"])]
    assert subtitle_db.get_audiobook_output_usage() == len(first.content)


def test_subtitle_cache_is_owner_scoped_on_a_shared_store(client_user_only, subtitle_db):
    client = client_user_only
    first = _render(client, project_id="book")
    other = CollectionsDatabase.from_backend(user_id="2", backend=subtitle_db.backend)
    client.app.dependency_overrides[get_collections_db_for_user] = lambda: other
    client.app.dependency_overrides[get_request_user] = lambda: User(id=2, username="reader", is_active=True)
    second = _render(client, project_id="book")
    assert second.headers["X-Subtitle-Cache-Hit"] == "0"
    assert second.headers["X-Subtitle-Output-Id"] != first.headers["X-Subtitle-Output-Id"]
    assert client.get(first.headers["X-Subtitle-Download-Url"]).status_code == 404
    assert client.get(second.headers["X-Subtitle-Download-Url"]).content == second.content
    assert other.get_audiobook_output_usage() == len(second.content)


def test_export_subtitles_srt_sentence_mode(client_user_only):
    payload = {
        "format": "srt",
        "mode": "sentence",
        "variant": "wide",
        "alignment": {
            "engine": "kokoro",
            "sample_rate": 24000,
            "words": [
                {"word": "Hello", "start_ms": 0, "end_ms": 400},
                {"word": "world.", "start_ms": 450, "end_ms": 900},
            ],
        },
    }
    resp = _post_subtitles(client_user_only, payload)
    assert resp.status_code == 200
    text = resp.text
    assert "Hello world." in text
    assert "00:00:00,000 --> 00:00:00,900" in text


def test_export_subtitles_from_alignment_output_cached(client_user_only):
    user_id = 1
    alignment_payload = {
        "engine": "kokoro",
        "sample_rate": 24000,
        "words": [
            {"word": "Hello", "start_ms": 0, "end_ms": 400},
            {"word": "world.", "start_ms": 450, "end_ms": 900},
        ],
    }
    outputs_dir = DatabasePaths.get_user_outputs_dir(user_id)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    alignment_filename = "alignment_test.json"
    (outputs_dir / alignment_filename).write_text(json.dumps(alignment_payload), encoding="utf-8")

    cdb = CollectionsDatabase(user_id)
    align_meta = {"project_id": "abk_test_sub", "chapter_id": "ch_001", "chapter_index": 0}
    alignment_row = cdb.create_output_artifact(
        type_="audiobook_alignment",
        title="alignment_test",
        format_="json",
        storage_path=alignment_filename,
        metadata_json=json.dumps(align_meta),
    )

    payload = {
        "format": "srt",
        "mode": "sentence",
        "variant": "wide",
        "alignment_output_id": alignment_row.id,
        "persist": True,
    }
    resp = _post_subtitles(client_user_only, payload)
    assert resp.status_code == 200
    output_id = resp.headers.get("X-Subtitle-Output-Id")
    assert output_id
    first_id = int(output_id)
    row = cdb.get_output_artifact(first_id)
    assert row.type == "audiobook_subtitle"

    resp2 = _post_subtitles(client_user_only, payload)
    assert resp2.status_code == 200
    assert resp2.headers.get("X-Subtitle-Output-Id") == str(first_id)


def test_persisted_subtitle_obeys_live_audiobook_quota(client_user_only, monkeypatch):
    monkeypatch.setenv("AUDIOBOOK_ARTIFACT_QUOTA_MB", "0.000001")
    payload = {
        "format": "srt", "persist": True, "mode": "sentence", "variant": "wide",
        "alignment": {"engine": "kokoro", "sample_rate": 24000,
                      "words": [{"word": "Hi", "start_ms": 0, "end_ms": 180}]},
    }
    response = _post_subtitles(client_user_only, payload)
    assert response.status_code == 413
    db = CollectionsDatabase(1)
    assert db.list_output_artifacts_by_types(types=["audiobook_subtitle"])[1] == 0
    assert not list(DatabasePaths.get_user_outputs_dir(1).glob("subtitle_*.srt"))
