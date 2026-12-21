"""Speech history recording and its public read contract on the two native media backends."""

import asyncio
import json
from contextlib import ExitStack, contextmanager
from datetime import datetime
from types import SimpleNamespace

import pytest
from cachetools import LRUCache
from fastapi import Request

from tldw_Server_API.app.api.v1.endpoints.audio import audio_history, audio_jobs, audio_tts
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_tts_source_hash_structures import (
    ensure_postgres_tts_history,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.TTS import tts_jobs_worker as worker

pytestmark = pytest.mark.integration
HISTORY = "/api/v1/audio/history"
SPEECH = "/api/v1/audio/speech"
OWNERS = (91, 92)


@pytest.fixture(params=["sqlite", "postgres", "postgres-v20"])
def history_store(request, tmp_path, monkeypatch):
    # The API caches by JOBS_DB_URL (or "default"), while the worker reads
    # JOBS_DB_PATH. Never reuse an earlier test's manager for this store.
    monkeypatch.setattr(audio_jobs, "_job_manager_cache", LRUCache(maxsize=audio_jobs.MAX_CACHED_JOB_MANAGER_INSTANCES))
    # Colocate the two owners so every read/write exercises history's own owner predicate.
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    if request.param != "sqlite":
        config = request.getfixturevalue("pg_database_config")
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("pg_temp_db")["dsn"])
        location = ":memory:"
    else:
        location = str(tmp_path / "media.db")
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=location)
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    with ExitStack() as stack:
        if backend.backend_type == BackendType.SQLITE:
            stack.callback(reset_managed_sqlite_backends, backends=[backend])
        else:
            stack.callback(backend.get_pool().close_all)
            if request.param == "postgres-v20":
                # Real upgraded catalogs first created this table with the native v20 DDL.
                with backend.transaction() as conn:
                    ensure_postgres_tts_history(SimpleNamespace(backend=backend), conn)

        def open_media(client_id="history-reader", **_):
            return MediaDatabase(location, client_id=client_id, backend=backend)

        yield backend, open_media


STAMP = "2026-02-05T19:41:07.123456+00:00"


def _seed(media, owner, *, favorite=False, text="Historical speech"):
    sql = (
        "INSERT INTO tts_history (user_id, created_at, text, text_hash, text_length, favorite, status, artifact_deleted_at) "
        "VALUES (?, ?, ?, ?, ?, ?, 'success', ?)"
    )
    params = (str(owner), STAMP, text, "historical", len(text), favorite, STAMP)
    if media.backend_type == BackendType.POSTGRESQL:
        return int(media.execute_query(sql + " RETURNING id", params, commit=True).fetchone()["id"])
    return media.execute_query(sql, params, commit=True).lastrowid


@pytest.fixture
def history_api(history_store, test_client, auth_headers, monkeypatch, sample_audio_bytes):
    backend, open_media = history_store
    users = {i: User(id=i, username=f"reader{i}", is_active=True) for i in OWNERS}

    async def current_user(request: Request):
        return users[int(request.headers["X-Test-Speech-Account"])]

    async def native_media():
        handle = open_media()
        try:
            yield handle
        finally:
            handle.close_connection()

    class SpeechProvider:
        async def generate_speech(self, request, **kwargs):
            request._tts_metadata = {"duration_ms": 1000, "voice": "af_heart", "format": "wav"}
            yield sample_audio_bytes

    async def local_speech():
        return SpeechProvider()

    for flag in ("TTS_HISTORY_ENABLED", "TTS_HISTORY_STORE_TEXT", "TTS_HISTORY_STORE_FAILED"):
        monkeypatch.setattr(settings, flag, True, raising=False)
    monkeypatch.setattr(settings, "TTS_HISTORY_HASH_KEY", "local-history-fixture-key", raising=False)
    monkeypatch.setattr(
        worker,
        "CollectionsDatabase",
        SimpleNamespace(for_user=lambda user_id: CollectionsDatabase.from_backend(user_id, backend)),
    )
    monkeypatch.setattr(worker, "create_media_database", open_media)
    monkeypatch.setattr(worker, "get_tts_service_v2", local_speech)
    overrides = test_client.app.dependency_overrides
    monkeypatch.setitem(overrides, audio_tts.get_request_user, current_user)
    monkeypatch.setitem(overrides, audio_history.get_media_db_for_user, native_media)
    monkeypatch.setitem(overrides, audio_tts.try_get_media_db_for_user, native_media)
    monkeypatch.setitem(overrides, audio_tts.get_tts_service, local_speech)

    def headers(owner):
        return {**auth_headers, "X-Test-Speech-Account": str(owner)}

    return SimpleNamespace(
        client=test_client,
        headers=headers,
        open_media=open_media,
        audio=sample_audio_bytes,
    )


async def _complete_job(manager, job_id):
    stop = asyncio.Event()
    running = asyncio.create_task(worker.run_tts_jobs_worker(stop))
    try:
        async with asyncio.timeout(20):
            while True:
                job = await asyncio.to_thread(manager.get_job, job_id)
                if job is None:
                    pytest.fail(f"Submitted speech job {job_id} is missing from the worker store")
                if job["status"] in {"completed", "failed", "cancelled"}:
                    return job
                if running.done():
                    await running
                    pytest.fail("TTS worker stopped before completing the submitted job")
                await asyncio.sleep(0.03)
    finally:
        stop.set()
        await asyncio.wait_for(running, timeout=10)


@pytest.mark.parametrize("queued", [False, True], ids=["synchronous", "job"])
def test_speech_production_persists_history(history_api, queued):
    api = history_api
    owner, neighbor = reversed(OWNERS) if queued else OWNERS
    with closing_media(api.open_media()) as media:
        neighbor_id = _seed(media, neighbor, favorite=True, text="Other account's speech")
    text = "Read the local fixture aloud."
    payload = {"model": "kokoro", "voice": "af_heart", "input": text, "response_format": "wav", "stream": False}
    response = api.client.post(SPEECH + ("/jobs" if queued else ""), json=payload, headers=api.headers(owner))
    assert response.status_code == 200, response.text
    if queued:
        job_id = response.json()["job_id"]
        job = asyncio.run(_complete_job(JobManager(), job_id))
        assert job["status"] == "completed", (job["status"], job.get("last_error"))
        result = job["result"]
        assert (DatabasePaths.get_user_outputs_dir(owner) / result["storage_path"]).read_bytes() == api.audio
    else:
        job_id = None
        assert response.content == api.audio

    with closing_media(api.open_media()) as media:
        rows = media.list_tts_history(user_id=str(owner))
        assert len(rows) == 1
        row = media.get_tts_history_entry(user_id=str(owner), history_id=rows[0]["id"])
        assert (row["text"], row["text_length"], row["duration_ms"]) == (text, len(text), 1000)
        assert type(row["generation_time_ms"]) is int
        assert row["status"] == "success" and row["job_id"] == job_id
        if queued:
            assert row["output_id"] == result["output_id"]
            assert json.loads(row["artifact_ids"]) == [f"output:{result['output_id']}"]
    public = api.client.get(f"{HISTORY}/{row['id']}", headers=api.headers(owner))
    assert public.status_code == 200, public.text
    assert public.json()["favorite"] is False and public.json()["text"] == text
    path = f"{HISTORY}/{row['id']}"
    assert api.client.get(path, headers=api.headers(neighbor)).status_code == 404
    for favorite in (True, False):
        patched = api.client.patch(path, json={"favorite": favorite}, headers=api.headers(owner))
        assert patched.json() == {"id": row["id"], "favorite": favorite}
        page = api.client.get(HISTORY, params={"favorite": favorite, "include_total": True}, headers=api.headers(owner))
        assert page.json()["total"] == 1 and page.json()["items"][0]["id"] == row["id"]
    assert api.client.delete(path, headers=api.headers(owner)).status_code == 204
    assert api.client.get(path, headers=api.headers(owner)).status_code == 404
    remaining = api.client.get(f"{HISTORY}/{neighbor_id}", headers=api.headers(neighbor))
    assert remaining.status_code == 200 and remaining.json()["favorite"] is True


@contextmanager
def closing_media(media):
    try:
        yield media
    finally:
        media.close_connection()


@pytest.fixture
def historical_rows(history_api):
    with closing_media(history_api.open_media()) as media:
        first, second = OWNERS
        one = _seed(media, first)
        two = _seed(media, first, favorite=True, text="Another first-account row")
        other = _seed(media, second, favorite=True, text="Second account only")
    return one, two, other


def test_list_filters_both_owners_and_pages_tied_timestamps(history_api, historical_rows):
    api = history_api
    one, two, other = historical_rows
    first, second = OWNERS
    for owner, flag, expected in (
        (first, False, [one]),
        (first, True, [two]),
        (second, True, [other]),
        (second, False, []),
    ):
        response = api.client.get(HISTORY, params={"include_total": True, "favorite": flag}, headers=api.headers(owner))
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["total"] == len(expected)
        assert [row["id"] for row in data["items"]] == expected
    page = api.client.get(HISTORY, params={"include_total": True, "limit": 1}, headers=api.headers(first)).json()
    following = api.client.get(
        HISTORY, params={"cursor": page["next_cursor"], "limit": 1}, headers=api.headers(first)
    ).json()
    assert page["total"] == 2
    assert [page["items"][0]["id"], following["items"][0]["id"]] == [two, one]
    assert datetime.fromisoformat(page["items"][0]["artifact_deleted_at"]) == datetime.fromisoformat(STAMP)


def test_counts_exclude_other_owners(history_api, historical_rows):
    with closing_media(history_api.open_media()) as media:
        assert [media.count_tts_history(user_id=str(OWNERS[0]), favorite=flag) for flag in (False, True)] == [1, 1]
        assert media.count_tts_history(user_id=str(OWNERS[1]), favorite=False) == 0


@pytest.mark.parametrize("favorite", [True, False])
def test_patch_and_read_back_only_as_owner(history_api, historical_rows, favorite):
    api = history_api
    one, two, _ = historical_rows
    target = one if favorite else two
    path = f"{HISTORY}/{target}"
    response = api.client.patch(path, json={"favorite": favorite}, headers=api.headers(OWNERS[0]))
    assert response.status_code == 200 and response.json() == {"id": target, "favorite": favorite}
    refused = api.client.patch(path, json={"favorite": not favorite}, headers=api.headers(OWNERS[1]))
    assert refused.status_code == 404
    assert api.client.get(path, headers=api.headers(OWNERS[0])).json()["favorite"] is favorite


def test_historical_detail_preserves_timestamp_precision_and_owner(history_api, historical_rows):
    api = history_api
    path = f"{HISTORY}/{historical_rows[2]}"
    response = api.client.get(path, headers=api.headers(OWNERS[1]))
    assert response.status_code == 200, response.text
    details = response.json()
    assert details["text"] == "Second account only"
    for key in ("created_at", "artifact_deleted_at"):
        assert datetime.fromisoformat(details[key]) == datetime.fromisoformat(STAMP)
    assert api.client.get(path, headers=api.headers(OWNERS[0])).status_code == 404


def test_soft_delete_hides_only_the_owned_history_row(history_api, historical_rows):
    api = history_api
    one = historical_rows[0]
    first, second = OWNERS
    h1, h2 = api.headers(first), api.headers(second)
    path = f"{HISTORY}/{one}"
    assert api.client.delete(path, headers=h2).status_code == 404
    assert api.client.delete(path, headers=h1).status_code == 204
    assert api.client.get(path, headers=h1).status_code == 404
    assert api.client.patch(path, json={"favorite": True}, headers=h1).status_code == 404
    with closing_media(api.open_media()) as media:
        assert media.get_tts_history_entry(user_id=str(first), history_id=one) is None
        retired = media.get_tts_history_entry(user_id=str(first), history_id=one, include_deleted=True)
        assert retired["deleted"] and retired["deleted_at"]
        assert media.get_tts_history_entry(user_id=str(second), history_id=one, include_deleted=True) is None
        assert media.count_tts_history(user_id=str(first)) == 1
        assert media.count_tts_history(user_id=str(second)) == 1


def test_explicitly_deleted_favorite_is_only_visible_to_owner_on_opt_in(history_store):
    _, open_media = history_store
    first, second = map(str, OWNERS)
    with closing_media(open_media()) as media:
        history_id = media.create_tts_history_entry(
            user_id=first, text_hash="retired", favorite=True, deleted=True, deleted_at=STAMP
        )
        assert history_id is not None
        assert media.count_tts_history(user_id=first, favorite=True) == 0
        assert media.get_tts_history_entry(user_id=first, history_id=history_id) is None
        assert media.get_tts_history_entry(user_id=second, history_id=history_id, include_deleted=True) is None
        row = media.get_tts_history_entry(user_id=first, history_id=history_id, include_deleted=True)
        assert row["favorite"] and row["deleted"]
