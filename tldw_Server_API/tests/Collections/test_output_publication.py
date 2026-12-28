"""Publication regressions using the supported Collections stores and real output files."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import outputs, reading
from tldw_Server_API.app.core.Collections import reading_service
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Watchlists import briefing_fulfillment
from tldw_Server_API.app.services import outputs_service


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        instant = datetime(2026, 5, 4, 12, 34, 56, tzinfo=timezone.utc)
        return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    @classmethod
    def utcnow(cls):
        return cls.now()


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path, monkeypatch):
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    backend = DatabaseBackendFactory.create_backend(config)
    directory = tmp_path / "outputs"
    directory.mkdir()
    monkeypatch.setattr(reading_service.DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: directory))
    db = CollectionsDatabase.from_backend(1, backend)
    try:
        yield db, directory
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


@pytest.fixture
def client(store, monkeypatch):
    db, _ = store
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    for module in (reading_service, reading, outputs):
        monkeypatch.setattr(module, "datetime", FrozenDatetime)
    app = FastAPI()
    app.include_router(reading.router, prefix="/api/v1")
    app.include_router(outputs.router, prefix="/api/v1")
    app.dependency_overrides[outputs.get_request_user] = lambda: reading.User(id=1, username="reader", is_active=True)
    app.dependency_overrides[outputs.get_collections_db_for_user] = lambda: db
    app.dependency_overrides[outputs.get_media_db_for_user] = lambda: SimpleNamespace(
        mark_tts_history_artifacts_deleted_for_output=lambda **kwargs: None
    )
    with TestClient(app, raise_server_exceptions=False) as http:
        yield http


def _item(db, text: str, url: str = "https://example.org/notes"):
    return db.upsert_content_item(
        origin="reading",
        url=url,
        canonical_url=url,
        domain="example.org",
        title="Field notes",
        summary=text,
        content_hash=None,
        word_count=3,
        published_at=None,
        metadata={"text": text},
    )


def _download(http, output_id):
    response = http.get(f"/api/v1/outputs/{output_id}/download")
    assert response.status_code == 200, response.text
    return response


@pytest.mark.parametrize("automatic", [True, False], ids=["save-archive", "explicit-archive"])
def test_same_second_archives_download_and_purge_independently(store, client, automatic):
    db, directory = store
    results = []
    for text in ("original field notes", "revised field notes"):
        if automatic:
            reply = client.post(
                "/api/v1/reading/save",
                json={
                    "url": "https://example.org/notes",
                    "title": "Field notes",
                    "content": text,
                    "archive_mode": "always",
                },
            )
            assert reply.status_code == 200, reply.text
            item = reply.json()
            assert item["has_archive_copy"]
            detail = client.get(f"/api/v1/reading/items/{item['id']}")
            assert detail.status_code == 200, detail.text
            output_id = detail.json()["metadata"]["archive_output_id"]
        else:
            item = _item(db, text)
            reply = client.post(f"/api/v1/reading/items/{item.id}/archive", json={"source": "text", "format": "md"})
            assert reply.status_code == 200, reply.text
            output_id = reply.json()["output_id"]
        results.append(output_id)
    original, revised = results
    assert original != revised
    assert db.get_output_artifact(original).storage_path != db.get_output_artifact(revised).storage_path
    assert "original field notes" in _download(client, original).text
    downloaded = _download(client, revised)
    assert "revised field notes" in downloaded.text
    assert "Field_notes" in downloaded.headers["content-disposition"]
    assert len(list(directory.iterdir())) == 2
    removed = client.delete(f"/api/v1/outputs/{original}", params={"hard": True, "delete_file": True})
    assert removed.status_code == 200, removed.text
    assert removed.json()["file_deleted"]
    assert _download(client, revised).content == downloaded.content
    assert len(list(directory.iterdir())) == 1


def test_invalid_explicit_archive_retention_leaves_no_file(store, client):
    db, directory = store
    item = _item(db, "retained evidence")
    reply = client.post(f"/api/v1/reading/items/{item.id}/archive", json={"retention_until": "not-a-date"})
    assert reply.status_code == 422, reply.text
    assert list(directory.iterdir()) == []
    assert db.list_output_artifacts()[1] == 0


@pytest.mark.asyncio
async def test_failed_automatic_archive_preserves_earlier_bytes(store, monkeypatch):
    db, directory = store
    monkeypatch.setattr(reading_service, "datetime", FrozenDatetime)
    service = reading_service.ReadingArchiveService(user_id=1, collections=db)
    args = {"item_id": 42, "title": "Field notes", "url": None, "media_item_id": None}
    output, _ = await service.create_archive_artifact(**args, body_text="surviving fields")
    path = directory / db.get_output_artifact(output).storage_path
    snapshot = path.read_bytes()

    def rejected(**kwargs):
        raise RuntimeError("insert interrupted")

    monkeypatch.setattr(db, "create_output_artifact", rejected)
    with pytest.raises(RuntimeError, match="insert interrupted"):
        await service.create_archive_artifact(**args, body_text="failed revision")
    assert list(directory.iterdir()) == [path]
    assert path.read_bytes() == snapshot


@pytest.mark.asyncio
async def test_watchlist_occurrence_replay_preserves_winning_content(store, monkeypatch):
    db, directory = store
    monkeypatch.setattr(briefing_fulfillment, "_outputs_dir_for_user", lambda user_id: directory)
    monkeypatch.setattr(briefing_fulfillment, "_resolve_output_path_for_user", lambda user_id, name: directory / name)
    args = {
        "user_id": 1,
        "collections_db": db,
        "occurrence": SimpleNamespace(id=5, occurrence_key="existing-research-day"),
        "job": SimpleNamespace(id=7, name="Daily research"),
        "run": SimpleNamespace(id=11),
        "contract": {"text": {"type": "briefing_markdown", "format": "md"}, "editorial": {}},
    }
    first = await briefing_fulfillment._persist_text_output(**args, content="# First", metadata={"render": "First"})
    second = await briefing_fulfillment._persist_text_output(**args, content="# Second", metadata={"render": "Second"})
    assert first == second
    row = db.get_output_artifact(first)
    assert '"First"' in row.metadata_json
    assert (directory / row.storage_path).read_text() == "# First"
    assert len(list(directory.iterdir())) == 1


def test_same_title_manual_outputs_and_failed_variant_keep_independent_bytes(store, client, monkeypatch):
    db, directory = store
    template = db.create_output_template("Field notes", "briefing_markdown", "md", "{{ note }}", None, False)
    ids = []
    for text in ("First render", "Second render"):
        reply = client.post(
            "/api/v1/outputs", json={"template_id": template.id, "title": "Daily notes", "data": {"note": text}}
        )
        assert reply.status_code == 200, reply.text
        ids.append(reply.json()["id"])
    assert [_download(client, oid).text for oid in ids] == ["First render", "Second render"]
    prior = {file.name: file.read_bytes() for file in directory.iterdir()}

    async def interrupted(**kwargs):
        kwargs["path"].write_bytes(b"incomplete audio")
        raise RuntimeError("speech interrupted")

    monkeypatch.setattr(outputs_service, "_write_tts_audio_file", interrupted)
    reply = client.post(
        "/api/v1/outputs",
        json={
            "template_id": template.id,
            "title": "Daily notes",
            "data": {"note": "aborted render"},
            "generate_tts": True,
        },
    )
    assert reply.status_code == 500
    assert {file.name: file.read_bytes() for file in directory.iterdir()} == prior
    assert db.list_output_artifacts()[1] == 2


def test_rejected_audio_registration_removes_only_this_request(store, client, monkeypatch):
    db, directory = store
    template = db.create_output_template("Field notes", "briefing_markdown", "md", "{{ note }}", None, False)
    request = {"template_id": template.id, "title": "Daily notes", "data": {"note": "Prior notes"}}
    prior = client.post("/api/v1/outputs", json=request)
    assert prior.status_code == 200
    original = {path.name: path.read_bytes() for path in directory.iterdir()}
    register = db.create_output_artifact

    def fail_audio(**kwargs):
        if kwargs["type_"] == "tts_audio":
            raise DatabaseError("simulated database failure")
        return register(**kwargs)

    async def render_audio(**kwargs):
        kwargs["path"].write_bytes(b"generated audio")

    monkeypatch.setattr(db, "create_output_artifact", fail_audio)
    monkeypatch.setattr(outputs_service, "_write_tts_audio_file", render_audio)
    failure = client.post("/api/v1/outputs", json={**request, "generate_tts": True})
    assert failure.status_code == 500
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == original
    assert db.list_output_artifacts()[1] == 1
    assert failure.json()["detail"] == "db_insert_failed"


@pytest.mark.parametrize("automatic", [True, False], ids=["save", "explicit"])
def test_archive_registration_error_retains_saved_item_and_prior_bytes(store, client, monkeypatch, automatic):
    db, directory = store
    item = _item(db, "saved reading item")
    url = f"/api/v1/reading/items/{item.id}/archive"
    prior = client.post(url, json={"source": "text", "format": "md"})
    assert prior.status_code == 200
    original = {path.name: path.read_bytes() for path in directory.iterdir()}

    def fail(**kwargs):
        raise DatabaseError("simulated database failure")

    monkeypatch.setattr(db, "create_output_artifact", fail)
    if automatic:
        response = client.post(
            "/api/v1/reading/save",
            json={
                "url": "https://example.org/another",
                "title": "Another item",
                "content": "Still saved",
                "archive_mode": "always",
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["has_archive_copy"] is False
        detail = client.get(f"/api/v1/reading/items/{response.json()['id']}")
        assert detail.json()["text"] == "Still saved"
        assert "simulated database failure" not in detail.text
    else:
        response = client.post(url, json={"source": "text", "format": "md"})
        assert response.status_code == 500
        assert response.json()["detail"] == "reading_archive_db_failed"
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == original
    assert db.list_output_artifacts()[1] == 1


def test_published_media_metadata_uses_downloadable_filename(store, client, monkeypatch):
    db, directory = store
    saved = []

    def ingest(**kwargs):
        saved.append(json.loads(kwargs["safe_metadata"]))
        return 123, "media-item", "ok"

    monkeypatch.setattr(
        outputs_service, "get_media_repository", lambda db: SimpleNamespace(add_media_with_keywords=ingest)
    )
    template = db.create_output_template("Field notes", "briefing_markdown", "md", "{{ note }}", None, False)
    result = client.post(
        "/api/v1/outputs",
        json={
            "template_id": template.id,
            "title": "Field notes",
            "data": {"note": "Published notes"},
            "ingest_to_media_db": True,
        },
    )
    assert result.status_code == 200, result.text
    value = result.json()
    assert saved[0]["storage_path"] == value["storage_path"]
    assert (directory / saved[0]["storage_path"]).read_bytes() == _download(client, value["id"]).content


def test_existing_title_and_filename_stay_downloadable_by_name(store, client):
    from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError

    db, directory = store
    args = {"type_": "briefing_markdown", "title": "Daily notes", "format_": "md", "storage_path": "legacy-notes.md"}
    row = db.create_output_artifact(**args)
    (directory / row.storage_path).write_text("Legacy notes")
    with pytest.raises(UniqueConstraintError):
        db.create_output_artifact(**args)

    template = db.create_output_template("Render", "briefing_markdown", "md", "{{ note }}", None, False)
    created = client.post(
        "/api/v1/outputs", json={"template_id": template.id, "title": row.title, "data": {"note": "New edition"}}
    )
    assert created.status_code == 200, created.text
    new_title = created.json()["title"]
    assert new_title.startswith(f"{row.title} (")
    for title, expected in ((row.title, "Legacy notes"), (new_title, "New edition")):
        download = client.get("/api/v1/outputs/download/by-name", params={"title": title, "format": "md"})
        assert download.status_code == 200
        assert download.text == expected
    assert row.storage_path in _download(client, row.id).headers["content-disposition"]


@pytest.mark.asyncio
async def test_cancelled_audio_variant_discards_primary_and_partial_audio(store, monkeypatch):
    db, directory = store
    template = db.create_output_template("Field notes", "briefing_markdown", "md", "{{ note }}", None, False)

    async def cancel(**kwargs):
        kwargs["path"].write_bytes(b"incomplete audio")
        raise asyncio.CancelledError()

    monkeypatch.setattr(outputs_service, "_write_tts_audio_file", cancel)
    with pytest.raises(asyncio.CancelledError):
        await outputs.create_output(
            payload=outputs.OutputCreateRequest(
                template_id=template.id, title="Daily notes", data={"note": "report"}, generate_tts=True
            ),
            current_user=reading.User(id=1, username="reader", is_active=True),
            cdb=db,
            media_db=object(),
        )
    assert list(directory.iterdir()) == []
    assert db.list_output_artifacts()[1] == 0


@pytest.fixture
def digest_job(store, monkeypatch):
    """Bind both the handler and ReadingService to the isolated owner."""
    db, _ = store
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    schedule = db.create_reading_digest_schedule(
        id="field-digest",
        tenant_id="1",
        name="Daily notes",
        cron="0 8 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={},
        template_id=None,
        template_name=None,
        format="md",
        retention_days=None,
    )
    return {"id": 41, "owner_user_id": "1", "payload": {"schedule_id": schedule.id, "user_id": 1}}


@pytest.mark.asyncio
async def test_digest_jobs_keep_separate_publications_for_same_second(store, digest_job, monkeypatch):
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store
    monkeypatch.setattr(digest, "datetime", FrozenDatetime)
    captures = []
    for job_id, text in enumerate(("First observation", "Second observation"), 2):
        _item(db, text)
        result = await digest.handle_reading_digest_job({**digest_job, "id": job_id})
        assert result["status"] == "succeeded"
        row = db.get_output_artifact(result["output_id"])
        captures.append((directory / row.storage_path, (directory / row.storage_path).read_bytes()))
    assert b"First observation" in captures[0][1]
    assert b"Second observation" in captures[1][1]
    assert captures[0][0] != captures[1][0]
    assert all(path.read_bytes() == initial for path, initial in captures)


@pytest.mark.asyncio
async def test_digest_replay_after_interrupted_publication_restores_history(store, digest_job, monkeypatch):
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store
    schedule_id = digest_job["payload"]["schedule_id"]
    _item(db, "Original")
    publish = digest.publish_output_text

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(digest, "publish_output_text", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await digest.handle_reading_digest_job(digest_job)

    (original,), _ = db.list_output_artifacts()
    path = directory / original.storage_path
    snapshot = path.read_bytes()
    assert b"Original" in snapshot
    assert db.get_reading_digest_schedule(schedule_id).last_status == "running"
    _item(db, "Replacement")
    _item(db, "New article", "https://example.org/new")
    result = await digest.handle_reading_digest_job(digest_job)
    assert result == {"status": "succeeded", "output_id": original.id, "item_count": 1}
    assert db.get_reading_digest_schedule(schedule_id).last_status == "succeeded"

    # An old delivery must not complete a later run or require a surviving schedule.
    db.set_reading_digest_history(schedule_id, last_run_at="2099-01-01T00:00:00+00:00", last_status="running")
    assert await digest.handle_reading_digest_job(digest_job) == result
    assert db.get_reading_digest_schedule(schedule_id).last_status == "running"
    db.delete_reading_digest_schedule(schedule_id)
    assert await digest.handle_reading_digest_job(digest_job) == result
    assert db.list_output_artifacts()[1] == 1
    assert list(directory.iterdir()) == [path]
    assert path.read_bytes() == snapshot


@pytest.mark.asyncio
async def test_concurrent_digest_candidates_return_winning_item_count_and_file(store, digest_job, monkeypatch):
    from threading import Barrier, Event

    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store
    _item(db, "Original")
    first_ready, candidates = Event(), Barrier(2)
    insert = db.create_output_artifact

    def register(**kwargs):
        first_ready.set()
        candidates.wait(timeout=10)
        return insert(**kwargs)

    monkeypatch.setattr(db, "create_output_artifact", register)
    first = asyncio.create_task(digest.handle_reading_digest_job(digest_job))
    assert await asyncio.to_thread(first_ready.wait, 10)
    _item(db, "New article", "https://example.org/new")
    a, b = await asyncio.gather(first, digest.handle_reading_digest_job(digest_job))
    assert a == b
    (winner,), _ = db.list_output_artifacts()
    assert winner.id == a["output_id"]
    assert json.loads(winner.metadata_json)["item_count"] == a["item_count"]
    path = directory / winner.storage_path
    assert list(directory.iterdir()) == [path]
    assert ("New article" in path.read_text()) == (a["item_count"] == 2)


@pytest.mark.asyncio
async def test_digest_replay_finds_unkeyed_publication_for_same_owner_and_type(store, digest_job):
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store
    other = CollectionsDatabase.from_backend(2, db.backend)
    for owner, kind, name in (
        (other, "reading_digest", "other"),
        (db, "archive", "archive"),
        (db, "reading_digest", "old"),
    ):
        path = directory / f"{name}.md"
        path.write_text(name)
        row = owner.create_output_artifact(
            type_=kind,
            title=name,
            job_id=digest_job["id"],
            format_="md",
            storage_path=path.name,
            metadata_json=json.dumps({"schedule_id": digest_job["payload"]["schedule_id"], "item_count": 7}),
        )
    result = await digest.handle_reading_digest_job(digest_job)
    assert result == {"status": "succeeded", "output_id": row.id, "item_count": 7}
    assert db.list_output_artifacts()[1] == 2
    assert len(list(directory.iterdir())) == 3


@pytest.mark.asyncio
async def test_digest_lost_insert_reply_preserves_committed_file(store, digest_job, monkeypatch):
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store
    _item(db, "Original")
    insert = db.create_output_artifact

    def lost_reply(**kwargs):
        insert(**kwargs)
        raise DatabaseError("lost reply after commit")

    monkeypatch.setattr(db, "create_output_artifact", lost_reply)
    result = await digest.handle_reading_digest_job(digest_job)
    assert await digest.handle_reading_digest_job(digest_job) == result
    (row,), _ = db.list_output_artifacts()
    assert row.id == result["output_id"]
    assert "Original" in (directory / row.storage_path).read_text()


@pytest.mark.asyncio
async def test_digest_failed_registration_can_retry_without_orphaned_files(store, digest_job, monkeypatch):
    from tldw_Server_API.app.core.Collections import reading_digest_jobs as digest

    db, directory = store

    def reject(**kwargs):
        raise DatabaseError("interrupted insert")

    with monkeypatch.context() as patch:
        patch.setattr(db, "create_output_artifact", reject)
        with pytest.raises(digest.ReadingDigestJobError, match="reading_digest_db_insert_failed"):
            await digest.handle_reading_digest_job(digest_job)

    assert list(directory.iterdir()) == []
    assert db.get_reading_digest_schedule(digest_job["payload"]["schedule_id"]).last_status == "error"
    result = await digest.handle_reading_digest_job(digest_job)
    assert await digest.handle_reading_digest_job({**digest_job, "id": str(digest_job["id"])}) == result
    assert db.list_output_artifacts()[1] == len(list(directory.iterdir())) == 1


@pytest.mark.asyncio
async def test_concurrent_watchlist_candidates_converge_on_one_file_and_receipt(store, monkeypatch):
    from threading import Barrier, Event

    db, directory = store
    args = {
        "user_id": 1,
        "collections_db": db,
        "occurrence": SimpleNamespace(id=9, occurrence_key="native-race"),
        "job": SimpleNamespace(id=17, name="Nightly report"),
        "run": SimpleNamespace(id=21),
        "contract": {"text": {"type": "briefing_markdown", "format": "md"}, "editorial": {}},
    }
    rendezvous, first_done = Barrier(2), Event()
    insert = db.create_output_artifact

    def contenders(**kwargs):
        rendezvous.wait(timeout=8)
        if json.loads(kwargs["metadata_json"])["writer"] == "first":
            try:
                return insert(**kwargs)
            finally:
                first_done.set()
        if not first_done.wait(timeout=8):
            raise TimeoutError("first output was never committed")
        return insert(**kwargs)

    monkeypatch.setattr(db, "create_output_artifact", contenders)
    ids = await asyncio.gather(
        *(
            briefing_fulfillment._persist_text_output(**args, content=label, metadata={"writer": label})
            for label in ("first", "second")
        )
    )
    assert ids[0] == ids[1]
    row = db.get_output_artifact(ids[0])
    assert json.loads(row.metadata_json)["writer"] == "first"
    assert (directory / row.storage_path).read_text() == "first"
    assert len(list(directory.iterdir())) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preferences", "failure"),
    [
        ({"auto_output": {"enabled": True}}, "registration"),
        ({"briefing_pipeline": {"text": {"enabled": True}}}, "partial-write"),
    ],
)
async def test_actual_watchlist_worker_recovers_after_failed_publication(store, monkeypatch, preferences, failure):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Watchlists.pipeline import run_watchlist_job

    db, directory = store
    watch = WatchlistsDatabase(user_id=1, backend=db.backend)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", classmethod(lambda cls, user_id: watch))
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    job = watch.create_job(
        name="Daily field reports",
        description=None,
        scope_json=None,
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=json.dumps(preferences),
    )

    def reject_registration(**kwargs):
        raise DatabaseError("registration unavailable")

    write_text = Path.write_text

    def interrupt_write(path, value, **kwargs):
        if path.parent == directory:
            write_text(path, "partial text", **kwargs)
            raise OSError("write interrupted")
        return write_text(path, value, **kwargs)

    with monkeypatch.context() as interruption:
        if failure == "registration":
            interruption.setattr(db, "create_output_artifact", reject_registration)
        else:
            interruption.setattr(Path, "write_text", interrupt_write)
        result = await run_watchlist_job(1, job.id)
    first = watch.get_briefing_occurrence_for_run(result["run_id"])
    assert first.output_id is None
    assert json.loads(first.stages_json)["persist_text"]["status"] == "failed"
    assert list(directory.iterdir()) == []
    args = {
        "user_id": 1,
        "job": job,
        "run": watch.get_run(result["run_id"]),
        "watchlists_db": watch,
        "collections_db": db,
    }
    retry = await briefing_fulfillment.fulfill_watchlist_briefing(**args)
    replay = await briefing_fulfillment.fulfill_watchlist_briefing(**args)
    assert retry.artifact_status == "ready"
    assert replay.output_id == retry.output_id
    row = db.get_output_artifact(retry.output_id)
    assert "No qualifying new material" in (directory / row.storage_path).read_text()
    assert len(list(directory.iterdir())) == 1

    next_run = await run_watchlist_job(1, job.id)
    next_occurrence = watch.get_briefing_occurrence_for_run(next_run["run_id"])
    assert next_occurrence.output_id != retry.output_id
    next_row = db.get_output_artifact(next_occurrence.output_id)
    assert next_row.storage_path != row.storage_path
    assert {path.name for path in directory.iterdir()} == {row.storage_path, next_row.storage_path}


@pytest.mark.asyncio
async def test_partial_text_write_is_removed_and_cannot_overwrite_existing_archive(store, monkeypatch):
    db, directory = store
    monkeypatch.setattr(reading_service, "datetime", FrozenDatetime)
    service = reading_service.ReadingArchiveService(user_id=1, collections=db)
    args = {"item_id": 42, "title": "Field notes", "url": None, "media_item_id": None}
    output, _ = await service.create_archive_artifact(**args, body_text="keep these notes")
    path = directory / db.get_output_artifact(output).storage_path
    before = path.read_bytes()
    write_text = Path.write_text

    def fail_after_prefix(self, text, **kwargs):
        if self.parent == directory:
            write_text(self, "partial", **kwargs)
            raise OSError("disk full")
        return write_text(self, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_after_prefix)
    with pytest.raises(OSError):
        await service.create_archive_artifact(**args, body_text="incomplete")
    assert path.read_bytes() == before
    assert list(directory.iterdir()) == [path]
    assert db.list_output_artifacts()[1] == 1
