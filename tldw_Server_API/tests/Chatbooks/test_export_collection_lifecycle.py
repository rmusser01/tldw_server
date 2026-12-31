"""Synchronous Chatbook exports must release the event loop without abandoning staging."""

import asyncio
import json
import sqlite3
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ContentType
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, current_operation_is_open
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Chatbooks.test_chatbooks_api_error_and_preview_mapping import _make_app
from tldw_Server_API.tests.Jobs import test_chacha_jobs_workers_postgres

pytestmark = pytest.mark.integration
pg_owner = test_chacha_jobs_workers_postgres.pg_owner


@pytest.fixture
def make_exporter(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("TEST_MODE", "true")
    with ExitStack() as stack:

        def make(owner):
            db = CharactersRAGDB(tmp_path / f"{owner}.db", client_id=str(owner))
            stack.callback(db.close_all_connections)
            service = ChatbookService(user_id=str(owner), user_id_int=owner, db=db)
            note = db.add_note("Test", f"private body for owner {owner}")
            app = _make_app(service)
            app.dependency_overrides[chatbooks.get_request_user] = lambda: User(
                id=owner, username=f"user{owner}", is_active=True
            )
            client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
            return service, note, client

        yield make


def export_request(client, note, continuation=False):
    if continuation:
        return client.post(
            "/api/v1/chatbooks/export/continue",
            json={
                "export_id": "base",
                "continuations": [{"evaluation_id": "eval", "continuation_token": str(uuid4())}],
            },
        )
    return client.post(
        "/api/v1/chatbooks/export",
        json={
            "name": "Selected notes",
            "description": "Test",
            "content_selections": {"note": [note]},
        },
    )


@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_collection_keeps_loop_live_and_owns_staging(make_exporter, monkeypatch, continuation, outcome):
    service, note, client = make_exporter(1)
    loop = asyncio.get_running_loop()
    caller = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    observed = []

    def block():
        (work_dir,) = service.temp_dir.iterdir()
        connection = service.db.get_connection()
        observed.append((threading.get_ident(), current_operation_is_open(), connection))
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() != caller:
            assert release.wait(10)
        assert work_dir.is_dir()
        assert service.db.get_connection() is connection
        finished.set()
        if outcome == "error":
            raise OSError("collector failed")

    def list_runs(**kwargs):
        block()
        return [{"id": "next"}], False

    collect_notes = service._collect_notes

    def collect(*args):
        block()
        return collect_notes(*args)

    monkeypatch.setattr(service, "_collect_notes", collect)
    monkeypatch.setattr(service, "_evaluations_db", SimpleNamespace(list_runs=list_runs))
    async with client:
        task = asyncio.create_task(export_request(client, note, continuation))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            progressed = not finished.is_set()
            if outcome == "cancel":
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert any(service.temp_dir.iterdir())
        finally:
            release.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            response = await task
    assert progressed, "the event loop could not advance until collection returned"
    assert observed[0][0] != caller
    assert observed[0][1]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        observed[0][2].cursor()
    assert finished.is_set()
    assert not list(service.temp_dir.iterdir())
    if outcome == "success":
        assert response.status_code == 200, response.text
        result = response.json()
        job = service.get_export_job(result["job_id"])
        assert result["download_url"] == job.download_url
        with ZipFile(job.output_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if continuation:
                assert manifest["export_id"] == "base_cont_1"
                assert manifest["statistics"]["total_evaluations"] == 1
            else:
                assert manifest["statistics"]["total_notes"] == 1
    else:
        assert not list(service.export_dir.iterdir())
        if outcome == "error":
            assert response.status_code == (500 if continuation else 400)


async def test_simultaneous_exports_do_not_share_user_data(make_exporter, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    caller = threading.get_ident()

    async def export(owner):
        service, note, client = make_exporter(owner)
        original = service._collect_notes

        def collect(*args):
            if threading.get_ident() != caller:
                barrier.wait()
            return original(*args)

        monkeypatch.setattr(service, "_collect_notes", collect)
        async with client:
            response = await export_request(client, note)
        assert response.status_code == 200, response.text
        job = service.get_export_job(response.json()["job_id"])
        assert job.user_id == str(owner)
        assert Path(job.output_path).parent == service.export_dir
        with ZipFile(job.output_path) as archive:
            (payload,) = [
                archive.read(name).decode() for name in archive.namelist() if name.startswith("content/notes/")
            ]
        return payload

    first, second = await asyncio.gather(export(1), export(2))
    assert "private body for owner 1" in first and "private body for owner 2" not in first
    assert "private body for owner 2" in second and "private body for owner 1" not in second


async def test_cancellation_during_cleanup_does_not_orphan_a_completed_archive(make_exporter, monkeypatch):
    service, note, client = make_exporter(1)
    entered = asyncio.Event()
    release = asyncio.Event()
    remove = service._remove_work_dir

    async def pause_cleanup(work_dir):
        entered.set()
        await release.wait()
        await remove(work_dir)

    monkeypatch.setattr(service, "_remove_work_dir", pause_cleanup)
    async with client:
        task = asyncio.create_task(export_request(client, note))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert any(service.export_dir.iterdir())
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not list(service.temp_dir.iterdir())
    assert not list(service.export_dir.iterdir())


@pytest.mark.postgres
async def test_postgres_export_returns_each_worker_checkout(pg_owner):
    with chacha_operation(independent=True):
        service = ChatbookService(user_id="1", user_id_int=1, db=pg_owner.db)
        note = service.db.add_note("PostgreSQL note", "Read me on a worker")

    success, message, path = await service.create_chatbook(
        name="Postgres export", description="Test", content_selections={ContentType.NOTE: [note]}
    )
    assert success, message
    assert path is not None
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["statistics"]["total_notes"] == 1
    assert pg_owner.outstanding() == []


@pytest.mark.parametrize("continuation", [False, True])
async def test_export_filesystem_metadata_stays_off_loop(make_exporter, monkeypatch, continuation):
    service, note, client = make_exporter(1)
    if continuation:
        monkeypatch.setattr(
            service, "_evaluations_db", SimpleNamespace(list_runs=lambda **kwargs: ([{"id": "next"}], False))
        )
    caller = threading.get_ident()
    seen = set()
    inline = []
    resolve = Path.resolve
    stat = Path.stat

    def record(operation):
        seen.add(operation)
        if threading.get_ident() == caller:
            inline.append(operation)

    def trace_resolve(path, *args, **kwargs):
        if path == service.temp_dir or path.parent == service.temp_dir:
            record("work directory")
        elif path == service.export_dir or path.parent == service.export_dir:
            record("export path")
        return resolve(path, *args, **kwargs)

    def trace_stat(path, *args, **kwargs):
        result = stat(path, *args, **kwargs)
        if path.parent == service.export_dir and path.suffix == ".zip":
            record("archive size")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", trace_resolve)
        patch.setattr(Path, "stat", trace_stat)
        async with client:
            response = await export_request(client, note, continuation)
    assert response.status_code == 200, response.text
    assert seen == {"work directory", "export path", "archive size"}
    assert not inline
    job = service.get_export_job(response.json()["job_id"])
    assert job.file_size_bytes == Path(job.output_path).stat().st_size
    assert not list(service.temp_dir.iterdir())
