"""Mounted run deletion with real Research, Jobs and output files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import research_runs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.service import ResearchService

ROUTE = "/api/v1/research/runs"


@pytest.fixture
def library(tmp_path):
    jobs = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite")
    outputs = tmp_path / "outputs"

    def service():
        return ResearchService(research_db_path=tmp_path / "research.db", outputs_dir=outputs, job_manager=jobs)

    api = FastAPI()
    api.include_router(research_runs.router, prefix="/api/v1")
    api.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    api.dependency_overrides[research_runs.get_research_service] = service
    with TestClient(api) as client:
        def create(query):
            response = client.post(ROUTE, json={"query": query})
            response.raise_for_status()
            return response.json()["id"]

        yield client, create, service, outputs


def write(store, session, name, content):
    row = store.write_text(owner_user_id="1", session_id=session, artifact_name=name,
                           content=content, phase="packaging", job_id=None)
    return Path(row.storage_path)


def record(db, session, name, version, path):
    db.record_artifact(session_id=session, artifact_name=name, artifact_version=version,
                       storage_path=str(path), byte_size=path.stat().st_size, checksum="historic",
                       content_type="text/plain", phase="packaging")


def test_http_delete_removes_owned_versions_and_preserves_other_files(library, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Research import artifact_store

    monkeypatch.setattr(artifact_store, "_CLEANUP_PAGE", 2)
    client, create, service, outputs = library
    first, second = create("Run to remove"), create("Remaining run")
    db = service()._db_for_user("1")
    store = ResearchArtifactStore(base_dir=outputs, db=db)
    versions = [write(store, first, "final_report.md", value) for value in ("old", "new")]
    other = write(store, second, "final_report.md", "other")
    shared = write(store, first, "plan.json", "shared")
    record(db, second, "plan.json", 1, shared)
    outside = tmp_path / "source.txt"
    outside.write_text("registered source")
    record(db, first, "source.txt", 1, outside)
    legacy = outputs / "research" / first / "bundle.json"
    legacy.parent.mkdir()
    legacy.write_text("old unversioned bytes")
    record(db, first, "bundle.json", 1, legacy)
    record(db, first, "bundle.json", 2, legacy)
    unrelated = versions[0].parent / "personal.txt"
    unrelated.write_text("retained")

    response = client.delete(f"{ROUTE}/{first}")
    assert (response.status_code, response.json()) == (200, {"deleted": True})  # nosec B101
    assert not any(p.exists() for p in [*versions, legacy])  # nosec B101
    assert [p.read_text() for p in [other, shared, outside, unrelated]] == [  # nosec B101
        "other", "shared", "registered source", "retained"
    ]
    reopened = service()._db_for_user("1")
    assert reopened.get_session(first) is None and reopened.list_artifacts(first) == []  # nosec B101
    assert client.delete(f"{ROUTE}/{first}").status_code == 404  # nosec B101


def test_failed_unlink_stays_pending_and_reopened_delete_reclaims(library, monkeypatch):
    client, create, service, outputs = library
    session = create("Recover a partial deletion")
    store = ResearchArtifactStore(base_dir=outputs, db=service()._db_for_user("1"))
    files = [write(store, session, f"output-{i}.md", "research") for i in range(3)]
    unlink = Path.unlink
    removed = []

    def once(path, *args, **kwargs):
        if path in files:
            if len(removed) == 1:
                raise OSError("fixture disk unavailable")
            removed.append(path)
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", once)
        response = client.delete(f"{ROUTE}/{session}")
    assert response.status_code == 503 and "cleanup_pending" in response.json()["detail"]  # nosec B101
    assert len(removed) == 1 and sum(path.exists() for path in files) == 2  # nosec B101
    assert client.get(f"{ROUTE}/{session}").status_code == 404  # nosec B101
    with pytest.raises(KeyError):
        service().delete_run(owner_user_id="2", session_id=session)
    assert client.delete(f"{ROUTE}/{session}").json() == {"deleted": True}  # nosec B101
    assert not any(path.exists() for path in files)  # nosec B101


def test_delete_orders_inflight_and_late_artifact_publication(library, monkeypatch):
    client, create, service, outputs = library
    session = create("Delete during publication")
    db = service()._db_for_user("1")
    store = ResearchArtifactStore(base_dir=outputs, db=db)
    entered, release = Event(), Event()
    publish = store._write_bytes_atomically

    def held(path, payload):
        publish(path, payload)
        entered.set()
        assert release.wait(5)  # nosec B101

    monkeypatch.setattr(store, "_write_bytes_atomically", held)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writing = pool.submit(write, store, session, "bundle.json", "data")
        assert entered.wait(5)  # nosec B101
        deleting = pool.submit(client.delete, f"{ROUTE}/{session}")
        try:
            # The writer is between physical install and durable manifest registration.
            with pytest.raises(TimeoutError):
                deleting.result(timeout=0.2)
        finally:
            release.set()
        artifact = writing.result(timeout=5)
        assert deleting.result(timeout=5).status_code == 200  # nosec B101
    assert not artifact.exists()  # nosec B101
    with pytest.raises((KeyError, ValueError)):
        write(store, session, "late.md", "late")
    assert not artifact.parent.exists()  # nosec B101


def test_historical_relative_registration_keeps_shared_file(library, tmp_path, monkeypatch):
    client, create, service, outputs = library
    first, second = create("Historical owner"), create("Historical consumer")
    db = service()._db_for_user("1")
    path = write(ResearchArtifactStore(base_dir=outputs, db=db), first, "bundle.json", "shared")
    monkeypatch.chdir(tmp_path)
    record(db, second, "bundle.json", 1, path.relative_to(tmp_path))
    assert client.delete(f"{ROUTE}/{first}").status_code == 200  # nosec B101
    assert path.read_text() == "shared"  # nosec B101


@pytest.mark.parametrize("interrupted", ["publication", "cleanup"])
def test_reopen_after_process_exit_reclaims_owned_files(library, interrupted):
    import subprocess  # nosec B404 - offline test process owns one private database
    import sys

    client, create, service, outputs = library
    session = create("Recover process interruption")
    db = service()._db_for_user("1")
    store = ResearchArtifactStore(base_dir=outputs, db=db)
    saved = [write(store, session, f"report-{i}.md", "saved") for i in range(2)]
    control = write(store, create("Another run"), "bundle.json", "retained")
    script = """
import os, sys
from pathlib import Path
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
mode, database, outputs, session = sys.argv[1:]
store = ResearchArtifactStore(base_dir=outputs, db=ResearchSessionsDB(database))
if mode == "publication":
    install = store._write_bytes_atomically
    def interrupt(path, data):
        install(path, data)
        os._exit(27)
    store._write_bytes_atomically = interrupt
    store.write_text(owner_user_id="1", session_id=session, artifact_name="final.md",
                     content="installed before manifest", phase="packaging", job_id=None)
else:
    unlink = Path.unlink
    def interrupt(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        os._exit(27)
    Path.unlink = interrupt
    store.delete_outputs("1", session)
"""
    result = subprocess.run(  # nosec B603 - literal program and pytest's private paths
        [sys.executable, "-c", script, interrupted, str(db.db_path), str(outputs), session],
        capture_output=True, timeout=25,
    )
    assert result.returncode == 27, result.stderr  # nosec B101
    assert len(list(saved[0].parent.iterdir())) == (3 if interrupted == "publication" else 1)  # nosec B101
    assert client.delete(f"{ROUTE}/{session}").status_code == 200  # nosec B101
    assert not saved[0].parent.exists() and control.read_text() == "retained"  # nosec B101


@pytest.mark.asyncio
async def test_claimed_research_worker_cannot_publish_after_http_deletion(library, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Research import jobs, jobs_worker

    client, create, service, outputs = library
    session = create("Planning run with a claimed job")
    db = service()._db_for_user("1")
    manager = service().get_job_manager()
    job_id = int(db.get_session(session).active_job_id)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: manager)
    entered, release, finished, stop = (asyncio.Event() for _ in range(4))
    write_json = jobs._write_json_artifact

    async def pause_before_publication(store, **artifact):
        entered.set()
        await release.wait()
        try:
            return await write_json(store, **artifact)
        finally:
            finished.set()

    monkeypatch.setattr(jobs, "_write_json_artifact", pause_before_publication)
    worker = asyncio.create_task(jobs_worker.run_research_jobs_worker(
        stop, research_db_path=db.db_path, outputs_dir=outputs
    ))
    try:
        await asyncio.wait_for(entered.wait(), 8)
        assert manager.get_job(job_id)["worker_id"]  # nosec B101
        response = await asyncio.to_thread(client.delete, f"{ROUTE}/{session}")
        assert response.status_code == 200  # nosec B101
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
    finally:
        release.set()
        stop.set()
        await asyncio.wait_for(worker, 8)
    assert db.get_session(session) is None and not db.list_artifacts(session)  # nosec B101
    assert not any(p.is_file() for p in outputs.rglob("*"))  # nosec B101


@pytest.mark.parametrize("owner_first", [True, False])
def test_shared_owned_file_retires_when_last_run_is_deleted(library, tmp_path, monkeypatch, owner_first):
    client, create, service, outputs = library
    owner, reader, third = (create(q) for q in ("Original report", "First reader", "Last reader"))
    db = service()._db_for_user("1")
    shared = write(ResearchArtifactStore(base_dir=outputs, db=db), owner, "final_report.md", "shared")
    outside = tmp_path / "imported-source.md"
    outside.write_text("externally owned")
    for session in (reader, third):
        record(db, session, "final_report.md", 1, shared)
        record(db, session, "imported-source.md", 1, outside)
    for session in ((owner, reader) if owner_first else (reader, owner)):
        assert client.delete(f"{ROUTE}/{session}").status_code == 200  # nosec B101
        assert shared.read_text() == "shared" and outside.exists()  # nosec B101
    with monkeypatch.context() as fault:
        unlink = Path.unlink

        def fail_shared(path, *args, **kwargs):
            if path == shared:
                raise OSError("fixture shared disk unavailable")
            return unlink(path, *args, **kwargs)

        fault.setattr(Path, "unlink", fail_shared)
        assert client.delete(f"{ROUTE}/{third}").status_code == 503  # nosec B101
        assert shared.read_text() == "shared"  # nosec B101
    assert service().delete_run(owner_user_id="1", session_id=third)  # nosec B101
    assert not shared.exists() and outside.read_text() == "externally owned"  # nosec B101


def test_checkpoint_writer_wait_keeps_other_run_reads_available(library, monkeypatch):
    client, create, _, _ = library
    session = create("Read during a writer wait")
    entered, release = Event(), Event()

    def busy_writer(self, **_kwargs):
        from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError

        entered.set()
        assert release.wait(5)  # nosec B101
        raise LockAcquisitionError("fixture publication lock busy")

    monkeypatch.setattr(ResearchService, "approve_checkpoint", busy_writer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        approval = pool.submit(client.post, f"{ROUTE}/{session}/checkpoints/check/patch-and-approve", json={})
        try:
            assert entered.wait(5)  # nosec B101
            assert pool.submit(client.get, f"{ROUTE}/{session}").result(timeout=1).status_code == 200  # nosec B101
        finally:
            release.set()
        assert approval.result(timeout=3).status_code == 503  # nosec B101
