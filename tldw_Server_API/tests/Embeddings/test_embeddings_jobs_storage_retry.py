"""Prove the embedding worker's public status against independent persistent stores."""

import asyncio
import json
import sqlite3
import subprocess  # nosec B404 - isolated interpreter reads the fixture Chroma store
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.Embeddings.services import jobs_worker as worker
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerSDK


class OneJobWorker(WorkerSDK):
    """Stop the normal worker loop after it settles one acquired job."""

    async def run(self, *, handler, **options):
        async def once(job):
            try:
                return await handler(job)
            finally:
                self.stop()

        await super().run(handler=once, **options)


@pytest.fixture
def stores(tmp_path, monkeypatch, authnz_users_db):
    authnz_users_db.touch()
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setenv("EMBEDDINGS_JOBS_QUEUE", "default")
    monkeypatch.setenv("EMBEDDINGS_JOBS_RETRY_BACKOFF_SECONDS", "1")
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "100")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    media_path = tmp_path / "media.db"
    with worker.managed_media_database(client_id="fixture", db_path=str(media_path)) as db:
        media_id, _, _ = db.add_media_with_keywords(
            title="Fixture", url="urn:local:embedding-storage", media_type="article", content="fixture text"
        )
    now = datetime.now(timezone.utc)

    def advance():
        nonlocal now
        now += timedelta(minutes=10)

    jobs = JobManager(db_path=tmp_path / "jobs.db", clock=SimpleNamespace(now_utc=lambda: now))
    root = jobs.create_job(
        domain="embeddings",
        queue="low",
        job_type="embeddings_pipeline",
        payload={"media_id": media_id},
        owner_user_id="43",
    )
    payload = {
        "media_id": media_id,
        "root_job_uuid": root["uuid"],
        "embedding_model": "fixture-model",
        "embedding_provider": "custom",
    }
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "chunks.json").write_text(json.dumps([{"index": 0, "text": "fixture text"}]))
    (artifacts / "embeddings.json").write_text(json.dumps({"embeddings": [[0.2, 0.3, 0.5]]}))

    def enqueue(job_type="embeddings_storage", *, retries=2, **extras):
        return jobs.create_job(
            domain="embeddings",
            queue="default",
            job_type=job_type,
            payload={**payload, **extras},
            owner_user_id="43",
            max_retries=retries,
        )

    def status(row):
        return jobs.get_job_by_uuid(row["uuid"])["status"]

    def media_state():
        with closing(sqlite3.connect(media_path)) as conn:
            return conn.execute(
                "SELECT vector_processing, chunking_status FROM Media WHERE id=?", (media_id,)
            ).fetchone()

    monkeypatch.setattr(worker, "_jobs_manager", lambda: jobs)
    monkeypatch.setattr(worker, "get_user_media_db_path", lambda _owner: str(media_path))
    monkeypatch.setattr(worker, "_artifact_dir", lambda *_: artifacts)
    monkeypatch.setattr(worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(worker, "invalidate_rag_caches", lambda *_, **__: None)
    monkeypatch.setattr(worker, "WorkerSDK", OneJobWorker)
    return SimpleNamespace(
        enqueue=enqueue,
        status=status,
        media=media_state,
        root=root,
        config=config,
        artifacts=artifacts,
        media_id=media_id,
        advance=advance,
        jobs=jobs,
    )


def unavailable(*args, **kwargs):
    raise RuntimeError("fixture persistent store unavailable")


async def run_one():
    await asyncio.wait_for(worker.main(), timeout=15)


@pytest.mark.asyncio
async def test_storage_requeues_without_terminal_publication_then_persists_across_processes(stores, monkeypatch):
    child = stores.enqueue()
    with monkeypatch.context() as outage:
        outage.setattr(chroma.chromadb, "PersistentClient", unavailable)
        await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == ("queued", "queued", (0, "pending"))  # nosec B101
    assert not (stores.artifacts / "storage.json").exists()  # nosec B101
    stores.advance()
    await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == (
        "completed",
        "completed",
        (1, "completed"),
    )  # nosec B101
    assert json.loads((stores.artifacts / "storage.json").read_text())["embedding_count"] == 1  # nosec B101
    read = """
import json, sys
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
with ChromaDBManager(user_id="43", user_embedding_config=json.loads(sys.argv[1])) as manager:
    print(json.dumps(manager.get_collection("user_43_media_embeddings").get(ids=[sys.argv[2]])["ids"]))
"""
    expected = f"media_{stores.media_id}_chunk_0"
    proc = subprocess.run(  # nosec B603
        [sys.executable, "-c", read, json.dumps(stores.config), expected],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == [expected]  # nosec B101


@pytest.mark.asyncio
async def test_exhausted_storage_failure_publishes_after_the_real_final_lease(stores, monkeypatch):
    child = stores.enqueue(retries=1)
    monkeypatch.setattr(chroma.chromadb, "PersistentClient", unavailable)
    await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == ("queued", "queued", (0, "pending"))  # nosec B101
    stores.advance()
    await run_one()
    assert stores.status(child) == stores.status(stores.root) == "failed"  # nosec B101
    assert stores.media()[0] == -1  # nosec B101
    assert not (stores.artifacts / "storage.json").exists()  # nosec B101


@pytest.mark.asyncio
async def test_permanent_validation_failure_and_its_publication_follow_stage_settlement(stores):
    child = stores.enqueue(retries=3)
    (stores.artifacts / "embeddings.json").unlink()
    await run_one()
    assert stores.status(child) == stores.status(stores.root) == "failed"  # nosec B101
    assert stores.media()[0] == -1  # nosec B101


@pytest.mark.asyncio
async def test_rejected_failure_settlement_leaves_root_and_media_unchanged(stores, monkeypatch):
    child = stores.enqueue()
    (stores.artifacts / "chunks.json").unlink()
    real_fail = stores.jobs.fail_job

    def rejected(job_id, *args, **kwargs):
        return False if job_id == child["id"] else real_fail(job_id, *args, **kwargs)

    monkeypatch.setattr(stores.jobs, "fail_job", rejected)
    await run_one()
    assert (stores.status(stores.root), stores.media()) == ("queued", (0, "pending"))  # nosec B101


@pytest.mark.asyncio
async def test_custom_failure_leaves_media_untouched_and_explicit_stub_job_completes(stores):
    custom = stores.enqueue(
        "content_embeddings",
        collection_name="fixture",
        document_id="doc",
        embedding_provider="voyage",
        embedding_model="voyage-3",
    )
    await run_one()
    assert stores.status(custom) == stores.status(stores.root) == "failed"  # nosec B101
    assert stores.media() == (0, "pending")  # nosec B101
    stores.config["chroma_client_settings"] = {"backend": "stub"}
    stub = stores.enqueue(root_job_uuid=None)
    await run_one()
    assert stores.status(stub) == "completed"  # nosec B101


@pytest.mark.asyncio
async def test_custom_document_retries_storage_and_completes_without_media_changes(stores, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    async def vectors(**_kwargs):
        return [[0.2, 0.3, 0.5]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", vectors)
    child = stores.enqueue(
        "content_embeddings", content="custom fixture", collection_name="fixture_docs", document_id="fixture-document"
    )
    with monkeypatch.context() as outage:
        outage.setattr(chroma.chromadb, "PersistentClient", unavailable)
        await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == ("queued", "queued", (0, "pending"))  # nosec B101
    stores.advance()
    await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == (
        "completed",
        "completed",
        (0, "pending"),
    )  # nosec B101
    with chroma.ChromaDBManager(user_id="43", user_embedding_config=stores.config) as manager:
        assert manager.get_collection("fixture_docs").count() == 1  # nosec B101


@pytest.mark.parametrize(
    ("case_kind", "owner_user_id", "multi_user"),
    [
        ("missing_media_id", "43", False),
        ("invalid_media_id", "43", False),
        ("missing_owner_user_id", None, True),
    ],
)
def test_publish_terminal_failure_fails_root_when_payload_identity_is_invalid(
    stores, monkeypatch, case_kind, owner_user_id, multi_user
):
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    payload = {"root_job_uuid": stores.root["uuid"]}
    if case_kind == "invalid_media_id":
        payload["media_id"] = "not-an-int"
    elif case_kind == "missing_owner_user_id":
        payload["media_id"] = stores.media_id

    job = {
        "id": 999,
        "job_type": "embeddings_storage",
        "payload": payload,
        "owner_user_id": owner_user_id,
    }
    if multi_user:
        try:
            with monkeypatch.context() as mp:
                mp.setenv("AUTH_MODE", "multi_user")
                reset_settings()
                worker._publish_terminal_failure(job, RuntimeError("terminal failure"))
        finally:
            reset_settings()
    else:
        worker._publish_terminal_failure(job, RuntimeError("terminal failure"))

    root_row = stores.jobs.get_job_by_uuid(stores.root["uuid"])
    assert root_row["status"] == "failed"  # nosec B101
    assert root_row["error_message"] == "terminal failure"  # nosec B101
    assert stores.media() == (0, "pending")  # nosec B101


@pytest.mark.asyncio
async def test_receipt_interruption_replays_committed_media_generation(stores, monkeypatch):
    """An unacknowledged storage checkpoint must not duplicate committed vectors."""
    child = stores.enqueue()
    receipt = stores.artifacts / "storage.json"
    replace = worker.os.replace

    def interrupt_receipt(src, dst):
        if dst == receipt:
            raise OSError("fixture interrupted receipt publication")
        return replace(src, dst)

    with monkeypatch.context() as outage:
        outage.setattr(worker.os, "replace", interrupt_receipt)
        await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == ("queued", "queued", (0, "pending"))
    assert not receipt.exists()
    assert {p.name for p in stores.artifacts.iterdir()} == {"chunks.json", "embeddings.json", "media-generation"}
    with chroma.ChromaDBManager(user_id="43", user_embedding_config=stores.config) as manager:
        assert manager.get_collection("user_43_media_embeddings").count() == 1

    stores.advance()
    await run_one()
    assert (stores.status(child), stores.status(stores.root), stores.media()) == (
        "completed", "completed", (1, "completed")
    )
    assert json.loads(receipt.read_text())["embedding_count"] == 1
    with chroma.ChromaDBManager(user_id="43", user_embedding_config=stores.config) as manager:
        assert manager.get_collection("user_43_media_embeddings").count() == 1
