"""Exercise vector batch polling against real, independent per-user databases."""

import asyncio
import sqlite3
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vs
from tldw_Server_API.app.core.Embeddings import vector_store_batches_db as batches

PREFIX = "/vector_stores/vs_x/vectors/batches"
BODY = {"records": [{"id": "a", "values": [0.1, 0.2]}]}


@pytest.fixture()
def upsert(monkeypatch, tmp_path):
    monkeypatch.setattr(batches, "get_db_path", lambda uid: tmp_path / f"{uid}.db")
    write = AsyncMock(return_value={"upserted": 1})
    monkeypatch.setattr(vs, "upsert_vectors", write)
    return write


def _worker(uid: int) -> TestClient:
    app = FastAPI()
    app.include_router(vs.router)
    app.dependency_overrides[vs.get_request_user] = lambda: SimpleNamespace(id=uid)
    return TestClient(app)


@pytest.mark.integration
def test_post_and_poll_share_the_durable_record(upsert):
    with _worker(7) as owner, _worker(9) as other:
        response = owner.post(PREFIX, json=BODY)
        assert response.status_code == 200
        batch = response.json()
        assert batch["id"].startswith("vsb_")
        path = f"{PREFIX}/{batch['id']}"
        assert other.get(path).status_code == 404
        assert owner.get(path.replace("vs_x", "vs_y")).status_code == 404
        assert owner.get(path).json() == batch == batches.get_batch(batch["id"], "7")
        assert batch["meta"] == {"records": 1}
        assert batch["store_id"] == "vs_x"
        assert batch["status"] == "completed"
        assert batch["upserted"] == 1
    with _worker(7) as fresh:
        assert fresh.get(path).json() == batch


@pytest.mark.integration
def test_existing_history_checks_both_parents(upsert):
    for uid, store in ((7, "vs_x"), (9, "vs_y")):
        batches.create_batch("vsb_1", store, str(uid), meta={"source": "import"})
    for uid, store, wrong_store in ((7, "vs_x", "vs_y"), (9, "vs_y", "vs_x")):
        with _worker(uid) as client:
            path = f"{PREFIX}/vsb_1"
            record = client.get(path.replace("vs_x", store)).json()
            assert record == batches.get_batch("vsb_1", str(uid))
            assert record["status"] == "processing"
            assert client.get(path.replace("vs_x", wrong_store)).status_code == 404
            assert client.get(f"{PREFIX}/missing").status_code == 404


@pytest.mark.unit
@pytest.mark.parametrize("stamp", [None, "9"])
async def test_mismatched_or_unstamped_owner_is_not_served(monkeypatch, stamp):
    record = {"id": "vsb_1", "store_id": "vs_x", "user_id": stamp}
    monkeypatch.setattr(batches, "get_batch", lambda *args, **kwargs: record)
    with pytest.raises(HTTPException) as exc:
        await vs.get_batch_status("vs_x", "vsb_1", SimpleNamespace(id=7))
    assert exc.value.status_code == 404


@pytest.mark.integration
def test_repeated_posts_never_mask_another_workers_updates(upsert):
    with _worker(7) as client:
        ids = [client.post(PREFIX, json=BODY).json()["id"] for _ in range(32)]
        assert batches.count_batches("7") == len(ids)
        for bid in ids:
            batches.update_batch(bid, "7", meta={"worker": "remote"})
            assert client.get(f"{PREFIX}/{bid}").json()["meta"] == {"worker": "remote"}


@pytest.mark.integration
def test_creation_failure_stops_before_vector_write(upsert, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("batch storage unavailable")

    monkeypatch.setattr(batches, "create_batch", unavailable)
    with _worker(7) as client:
        response = client.post(PREFIX, json=BODY)
    upsert.assert_not_awaited()
    assert response.status_code == 503


@pytest.mark.integration
def test_completion_failure_does_not_claim_durable_success(upsert, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("batch storage unavailable")

    monkeypatch.setattr(batches, "update_batch", unavailable)
    with _worker(7) as client:
        response = client.post(PREFIX, json=BODY)
    upsert.assert_awaited_once()
    assert response.status_code == 500
    (batch,) = batches.list_batches("7")
    assert batch["id"] in response.text


@pytest.mark.integration
def test_poll_reports_storage_errors_separately_from_missing_records(upsert, monkeypatch):
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("private database path")

    monkeypatch.setattr(batches, "get_batch", unavailable)
    with _worker(7) as client:
        response = client.get(f"{PREFIX}/vsb_1")
    assert response.status_code == 503
    assert "private database path" not in response.text


@pytest.mark.integration
def test_failed_status_write_preserves_original_refusal(upsert, monkeypatch):
    upsert.side_effect = HTTPException(422, detail="Invalid vector")

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("private database path")

    monkeypatch.setattr(batches, "update_batch", unavailable)
    with _worker(7) as client:
        response = client.post(PREFIX, json=BODY)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid vector"}


@pytest.mark.integration
@pytest.mark.parametrize("acknowledged", [False, True])
async def test_cancelled_request_preserves_write_outcome(upsert, acknowledged):
    with anyio.CancelScope() as scope:

        async def cancel_in_provider(**kwargs):
            scope.cancel()
            if not acknowledged:
                await anyio.sleep(0)
            return {"upserted": 1}

        upsert.side_effect = cancel_in_provider
        await vs.upsert_vectors_batch("vs_x", vs.UpsertVectorsRequest(**BODY), SimpleNamespace(id=7))
    assert scope.cancelled_caught
    (row,) = batches.list_batches("7")
    assert row["status"] == ("completed" if acknowledged else "failed")
    assert row["upserted"] == int(acknowledged)
    assert row["error"] == (None if acknowledged else "Vector batch upsert cancelled")


@pytest.mark.integration
async def test_cancelled_creation_waits_for_late_insert_before_marking_failed(upsert, monkeypatch):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    create = batches.create_batch

    def slow_insert(**kwargs):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(timeout=5)
            create(**kwargs)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(batches, "create_batch", slow_insert)
    task = asyncio.create_task(vs.upsert_vectors_batch("vs_x", vs.UpsertVectorsRequest(**BODY), SimpleNamespace(id=7)))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        release.set()
    upsert.assert_not_awaited()
    (row,) = batches.list_batches("7")
    assert row["status"] == "failed"


@pytest.mark.integration
async def test_unexpected_adapter_error_is_recorded_and_reraised(upsert):
    upsert.side_effect = sqlite3.OperationalError("provider failed")
    with pytest.raises(sqlite3.OperationalError, match="provider failed"):
        await vs.upsert_vectors_batch("vs_x", vs.UpsertVectorsRequest(**BODY), SimpleNamespace(id=7))
    (row,) = batches.list_batches("7")
    assert row["status"] == "failed"
    assert row["error"] == "Vector batch upsert failed"


@pytest.mark.integration
def test_batch_history_releases_handles_without_garbage_collection(upsert, monkeypatch):
    opened = []
    connect = batches._connect

    def capture(uid):
        connection = connect(uid)
        opened.append(connection)
        return connection

    monkeypatch.setattr(batches, "_connect", capture)
    with _worker(7) as client:
        row = client.post(PREFIX, json=BODY).json()
        assert client.get(f"{PREFIX}/{row['id']}").json() == row
    assert batches.list_batches("7") == [row]
    assert batches.count_batches("7") == 1
    assert opened
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.cursor()
