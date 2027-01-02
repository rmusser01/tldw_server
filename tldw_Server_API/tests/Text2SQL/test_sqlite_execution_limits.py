"""Exercise pending SQLite work and bounded result projection using local fixtures."""

import asyncio
import base64
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import text2sql
from tldw_Server_API.app.core.RAG.rag_service import transport as rag_transport
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import SQLRetriever
from tldw_Server_API.app.core.Text2SQL import executor
from tldw_Server_API.app.core.Text2SQL.service import Text2SQLCoreService


class _Connection:
    """Simulate SQLite work that keeps running after its caller is cancelled."""

    description = (("left",), ("right",))

    def __init__(self, *, block: str = "execute") -> None:
        self.block = block
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.events: list[str] = []
        self.reads = 0
        self.interval = 0
        self.worker: asyncio.Task[bool] | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.events.append("close")
        self.release.set()
        if self.worker:
            await self.worker

    async def set_progress_handler(self, handler: Callable[[], int], interval: int):
        self.progress = handler
        self.interval = interval

    async def interrupt(self):
        self.events.append("interrupt")
        self.release.set()

    async def execute(self, statement: str):
        if statement == "PRAGMA query_only = ON":
            self.events.append("query_only")
        elif self.block == "execute":
            await self._run_worker()
        return self

    async def _run_worker(self):
        self.worker = asyncio.create_task(self.release.wait())
        self.started.set()
        await asyncio.shield(self.worker)

    async def close(self):
        self.events.append("close_cursor")

    async def fetchone(self):
        if self.block == "fetch":
            await self._run_worker()
        self.reads += 1
        if self.reads > 500:
            return None
        return ("🦊" * 700, b"\xff" * 5000)

    async def fetchmany(self, _count: int):
        pytest.fail("a batch of unbounded cells was requested")


def _install(monkeypatch: pytest.MonkeyPatch, connection: _Connection) -> None:
    def connect(database: str, **kwargs: Any):
        assert database.endswith("?mode=ro") and kwargs["uri"] is True  # nosec B101
        return connection

    monkeypatch.setattr(executor.aiosqlite, "connect", connect)


async def _query(path: Path, sql: str, *, timeout_ms: int = 5000):
    return await text2sql.query_text2sql(
        text2sql.Text2SQLRequest(query=sql, target_id="media_db", timeout_ms=timeout_ms),
        current_user=text2sql.User(id=1, username="example", permissions=["sql.read", "sql.target:media_db"]),
        media_db=SimpleNamespace(db_path=path),
    )


@pytest.mark.asyncio
async def test_timeout_interrupts_before_close_and_maps_to_504(tmp_path, monkeypatch):
    connection = _Connection()
    _install(monkeypatch, connection)
    with pytest.raises(HTTPException) as error:
        await asyncio.wait_for(_query(tmp_path / "read.db", "SELECT 1", timeout_ms=100), timeout=2)
    assert error.value.status_code == 504 and error.value.detail["code"] == "sql_timeout"  # nosec B101
    assert connection.events == ["query_only", "interrupt", "close"]  # nosec B101
    assert connection.interval == 1000 and connection.worker.done() and connection.progress()  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["execute", "fetch"])
async def test_cancelled_caller_interrupts_before_cleanup(monkeypatch, stage):
    connection = _Connection(block=stage)
    _install(monkeypatch, connection)
    task = asyncio.create_task(
        executor.SqliteReadOnlyExecutor("test.db").execute("SELECT 1", timeout_ms=5000, max_rows=1)
    )
    await asyncio.wait_for(connection.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    cleanup = ["close_cursor", "close"] if stage == "fetch" else ["close"]
    assert connection.events == ["query_only", "interrupt", *cleanup]  # nosec B101
    assert connection.interval == 1000 and connection.worker.done() and connection.progress()  # nosec B101


@pytest.mark.asyncio
async def test_incremental_fetch_stops_at_first_row_over_serialized_budget(monkeypatch):
    connection = _Connection(block="none")
    _install(monkeypatch, connection)
    service = Text2SQLCoreService(
        generator=text2sql._PassThroughSqlGenerator(), executor=executor.SqliteReadOnlyExecutor("wide.db")
    )
    result = await service.generate_and_execute(query="SELECT 1", target_id="media_db", max_rows=500)
    payload = {"columns": result["columns"], "rows": result["rows"]}
    assert 0 < result["row_count"] == connection.reads - 1 < 500  # nosec B101
    assert len(json.dumps(payload)) <= 1024 * 1024  # nosec B101
    assert result["truncated"] and result["row_count_total"] is None  # nosec B101
    budget = result["guardrail"]["result_budget"]
    assert budget["rows_truncated"] and budget["cells_truncated"] == 2 * len(result["rows"])  # nosec B101
    payload["rows"].append(payload["rows"][0])
    assert len(json.dumps(payload)) > 1024 * 1024  # nosec B101


@pytest.mark.asyncio
async def test_rest_and_rag_preserve_unicode_and_encode_blob_prefixes(tmp_path, monkeypatch):
    path = tmp_path / "values.db"
    text = "🦊" * 300_000
    blob = b"\xff\x00" * 500
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE samples(body TEXT, data BLOB, short BLOB)")
        db.execute("INSERT INTO samples VALUES (?, ?, ?)", (text, blob, blob[:1]))
    monkeypatch.setattr(rag_transport, "log_rag_queries_for_org_context", AsyncMock())
    sql = "SELECT body AS value, data AS value, short AS value_2 FROM samples"
    response = await _query(path, sql)
    item = json.loads(response.model_dump_json())
    assert item["columns"] == ["value", "value_3", "value_2"]  # nosec B101
    row = item["rows"][0]
    assert row["value"] == text[:512]  # nosec B101
    assert base64.b64decode(row["value_3"]["base64"]) == blob[:384]  # nosec B101
    assert row["value_2"] == {"base64": "/w=="}  # nosec B101
    assert item["truncated"]  # nosec B101
    budget = item["guardrail"]["result_budget"]
    assert budget["cells_truncated"] == 2 and not budget["rows_truncated"]  # nosec B101
    docs = await SQLRetriever(str(path)).retrieve(sql)
    assert json.loads(docs[0].content) == row  # nosec B101
    rag_budget = docs[0].metadata["guardrail"]["result_budget"]
    assert rag_budget["cells_truncated"] == 2 and not rag_budget["rows_truncated"]  # nosec B101
    assert docs[0].metadata["truncated"]  # nosec B101


@pytest.mark.asyncio
async def test_sqlite_rejects_oversized_native_values(tmp_path, monkeypatch):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    monkeypatch.setattr(rag_transport, "log_rag_queries_for_org_context", AsyncMock())
    with pytest.raises(HTTPException) as error:
        await _query(path, "SELECT zeroblob(8388609) AS payload")
    assert error.value.status_code == 413  # nosec B101
    assert error.value.detail["code"] == "sql_result_too_large"  # nosec B101
    docs = await SQLRetriever(str(path)).retrieve("SELECT zeroblob(8388609) AS payload")
    assert docs == []  # nosec B101


@pytest.mark.asyncio
async def test_native_progress_deadline_maps_interrupt_to_timeout(tmp_path, monkeypatch):
    """Make only the worker observe the deadline, without racing the event-loop timer."""
    path = tmp_path / "readings.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE readings (value INTEGER)")
        db.executemany("INSERT INTO readings VALUES (?)", ((n,) for n in range(1000)))
    loop_thread = threading.get_ident()
    reader = executor.SqliteReadOnlyExecutor(str(path))
    with monkeypatch.context() as patch:
        patch.setattr(executor, "monotonic", lambda: 0 if threading.get_ident() == loop_thread else 10)
        with pytest.raises(TimeoutError) as error:
            await reader.execute("SELECT SUM(value) FROM readings", timeout_ms=5000, max_rows=1)
        assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT  # nosec B101
    result = await reader.execute("SELECT SUM(value) AS total FROM readings", timeout_ms=5000, max_rows=1)
    assert result["rows"] == [{"total": 499500}]  # nosec B101


@pytest.mark.asyncio
async def test_connection_open_respects_timeout(monkeypatch):
    class _PendingConnection(_Connection):
        async def __aenter__(self):
            await self.release.wait()

    _install(monkeypatch, _PendingConnection())
    reader = executor.SqliteReadOnlyExecutor("test.db")
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1) as guard:
            await reader.execute("SELECT 1", timeout_ms=100, max_rows=1)
    assert not guard.expired()  # nosec B101


@pytest.mark.asyncio
async def test_exact_json_limit_and_oversized_column_names(tmp_path, monkeypatch):
    path = tmp_path / "bounds.db"
    sqlite3.connect(path).close()
    reader = executor.SqliteReadOnlyExecutor(str(path))
    size = len(json.dumps({"columns": ["id"], "rows": [{"id": 1}]}))
    for allowance, count in ((size, 1), (size - 1, 0)):
        monkeypatch.setattr(executor, "MAX_RESULT_BYTES", allowance)
        result = await reader.execute("SELECT 1 AS id", timeout_ms=5000, max_rows=1)
        assert result["columns"] == ["id"]  # nosec B101
        assert result["row_count"] == count  # nosec B101
        assert result["truncated"] is (count == 0)  # nosec B101
    with pytest.raises(executor.SqlResultTooLarge):
        await reader.execute("SELECT 1 AS a_column_too_long_for_the_envelope", timeout_ms=5000, max_rows=1)
