"""Regression tests for Batch K-3 retro review fixes (#5302 #5205 #5140 #5133 #5111 #5079 #5031 #5161)."""

from __future__ import annotations

import asyncio
from datetime import datetime
import gc
import gzip
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from mcp_unified.federation.process_policy import (
    StdioProcessPolicy,
    StdioProcessPolicyViolation,
    validate_stdio_process_policy,
)
from mcp_unified.federation.stdio_transport import StdioExternalTransport
from mcp_unified.smoke.exceptions import McpSmokeTransportError
from mcp_unified.smoke.real_llm import InvalidCompletionError, call_openai_compatible
from mcp_unified.smoke.transports import LiveHttpTransport, LiveWebSocketTransport
from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService
from tldw_Server_API.app.core.Chunking.auto_boundary_assistant import _extract_llm_response_text
from tldw_Server_API.app.core.DB_Management.chacha import schema_bootstrap, sqlite_schema
from tldw_Server_API.app.core.DB_Management.router_quota import key_budget_query, rotation_lineage_query
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exceptions import ResponseTooLargeError
from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import fetch_image_bytes
from tldw_Server_API.app.core.Image_Generation.adapters.image_operation import ImageOperation
from tldw_Server_API.app.core.Image_Generation.adapters.modelstudio_image_adapter import ModelStudioImageAdapter
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError
from tldw_Server_API.app.core.LLM_Calls.provider_results import (
    _extract_text_from_upstream_sse,
    extract_response_content,
)
from tldw_Server_API.app.core.MCP_unified.external_servers.transports.websocket_adapter import (
    WebSocketExternalMCPAdapter,
)
from tldw_Server_API.app.services import workflows_artifact_gc_service as gc_svc

pytestmark = pytest.mark.unit


# --- PR #5302: ChaCha savepoint BaseException rollback & unlocked preflight fallthrough ---


def test_chacha_flashcard_fts_savepoint_rolls_back_on_keyboard_interrupt() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE flashcards(id INTEGER PRIMARY KEY, front_search TEXT, back_search TEXT, notes_search TEXT, deleted INTEGER)"
    )
    conn.execute("CREATE VIRTUAL TABLE flashcards_fts USING fts5(front_search, back_search, notes_search)")
    conn.commit()

    class _InterruptingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        @property
        def in_transaction(self) -> bool:
            return self._inner.in_transaction

        def execute(self, sql: str, *args: Any):
            if "INSERT INTO flashcards_fts" in sql:
                raise KeyboardInterrupt("simulated interrupt")
            return self._inner.execute(sql, *args)

    with pytest.raises(KeyboardInterrupt):
        sqlite_schema._ensure_flashcard_fts_triggers_sqlite(None, _InterruptingConn(conn))  # type: ignore[arg-type]  # test wrapper
    row = conn.execute("SELECT name FROM sqlite_master WHERE name='flashcards_fts'").fetchone()
    assert row is not None
    conn.close()


def test_chacha_unlocked_preflight_falls_through_on_file_change_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "chacha.db"
    db_file.write_bytes(b"placeholder")
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    def _racing_preflight(*_a: Any, **_kw: Any) -> bool:
        raise SchemaError("SQLite files changed during the schema preflight. Retry initialization.")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.chacha.migrations.sync_history.preflight_sqlite_file",
        _racing_preflight,
    )
    ctx = SimpleNamespace(code_schema_version=102)
    assert schema_bootstrap._sqlite_repairs_current(ctx, db_file, unlocked=True) is False
    with pytest.raises(SchemaError):
        schema_bootstrap._sqlite_repairs_current(ctx, db_file, unlocked=False)


# --- PR #5205: provider_results empty/SSE blocks & DocumentGenerator blank rejection ---


def test_provider_results_normalizes_empty_and_sse_block_lists() -> None:
    assert extract_response_content({"choices": [{"message": {"content": ""}}]}) is None
    assert extract_response_content({"choices": [{"message": {"content": [{"type": "text", "text": ""}]}}]}) is None
    assert _extract_llm_response_text({"choices": [{"message": {"content": ""}}]}) == ""

    sse_frame = 'data: {"choices":[{"delta":{"content":[{"type":"text","text":"hello"},{"type":"image_url","url":"x"}]}}]}\n\n'
    text, err, done = _extract_text_from_upstream_sse(sse_frame)
    assert (text, err, done) == ("hello", None, False)

    non_text_sse = 'data: {"choices":[{"delta":{"content":[{"type":"image_url","url":"x"}]}}]}\n\n'
    text2, err2, done2 = _extract_text_from_upstream_sse(non_text_sse)
    assert (text2, err2, done2) == (None, None, False)


def test_document_generator_rejects_empty_and_whitespace_content(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError

    svc = object.__new__(DocumentGeneratorService)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.document_generator.chat_api_call",
        lambda **_kw: {"choices": [{"message": {"content": "   \n\t "}}]},
    )
    with pytest.raises(ChatAPIError, match="empty document content"):
        svc._call_llm(provider="openai", model="gpt-4o", api_key="k", system_prompt="s", user_prompt="u")


# --- PR #5140: Bounded decompression & RecursionError containment ---


@pytest.mark.asyncio
async def test_smoke_http_and_real_llm_bound_gzip_bomb_and_catch_recursion_error() -> None:
    class _ChunkedAsyncStream(httpx.AsyncByteStream):
        def __init__(self, data: bytes, chunk_size: int = 1024) -> None:
            self._data = data
            self._chunk_size = chunk_size

        async def __aiter__(self):
            for idx in range(0, len(self._data), self._chunk_size):
                yield self._data[idx : idx + self._chunk_size]

    bomb = gzip.compress(b"A" * (256 * 1024))

    def _bomb_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept-encoding") == "identity"
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_ChunkedAsyncStream(bomb))

    client = httpx.AsyncClient(transport=httpx.MockTransport(_bomb_handler))
    try:
        transport = LiveHttpTransport("http://example.test/mcp", response_max_bytes=1024)
        transport._client = client
        with pytest.raises(McpSmokeTransportError) as exc_info:
            await transport.request({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert "response_too_large" in exc_info.value.reason_code

        with pytest.raises(ValueError, match="size bound"):
            await call_openai_compatible(api_key="k", prompt="hi", base_url="http://example.test", http_client=client)
    finally:
        await client.aclose()

    deep_json = b"[" * 4000 + b"]" * 4000

    def _deep_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkedAsyncStream(deep_json))

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(_deep_handler))
    try:
        with pytest.raises(InvalidCompletionError):
            await call_openai_compatible(api_key="k", prompt="hi", base_url="http://example.test", http_client=client2)
    finally:
        await client2.aclose()

    trailing_gzip = gzip.compress(b'{"ok": true}') + b"trailing-garbage"

    def _trailing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_ChunkedAsyncStream(trailing_gzip))

    client3 = httpx.AsyncClient(transport=httpx.MockTransport(_trailing_handler))
    try:
        transport3 = LiveHttpTransport("http://example.test/mcp", response_max_bytes=1024)
        transport3._client = client3
        with pytest.raises(McpSmokeTransportError) as exc_trailing:
            await transport3.request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert exc_trailing.value.reason_code == "transport_invalid_encoding"
        with pytest.raises(ValueError, match="trailing data"):
            await call_openai_compatible(api_key="k", prompt="hi", base_url="http://example.test", http_client=client3)
    finally:
        await client3.aclose()


# --- PR #5133: Stdio cleanup task tracking & WebSocket future retrieval ---


@pytest.mark.asyncio
async def test_stdio_transport_close_awaits_background_cleanup_task() -> None:
    import sys

    policy = StdioProcessPolicy(allowed_executables=(sys.executable,))
    with pytest.raises(StdioProcessPolicyViolation):
        validate_stdio_process_policy(
            server_id="s1",
            command=("   ", "--arg"),
            cwd=None,
            env_allowlist=(),
            policy=policy,
        )

    from mcp_unified.storage.models import ExternalServerDefinition

    transport = StdioExternalTransport(
        ExternalServerDefinition(id="s1", name="s1", transport="stdio", command=[sys.executable, "-V"]),
        process_policy=policy,
    )
    finished = False

    async def _slow_wait() -> int:
        nonlocal finished
        await asyncio.sleep(0.02)
        finished = True
        return 0

    proc = SimpleNamespace(returncode=None, stdin=None, terminate=lambda: None, kill=lambda: None, wait=_slow_wait)
    transport._proc = proc  # type: ignore[assignment]  # test stub process
    transport._schedule_process_cleanup(proc)  # type: ignore[arg-type]  # test stub process
    await transport.close()
    assert finished is True
    assert not transport._cleanup_tasks


@pytest.mark.asyncio
async def test_websocket_transports_do_not_leak_unretrieved_future_exceptions() -> None:
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    try:
        ws_transport = LiveWebSocketTransport("ws://example.test/mcp")
        fut = loop.create_future()
        ws_transport._pending[1] = fut
        ws_transport._fail_pending(McpSmokeTransportError("transport_closed", "closed"))
        assert fut.done() and isinstance(fut.exception(), McpSmokeTransportError)
        ws_transport._discard_pending([1], [fut])
        assert ws_transport._pending == {}

        adapter = object.__new__(WebSocketExternalMCPAdapter)
        adapter._pending = {}
        adapter._send_lock = asyncio.Lock()
        adapter._connected = True
        adapter._next_request_id = 1
        adapter.server_id = "s1"
        adapter.server_config = SimpleNamespace(timeouts=SimpleNamespace(request_seconds=1.0))

        async def _failing_send(_data: str) -> None:
            adapter._fail_pending(RuntimeError("disconnect"))
            raise RuntimeError("send failed")

        adapter._ws = SimpleNamespace(send=_failing_send)  # type: ignore[assignment]  # test stub socket
        adapter._ensure_connected = AsyncMock(return_value=adapter._ws)
        with pytest.raises(RuntimeError, match="send failed"):
            await adapter._jsonrpc_request("tools/list", {})
        assert adapter._pending == {}

        del fut
        gc.collect()
        await asyncio.sleep(0)
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prev_handler)


# --- PR #5111: fetch_image_bytes max_bytes/ResponseTooLargeError & Model Studio redirect allowlist ---


def test_fetch_image_bytes_deadline_max_bytes_and_redirect_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ImageGenerationError, match="positive max_bytes"):
        fetch_image_bytes("https://example.test/img.png", timeout=1.0, deadline=10.0, max_bytes=None)

    def _oversize_fetch(**_kw: Any) -> Any:
        raise ResponseTooLargeError("Response exceeds max_response_bytes limit")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils.fetch",
        _oversize_fetch,
    )
    with pytest.raises(ImageGenerationError, match="image content too large"):
        fetch_image_bytes("https://example.test/img.png", timeout=1.0, deadline=10.0, max_bytes=128)

    def _redirect_fetch(**kw: Any) -> Any:
        assert kw["allow_redirects"] is False
        return SimpleNamespace(
            status_code=302,
            headers={"location": "https://evil.example/steal.png"},
            url=kw["url"],
            content=b"",
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils.fetch",
        _redirect_fetch,
    )
    seen_hops: list[str] = []

    def _validator(u: str) -> None:
        seen_hops.append(u)
        if "evil.example" in u:
            raise ImageGenerationError("Model Studio returned unsupported image URL host")

    with pytest.raises(ImageGenerationError, match="unsupported image URL host"):
        fetch_image_bytes(
            "https://bucket.aliyuncs.com/a.png",
            timeout=1.0,
            deadline=10.0,
            max_bytes=128,
            url_validator=_validator,
        )
    assert seen_hops == ["https://bucket.aliyuncs.com/a.png", "https://evil.example/steal.png"]


def test_image_operation_json_limit_headroom_and_modelstudio_expiry() -> None:
    now = [100.0]
    op = ImageOperation("Model Studio", timeout=5.0, max_bytes=4_000_000, clock=lambda: now[0])
    captured: dict[str, Any] = {}

    def _fake_fetch(**kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {"ok": True}

    assert op.request_json(_fake_fetch, "submit failed") == {"ok": True}
    assert captured["max_response_bytes"] >= 5_600_000

    adapter = object.__new__(ModelStudioImageAdapter)
    now[0] = 200.0
    with pytest.raises(ImageGenerationError, match="timed out"):
        adapter._validate_remote_image_url("https://bucket.aliyuncs.com/a.png?sig=secret", op)


# --- PR #5079: router_quota sargable SQL & no user_id inner join drop ---


def test_router_quota_query_sargable_and_no_api_keys_join() -> None:
    now = datetime(2026, 6, 15, 12, 0, 0)  # naive UTC accepted
    pg_sql, pg_params = key_budget_query(True, [1, 2], now)
    assert "JOIN api_keys" not in pg_sql
    assert "l.ts >= $1 AND l.ts < $4" in pg_sql
    assert "l.ts >= $3 AND l.ts < $4" in pg_sql
    assert len(pg_params) == 5

    sq_sql, sq_params = key_budget_query(False, [1, 2], now)
    assert "JOIN api_keys" not in sq_sql
    assert "AND l.ts >= ? AND l.ts < ?" in sq_sql
    assert len(sq_params) == 7

    lin_sql, lin_params = rotation_lineage_query(False, 10, 9)
    assert "WITH RECURSIVE lineage" in lin_sql
    assert lin_params == [10, 9]

    with pytest.raises(ValueError, match="non-empty"):
        key_budget_query(False, [], now)

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE api_keys (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            is_virtual INTEGER NOT NULL,
            status TEXT NOT NULL,
            rotated_from INTEGER,
            rotated_to INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE llm_usage_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            total_tokens INTEGER NOT NULL,
            total_cost_usd REAL NOT NULL
        )
        """
    )
    # Multi-hop reciprocal chain: 8 -> 9 -> 10, plus broken chain 20 -> 19 (non-reciprocal).
    conn.executemany(
        "INSERT INTO api_keys(id, user_id, is_virtual, status, rotated_from, rotated_to) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (8, 1, 1, "rotated", None, 9),
            (9, 1, 1, "rotated", 8, 10),
            (10, 1, 1, "active", 9, None),
            (19, 1, 1, "rotated", None, None),
            (20, 1, 1, "active", 19, None),
        ],
    )
    conn.executemany(
        "INSERT INTO llm_usage_log(key_id, ts, total_tokens, total_cost_usd) VALUES (?, ?, ?, ?)",
        [
            (8, "2026-06-14T23:59:59.999999+00:00", 100, 0.10),
            (9, "2026-06-15T00:00:00.000001+00:00", 200, 0.20),
            (10, "2026-06-15T23:59:59.999999+00:00", 300, 0.30),
        ],
    )
    rows = conn.execute(lin_sql, lin_params).fetchall()
    assert sorted(r[0] for r in rows) == [8, 9, 10]
    assert rows[0][1] == 8

    broken_sql, broken_params = rotation_lineage_query(False, 20, 19)
    broken_rows = conn.execute(broken_sql, broken_params).fetchall()
    assert broken_rows == [(20, None)]

    bud_sql, bud_params = key_budget_query(False, [8, 9, 10], datetime(2026, 6, 15, 23, 59, 59))
    bud_rows = {r[0]: r[1:] for r in conn.execute(bud_sql, bud_params).fetchall()}
    assert bud_rows[8][0] == 100 and (bud_rows[8][1] or 0) == 0
    assert bud_rows[9][0] == 200 and bud_rows[9][1] == 200
    assert (bud_rows[10][0] or 0) == 0 and bud_rows[10][1] == 300
    conn.close()


# --- PR #5031: workflow artifact GC multi-source workdir, canonical_path aliases, retained outcome ---


def test_workflow_artifact_gc_canonical_path_aliases_and_retained_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    monkeypatch.setattr(gc_svc, "workflow_ingest_root", lambda: tmp_path / "workflows")
    step_root = tmp_path / "workflows" / "ingest_12345_step1"
    src_dir = step_root / "source_0"
    src_dir.mkdir(parents=True)
    target_file = src_dir / "clip.mp4"
    target_file.write_bytes(b"video")

    owned = gc_svc._owned_file(
        {
            "gc_step": "step1",
            "gc_step_type": "media_ingest",
            "type": "download",
            "gc_workdir": str(step_root),
        },
        f"file://{target_file}",
    )
    assert owned is not None

    # Create a run + step_run + two artifacts referencing the same file via aliased '..' path.
    db.create_run(
        run_id="run-1",
        tenant_id="t1",
        user_id="u1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={},
    )
    db.create_step_run(
        step_run_id="step1",
        run_id="run-1",
        step_id="s1",
        name="ingest",
        step_type="media_ingest",
        tenant_id="t1",
        inputs={},
    )
    db.update_step_subprocess(step_run_id="step1", workdir=str(step_root))
    db.add_artifact(
        artifact_id="art-old",
        tenant_id="t1",
        run_id="run-1",
        step_run_id="step1",
        type="download",
        uri=f"file://{target_file}",
    )
    # Alias with '..' component referencing the same file.
    alias_uri = f"file://{step_root}/source_0/../source_0/clip.mp4"
    db.add_artifact(
        artifact_id="art-new",
        tenant_id="t1",
        run_id="run-1",
        step_run_id="step1",
        type="download",
        uri=alias_uri,
    )
    # Backdate art-old so it is expired.
    db._sqlite_connection.execute(
        "UPDATE workflow_artifacts SET created_at = '2020-01-01T00:00:00Z' WHERE artifact_id = 'art-old'"
    )
    db._sqlite_connection.commit()

    expired = db.list_artifacts_older_than("2025-01-01T00:00:00Z")
    assert len(expired) == 1
    outcome = gc_svc._retire_artifact(db, expired[0], "2025-01-01T00:00:00Z")
    assert outcome == "reference_only"
    assert target_file.exists()
