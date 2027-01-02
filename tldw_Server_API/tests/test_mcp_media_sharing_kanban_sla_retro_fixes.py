"""Regression tests for retro Important findings batch M (#5449 #5269 #5180 #5101 #5435 #5163 #5162 #5146)."""

from __future__ import annotations

from datetime import datetime, timezone
import errno
from io import BytesIO
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = pytest.mark.unit


# --- PR #5449: MCP gateway CLI cyclic symlink ELOOP & 0o444 guard ---


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
def test_mcp_gateway_cli_write_export_cyclic_symlink_raises_oserror_eloop(tmp_path: Path) -> None:
    from mcp_unified.gateway import cli as gateway_cli

    link_a = tmp_path / "a.json"
    link_b = tmp_path / "b.json"
    link_a.symlink_to(link_b)
    link_b.symlink_to(link_a)

    with pytest.raises(OSError) as exc_info:
        gateway_cli._write_export(link_a, '{"ok": true}\n')
    assert exc_info.value.errno == errno.ELOOP


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="Non-root POSIX permission test")
def test_mcp_gateway_cli_write_export_rejects_readonly_target(tmp_path: Path) -> None:
    from mcp_unified.gateway import cli as gateway_cli

    dest = tmp_path / "readonly.json"
    dest.write_text("original", encoding="utf-8")
    dest.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            gateway_cli._write_export(dest, "updated")
        assert dest.read_text(encoding="utf-8") == "original"
        assert not list(tmp_path.glob(".mcp-export-*"))
    finally:
        dest.chmod(0o644)


# --- PR #5269: MCP content health probes catch real DB facade exceptions ---


@pytest.mark.asyncio
async def test_mcp_content_health_probes_catch_real_facade_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
    from tldw_Server_API.app.core.exceptions import PromptsDatabaseError
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations import (
        characters_module,
        chats_module,
        notes_module,
        prompts_module,
    )

    monkeypatch.setenv("MCP_HEALTHCHECK_DB_WRITE_TEST", "1")

    def _raise_chacha(*_args: object, **_kwargs: object) -> object:
        raise CharactersRAGDBError("boom")

    def _raise_prompts(*_args: object, **_kwargs: object) -> object:
        raise PromptsDatabaseError("boom")

    monkeypatch.setattr(characters_module, "CharactersRAGDB", _raise_chacha)
    monkeypatch.setattr(chats_module, "CharactersRAGDB", _raise_chacha)
    monkeypatch.setattr(notes_module, "CharactersRAGDB", _raise_chacha)
    monkeypatch.setattr(prompts_module, "PromptsDatabase", _raise_prompts)

    for mod_cls, name in [
        (characters_module.CharactersModule, "characters"),
        (chats_module.ChatsModule, "chats"),
        (notes_module.NotesModule, "notes"),
        (prompts_module.PromptsModule, "prompts"),
    ]:
        checks = await mod_cls(ModuleConfig(name=name)).check_health()
        assert checks.get("ephemeral_db_ok") is False


# --- PR #5180: Google embedding provider normalization, batch size cap, and monotonic deadline ---


def test_google_embedding_provider_normalization_and_batch_cap() -> None:
    from tldw_Server_API.app.core.Embeddings.provider_runtime import effective_provider_batch_size
    from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import (
        GOOGLE_EMBEDDING_BATCH_LIMIT,
        GoogleEmbeddingsAdapter,
    )
    from tldw_Server_API.app.core.Notes_Graph.semantic_embeddings import (
        _is_google_provider,
        plan_semantic_embedding_batches,
    )

    assert _is_google_provider("Google") is True
    assert _is_google_provider(" google ") is True
    assert _is_google_provider("openai") is False
    assert GoogleEmbeddingsAdapter._batch_size({"input": ["a"], "max_batch_size": None}) == GOOGLE_EMBEDDING_BATCH_LIMIT

    chunks = [
        SimpleNamespace(
            chunk_id=f"c{i}",
            note_id="n1",
            chunk_index=i,
            provider_input=SimpleNamespace(text="hello", content_hash=f"h{i}"),
        )
        for i in range(105)
    ]
    settings = SimpleNamespace(
        max_chunks_per_run=500,
        max_provider_input_bytes=10_000,
        max_provider_bytes_per_run=1_000_000,
        max_provider_batch_inputs=128,
        max_provider_batch_bytes=1_000_000,
        max_provider_requests_per_run=50,
    )
    plan = plan_semantic_embedding_batches(chunks, settings, provider=" Google ")  # type: ignore[arg-type]  # test stub chunks and settings
    assert len(plan.batches) == 2
    assert len(plan.batches[0]) == GOOGLE_EMBEDDING_BATCH_LIMIT
    assert effective_provider_batch_size("google", 256) <= GOOGLE_EMBEDDING_BATCH_LIMIT


@pytest.mark.asyncio
async def test_google_embeddings_aembed_rejects_none_input() -> None:
    from tldw_Server_API.app.core.LLM_Calls.providers.base import EmbeddingsUpstreamError
    from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import GoogleEmbeddingsAdapter

    adapter = GoogleEmbeddingsAdapter()
    with pytest.raises(EmbeddingsUpstreamError) as exc_info:
        await adapter.aembed({"input": None, "api_key": "k"})
    assert exc_info.value.status_code == 400

    # single=True with size > 1 still steps by 1.
    reqs = list(
        GoogleEmbeddingsAdapter._requests(
            ["a", "b", "c"], model_resource="models/text-embedding-004", size=50, single=True
        )
    )
    assert len(reqs) == 3 and all(method == "embedContent" and expected == 1 for method, _p, expected in reqs)


@pytest.mark.asyncio
async def test_google_embeddings_aembed_and_embed_enforce_monotonic_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.LLM_Calls.providers import google_embeddings_adapter as ga
    from tldw_Server_API.app.core.LLM_Calls.providers.base import EmbeddingsUpstreamError

    adapter = ga.GoogleEmbeddingsAdapter()
    clock = [100.0]
    monkeypatch.setattr(ga.time, "monotonic", lambda: clock[0])
    seen_timeouts: list[float] = []

    async def _fake_post(req: dict[str, object], **kw: object) -> dict[str, object]:
        seen_timeouts.append(float(req["timeout"]))  # type: ignore[arg-type]  # numeric timeout
        clock[0] += 35.0
        payload = kw["payload"]
        count = len(payload["requests"])  # type: ignore[index]  # batch payload
        return {"embeddings": [{"values": [0.1]} for _ in range(count)]}

    monkeypatch.setattr(ga, "post_embeddings_json", _fake_post)
    # Default 60s aggregate deadline when timeout is omitted: 2nd chunk gets 25s, 3rd expires.
    with pytest.raises(EmbeddingsUpstreamError) as exc_info:
        await adapter.aembed({"input": ["x"] * 205, "api_key": "k", "max_batch_size": 100})
    assert exc_info.value.status_code == 504
    assert seen_timeouts == [60.0, 25.0]

    # Sync _post_embedding recomputes remaining timeout before 401 fallback retry.
    clock[0] = 200.0
    sync_timeouts: list[float] = []

    def _fake_fetch(**kw: object) -> SimpleNamespace:
        sync_timeouts.append(float(kw["timeout"]))  # type: ignore[arg-type]  # numeric timeout
        clock[0] += 4.0
        return SimpleNamespace(status_code=401 if len(sync_timeouts) == 1 else 200)

    monkeypatch.setattr(ga._http_client, "fetch", _fake_fetch)
    resp = adapter._post_embedding(
        url="https://custom.example/v1beta/models/m:embedContent",
        headers={"Content-Type": "application/json"},
        payload={},
        api_key="k",
        allow_query_key_fallback=True,
        timeout=10.0,
        deadline=210.0,
    )
    assert resp.status_code == 200
    assert sync_timeouts == [10.0, 6.0]


# --- PR #5101: Original PDF imported_media/, StorageError propagation, and bounded read ---


@pytest.mark.asyncio
async def test_load_pdf_original_storage_init_error_and_imported_media(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core import Storage
    from tldw_Server_API.app.core.Storage.storage_interface import StorageError
    from tldw_Server_API.app.services.media_pdf_original import OriginalTooLarge, load_pdf_original

    db = Mock()
    db.get_media_file.return_value = {"storage_path": "paper.pdf", "mime_type": "application/pdf; charset=binary"}

    def _broken_backend() -> object:
        raise ValueError("unknown storage backend")

    monkeypatch.setattr(Storage, "get_storage_backend", _broken_backend)
    with pytest.raises(StorageError, match="Failed to initialize storage backend"):
        await load_pdf_original(db, 1, {"type": "pdf"})

    # Oversized streamed body raises OriginalTooLarge even if get_size lies.
    class _GrowingStreamStorage:
        async def get_size(self, _path: str) -> int:
            return 10

        async def retrieve_stream(self, _path: str):
            yield b"0123456789"
            yield b"EXTRA"

    monkeypatch.setattr(Storage, "get_storage_backend", lambda: _GrowingStreamStorage())
    with pytest.raises(OriginalTooLarge) as exc_info:
        await load_pdf_original(db, 1, {"type": "pdf"}, max_size=12)
    assert exc_info.value.limit == 12

    # imported_media/ routes through Sync.v2.media_originals.storage_for with user_id.
    db.get_media_file.return_value = {"storage_path": "imported_media/media_1/doc.pdf", "mime_type": "application/pdf"}
    with pytest.raises(StorageError, match="User context required"):
        await load_pdf_original(db, 1, {"type": "pdf"}, user_id=None)

    fake_storage = AsyncMock()
    fake_storage.get_size.return_value = 4
    fake_storage.retrieve.return_value = BytesIO(b"%PDF")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.media_originals.storage_for",
        lambda uid, mid, _name, _path: fake_storage,
    )
    handle = await load_pdf_original(db, 1, {"type": "pdf"}, user_id=42)
    assert handle is not None
    assert handle.read() == b"%PDF"
    handle.close()


# --- PR #5435: Ingestion source shared_source_media_ids scoping & IngestionSourceUrlOccupiedError ---


@pytest.mark.asyncio
async def test_shared_source_media_ids_scoped_and_ignores_malformed_json() -> None:
    from tldw_Server_API.app.core.DB_Management.Ingestion_Sources_DB import shared_source_media_ids

    raw_conn = sqlite3.connect(":memory:")
    raw_conn.row_factory = sqlite3.Row
    raw_conn.executescript(
        """
        CREATE TABLE ingestion_sources (id INTEGER PRIMARY KEY, user_id INTEGER, sink_type TEXT);
        CREATE TABLE ingestion_source_items (source_id INTEGER, binding_json TEXT);
        INSERT INTO ingestion_sources VALUES (1, 10, 'media'), (2, 10, 'media');
        INSERT INTO ingestion_source_items VALUES
            (1, '{"media_id": 100}'),
            (2, '{"media_id": 100}'),
            (1, '{"media_id": 200}'),
            (1, '{not-valid-json');
        """
    )

    class _FakeCursor:
        def __init__(self, rows: list[sqlite3.Row]) -> None:
            self._rows = rows

        async def fetchall(self) -> list[sqlite3.Row]:
            return self._rows

    class _FakeDB:
        backend = "sqlite"

        async def execute(self, sql: str, params: tuple[object, ...] = ()) -> _FakeCursor:
            return _FakeCursor(raw_conn.execute(sql, params).fetchall())

    db = _FakeDB()
    assert await shared_source_media_ids(db, 1, candidate_media_ids=set()) == set()
    assert await shared_source_media_ids(db, 1, candidate_media_ids={100, 200}) == {100}
    raw_conn.close()


# --- PR #5162: SQLite SLA chronological UTC ordering & PG _pg_transaction ---


def test_jobs_sla_sqlite_orders_mixed_utc_timestamps_chronologically_with_nulls_last() -> None:
    from tldw_Server_API.app.core.DB_Management.jobs_sla_repository import list_sla_breach_candidates

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE job_sla_policies (
            domain TEXT, queue TEXT, job_type TEXT,
            enabled INTEGER, max_queue_latency_seconds REAL, max_duration_seconds REAL
        );
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY, domain TEXT, queue TEXT, job_type TEXT,
            status TEXT, created_at TEXT, acquired_at TEXT, started_at TEXT
        );
        INSERT INTO job_sla_policies VALUES ('d', 'q', 't', 1, 10, 10);
        INSERT INTO jobs VALUES
            (1, 'd', 'q', 't', 'queued', '2026-01-10 01:00:00', NULL, NULL),
            (2, 'd', 'q', 't', 'queued', '2026-01-10T00:30:00+00:00', NULL, NULL),
            (3, 'd', 'q', 't', 'queued', '2026-01-09T18:30:00-07:00', NULL, NULL),
            (4, 'd', 'q', 't', 'processing', NULL, '2026-01-10T00:00:00+00:00', '2026-01-10T00:00:00+00:00');
        """
    )

    class _FakeManager:
        backend = "sqlite"

        def _connect(self) -> sqlite3.Connection:
            return conn

    rows = list_sla_breach_candidates(
        _FakeManager(),  # type: ignore[arg-type]  # test stub manager
        now=datetime(2026, 1, 10, 2, 0, 0, tzinfo=timezone.utc),
        domain="d",
        queue="q",
        job_type="t",
    )
    assert [row["id"] for row in rows] == [2, 1, 3, 4]


# --- PR #5146: Kanban single-snapshot reads & include_deleted / parent filter in card counts ---


def test_kanban_get_card_counts_respects_parent_archive_and_include_deleted() -> None:
    from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB

    db = KanbanDB(db_path=":memory:", user_id="u1")
    board = db.create_board(name="B1", client_id="c1")
    lst = db.create_list(board_id=board["id"], name="L1", client_id="c1")
    db.create_card(list_id=lst["id"], title="C1", client_id="c1")

    snap = db.get_board_with_lists(board["id"], include_lists=True, include_cards=False)
    assert snap is not None
    assert snap["total_cards"] == 1
    assert snap["lists"][0]["card_count"] == 1

    # Soft-deleting the list cascades deleted=1 to its card; include_deleted=True counts it.
    db.delete_list(lst["id"])
    lists_del = db.list_lists_with_counts(board["id"], include_deleted=True)
    assert len(lists_del) == 1
    assert lists_del[0]["card_count"] == 1
    assert db.get_card_counts_for_list_ids([lst["id"]], board_id=board["id"], include_deleted=False) == {lst["id"]: 0}

    # Archived parent list/board hides counts unless include_archived=True.
    board2 = db.create_board(name="B2", client_id="c2")
    lst2 = db.create_list(board_id=board2["id"], name="L2", client_id="c2")
    db.create_card(list_id=lst2["id"], title="C2", client_id="c2")
    db.archive_list(lst2["id"], archive=True)
    assert db.get_card_counts_for_list_ids([lst2["id"]], board_id=board2["id"], include_archived=False) == {
        lst2["id"]: 0
    }
    assert db.get_card_counts_for_list_ids([lst2["id"]], board_id=board2["id"], include_archived=True) == {
        lst2["id"]: 1
    }
    db.archive_list(lst2["id"], archive=False)
    db.archive_board(board2["id"], archive=True)
    assert db.get_card_counts_for_list_ids([lst2["id"]], board_id=board2["id"], include_archived=False) == {
        lst2["id"]: 0
    }
    assert db.get_card_counts_for_list_ids([lst2["id"]], board_id=board2["id"], include_archived=True) == {
        lst2["id"]: 1
    }


@pytest.mark.asyncio
async def test_real_filesystem_storage_bounded_stream_and_navigation_user_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.media.navigation import _navigation_cache
    from tldw_Server_API.app.core import Storage
    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
    from tldw_Server_API.app.services.media_pdf_original import OriginalTooLarge, load_pdf_original

    fs = FileSystemStorage(base_path=tmp_path)
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.7" + b"0" * 100)
    db = Mock()
    db.get_media_file.return_value = {"storage_path": "doc.pdf", "mime_type": "application/pdf"}
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: fs)
    # Pretend get_size returned a smaller size to verify retrieve_stream enforces max_size.
    monkeypatch.setattr(fs, "get_size", AsyncMock(return_value=10))
    with pytest.raises(OriginalTooLarge):
        await load_pdf_original(db, 1, {"type": "pdf"}, max_size=32)

    cache = _navigation_cache(
        db=SimpleNamespace(),  # type: ignore[arg-type]  # stub db for cache scope check
        user=SimpleNamespace(id=77),  # type: ignore[arg-type]  # stub user
        media_id=1,
        media={},
        include_generated=False,
        cache_provider=lambda: None,
    )
    assert cache.user_id == 77


def test_media_sink_filename_containing_already_exists_does_not_false_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink import apply_media_change

    fake_repo = SimpleNamespace(
        add_media_with_keywords=Mock(return_value=(42, "uuid-42", "Media 'already exists' added."))
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink.get_media_by_url",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink.get_media_repository",
        lambda _db: fake_repo,
    )
    res = apply_media_change(
        object(),
        binding={},
        change={"relative_path": "already exists.md", "source_id": 5, "text": "hello"},
        policy="canonical",
    )
    assert res == {"action": "created", "media_id": 42}

    # shared=True without source_id passes touch_existing=False and raises IngestionSourceUrlOccupiedError on collision.
    from tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink import IngestionSourceUrlOccupiedError

    shared_calls: list[dict[str, object]] = []
    shared_repo = SimpleNamespace(
        add_media_with_keywords=lambda **kw: (shared_calls.append(kw) or (99, "u", "Media 'doc.md' already exists"))
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink.get_media_repository",
        lambda _db: shared_repo,
    )
    with pytest.raises(IngestionSourceUrlOccupiedError):
        apply_media_change(
            object(),
            binding={"media_id": 99},
            change={"relative_path": "doc.md", "text": "updated", "shared_media_binding": True},
            policy="canonical",
        )
    assert shared_calls and shared_calls[0].get("touch_existing") is False


def test_sharing_worker_scope_and_workspace_inbox_archived_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from tldw_Server_API.app.api.v1.endpoints import sharing as sharing_ep
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    scope_entered = False

    @contextmanager
    def _worker_scope():
        nonlocal scope_entered
        scope_entered = True
        yield

    fake_media_db = SimpleNamespace(worker_connection_scope=_worker_scope)

    @contextmanager
    def _managed_owner_db(_uid: int):
        yield fake_media_db

    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.jobs_deps.try_get_job_manager",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.DB_Deps.managed_media_db_for_owner",
        _managed_owner_db,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.job_status.list_recent_workspace_source_ingest_jobs",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.status_projection.build_source_status_projection",
        lambda **_kw: {"sources": [{"status": "ready"}]},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.source_preview.build_workspace_source_preview",
        lambda **_kw: {"state": "ready", "content_available": True, "preview_mode": "excerpt", "snippets": []},
    )

    ctx = SimpleNamespace(owner_user_id=7, workspace_id="ws-1")
    out = sharing_ep._build_recipient_source_preview(
        context=ctx,  # type: ignore[arg-type]  # stub context
        source={"id": "src-1", "title": "Doc"},
        max_chars=100,
        chunk_limit=5,
        chunk_index=None,
    )
    assert scope_entered is True
    assert out["source_id"] == "src-1"
    assert out["state"] == "ready"

    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="c1")
    try:
        ws = db.workspace_store.upsert_workspace("ws-inbox-1", "W1", description="d", archived=False)
        entries = db.workspace_store.get_workspace_inbox_entries([ws["id"]])
        assert len(entries) == 1
        assert entries[0]["id"] == ws["id"]
        assert type(entries[0]["archived"]) is bool
        assert entries[0]["archived"] is False
    finally:
        db.close_connection()


def test_jobs_sla_postgres_wraps_cursor_in_pg_transaction() -> None:
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management.jobs_sla_repository import list_sla_breach_candidates

    events: list[str] = []
    executed_params: list[tuple[object, ...]] = []
    sample_row = {"id": 99, "domain": "d", "queue": "q", "job_type": "t", "status": "queued"}

    class _FakeCursor:
        def execute(self, _sql: str, params: tuple[object, ...]) -> None:
            events.append("execute")
            executed_params.append(params)

        def __iter__(self):
            return iter([sample_row])

    class _FakeManager:
        backend = "postgres"

        def _connect(self) -> SimpleNamespace:
            return SimpleNamespace(close=lambda: events.append("close"))

        @contextmanager
        def _pg_transaction(self, _conn: object):
            events.append("tx_enter")
            yield
            events.append("tx_exit")

        @contextmanager
        def _pg_cursor(self, _conn: object):
            events.append("cur_enter")
            yield _FakeCursor()
            events.append("cur_exit")

    now = datetime(2026, 1, 10, 2, 0, 0, tzinfo=timezone.utc)
    rows = list_sla_breach_candidates(
        _FakeManager(),  # type: ignore[arg-type]  # test stub manager
        now=now,
        domain=None,
        queue=None,
        job_type=None,
    )
    assert rows == [sample_row]
    assert executed_params and now in executed_params[0]
    assert events == ["tx_enter", "cur_enter", "execute", "cur_exit", "tx_exit", "close"]
