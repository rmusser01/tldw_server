"""Complete flashcard exports through native content stores, HTTP, and MCP."""

import asyncio
import base64
import io
import sqlite3
import zipfile
from collections import Counter
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.flashcards import router
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha import flashcard_store
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware, chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import FlashcardsModule


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def export_db(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(tmp_path / "cards.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def http_client(export_db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: export_db
    with TestClient(app) as client:
        yield client


def _seed(db, count, *, workspace_id=None):
    deck = db.flashcard_store.add_deck("Export", workspace_id=workspace_id)
    # One set-based insert with exactly tied sort keys, including the last row.
    if db.backend_type == BackendType.POSTGRESQL:
        source = "SELECT n, lpad(n::text, 12, '0') AS suffix FROM generate_series(1, ?) AS s(n)"
    else:
        source = """WITH RECURSIVE s(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM s WHERE n < ?)
                    SELECT n, printf('%012d', n) AS suffix FROM s"""
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO flashcards(uuid, deck_id, front, back, front_search, back_search, "  # nosec B608 - fixed native series, bound values
            "client_id, created_at, last_modified, due_at) "
            "SELECT '00000000-0000-4000-8000-' || suffix, ?, 'Card' || n, 'A', 'needle', 'A', "
            "?, '2026-01-01', '2026-01-01', '2026-01-02' FROM (" + source + ") AS series",
            (deck, db.client_id, count),
        )
    return deck


def _fronts_from_apkg(content, tmp_path):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        collection = tmp_path / "readback.anki2"
        collection.write_bytes(archive.read("collection.anki2"))
    with closing(sqlite3.connect(collection)) as conn:
        return [row[0].split("\x1f", 1)[0] for row in conn.execute("SELECT flds FROM notes ORDER BY id")]


def _mcp(db, monkeypatch, *, max_result_bytes=None):
    settings = {} if max_result_bytes is None else {"max_export_result_bytes": max_result_bytes}
    module = FlashcardsModule(ModuleConfig(name="flashcards", settings=settings))

    # Match production's per-call DB lifetime and use the same isolated native backend.
    def open_db(_context):
        backend = (
            DatabaseBackendFactory.create_backend(db.backend.config)
            if db.backend_type == BackendType.POSTGRESQL
            else None
        )
        return CharactersRAGDB(db.db_path_str, client_id=db.client_id, backend=backend)

    monkeypatch.setattr(module, "_open_db", open_db)
    return module


def _tool(module, fmt, *, workspace_id=None, **kwargs):
    ctx = SimpleNamespace(metadata={"workspace_id": workspace_id} if workspace_id else {})
    return asyncio.run(module.execute_tool("flashcards.export", {"format": fmt, **kwargs}, context=ctx))


@pytest.mark.integration
def test_all_formats_include_the_real_100001st_card(export_db, http_client, monkeypatch, tmp_path):
    count = 100_001
    deck = _seed(export_db, count)
    module = _mcp(export_db, monkeypatch, max_result_bytes=16 * 1024 * 1024)
    expected = [f"Card{i}" for i in range(1, count + 1)]
    outcomes = {}
    for fmt in ("csv", "json", "apkg"):
        response = http_client.get("/api/v1/flashcards/export", params={"format": fmt, "deck_id": deck})
        assert response.status_code == 200  # nosec B101 - pytest assertion
        if fmt == "apkg":
            fronts = _fronts_from_apkg(response.content, tmp_path)
        elif fmt == "json":
            fronts = [row["front"] for row in response.json()]
        else:
            fronts = [row.split("\t")[1] for row in response.text.splitlines()]
        outcomes["http-" + fmt] = (len(fronts), fronts.count(expected[-1]), fronts == expected)
    for fmt in ("csv", "apkg"):
        result = _tool(module, fmt, deck_id=deck, include_header=False)
        assert result["success"], result.get("error")  # nosec B101 - pytest assertion
        data = base64.b64decode(result["content_base64"], validate=True)
        assert result["size_bytes"] == len(data)  # nosec B101 - pytest assertion
        fronts = (
            _fronts_from_apkg(data, tmp_path)
            if fmt == "apkg"
            else [row.split(",")[1] for row in data.decode().splitlines()]
        )
        outcomes["mcp-" + fmt] = (len(fronts), fronts.count(expected[-1]), fronts == expected)
    assert outcomes == dict.fromkeys(outcomes, (count, 1, True))  # nosec B101 - pytest assertion


@pytest.mark.integration
@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_http_reads_one_select_in_bounded_native_pages(export_db, http_client, monkeypatch, fmt):
    _seed(export_db, 567)
    sizes = []
    counts = Counter()

    def card_select(sql):
        return "from flashcards f" in " ".join(sql.lower().split()) and "select f.uuid" in sql.lower()

    if export_db.backend_type == BackendType.POSTGRESQL:
        execute = export_db.backend.execute

        def observe_pg(sql, *args, **kwargs):
            result = execute(sql, *args, **kwargs)
            if card_select(sql):
                counts["select"] += 1
                if result.rows:
                    sizes.append(len(result.rows))
            elif sql.lstrip().lower().startswith("fetch"):
                sizes.append(len(result.rows))
            return result

        monkeypatch.setattr(export_db.backend, "execute", observe_pg)
    else:
        execute = export_db.execute_query

        def observe_sqlite(sql, *args, **kwargs):
            cursor = execute(sql, *args, **kwargs)
            if not card_select(sql):
                return cursor
            counts["select"] += 1

            class MeasuredCursor:
                def close(self):
                    cursor.close()

                def fetchmany(self, size):
                    rows = cursor.fetchmany(size)
                    sizes.append(len(rows))
                    return rows

                def fetchall(self):
                    rows = cursor.fetchall()
                    sizes.append(len(rows))
                    return rows

            return MeasuredCursor()

        monkeypatch.setattr(export_db, "execute_query", observe_sqlite)
    result = http_client.get("/api/v1/flashcards/export", params={"format": fmt})
    assert result.status_code == 200  # nosec B101 - pytest assertion
    assert counts["select"] == 1  # nosec B101 - pytest assertion
    assert sum(sizes) == 567 and 0 < max(sizes) < 567  # nosec B101 - pytest assertion


@pytest.mark.integration
def test_cursor_snapshot_and_early_close(export_db, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(flashcard_store, "FLASHCARD_EXPORT_PAGE_SIZE", 2)
    deck = _seed(export_db, 5)
    store = export_db.flashcard_store
    with chacha_operation(), closing(store.iter_flashcard_export_pages(deck_id=deck)) as pages:
        assert [row["front"] for row in next(pages)] == ["Card1", "Card2"]  # nosec B101 - pytest assertion

        def writer():
            with chacha_operation(independent=True), export_db.transaction() as conn:
                conn.execute("UPDATE flashcards SET front = 'changed' WHERE front = 'Card4'")

        with ThreadPoolExecutor(max_workers=1) as workers:
            workers.submit(writer).result(timeout=5)
        assert [row["front"] for row in next(pages)] == ["Card3", "Card4"]  # nosec B101 - pytest assertion
    with closing(store.iter_flashcard_export_pages(deck_id=deck)) as pages:
        assert [row["front"] for page in pages for row in page] == ["Card1", "Card2", "Card3", "changed", "Card5"]  # nosec B101 - pytest assertion


@pytest.mark.integration
@pytest.mark.parametrize("fmt", ["csv", "apkg"])
def test_mcp_rejects_excess_base64_without_partial_content(export_db, monkeypatch, fmt):
    _seed(export_db, 6)
    result = _tool(_mcp(export_db, monkeypatch, max_result_bytes=16), fmt)
    assert result["success"] is False  # nosec B101 - pytest assertion
    assert "base64" in result["error"].lower() and "content_base64" not in result  # nosec B101 - pytest assertion


@pytest.mark.integration
def test_filters_and_scope_survive_paging(export_db, http_client, monkeypatch, tmp_path):
    monkeypatch.setattr(flashcard_store, "FLASHCARD_EXPORT_PAGE_SIZE", 2)
    store = export_db.flashcard_store
    export_db.workspace_store.upsert_workspace("w1", "One")
    export_db.workspace_store.upsert_workspace("w2", "Two")
    scoped = store.add_deck("Workspace", workspace_id="w1")
    foreign = store.add_deck("Foreign", workspace_id="w2")
    plain = store.add_deck("Personal")
    for deck, front, tags in [
        (scoped, "Needle one", ["target"]),
        (scoped, "Needle two", ["target"]),
        (scoped, "Needle three", ["target"]),
        (scoped, "Needle untagged", []),
        (scoped, "Different", ["target"]),
        (foreign, "Needle foreign", ["target"]),
        (plain, "Needle personal", ["target"]),
    ]:
        card = store.add_flashcard({"deck_id": deck, "front": front, "back": "answer"})
        if tags:
            store.set_flashcard_tags(card, tags)
    deleted = store.add_flashcard({"deck_id": scoped, "front": "Needle deleted", "back": "answer"})
    store.set_flashcard_tags(deleted, ["target"])
    store.soft_delete_flashcard(deleted, store.get_flashcard(deleted)["version"])
    args = {"deck_id": scoped, "q": "needle", "tag": "target"}
    expected = {"Needle one", "Needle two", "Needle three"}
    for fmt in ("csv", "json", "apkg"):
        response = http_client.get("/api/v1/flashcards/export", params={**args, "workspace_id": "w1", "format": fmt})
        assert response.is_success  # nosec B101 - pytest assertion
        if fmt == "json":
            fronts = [row["front"] for row in response.json()]
        elif fmt == "apkg":
            fronts = _fronts_from_apkg(response.content, tmp_path)
        else:
            fronts = [line.split("\t")[1] for line in response.text.splitlines()]
        assert set(fronts) == expected and len(fronts) == len(expected)  # nosec B101 - pytest assertion
    mod = _mcp(export_db, monkeypatch)
    for fmt in ("csv", "tsv", "apkg"):
        result = _tool(mod, fmt, workspace_id="w1", include_header=False, **args)
        assert result["success"], result.get("error")  # nosec B101 - pytest assertion
        data = base64.b64decode(result["content_base64"])
        if fmt == "apkg":
            fronts = _fronts_from_apkg(data, tmp_path)
        else:
            fronts = [line.split("," if fmt == "csv" else "\t")[1] for line in data.decode().splitlines()]
        assert set(fronts) == expected and len(fronts) == len(expected)  # nosec B101 - pytest assertion


@pytest.mark.integration
def test_mcp_accepts_exact_encoded_result_boundary(export_db, monkeypatch):
    import json

    _seed(export_db, 4)
    result = _tool(_mcp(export_db, monkeypatch), "csv")
    size = len(json.dumps(result, separators=(",", ":")).encode("utf-8"))
    for limit, success in [(size, True), (size - 1, False)]:
        actual = _tool(_mcp(export_db, monkeypatch, max_result_bytes=limit), "csv")
        assert actual["success"] is success  # nosec B101 - pytest assertion
        assert ("content_base64" in actual) is success  # nosec B101 - pytest assertion


@pytest.mark.integration
@pytest.mark.parametrize("disconnect", [False, True])
def test_download_releases_snapshot_before_send_and_always_closes_spool(export_db, monkeypatch, disconnect):
    from starlette.requests import ClientDisconnect

    from tldw_Server_API.app.api.v1.endpoints import flashcards
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_holds_connection

    _seed(export_db, 2)
    with export_db.transaction() as conn:
        conn.execute("UPDATE flashcards SET back = ? WHERE front = 'Card1'", ("x" * 1_100_000,))
    files = []
    spool = flashcards.SpooledTemporaryFile

    def track_file(*args, **kwargs):
        output = spool(*args, **kwargs)
        files.append(output)
        return output

    monkeypatch.setattr(flashcards, "SpooledTemporaryFile", track_file)

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: export_db
    scope = {
        "type": "http",
        "asgi": {"spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/v1/flashcards/export",
        "raw_path": b"/api/v1/flashcards/export",
        "query_string": b"format=json",
        "headers": [],
        "server": ("test", 80),
        "client": ("test", 1234),
    }
    sizes = []

    async def send(message):
        assert not current_operation_holds_connection(export_db)  # nosec B101 - pytest assertion
        if message["type"] == "http.response.body":
            sizes.append(len(message["body"]))
            if disconnect:
                raise OSError("disconnected during file delivery")

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    if disconnect:
        with pytest.raises(ClientDisconnect):
            asyncio.run(app(scope, receive, send))
    else:
        asyncio.run(app(scope, receive, send))
        assert sum(sizes) > 1_100_000  # nosec B101 - pytest assertion
    assert 0 < max(sizes) <= 64 * 1024  # nosec B101 - pytest assertion
    assert len(files) == 1 and files[0].closed  # nosec B101 - pytest assertion


@pytest.mark.integration
def test_abandoned_export_preserves_caller_transaction(export_db, monkeypatch):
    monkeypatch.setattr(flashcard_store, "FLASHCARD_EXPORT_PAGE_SIZE", 2)
    deck = _seed(export_db, 4)
    store = export_db.flashcard_store
    with chacha_operation(), pytest.raises(RuntimeError, match="caller rollback"), export_db.transaction() as conn:
        conn.execute("UPDATE flashcards SET front = 'caller edit' WHERE front = 'Card1'")
        with closing(store.iter_flashcard_export_pages(deck_id=deck)) as pages:
            assert next(pages)[0]["front"] == "caller edit"  # nosec B101 - pytest assertion
        if export_db.backend_type == BackendType.POSTGRESQL:
            count = conn.execute("SELECT COUNT(*) AS n FROM pg_cursors WHERE name LIKE 'flashcard_export_%'").fetchone()
            assert count["n"] == 0  # nosec B101 - pytest assertion
        conn.execute("UPDATE flashcards SET back = 'caller work' WHERE front = 'Card2'")
        raise RuntimeError("caller rollback")
    rows = store.list_flashcards(deck_id=deck)
    assert [(row["front"], row["back"]) for row in rows] == [(f"Card{i}", "A") for i in range(1, 5)]  # nosec B101 - pytest assertion
