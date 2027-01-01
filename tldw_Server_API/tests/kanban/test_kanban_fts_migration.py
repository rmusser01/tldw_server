"""Kanban FTS upgrades and reads on real, per-user SQLite files."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event

import pytest
from cachetools import LRUCache
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import kanban_deps
from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_boards
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB, KanbanDBError, _kanban_card_indexable
from tldw_Server_API.app.core.Embeddings.services import jobs_worker

pytestmark = pytest.mark.integration


def _schema_counter(path: Path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("PRAGMA schema_version").fetchone()[0]


def _matches(path: Path, term: str) -> list[int]:
    with closing(sqlite3.connect(path)) as conn:
        return [
            r[0]
            for r in conn.execute(
                "SELECT rowid FROM kanban_cards_fts WHERE kanban_cards_fts MATCH ? ORDER BY rowid", (term,)
            )
        ]


def _legacy(db: KanbanDB, card_list: dict) -> tuple[int, int, int]:
    """Simulate the old unfiltered content table with a lost update trigger."""
    ids = [
        db.create_card(list_id=card_list["id"], title=title, client_id=title)["id"]
        for title in ("obsolete", "archivedword", "deletedword")
    ]
    with closing(sqlite3.connect(db.db_path)) as conn, conn:
        conn.execute("PRAGMA user_version=0")
        conn.execute("DROP TRIGGER kanban_cards_au")
        conn.execute("DROP TABLE kanban_cards_fts")
        conn.execute("DROP VIEW IF EXISTS kanban_searchable_cards")
        conn.execute("""CREATE VIRTUAL TABLE kanban_cards_fts USING fts5(
            title, description, content='kanban_cards', content_rowid='id')""")
        conn.execute("INSERT INTO kanban_cards_fts(kanban_cards_fts) VALUES ('rebuild')")
        conn.execute("UPDATE kanban_cards SET title='recovered' WHERE id=?", (ids[0],))
        conn.execute("UPDATE kanban_cards SET archived=1 WHERE id=?", (ids[1],))
        conn.execute("UPDATE kanban_cards SET deleted=1 WHERE id=?", (ids[2],))
    return ids[0], ids[1], ids[2]


@contextmanager
def _isolated_kanban_cache() -> Iterator[LRUCache]:
    """Retire only this test's handles and restore the process cache before reopen."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        cache = LRUCache(maxsize=kanban_deps.MAX_CACHED_KANBAN_DB_INSTANCES)
        monkeypatch.setattr(kanban_deps, "_kanban_db_instances", cache)
        monkeypatch.setattr(kanban_deps, "_kanban_db_generation", [0])
        monkeypatch.setattr(kanban_deps, "_kanban_db_pending", {})
        monkeypatch.setattr(kanban_deps, "_kanban_db_health_checks", {})
        try:
            yield cache
        finally:
            kanban_deps.close_all_kanban_db_instances()


def test_warm_http_and_reopen_preserve_catalog(
    temp_db_path: Path, sample_board: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _schema_counter(temp_db_path)
    statements = []
    connect = KanbanDB._connect

    def traced(db: KanbanDB) -> sqlite3.Connection:
        conn = connect(db)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(KanbanDB, "_connect", traced)
    app = FastAPI()
    app.include_router(kanban_boards.router, prefix="/api/v1/kanban")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="author", is_active=True, is_admin=True)
    with _isolated_kanban_cache() as cache, TestClient(app) as client:
        cached = []
        for _ in range(2):
            result = client.get("/api/v1/kanban/boards")
            assert result.status_code == 200, result.text
            assert result.json()["boards"][0]["id"] == sample_board["id"]
            (instance,) = cache.values()
            cached.append(instance)
        assert cached[0] is cached[1]  # nosec B101 - pytest assertion
    with KanbanDB(str(temp_db_path), "1") as reopened:
        assert reopened.get_board(sample_board["id"])["name"] == sample_board["name"]
    assert _schema_counter(temp_db_path) == original
    assert not [
        s for s in statements if any(token in s.upper() for token in ("CREATE ", "DROP ", "ALTER ", "BEGIN IMMEDIATE"))
    ]


def test_worker_checks_an_existing_card_without_bootstrapping(
    temp_db_path: Path,
    sample_card: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _schema_counter(temp_db_path)
    connects = []
    connect = sqlite3.connect

    def observe(path, *args, **kw):
        connects.append(str(path))
        return connect(path, *args, **kw)

    monkeypatch.setattr(sqlite3, "connect", observe)
    card = sample_card["id"]
    assert _kanban_card_indexable(user_id="1", card_id=card, expected_version=sample_card["version"])
    assert _kanban_card_indexable(user_id="1", card_id=card, expected_version="invalid")
    assert not _kanban_card_indexable(user_id="1", card_id=card, expected_version=sample_card["version"] + 1)
    request = {
        "request_source": "kanban",
        "card_id": card,
        "card_version": -1,
        "content": "old",
        "collection_name": "cards",
        "document_id": "card1",
    }
    skipped = asyncio.run(
        jobs_worker._handle_custom_content_job(
            {}, request, media_id=0, user_id="1", embedding_model="test", embedding_provider="test", root_uuid=None
        )
    )
    assert skipped["skip_reason"] == "card_not_indexable"
    assert all("mode=ro" in path for path in connects)
    assert _schema_counter(temp_db_path) == original
    missing = DatabasePaths.resolve_kanban_db_path("newowner")
    assert not _kanban_card_indexable(user_id="newowner", card_id=1)
    assert not missing.parent.exists()
    with closing(connect(temp_db_path)) as conn, conn:
        conn.execute("UPDATE kanban_boards SET user_id='another-owner' WHERE id=?", (sample_card["board_id"],))
    assert not _kanban_card_indexable(user_id="1", card_id=card)


def test_legacy_repair_and_explicit_rebuild_only_index_active_cards(
    temp_db_path: Path, kanban_db: KanbanDB, sample_list: dict
) -> None:
    active, archived, deleted = _legacy(kanban_db, sample_list)
    with KanbanDB(str(temp_db_path), "1") as db:
        for rebuild in (False, True):
            if rebuild:
                db.rebuild_fts()
            assert _matches(temp_db_path, "recovered") == [active]
            assert _matches(temp_db_path, "obsolete OR archivedword OR deletedword") == []
        assert not _kanban_card_indexable(user_id="1", card_id=archived)
        assert not _kanban_card_indexable(user_id="1", card_id=deleted)
        assert db.delete_card(archived, hard_delete=True)
        assert db.delete_card(deleted, hard_delete=True)
    before = _schema_counter(temp_db_path)
    with KanbanDB(str(temp_db_path), "1"):
        assert _schema_counter(temp_db_path) == before


def test_failed_trigger_install_rolls_back_then_retries(
    temp_db_path: Path, kanban_db: KanbanDB, sample_list: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    active, _, _ = _legacy(kanban_db, sample_list)
    original = _schema_counter(temp_db_path)
    connect = KanbanDB._connect

    def refuse_replacement(db: KanbanDB) -> sqlite3.Connection:
        conn = connect(db)

        def authorize(action, name, *_):
            return (
                sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_CREATE_TRIGGER and name == "kanban_cards_au"
                else sqlite3.SQLITE_OK
            )

        conn.set_authorizer(authorize)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(KanbanDB, "_connect", refuse_replacement)
        with pytest.raises((KanbanDBError, sqlite3.DatabaseError), match="(?i)authoriz"):
            KanbanDB(str(temp_db_path), "1")
    with closing(sqlite3.connect(temp_db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    assert _schema_counter(temp_db_path) == original
    assert _matches(temp_db_path, "obsolete") == [active]
    with KanbanDB(str(temp_db_path), "1"):
        assert _matches(temp_db_path, "recovered") == [active]
        assert _matches(temp_db_path, "obsolete") == []


def test_writer_cannot_commit_inside_trigger_replacement(
    temp_db_path: Path, kanban_db: KanbanDB, sample_list: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    active, archived, _ = _legacy(kanban_db, sample_list)
    paused, resume = Event(), Event()
    connect = KanbanDB._connect
    writer_waiting, opener_waiting = Event(), Event()
    installs = []

    def traced(db: KanbanDB) -> sqlite3.Connection:
        conn = connect(db)

        def trace(statement: str) -> None:
            sql = " ".join(statement.upper().split())
            if sql.startswith("CREATE TRIGGER KANBAN_CARDS_AI "):
                installs.append(sql)
                if not paused.is_set():
                    paused.set()
                    resume.wait(15)
            elif paused.is_set() and sql == "BEGIN IMMEDIATE":
                opener_waiting.set()
            elif sql.startswith("INSERT INTO KANBAN_CARDS "):
                writer_waiting.set()

        conn.set_trace_callback(trace)
        return conn

    def migrate() -> None:
        with KanbanDB(str(temp_db_path), "1"):
            pass

    def edit_cards() -> int:
        created = kanban_db.create_card(list_id=sample_list["id"], title="inserted", client_id="writer")["id"]
        kanban_db.update_card(active, title="edited")
        kanban_db.archive_card(created)
        kanban_db.delete_card(archived, hard_delete=True)
        return created

    monkeypatch.setattr(KanbanDB, "_connect", traced)
    with ThreadPoolExecutor(max_workers=3) as pool:
        upgrading = pool.submit(migrate)
        try:
            assert paused.wait(10)
            assert _matches(temp_db_path, "obsolete") == [active]
            with closing(sqlite3.connect(temp_db_path, timeout=0)) as contender:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    contender.execute("BEGIN IMMEDIATE")
            editing = pool.submit(edit_cards)
            reopening = pool.submit(KanbanDB, str(temp_db_path), "1")
            assert writer_waiting.wait(5)
            assert opener_waiting.wait(5)
            assert not editing.done() and not reopening.done()
        finally:
            resume.set()
        upgrading.result(timeout=15)
        created = editing.result(timeout=15)
        reopening.result(timeout=15).close()
    assert len(installs) == 1
    assert _matches(temp_db_path, "edited") == [active]
    assert _matches(temp_db_path, "obsolete OR recovered OR archivedword OR deletedword OR inserted") == []
    kanban_db.archive_card(created, archive=False)
    assert _matches(temp_db_path, "inserted") == [created]


def test_reopen_repairs_damaged_current_catalog(temp_db_path: Path, sample_card: dict) -> None:
    with closing(sqlite3.connect(temp_db_path)) as conn, conn:
        conn.execute("DROP TRIGGER kanban_cards_au")
        conn.execute("CREATE TRIGGER kanban_cards_au AFTER UPDATE ON kanban_cards BEGIN SELECT 1; END")
        conn.execute("UPDATE kanban_cards SET title='freshterm' WHERE id=?", (sample_card["id"],))
    with KanbanDB(str(temp_db_path), "1"):
        assert _matches(temp_db_path, "freshterm") == [sample_card["id"]]


def test_newer_store_refuses_schema_changes(temp_db_path: Path, kanban_db: KanbanDB) -> None:
    with closing(sqlite3.connect(temp_db_path)) as conn, conn:
        conn.execute("PRAGMA user_version=99")
    original = _schema_counter(temp_db_path)
    with pytest.raises(KanbanDBError, match="newer"):
        KanbanDB(str(temp_db_path), "1")
    assert _schema_counter(temp_db_path) == original


def test_worker_receiving_a_job_before_schema_initialization_leaves_file_untouched(temp_db_path: Path) -> None:
    with closing(sqlite3.connect(temp_db_path)) as conn:
        conn.execute("CREATE TABLE previous_bootstrap (id INTEGER)")
    original = _schema_counter(temp_db_path)
    assert not _kanban_card_indexable(user_id="1", card_id=1)
    assert _schema_counter(temp_db_path) == original
