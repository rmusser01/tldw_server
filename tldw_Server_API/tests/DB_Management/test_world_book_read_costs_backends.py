"""Exercise world-book initialization and read costs on the mounted router and both databases."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import characters_endpoint
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookEntry, WorldBookService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha import world_book_reads
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Utils import tokenizer
from tldw_Server_API.tests.DB_Management.test_world_book_initialization_backends import world_book_db as world_book_db

pytestmark = pytest.mark.integration
ROOT = "/api/v1/characters/world-books"


@pytest.fixture
def ddl(world_book_db, monkeypatch):
    """Record DDL on transaction connections, including requests on other threads."""
    statements = []
    transaction = world_book_db.transaction

    class Recorder:
        def __init__(self, connection: Any) -> None:
            self.connection = connection

        def __getattr__(self, key: str) -> Any:
            return getattr(self.connection, key)

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            statement = " ".join(sql.lower().split())
            if statement.startswith(("create ", "alter ", "drop ")):
                statements.append(statement)
            if getattr(world_book_db, "fail_bootstrap", False) and statement.startswith(
                "create table if not exists world_book_entries"
            ):
                raise CharactersRAGDBError("injected bootstrap failure")
            return self.connection.execute(sql, *args, **kwargs)

    @contextmanager
    def recording_transaction(**kwargs):
        with transaction(**kwargs) as connection:
            yield Recorder(connection)

    monkeypatch.setattr(world_book_db, "transaction", recording_transaction)
    return statements


@pytest.fixture
def api(world_book_db):
    """Mount production routes with the test user's database."""
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(characters_endpoint.router, prefix="/api/v1/characters")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: world_book_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        world_book_db.close_all_connections()


def test_concurrent_first_use_creates_one_complete_schema(world_book_db: CharactersRAGDB, ddl: list[str]) -> None:
    """All callers see complete child tables and only one issues the schema writes."""
    gate = Barrier(2)

    def open_books() -> list:
        try:
            gate.wait(timeout=10)
            return WorldBookService(world_book_db).get_entries()
        finally:
            world_book_db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(open_books) for _ in range(2)]
        assert [call.result(timeout=30) for call in calls] == [[], []]
    assert sum(statement.startswith("create table") for statement in ddl) == 3
    assert sum(statement.startswith("create index") for statement in ddl) == 6
    assert sum(statement.startswith("create unique index") for statement in ddl) == (
        1 if world_book_db.backend_type == BackendType.POSTGRESQL else 0
    )


def test_failed_bootstrap_is_retried_after_caller_rollback(world_book_db: CharactersRAGDB, ddl: list[str]) -> None:
    """A transaction-local schema cannot mark a rolled-back database as initialized."""
    with pytest.raises(RuntimeError, match="cancel bootstrap"):
        with world_book_db.transaction():
            WorldBookService(world_book_db)
            raise RuntimeError("cancel bootstrap")
    ddl.clear()
    service = WorldBookService(world_book_db)
    assert sum(statement.startswith("create table") for statement in ddl) == 3
    assert service.create_world_book("Retry") > 0


@pytest.mark.usefixtures("ddl")
def test_failed_ddl_is_atomic_even_if_caller_commits(world_book_db, monkeypatch):
    """Catching a bootstrap error must leave neither partial tables nor stale readiness."""
    with world_book_db.transaction() as connection:
        monkeypatch.setattr(world_book_db, "fail_bootstrap", True, raising=False)
        with pytest.raises(CharactersRAGDBError, match="injected bootstrap failure"):
            WorldBookService(world_book_db)
        query = (
            "SELECT to_regclass('public.world_books') AS found"
            if world_book_db.backend_type == BackendType.POSTGRESQL
            else "SELECT max(name) AS found FROM sqlite_master WHERE name = 'world_books'"
        )
        assert connection.execute(query).fetchone()["found"] is None
    monkeypatch.setattr(world_book_db, "fail_bootstrap", False)
    assert WorldBookService(world_book_db).create_world_book("Recovered") > 0


def test_repeated_requests_issue_no_ddl_and_repair_missing_index(world_book_db, ddl, api):
    """Simulate an older installation missing one of the current indexes."""
    book = WorldBookService(world_book_db).create_world_book("No writes")
    with world_book_db.transaction() as conn:
        conn.execute("DROP INDEX idx_wb_entries_priority")
    ddl.clear()
    assert api.get(f"{ROOT}/{book}/statistics").json()["total_entries"] == 0
    assert any("create index if not exists idx_wb_entries_priority" in sql for sql in ddl)
    ddl.clear()
    for _ in range(3):
        assert api.get(ROOT).json()["total"] == 1
        assert api.get(f"{ROOT}/{book}/entries").json()["total"] == 0
        assert api.get(f"{ROOT}/{book}/statistics").json()["estimated_tokens"] == 0
    assert ddl == []


def test_statistics_use_one_bounded_cursor(world_book_db, api, monkeypatch):
    """Count data queries and rows retained per fetch rather than relying on timing thresholds."""
    service = WorldBookService(world_book_db)
    book = service.create_world_book("Many entries")
    content = "x" * 8192
    service.bulk_add_entries(book, [{"keywords": ["large"], "content": content}] * 257)
    service.add_entry(book, ["empty"], "")
    pages = []
    queries = []
    open_cursor = world_book_reads.evidence_cursor

    @contextmanager
    def measured_cursor(db, query, params):
        queries.append(query)
        with open_cursor(db, query, params) as cursor:

            class Meter:
                def fetchmany(self, size):
                    rows = cursor.fetchmany(size)
                    pages.append(len(rows))
                    return rows

            yield Meter()

    monkeypatch.setattr(world_book_reads, "evidence_cursor", measured_cursor)
    # A runtime reload publishes a new mapping after the service is imported.
    monkeypatch.setattr(
        config,
        "settings",
        {**config.settings, "TOKEN_ESTIMATOR_MODE": "char_approx", "TOKEN_CHAR_APPROX_DIVISOR": "invalid"},  # nosec B105 - tokenizer estimator settings, not secrets
    )
    stats = api.get(f"{ROOT}/{book}/statistics").json()
    assert stats["total_content_length"] == 257 * len(content)
    assert stats["estimated_tokens"] == (257 * (len(content) + 1) + 3) // 4
    assert len(queries) == 1
    assert sum(pages) == 258 and max(pages) <= 64


def test_large_listing_and_statistics_do_not_compile_matchers(world_book_db, api, monkeypatch):
    """Preserve all public fields, including disabled entries and literal backslashes."""
    service = WorldBookService(world_book_db)
    book = service.create_world_book("Lore")
    sample = {
        "keywords": [r"tower\hall", 'quote"here', "a.b"],
        "content": "West\tgate\u2003opens",
        "metadata": {"group": "West", "appendable": True, "recursive_scanning": True},
        "priority": 7,
        "enabled": False,
        "case_sensitive": True,
    }
    other = {"keywords": [r"port\d+"], "content": "南 door", "priority": 2, "regex_match": True}
    count = 401
    service.bulk_add_entries(book, [sample] + [other] * count)
    compiled = []
    compile_patterns = WorldBookEntry._compile_patterns

    def record(entry):
        compiled.append(entry.entry_id)
        return compile_patterns(entry)

    monkeypatch.setattr(WorldBookEntry, "_compile_patterns", record)
    response = api.get(f"{ROOT}/{book}/entries")
    assert response.status_code == 200
    listing = response.json()
    assert listing["total"] == count + 1
    assert listing["world_book_id"] == book
    first = listing["entries"][0]
    row = world_book_db.execute_query(
        "SELECT id,created_at,last_modified FROM world_book_entries WHERE world_book_id=? ORDER BY id LIMIT 1",
        (book,),
        read_only=True,
    ).fetchone()
    assert first == {
        **sample,
        **sample["metadata"],
        "world_book_id": book,
        "id": row["id"],
        "whole_word_match": True,
        "regex_match": False,
        "created_at": str(row["created_at"]).replace(" ", "T"),
        "last_modified": str(row["last_modified"]).replace(" ", "T"),
    }
    for mode in ("whitespace", "char_approx"):
        monkeypatch.setitem(config.settings, "TOKEN_ESTIMATOR_MODE", mode)
        monkeypatch.setitem(config.settings, "TOKEN_CHAR_APPROX_DIVISOR", 7)
        stats = api.get(f"{ROOT}/{book}/statistics")
        assert stats.status_code == 200
        assert stats.json() == {
            "world_book_id": book,
            "name": "Lore",
            "total_entries": count + 1,
            "enabled_entries": count,
            "disabled_entries": 1,
            "total_keywords": 3 + count,
            "regex_entries": count,
            "case_sensitive_entries": 1,
            "average_priority": (7 + 2 * count) / (count + 1),
            "total_content_length": len(sample["content"]) + count * len(other["content"]),
            "estimated_tokens": tokenizer.count_tokens(" ".join([sample["content"]] + [other["content"]] * count)),
        }
    assert compiled == []
    entry = WorldBookEntry(keywords=other["keywords"], regex_match=True)
    assert entry.matches("port45") and entry.matches("port23")
    assert len(compiled) == 1


@pytest.mark.parametrize("world_book_db", ["sqlite"], indirect=True)
def test_mixed_case_sqlite_schema_stays_read_only(world_book_db, ddl, api):
    """Existing SQLite objects keep their original spelling even though lookup ignores case."""
    book = WorldBookService(world_book_db).create_world_book("Existing")
    with world_book_db.transaction() as conn:
        conn.execute("ALTER TABLE world_book_entries RENAME TO renamed_entries")
        conn.execute("ALTER TABLE renamed_entries RENAME TO World_Book_Entries")
        conn.execute("DROP INDEX idx_wb_entries_priority")
        conn.execute("CREATE INDEX IDX_WB_ENTRIES_PRIORITY ON World_Book_Entries(priority DESC)")
    ddl.clear()

    for _ in range(2):
        response = api.get(f"{ROOT}/{book}/statistics")
        if response.status_code != 200 or response.json()["total_entries"] != 0:
            pytest.fail(f"Unexpected statistics response {response.status_code} for an existing empty book")
    if ddl:
        pytest.fail(f"Read-only requests issued {len(ddl)} redundant DDL statements")
