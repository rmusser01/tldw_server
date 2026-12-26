from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.services import admin_tool_catalog_service as svc


class _CursorStub:
    def __init__(self, *, rows: list[Any] | None = None) -> None:
        self._rows = list(rows or [])

    async def fetchall(self) -> list[Any]:
        return list(self._rows)


class _SqliteDbWithPgTraps:
    def __init__(self) -> None:
        self._is_sqlite = True
        self.execute_calls: list[tuple[str, Any]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[Any]:  # pragma: no cover - trap
        self.fetch_calls.append((str(query), tuple(args)))
        raise AssertionError("SQLite backend selection should not use fetch()")

    async def execute(self, query: str, params: Any) -> _CursorStub:
        self.execute_calls.append((str(query), params))
        return _CursorStub(
            rows=[
                (1, "sqlite-cat", "desc", None, None, 1, "2026-01-01", "2026-01-01"),
            ]
        )


class _PostgresDbWithSqliteTraps:
    def __init__(self) -> None:
        self._is_sqlite = False
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> str:  # pragma: no cover - trap
        raise AssertionError("Postgres backend selection should not use sqlite execute() in this path")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((str(query), tuple(args)))
        if "?" in query:
            raise AssertionError("Postgres path should not use sqlite placeholders")
        return [
            {
                "id": 2,
                "name": "pg-cat",
                "description": "desc",
                "org_id": None,
                "team_id": None,
                "is_active": True,
                "created_at": "2026-01-01",
                "updated_at": "2026-01-01",
            }
        ]


class _ExplodingSqliteDb:
    _is_sqlite = True

    def __init__(self, message: str) -> None:
        self.message = message

    async def execute(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(self.message)


class _ToolCatalogLookupDb:
    def __init__(self) -> None:
        self.fetchone_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchall_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchone(self, query: str, *args: Any) -> tuple[int]:
        self.fetchone_calls.append((str(query), tuple(args)))
        return (42,)

    async def fetchall(self, query: str, *args: Any) -> list[Any]:
        self.fetchall_calls.append((str(query), tuple(args)))
        return [("media.search",), (), {"tool_name": "notes.search"}]


async def _assert_tool_catalog_log_sanitized(
    call: Callable[[], Awaitable[Any]],
    *,
    expected_log: str,
    raw_marker: str,
) -> None:
    messages: list[str] = []
    sink_id = svc.logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        with pytest.raises(RuntimeError):
            await call()
    finally:
        svc.logger.remove(sink_id)

    joined = "\n".join(messages)
    assert expected_log in joined
    assert raw_marker not in joined
    assert "/private/" not in joined


@pytest.mark.asyncio
@pytest.mark.unit
async def test_list_tool_catalogs_sqlite_backend_selection_uses_execute() -> None:
    db = _SqliteDbWithPgTraps()

    rows = await svc.list_tool_catalogs(db, org_id=None, team_id=None, limit=10, offset=0)

    assert db.execute_calls
    assert not db.fetch_calls
    assert rows and rows[0]["name"] == "sqlite-cat"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_list_tool_catalogs_postgres_backend_selection_uses_fetch() -> None:
    db = _PostgresDbWithSqliteTraps()

    rows = await svc.list_tool_catalogs(db, org_id=None, team_id=None, limit=10, offset=0)

    assert db.fetch_calls
    query, params = db.fetch_calls[0]
    assert "$1" in query and "$2" in query
    assert params[-2:] == (10, 0)
    assert rows and rows[0]["name"] == "pg-cat"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_resolve_tool_catalog_filter_names_handles_tuple_rows() -> None:
    db = _ToolCatalogLookupDb()

    resolved = await svc.resolve_tool_catalog_filter_names(
        db,
        catalog_name="A",
        catalog_id=None,
        metadata={"team_id": 7},
        strict=True,
    )

    assert resolved == {"media.search", "notes.search"}
    assert db.fetchone_calls == [
        ("SELECT id FROM tool_catalogs WHERE name = ? AND team_id = ?", ("A", 7))
    ]
    assert db.fetchall_calls == [
        ("SELECT tool_name FROM tool_catalog_entries WHERE catalog_id = ?", (42,))
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_resolve_tool_catalog_filter_names_delegates_to_db_management(monkeypatch) -> None:
    from tldw_Server_API.app.core.DB_Management import Tool_Catalog_DB as tool_catalog_db

    calls: list[dict[str, Any]] = []

    async def _resolve_from_db_management(
        db: Any,
        *,
        catalog_name: str | None,
        catalog_id: Any,
        metadata: Any,
        strict: bool,
    ) -> set[str]:
        calls.append(
            {
                "db": db,
                "catalog_name": catalog_name,
                "catalog_id": catalog_id,
                "metadata": metadata,
                "strict": strict,
            }
        )
        return {"media.search"}

    monkeypatch.setattr(
        tool_catalog_db,
        "resolve_tool_catalog_filter_names",
        _resolve_from_db_management,
    )
    db = object()

    resolved = await svc.resolve_tool_catalog_filter_names(
        db,
        catalog_name="A",
        catalog_id="12",
        metadata={"team_id": 7},
        strict=True,
    )

    assert resolved == {"media.search"}
    assert calls == [
        {
            "db": db,
            "catalog_name": "A",
            "catalog_id": "12",
            "metadata": {"team_id": 7},
            "strict": True,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("call_factory", "expected_log", "raw_marker"),
    [
        (
            lambda db: svc.list_tool_catalogs(db, org_id=None, team_id=None, limit=10, offset=0),
            "Failed to list tool catalogs",
            "tool catalogs list failed",
        ),
        (
            lambda db: svc.list_visible_tool_catalogs(db, scope_norm="global", admin_all=True),
            "Failed to list visible tool catalogs",
            "visible tool catalogs list failed",
        ),
        (
            lambda db: svc.create_tool_catalog(
                db,
                name="new-cat",
                description="desc",
                org_id=None,
                team_id=None,
                is_active=True,
            ),
            "Failed to create tool catalog",
            "tool catalog create failed",
        ),
        (
            lambda db: svc.get_tool_catalog(db, 42),
            "Failed to get tool catalog",
            "tool catalog get failed",
        ),
        (
            lambda db: svc.delete_tool_catalog(db, 42),
            "Failed to delete tool catalog",
            "tool catalog delete failed",
        ),
        (
            lambda db: svc.list_tool_catalog_entries(db, 42),
            "Failed to list tool catalog entries",
            "tool catalog entries list failed",
        ),
        (
            lambda db: svc.add_tool_catalog_entry(db, 42, "media.search", None),
            "Failed to add tool catalog entry",
            "tool catalog entry add failed",
        ),
        (
            lambda db: svc.delete_tool_catalog_entry(db, 42, "media.search"),
            "Failed to delete tool catalog entry",
            "tool catalog entry delete failed",
        ),
    ],
)
async def test_tool_catalog_service_sanitizes_backend_failure_logs(
    call_factory: Callable[[Any], Awaitable[Any]],
    expected_log: str,
    raw_marker: str,
) -> None:
    db = _ExplodingSqliteDb(f"{raw_marker} at /private/tool-catalogs.db")

    await _assert_tool_catalog_log_sanitized(
        lambda: call_factory(db),
        expected_log=expected_log,
        raw_marker=raw_marker,
    )


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("call", "expected_args", "expected_row"),
    [
        (
            lambda db: svc.create_tool_catalog(
                db, name="guarded-cat", description=None, org_id=None,
                team_id=None, is_active=True,
            ),
            ("guarded-cat", None, None, None, True),
            {"id": 42, "name": "guarded-cat"},
        ),
        (
            lambda db: svc.add_tool_catalog_entry(db, 42, "media.search", None),
            (42, "media.search", None),
            {"catalog_id": 42, "tool_name": "media.search", "module_id": None},
        ),
    ],
)
async def test_postgres_catalog_writes_pass_the_managed_query_guard(
    call: Callable[[Any], Awaitable[Any]],
    expected_args: tuple[Any, ...],
    expected_row: dict[str, Any],
) -> None:
    """Catalog writes must survive the same query guard used by AuthNZ PostgreSQL."""
    from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _guard_sql

    identity = object()
    writes: list[tuple[Any, ...]] = []

    async def execute(query: str, *args: Any) -> str:
        _guard_sql(query, backend="postgres", connection_identity=identity, operation="execute")
        writes.append(args)
        return "INSERT 0 1"

    async def fetchrow(query: str, *args: Any) -> dict[str, Any] | None:
        _guard_sql(query, backend="postgres", connection_identity=identity, operation="fetchrow")
        if query.startswith("INSERT INTO tool_catalogs "):
            assert "ON CONFLICT" in query and "RETURNING id" in query
            writes.append(args)
        return None if query.startswith("SELECT 1 ") else expected_row

    db = SimpleNamespace(_is_sqlite=False, execute=execute, fetchrow=fetchrow)
    assert await call(db) == expected_row
    assert writes == [expected_args]
