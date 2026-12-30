from __future__ import annotations

from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_system_service as svc


class _CursorStub:
    def __init__(self, *, row: Any = None, rows: list[Any] | None = None) -> None:
        self._row = row
        self._rows = list(rows or ([] if row is None else [row]))
        self.description = [(key,) for key in ('total_used_mb', 'avg_used_mb', 'max_used_mb')]

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def fetchone(self) -> Any:
        return self._row

    async def fetchall(self) -> list[Any]:
        return list(self._rows)


class _SqliteRowLike:
    def __init__(self, keys: list[str], values: tuple[Any, ...]) -> None:
        self._keys = list(keys)
        self._values = tuple(values)

    def keys(self) -> list[str]:
        return list(self._keys)

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._values[key]
        idx = self._keys.index(str(key))
        return self._values[idx]


class _SqliteDbWithPgTraps:
    def __init__(self) -> None:
        self._is_sqlite = True
        self.execute_calls: list[tuple[str, Any]] = []
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchval_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> Any:  # pragma: no cover - trap
        self.fetchrow_calls.append((str(query), tuple(args)))
        raise AssertionError("sqlite path should not use fetchrow()")

    async def fetchval(self, query: str, *args: Any) -> Any:  # pragma: no cover - trap
        self.fetchval_calls.append((str(query), tuple(args)))
        raise AssertionError("sqlite path should not use fetchval()")

    async def fetch(self, query: str, *args: Any) -> list[Any]:  # pragma: no cover - trap
        self.fetch_calls.append((str(query), tuple(args)))
        raise AssertionError("sqlite path should not use fetch()")

    async def execute(self, query: str, params: Any = ()) -> _CursorStub:
        self.execute_calls.append((str(query), params))
        q = str(query).lower()
        if "from users" in q and "count(*) as total_users" in q:
            return _CursorStub(row=(10, 8, 7, 1, 2))
        if "native_chat_quota_reservations" in q:
            return _CursorStub(row=(100.0, 12.5, 50.0))
        if "from sessions" in q and "count(distinct user_id) as unique_users" in q:
            return _CursorStub(row=(4, 3))
        if "select count(*)" in q and "from audit_logs a" in q:
            return _CursorStub(row=(1,))
        if "select a.id, a.user_id" in q and "from audit_logs a" in q:
            return _CursorStub(
                rows=[
                    (
                        99,
                        1,
                        "alice",
                        "login",
                        "session",
                        123,
                        {"ok": True},
                        "127.0.0.1",
                        "2026-02-09T00:00:00+00:00",
                    )
                ]
            )
        raise AssertionError(f"Unexpected query: {query!r}")


class _PostgresDbWithSqliteTraps:
    def __init__(self) -> None:
        self._is_sqlite = False
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchval_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, Any]] = []

    async def execute(self, query: str, params: Any = ()) -> Any:  # pragma: no cover - trap
        self.execute_calls.append((str(query), params))
        raise AssertionError("postgres path should not use sqlite execute()")

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.fetchrow_calls.append((str(query), tuple(args)))
        if "?" in query:
            raise AssertionError("postgres path should not use sqlite placeholders")
        q = str(query).lower()
        if "from users" in q and "count(*) as total_users" in q:
            return {
                "total_users": 12,
                "active_users": 9,
                "verified_users": 8,
                "admin_users": 2,
                "new_users_30d": 3,
            }
        if "native_chat_quota_reservations" in q:
            return {
                "total_used_mb": 200.0,
                "total_quota_mb": 1500.0,
                "avg_used_mb": 16.5,
                "max_used_mb": 80.0,
            }
        if "from sessions" in q and "count(distinct user_id) as unique_users" in q:
            return {"active_sessions": 5, "unique_users": 4}
        return {}

    async def fetchval(self, query: str, *args: Any) -> int:
        self.fetchval_calls.append((str(query), tuple(args)))
        if "?" in query:
            raise AssertionError("postgres path should not use sqlite placeholders")
        return 1

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((str(query), tuple(args)))
        if "?" in query:
            raise AssertionError("postgres path should not use sqlite placeholders")
        return [
            {
                "id": 77,
                "user_id": 1,
                "username": "alice",
                "action": "login",
                "resource_type": "session",
                "resource_id": 456,
                "details": {"ok": True},
                "ip_address": "127.0.0.1",
                "created_at": "2026-02-09T00:00:00+00:00",
            }
        ]


class _FailingStatsDb:
    _is_sqlite = True

    async def execute(self, query: str, params: Any = ()) -> _CursorStub:
        raise RuntimeError("stats unavailable")


def _admin_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        permissions=[],
        is_admin=True,
        org_ids=[],
        team_ids=[],
    )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_system_stats_sqlite_backend_selection_uses_execute() -> None:
    db = _SqliteDbWithPgTraps()

    response = await svc.get_system_stats(db)

    assert response.users.total == 10
    assert response.storage.total_used_mb == 100.0
    # The real SELECT is now 3 columns (total_used_mb, avg_used_mb, max_used_mb); storage_keys
    # must match that shape or these two map to the wrong values in the raw-tuple fallback.
    assert response.storage.average_used_mb == 12.5
    assert response.storage.max_used_mb == 50.0
    assert response.sessions.active == 4
    assert db.execute_calls
    assert not db.fetchrow_calls
    assert not db.fetchval_calls
    assert not db.fetch_calls


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_system_stats_sqlite_row_objects_use_row_keys() -> None:
    class _SqliteDbWithRowObjects(_SqliteDbWithPgTraps):
        async def execute(self, query: str, params: Any = ()) -> _CursorStub:
            self.execute_calls.append((str(query), params))
            q = str(query).lower()
            if "from users" in q and "count(*) as total_users" in q:
                return _CursorStub(
                    row=_SqliteRowLike(
                        ["total_users", "active_users", "verified_users", "admin_users", "new_users_30d"],
                        (10, 8, 7, 1, 2),
                    )
                )
            if "native_chat_quota_reservations" in q:
                return _CursorStub(
                    row=_SqliteRowLike(
                        ["total_used_mb", "avg_used_mb", "max_used_mb"],
                        (100.0, 12.5, 50.0),
                    )
                )
            if "from sessions" in q and "count(distinct user_id) as unique_users" in q:
                return _CursorStub(
                    row=_SqliteRowLike(
                        ["active_sessions", "unique_users"],
                        (4, 3),
                    )
                )
            raise AssertionError(f"Unexpected query: {query!r}")

    db = _SqliteDbWithRowObjects()

    response = await svc.get_system_stats(db)

    assert response.users.total == 10
    # total_quota_mb no longer sums the legacy column; it is always null (spec 2 Sec. 5).
    assert response.storage.total_quota_mb is None
    assert response.sessions.unique_users == 3


@pytest.mark.asyncio
@pytest.mark.unit
async def test_debug_decode_token_reports_decoded_without_claiming_signature_validation() -> None:
    result = await svc.debug_decode_token(
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMiLCJpc3MiOiJ0ZXN0In0.signature"
    )

    assert result["decoded"] is True
    assert result["signature_verified"] is False
    assert result["subject"] == "123"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_debug_decode_token_sanitizes_decode_failures() -> None:
    result = await svc.debug_decode_token("header.payload.signature")

    assert result["decoded"] is False
    assert result["signature_verified"] is False
    assert result["error"] == "Failed to decode token."
    assert "Expecting value" not in result["error"]
    assert "header" not in result["error"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_debug_resolve_permissions_sanitizes_backend_failures() -> None:
    class _FailingDebugDb:
        async def execute(self, *_args, **_kwargs):
            raise RuntimeError("permission DB failed at /private/admin-permissions.db")

    result = await svc.debug_resolve_permissions(42, _FailingDebugDb())

    assert result["user_id"] == 42
    assert result["roles"] == []
    assert result["effective_permissions"] == []
    assert result["error"] == "Failed to resolve permissions."
    assert "permission DB failed" not in result["error"]
    assert "/private/admin-permissions.db" not in result["error"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_system_stats_postgres_backend_selection_uses_fetchrow() -> None:
    db = _PostgresDbWithSqliteTraps()

    response = await svc.get_system_stats(db)

    assert response.users.total == 12
    assert response.storage.max_used_mb == 80.0
    assert response.sessions.unique_users == 4
    assert len(db.fetchrow_calls) >= 3
    assert not db.execute_calls


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_system_stats_reports_unavailable_when_queries_fail() -> None:
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        await svc.get_system_stats(_FailingStatsDb())
    assert exc.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_audit_log_sqlite_backend_selection_uses_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _org_ids(_principal: AuthPrincipal) -> None:
        return None

    monkeypatch.setattr(svc.admin_scope_service, "get_admin_org_ids", _org_ids)
    db = _SqliteDbWithPgTraps()

    response = await svc.get_audit_log(
        user_id=None,
        action=None,
        resource=None,
        start=None,
        end=None,
        days=7,
        limit=10,
        offset=0,
        org_id=None,
        principal=_admin_principal(),
        db=db,
    )

    assert response.total == 1
    assert response.entries and response.entries[0].resource == "session:123"
    assert db.execute_calls
    assert not db.fetchval_calls
    assert not db.fetch_calls


@pytest.mark.asyncio
@pytest.mark.unit
async def test_get_audit_log_postgres_backend_selection_uses_fetch_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _org_ids(_principal: AuthPrincipal) -> None:
        return None

    monkeypatch.setattr(svc.admin_scope_service, "get_admin_org_ids", _org_ids)
    db = _PostgresDbWithSqliteTraps()

    response = await svc.get_audit_log(
        user_id=None,
        action=None,
        resource=None,
        start=None,
        end=None,
        days=7,
        limit=10,
        offset=0,
        org_id=None,
        principal=_admin_principal(),
        db=db,
    )

    assert response.total == 1
    assert response.entries and response.entries[0].resource == "session:456"
    assert db.fetchval_calls
    assert db.fetch_calls
    assert not db.execute_calls


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("postgres", [False, True])
async def test_explicit_zero_audit_user_filter_is_scoped_and_parameterized(monkeypatch, postgres) -> None:
    from unittest.mock import AsyncMock

    scope = AsyncMock()
    monkeypatch.setattr(svc.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))
    monkeypatch.setattr(svc.admin_scope_service, "enforce_admin_user_scope", scope)
    db = _PostgresDbWithSqliteTraps() if postgres else _SqliteDbWithPgTraps()
    principal = _admin_principal()
    await svc.get_audit_log(
        user_id=0,
        action=None,
        resource=None,
        start=None,
        end=None,
        days=7,
        limit=10,
        offset=0,
        org_id=None,
        principal=principal,
        db=db,
    )
    scope.assert_awaited_once_with(principal, 0, require_hierarchy=False)
    queries = db.fetchval_calls + db.fetch_calls if postgres else db.execute_calls
    selected = [(query, params) for query, params in queries if "audit_logs a" in query]
    assert selected and all(
        ("a.user_id = $1" if postgres else "a.user_id = ?") in query and params[0] == 0 for query, params in selected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"action_group": "destructive"}, ["user.DELETE", "token.revoke"]),
        ({"action_group": "login"}, ["auth.login_failed", "login.success"]),
        ({"action_group": "security"}, ["auth.security_lock"]),
        ({"action_group": "admin"}, ["feature_flag.changed", "maintenance.run"]),
        ({"admin_users_only": True}, ["featureXflag.changed", "token.revoke"]),
        ({"action": "maintenance.*"}, ["maintenance.run"]),
        ({"action": "user.DELETE"}, ["user.DELETE"]),
    ],
)
async def test_audit_presets_filter_the_full_scoped_population_before_paging(monkeypatch, filters, expected):
    from unittest.mock import AsyncMock

    import aiosqlite

    monkeypatch.setattr(svc.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=[41, 42]))
    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE users(id INTEGER, username TEXT, role TEXT, is_superuser BOOLEAN);
            CREATE TABLE roles(id INTEGER, name TEXT);
            CREATE TABLE user_roles(user_id INTEGER, role_id INTEGER);
            CREATE TABLE org_members(user_id INTEGER, org_id INTEGER);
            CREATE TABLE audit_logs(id INTEGER PRIMARY KEY, user_id INTEGER, action TEXT, resource_type TEXT,
                resource_id INTEGER, details TEXT, ip_address TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO users VALUES (1, 'member', 'user', 0), (2, 'other', 'user', 0), (3, 'owner', 'user', 0);
            INSERT INTO roles VALUES (1, 'owner');
            INSERT INTO user_roles VALUES (3, 1);
            INSERT INTO org_members VALUES (1, 41), (1, 42), (2, 99), (3, 41);
        """)
        events = [(1, 'maintenance.run'), (3, 'token.revoke'), (1, 'login.success'), (1, 'auth.security_lock'),
                  (1, 'auth.login_failed'), (1, 'user.DELETE'), (1, 'feature_flag.changed'),
                  (3, 'featureXflag.changed'), (2, 'admin.delete'), (2, 'login.denied')]
        await db.executemany("INSERT INTO audit_logs(user_id, action) VALUES (?, ?)", events + [(1, 'read')] * 1001)
        for offset in range(len(expected) + 1):
            args = {"user_id": None, "action": None, "resource": None, "start": None, "end": None,
                    "days": 7, "limit": 1, "offset": offset, "org_id": None, **filters}
            page = await svc.get_audit_log(principal=_admin_principal(), db=db, **args)
            assert page.total == len(expected)
            assert [entry.action for entry in page.entries] == expected[offset:offset + 1]


@pytest.mark.asyncio
async def test_export_bounded_slices_cover_all_10001_authorized_matches(monkeypatch):
    import csv
    import io
    import json
    from unittest.mock import AsyncMock

    import aiosqlite

    monkeypatch.setattr(svc.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=[41, 42]))
    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE users(id INTEGER, username TEXT);
            CREATE TABLE org_members(user_id INTEGER, org_id INTEGER);
            CREATE TABLE audit_logs(id INTEGER PRIMARY KEY, user_id INTEGER, action TEXT, resource_type TEXT,
                resource_id INTEGER, details TEXT, ip_address TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO users VALUES (1, 'in-scope'), (2, 'other-org');
            INSERT INTO org_members VALUES (1, 41), (2, 42);
        """)
        await db.executemany("INSERT INTO audit_logs(user_id, action) VALUES (?, ?)",
                             [(1, "selected")] * 10001 + [(2, "selected"), (1, "excluded")])
        filters = {"org_id": 41, "action": "selected", "user_id": None, "resource": None, "start": None,
                   "end": None, "days": 30, "db": db, "principal": _admin_principal()}
        preview, _, filename = await svc.export_audit_log(**filters, limit=1, offset=0, format="json")
        assert filename == "audit_log.json"
        payload = json.loads(preview)
        assert payload["total"] == 10001 and len(payload["items"]) == 1
        ids = []
        for offset in range(0, payload["total"], 1000):
            size = min(1000, payload["total"] - offset)
            content, _, filename = await svc.export_audit_log(**filters, limit=size, offset=offset, format="csv")
            assert filename == "audit_log.csv"
            rows = list(csv.DictReader(io.StringIO(content)))
            assert len(rows) == size
            ids.extend(int(row["id"]) for row in rows)
        assert ids == list(range(10001, 0, -1))


@pytest.mark.asyncio
async def test_permission_diagnostic_distinguishes_a_missing_subject_from_a_user_without_grants(monkeypatch):
    import aiosqlite
    from fastapi import HTTPException

    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY);
            CREATE TABLE user_roles (user_id INTEGER, role_id INTEGER, expires_at TEXT);
            CREATE TABLE roles (id INTEGER, name TEXT);
            INSERT INTO users VALUES (17), (18), (19);
            INSERT INTO roles VALUES (7, 'member'), (8, 'former'), (9, 'temporary');
            INSERT INTO user_roles VALUES
                (17, 7, NULL), (17, 8, '2000-01-01'), (17, 9, '2999-01-01'),
                (19, 8, '2000-01-01');
        """)
        monkeypatch.setattr(svc, "get_effective_permissions", lambda user_id: ["fixture.read"] if user_id == 17 else [])
        result = await svc.debug_resolve_permissions(17, db)
        assert result["roles"] == ["member", "temporary"]
        assert result["effective_permissions"] == ["fixture.read"]
        assert (await svc.debug_resolve_permissions(19, db))["roles"] == []
        assert (await svc.debug_resolve_permissions(18, db))["roles"] == []
        with pytest.raises(HTTPException) as missing:
            await svc.debug_resolve_permissions(77, db)
        assert missing.value.status_code == 404
