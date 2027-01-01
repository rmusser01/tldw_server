from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from tldw_Server_API.app.core.Resource_Governance.policy_admin import AuthNZPolicyAdmin


class _TxConn:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> Any:
        self.execute_calls.append((str(query), tuple(args)))
        return "OK"


class _TxCtx:
    def __init__(self, conn: _TxConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _TxConn:
        return self._conn

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeDbPool:
    def __init__(self, *, is_postgres: bool) -> None:
        self.pool = object() if is_postgres else None
        self._is_sqlite = not is_postgres
        self.tx_conn = _TxConn()
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchone_calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> _TxCtx:
        return _TxCtx(self.tx_conn)

    async def execute(self, query: str, *args: Any) -> Any:
        self.execute_calls.append((str(query), tuple(args)))
        return "OK"

    async def fetchone(self, query: str, *args: Any) -> Any:
        self.fetchone_calls.append((str(query), tuple(args)))
        return None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_initialize_sqlite_backend_selection_uses_sqlite_schema() -> None:
    db = _FakeDbPool(is_postgres=False)
    admin = AuthNZPolicyAdmin(db_pool=db)

    await admin.initialize()

    assert admin._initialized is True
    assert db.tx_conn.execute_calls
    assert any("payload text not null" in q.lower() for q, _ in db.tx_conn.execute_calls)
    assert all("jsonb" not in q.lower() for q, _ in db.tx_conn.execute_calls)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_initialize_postgres_backend_selection_uses_postgres_schema() -> None:
    db = _FakeDbPool(is_postgres=True)
    admin = AuthNZPolicyAdmin(db_pool=db)

    await admin.initialize()

    assert admin._initialized is True
    assert db.tx_conn.execute_calls
    assert any("payload jsonb not null" in q.lower() for q, _ in db.tx_conn.execute_calls)
    assert all("autoincrement" not in q.lower() for q, _ in db.tx_conn.execute_calls)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("is_postgres", [False, True], ids=["sqlite", "postgres"])
@pytest.mark.parametrize("version", [None, 7], ids=["automatic", "explicit"])
async def test_upsert_policy_uses_one_write(is_postgres: bool, version: int | None) -> None:
    db = _FakeDbPool(is_postgres=is_postgres)
    admin = AuthNZPolicyAdmin(db_pool=db)
    await admin.initialize()

    await admin.upsert_policy("test.policy", {"requests": {"rpm": 10}}, version=version)

    assert db.fetchone_calls == []
    assert len(db.execute_calls) == 1
    _, args = db.execute_calls[0]
    assert args[:3] == ("test.policy", '{"requests": {"rpm": 10}}', 1 if version is None else version)
    assert isinstance(args[3], datetime if is_postgres else str)
