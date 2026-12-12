"""Tool grant batches and both projections of the role matrix on real stores."""

import secrets
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.api.v1.endpoints.admin import admin_rbac as api
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo as repo
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute
from tldw_Server_API.app.core.AuthNZ.settings import Settings

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class Counter:
    """Record actual driver calls, optionally interrupting a completed mutation."""

    def __init__(self, conn: Any, interrupt: bool = False) -> None:
        self.conn = conn
        self.interrupt = interrupt
        self.mutations = 0
        self.commits = 0
        self.queries: list[str] = []

    async def commit(self) -> None:
        self.commits += 1
        await self.conn.commit()

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.conn, name)

        async def counted(sql: str, *args: Any) -> Any:
            self.queries.append(sql)
            result = await method(sql, *args)
            if self.interrupt and "role_permissions" in sql and sql.startswith(("INSERT", "DELETE")):
                self.mutations += 1
                if self.mutations == 2:
                    raise RuntimeError("interrupted after mutation")
            return result

        return counted


async def test_sqlite_tool_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "tool-grants.db"
    ensure_authnz_tables(path)
    pool = DatabasePool(
        Settings(
            AUTH_MODE="multi_user",
            DATABASE_URL=f"sqlite:///{path}",
            JWT_SECRET_KEY=secrets.token_urlsafe(32),
        )
    )
    await pool.initialize()
    try:
        await exercise(pool, False, monkeypatch)
    finally:
        await pool.close()


async def test_postgres_tool_batches(isolated_test_environment: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    await exercise(await get_db_pool(), True, monkeypatch)


async def exercise(pool: DatabasePool, pg: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    async def postgres() -> bool:
        return pg

    monkeypatch.setattr(admin, "_is_postgres_backend", postgres)
    async with pool.transaction() as conn:
        await execute(conn, pg, "INSERT INTO roles (id, name) VALUES (951, 'batch-a'), (952, 'batch-b')")
    for size in (1, 100):
        tools = [f"batch.{n}" for n in reversed(range(size))]
        names = [f"tools.execute:{tool}" for tool in tools]
        payload = api.ToolPermissionBatchRequest(tool_names=tools + [" ", f" {tools[0]} "])
        async with pool.transaction() as conn:
            db = Counter(conn)
            rows = await api.grant_tool_permissions_batch(951, payload, db)
        assert db.commits == 0 and len(db.queries) <= 3
        assert [row.name for row in rows] == names
        assert rows[0].category == "tools"
        assert rows[0].description == f"Execute tool {tools[0]}"
        async with pool.transaction() as conn:
            again = await api.grant_tool_permissions_batch(951, payload, conn)
            db = Counter(conn)
            result = await api.revoke_tool_permissions_batch(951, payload, db)
            repeated = await api.revoke_tool_permissions_batch(951, payload, conn)
        assert again == rows
        assert db.commits == 0 and len(db.queries) <= 2
        assert result == {"revoked": names, "count": size}
        assert repeated == {"revoked": [], "count": 0}

    prefix = api.ToolPermissionPrefixRequest(prefix="batch.")
    async with pool.transaction() as conn:
        db = Counter(conn)
        granted = await api.grant_tool_permissions_by_prefix(952, prefix, db)
        grant_count = len(db.queries)
        db = Counter(conn)
        removed = await api.revoke_tool_permissions_by_prefix(952, prefix, db)
        repeated = await api.revoke_tool_permissions_by_prefix(952, prefix, conn)
    assert len(granted) == 100
    assert grant_count <= 2 and len(db.queries) <= 2
    assert removed == {"revoked": [row.name for row in granted], "count": 100}
    assert repeated == {"revoked": [], "count": 0}

    await verify_rollback(pool, pg)
    await verify_matrix(pool)


async def verify_rollback(pool: DatabasePool, pg: bool) -> None:
    tools = [f"rollback.{i:04d}" for i in range(301)]
    payload = api.ToolPermissionBatchRequest(tool_names=tools)
    for action in (api.grant_tool_permissions_batch, api.revoke_tool_permissions_batch):
        with pytest.raises(HTTPException) as exc:
            async with pool.transaction() as conn:
                db = Counter(conn, interrupt=True)
                await action(951, payload, db)
        assert exc.value.status_code == 500 and db.mutations == 2
        async with pool.transaction() as conn:
            rows = await repo.list_role_tool_permissions(conn, is_postgres=pg, role_id=951)
            if action is api.grant_tool_permissions_batch:
                assert not rows
                assert not await repo.list_permissions(conn, is_postgres=pg, search="rollback.")
                await api.grant_tool_permissions_batch(951, payload, conn)
            else:
                assert [row["name"] for row in rows] == [f"tools.execute:{name}" for name in tools]


async def verify_matrix(pool: DatabasePool) -> None:
    async with pool.transaction() as conn:
        for role, name in [(951, "page.a"), (952, "page.b")]:
            await api.grant_tool_permissions_batch(role, api.ToolPermissionBatchRequest(tool_names=[name]), conn)
        for offset, role_names, total in [
            (0, None, 2),
            (1, None, 2),
            (0, ["batch-b"], 1),
            (2, None, 2),
            (0, ["absent"], 0),
        ]:
            db = Counter(conn)
            filters = {
                "category": "tools",
                "search": "page.",
                "role_search": "batch-",
                "role_names": role_names,
                "roles_limit": 1,
                "roles_offset": offset,
                "db": db,
            }
            matrix = await api.get_roles_matrix(**filters)
            boolean = await api.get_roles_matrix_boolean(**filters)
            assert matrix.total_roles == boolean.total_roles == total
            assert boolean.permission_names == ["tools.execute:page.a", "tools.execute:page.b"]
            assert [p.name for p in matrix.permissions] == boolean.permission_names
            if offset >= total:
                assert not matrix.roles and not boolean.roles and not boolean.matrix and not matrix.grants
                assert all("role_permissions" not in sql for sql in db.queries)
            else:
                index = 1 if role_names else offset
                assert [r.id for r in matrix.roles] == [r.id for r in boolean.roles] == [951 + index]
                assert [(g.role_id, g.permission_id) for g in matrix.grants] == [
                    (951 + index, matrix.permissions[index].id)
                ]
                assert boolean.matrix == [[index == 0, index == 1]]
