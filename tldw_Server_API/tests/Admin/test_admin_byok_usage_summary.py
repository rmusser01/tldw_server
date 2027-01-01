"""Read personal-key usage groups through the mounted admin route."""
from datetime import datetime, timedelta, timezone
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_byok
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal


@pytest.mark.parametrize("directory_size", [10, 1000])
def test_personal_usage_summary_is_paged_attributed_and_scoped(directory_size):
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT);
        CREATE TABLE llm_usage_log(ts TEXT, user_id INTEGER, provider TEXT, credential_source TEXT,
            billing_org_id INTEGER, total_tokens INTEGER, total_cost_usd REAL);
    """)
    conn.executemany("INSERT INTO users VALUES (?, ?)", [(i, f"user-{i}") for i in range(1, directory_size+1)])
    now = datetime.now(timezone.utc)
    recent, expired = [(now - timedelta(days=days)).isoformat() for days in (1, 35)]
    conn.executemany("INSERT INTO llm_usage_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                     [(recent, 1, "alpha", "user", 8, 2, 0.001)] * 5001 +
                     [(recent, 1, "alpha", "config", 8, 999, 99), (recent, 1, "alpha", None, 8, 90, 3),
                      (recent, 9999, "beta", "user", 8, 3, 1), (recent, 1, "alpha", "user", 2, 10, 1),
                      (expired, 1, "alpha", "user", 8, 10000, 10)])

    class Pool:
        pool = None
        queries = 0

        async def fetchall(self, sql, *args):
            self.queries += 1
            return conn.execute(sql, args).fetchall()

    pool = Pool()
    principal = AuthPrincipal(kind="user", user_id=1, username="admin", roles=["admin"], is_admin=True)
    app = FastAPI()
    app.include_router(admin_byok.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: principal
    app.dependency_overrides[admin_byok.get_db_pool] = lambda: pool
    try:
        with TestClient(app) as client:
            path = "/admin/byok/usage"
            response = client.get(path, params={"org_id": 8, "limit": 1})
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["total"] == 2
            assert data["unattributed_requests"] == 1
            assert data["items"][0] == {"user_id": 1, "username": "user-1", "provider": "alpha",
                                        "requests": 5001, "total_tokens": 10002, "total_cost_usd": pytest.approx(5.001)}
            assert pool.queries == 1
            last = client.get(path, params={"org_id": 8, "limit": 1, "offset": 1}).json()
            assert last["items"][0]["user_id"] == 9999 and last["items"][0]["username"] is None
            global_result = client.get(path).json()
            assert global_result["items"][0]["requests"] == 5002
            empty = client.get(path, params={"org_id": 3}).json()
            assert empty["items"] == [] and empty["total"] == 0 and empty["unattributed_requests"] == 0
            conn.execute("DROP TABLE users")
            assert client.get(path).status_code == 503
    finally:
        conn.close()
