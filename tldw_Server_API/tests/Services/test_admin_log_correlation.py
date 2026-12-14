"""Scoped audit-to-log correlation through the registered admin read routes."""

from collections import deque
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Logging import system_log_buffer
from tldw_Server_API.app.services import admin_scope_service, admin_users_service


@pytest.mark.asyncio
async def test_audit_request_search_reaches_scoped_regex_matches_across_pages(monkeypatch):
    app = FastAPI()
    app.include_router(admin_system.router, prefix="/admin")
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], org_ids=[41], team_ids=[])
    app.dependency_overrides[admin_system.get_auth_principal] = lambda: principal
    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=[41]))
    now = datetime.now(timezone.utc)
    entries = [
        {"timestamp": now + timedelta(seconds=i), "order": i, "level": "INFO", "message": f"Worker {i} done",
         "request_id": "audit-run" if i < 52 else "other", "org_id": 41, "user_id": 8}
        for i in range(82)
    ]
    entries += [{**entries[0], "org_id": 42}, {**entries[0], "user_id": 9}, {**entries[0], "message": "idle"}]
    monkeypatch.setattr(system_log_buffer, "ensure_system_log_buffer", lambda: None)
    monkeypatch.setattr(system_log_buffer, "_BUFFER", deque())
    monkeypatch.setattr(system_log_buffer, "_read_log_file_entries", lambda: iter(entries))

    async with aiosqlite.connect(":memory:") as db:
        await db.executescript("""
            CREATE TABLE users(id INTEGER, username TEXT);
            CREATE TABLE org_members(org_id INTEGER, user_id INTEGER);
            CREATE TABLE audit_logs(id INTEGER PRIMARY KEY, user_id INTEGER, action TEXT, resource_type TEXT,
                resource_id INTEGER, status TEXT, details TEXT, ip_address TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO users VALUES (1, 'admin');
            INSERT INTO org_members VALUES (41, 1);
        """)
        await admin_users_service._insert_user_deactivation_audit(
            db, is_pg=False, actor_id=1, target_user_id=8, reason="fixture", source_request_id="audit-run",
        )
        app.dependency_overrides[admin_system.get_db_read_transaction] = lambda: db
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
            audit = (await client.get("/admin/audit-log", params={"org_id": 41})).json()
            request_id = audit["entries"][0]["request_id"]
            assert request_id == "audit-run"
            query = {"request_id": request_id, "query_mode": "regex", "query": r"Worker \d+ done",
                     "user_id": 8, "limit": 25}
            pages = []
            for offset in (0, 25, 50):
                response = await client.get("/admin/system/logs", params={**query, "offset": offset})
                assert response.status_code == 200
                page = response.json()
                assert page["total"] == 52
                pages.extend(row["message"] for row in page["items"])
            assert pages == [f"Worker {i} done" for i in reversed(range(52))]
            denied = await client.get("/admin/system/logs", params={**query, "org_id": 42})
            assert denied.json()["total"] == 0
            invalid = await client.get("/admin/system/logs", params={**query, "query": "["})
            assert invalid.status_code == 400
