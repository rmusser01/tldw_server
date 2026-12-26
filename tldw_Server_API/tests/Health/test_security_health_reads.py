"""Security health reads committed, principal-scoped events without owning a writer."""

import asyncio
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import health
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Audit.unified_audit_service import (
    AuditContext,
    AuditEventType,
    UnifiedAuditService,
)
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_LOGS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    StoragePathValidationError,
)


def _client(user_id: int | None) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(health.router)
    principal = AuthPrincipal(kind="user", user_id=user_id, permissions=[SYSTEM_LOGS])
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["per_user", "shared"])
async def test_polling_uses_scoped_read_only_snapshots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    path = tmp_path / "events #1.db"
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_MODE", mode)
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_ROLLBACK", False)
    monkeypatch.setenv("AUDIT_SHARED_DB_PATH", str(path))
    monkeypatch.setattr(DatabasePaths, "resolve_shared_audit_db_path", lambda: path)
    monkeypatch.setattr(DatabasePaths, "resolve_audit_db_path", lambda uid: path if uid == 7 else tmp_path / "other.db")
    writer = UnifiedAuditService(db_path=str(path), storage_mode=mode, enable_pii_detection=False)
    await writer.initialize(start_background_tasks=False)

    async def write_event(uid: int) -> None:
        await writer.log_event(
            event_type=AuditEventType.SECURITY_SCAN,
            context=AuditContext(user_id=str(uid), ip_address=f"192.0.2.{uid}"),
            result="failure",
        )
        await writer.flush(raise_on_failure=True)

    stopped = False
    try:
        await writer.log_event(
            event_type=AuditEventType.SECURITY_SCAN,
            context=AuditContext(user_id="7", ip_address="192.0.2.99"),
            result="success",
        )
        await write_event(7)
        if mode == "shared":
            await write_event(8)
        traced: list[str] = []
        connect = sqlite3.connect

        def trace(*args, **kwargs):
            connection = connect(*args, **kwargs)
            connection.set_trace_callback(traced.append)
            return connection

        monkeypatch.setattr(sqlite3, "connect", trace)
        async with _client(7) as client:
            for _ in range(2):
                response = await client.get("/health/security")
                assert response.status_code == 200
                summary = response.json()["summary"]
                assert (summary["total_events"], summary["failure_events"]) == (2, 1)
                assert summary["top_failing_ips"] == ["192.0.2.7"]
            queries = [s.strip().upper() for s in traced]
            assert sum(s.startswith("SELECT") for s in queries) == 4
            assert queries and all(s.startswith(("BEGIN", "SELECT", "ROLLBACK", "COMMIT")) for s in queries)
            assert not any("CHAIN_HASH" in s or "EVENT_HASH" in s for s in queries)

            during_write, _ = await asyncio.gather(client.get("/health/security"), write_event(7))
            current = during_write.json()["summary"]
            assert (current["total_events"], current["failure_events"]) in {(2, 1), (3, 2)}
            during_stop, _ = await asyncio.gather(client.get("/health/security"), writer.stop())
            stopped = True
            assert during_stop.json()["summary"]["failure_events"] == 2
    finally:
        if not stopped:
            await writer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("uid", [None, 0])
async def test_no_scope_against_populated_shared_audit_db_is_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, uid: int | None
) -> None:
    path = tmp_path / "populated_shared.db"
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_MODE", "shared")
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_ROLLBACK", False)
    monkeypatch.setenv("AUDIT_SHARED_DB_PATH", str(path))
    monkeypatch.setattr(DatabasePaths, "resolve_shared_audit_db_path", lambda: path)
    writer = UnifiedAuditService(db_path=str(path), storage_mode="shared", enable_pii_detection=False)
    await writer.initialize(start_background_tasks=False)
    try:
        await writer.log_event(
            event_type=AuditEventType.SECURITY_SCAN,
            context=AuditContext(user_id="7", ip_address="192.0.2.7"),
            result="failure",
        )
        await writer.flush(raise_on_failure=True)
    finally:
        await writer.stop()

    async with _client(uid) as client:
        response = await client.get("/health/security")
    assert response.status_code == 503
    body = response.json()
    assert body["risk_level"] == body["status"] == "unknown"
    assert body["summary"] == {}
    assert body["error"] == "Security health unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["shared", "per_user"])
async def test_missing_audit_file_is_unknown_without_creating_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    base = tmp_path / "nonexistent_parent"
    path = base / "missing.db"
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_MODE", mode)
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_ROLLBACK", False)
    monkeypatch.setenv("AUDIT_SHARED_DB_PATH", str(path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    async with _client(7) as client:
        response = await client.get("/health/security")
    assert response.status_code == 503
    body = response.json()
    assert body["risk_level"] == body["status"] == "unknown"
    assert body["summary"] == {}
    assert body["error"] == "Security health unavailable"
    assert not base.exists()
    assert not path.exists()


@pytest.mark.asyncio
async def test_storage_path_validation_error_returns_unknown_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_MODE", "per_user")
    monkeypatch.setitem(config.settings, "AUDIT_STORAGE_ROLLBACK", False)

    def _reject_path(_user_id: int) -> Path:
        raise StoragePathValidationError("untrusted audit root")

    monkeypatch.setattr(DatabasePaths, "resolve_audit_db_path", _reject_path)
    async with _client(7) as client:
        response = await client.get("/health/security")
    assert response.status_code == 503
    body = response.json()
    assert body["risk_level"] == body["status"] == "unknown"
    assert body["summary"] == {}
    assert body["error"] == "Security health unavailable"
