"""Real-backend rotation rejection, rollback, and audit contracts."""

import sqlite3
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services
from tldw_Server_API.app.api.v1.endpoints.admin.admin_api_keys import admin_delete_virtual_key
from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
from tldw_Server_API.app.core.AuthNZ import api_key_manager as manager_module
from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager, reset_api_key_manager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.services import admin_api_keys_service

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def rotation_context(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, fresh_services,
) -> AsyncIterator[tuple[APIKeyManager, int]]:
    backend = request.param
    db_url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if backend == "postgres"
        else f"sqlite:///{tmp_path / 'rotation.db'}"
    )
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("JWT_SECRET_KEY", uuid.uuid4().hex + uuid.uuid4().hex)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_api_key_manager()
    await shutdown_all_audit_services()
    reset_settings()
    pool = await get_db_pool()
    try:
        assert bool(pool.pool) is (backend == "postgres")
        users = UsersDB(pool)
        await users.initialize(ensure_schema=False)
        user = await users.create_user(  # nosec B106 # Inert fixture hash, never used for login
            username="rotation-user",
            email="rotation@example.com",
            password_hash="unused-fixture-hash",
        )
        manager = APIKeyManager(db_pool=pool)
        await manager.initialize()
        yield manager, int(user["id"])
    finally:
        await shutdown_all_audit_services()
        await reset_api_key_manager()
        reset_settings()


def _audit_rows(user_id: int) -> list[tuple[str, str]]:
    """Read the real per-user audit receipt independently of manager state."""
    with sqlite3.connect(DatabasePaths.get_audit_db_path(user_id)) as conn:
        return conn.execute(
            "SELECT action, resource_id FROM audit_events ORDER BY timestamp, event_id"
        ).fetchall()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_state", ["missing", "foreign", "revoked", "late_inactive", "late_suspended"])
async def test_rotation_rejection_preserves_value_error_and_state(
    rotation_context: tuple[APIKeyManager, int],
    monkeypatch: pytest.MonkeyPatch,
    source_state: str,
) -> None:
    manager, user_id = rotation_context
    pool = manager.db_pool
    created = await manager.create_api_key(user_id=user_id, name="source", scope="read")
    key_id = int(created["id"])
    repo = manager._get_repo()
    active_snapshot = await repo.fetch_key_for_user(key_id, user_id)
    if source_state in {"revoked", "late_inactive"}:
        await manager.revoke_api_key(key_id, user_id=user_id, reason="test rejection")
    if source_state == "late_suspended":
        now = datetime.now(timezone.utc)
        await repo.suspend_keys_created_since(user_id=user_id, since=now - timedelta(days=1), now=now)
    if source_state in {"late_inactive", "late_suspended"}:
        # Model a stale active read; the real conditional update must still reject
        # the persisted restriction and roll back its provisional replacement key.
        monkeypatch.setattr(repo, "fetch_key_for_user", AsyncMock(return_value=active_snapshot))

    before = [dict(row) for row in await pool.fetchall("SELECT * FROM api_keys ORDER BY id")]
    audit_before = _audit_rows(user_id)
    with pytest.raises(ValueError, match="^API key not found or unauthorized$"):
        await manager.rotate_api_key(
            key_id=key_id + 1 if source_state == "missing" else key_id,
            user_id=user_id + 1 if source_state == "foreign" else user_id,
        )

    assert [dict(row) for row in await pool.fetchall("SELECT * FROM api_keys ORDER BY id")] == before
    assert _audit_rows(user_id) == audit_before


@pytest.mark.asyncio
async def test_rotation_commits_links_and_mandatory_audit(
    rotation_context: tuple[APIKeyManager, int],
) -> None:
    manager, user_id = rotation_context
    original = await manager.create_api_key(user_id=user_id, name="source", scope="read")

    rotated = await manager.rotate_api_key(key_id=int(original["id"]), user_id=user_id)

    rows = [dict(row) for row in await manager.db_pool.fetchall("SELECT * FROM api_keys ORDER BY id")]
    assert len(rows) == 2
    assert (rows[0]["id"], rows[0]["status"], rows[0]["rotated_to"]) == (
        original["id"], "rotated", rotated["id"]
    )
    assert (rows[1]["id"], rows[1]["status"], rows[1]["rotated_from"]) == (
        rotated["id"], "active", original["id"]
    )
    assert ("api_key.rotate", str(rotated["id"])) in _audit_rows(user_id)


@pytest.mark.asyncio
async def test_rotation_audit_failure_rolls_back_both_keys(
    rotation_context: tuple[APIKeyManager, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, user_id = rotation_context
    original = await manager.create_api_key(user_id=user_id, name="source", scope="read")
    before = [dict(row) for row in await manager.db_pool.fetchall("SELECT * FROM api_keys ORDER BY id")]
    audit_before = _audit_rows(user_id)
    monkeypatch.setattr(
        manager_module,
        "emit_mandatory_api_key_management_audit",
        AsyncMock(side_effect=MandatoryAuditWriteError("Mandatory audit persistence unavailable")),
    )

    with pytest.raises(MandatoryAuditWriteError, match="Mandatory audit persistence unavailable"):
        await manager.rotate_api_key(key_id=int(original["id"]), user_id=user_id)

    assert [dict(row) for row in await manager.db_pool.fetchall("SELECT * FROM api_keys ORDER BY id")] == before
    assert _audit_rows(user_id) == audit_before


@pytest.mark.asyncio
async def test_unrelated_value_error_remains_a_storage_failure(
    rotation_context: tuple[APIKeyManager, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, user_id = rotation_context
    monkeypatch.setattr(
        manager._get_repo(), "fetch_key_for_user", AsyncMock(side_effect=ValueError("invalid storage value"))
    )

    with pytest.raises(DatabaseError, match="Failed to rotate API key"):
        await manager.rotate_api_key(key_id=1, user_id=user_id)


@pytest.mark.asyncio
async def test_virtual_rotation_preserves_constraints(rotation_context):
    manager, user_id = rotation_context
    parent = await manager.create_api_key(user_id=user_id, name="parent")
    source = await manager.create_virtual_key(
        user_id=user_id,
        name="limited",
        parent_key_id=parent["id"],
        allowed_endpoints=["chat.completions"],
        allowed_providers=["local"],
        allowed_models=["test-model"],
        budget_day_tokens=50,
        budget_month_tokens=200,
        budget_day_usd=1,
        budget_month_usd=5,
        allowed_methods=["POST"],
        max_calls=3,
    )
    replacement = await manager.rotate_api_key(source["id"], user_id)
    repo = manager._get_repo()
    before = await repo.fetch_key_for_user(source["id"], user_id)
    after = await repo.fetch_key_for_user(replacement["id"], user_id)
    assert after["expires_at"] == before["expires_at"]
    for field in (
        "is_virtual", "parent_key_id", "org_id", "team_id", "scope", "metadata",
        "llm_budget_day_tokens", "llm_budget_month_tokens", "llm_budget_day_usd", "llm_budget_month_usd",
        "llm_allowed_endpoints", "llm_allowed_providers", "llm_allowed_models",
    ):
        assert after[field] == before[field], field


@pytest.mark.asyncio
async def test_virtual_admin_revoke_checks_scope_owner_and_kind(rotation_context, monkeypatch):
    manager, user_id = rotation_context
    monkeypatch.setattr(admin_api_keys_service, "get_api_key_manager", AsyncMock(return_value=manager))
    admin = AuthPrincipal(kind="user", user_id=user_id, roles=["admin"])
    regular = await manager.create_api_key(user_id=user_id, name="ordinary")
    virtual = await manager.create_virtual_key(user_id=user_id, name="limited")
    for owner, key in ((user_id, regular), (user_id + 1, virtual)):
        with pytest.raises(HTTPException) as rejected:
            await admin_delete_virtual_key(owner, key["id"], principal=admin)
        assert rejected.value.status_code == 404

    await admin_delete_virtual_key(user_id, virtual["id"], principal=admin)
    repo = manager._get_repo()
    assert (await repo.fetch_key_for_user(regular["id"], user_id))["status"] == "active"
    assert (await repo.fetch_key_for_user(virtual["id"], user_id))["status"] == "revoked"
    assert ("api_key.revoke", str(virtual["id"])) in _audit_rows(user_id)


@pytest.mark.asyncio
@pytest.mark.concurrent
async def test_competing_rotations_wait_without_transactions_and_recheck_status(rotation_context, monkeypatch):
    """Both derivations start on an active key. Only the first to commit may rotate it."""
    import asyncio
    import threading
    from contextlib import asynccontextmanager

    manager, user_id = rotation_context
    created = await manager.create_api_key(user_id=user_id, name="source")
    pool = manager.db_pool
    transaction = pool.transaction
    transactions = 0

    @asynccontextmanager
    async def tracked_transaction(*args, **kwargs):
        nonlocal transactions
        async with transaction(*args, **kwargs) as conn:
            transactions += 1
            try:
                yield conn
            finally:
                transactions -= 1

    loop = asyncio.get_running_loop()
    started = asyncio.Queue()
    releases = [threading.Event(), threading.Event()]
    generate = manager.generate_api_key

    def paused_generation():
        release = waiting.pop()
        loop.call_soon_threadsafe(started.put_nowait, release)
        if not release.wait(timeout=15):
            raise TimeoutError("rotation did not resume")
        return generate()

    waiting = list(releases)
    monkeypatch.setattr(pool, "transaction", tracked_transaction)
    monkeypatch.setattr(manager, "generate_api_key", paused_generation)
    racers = set()
    try:
        for _ in releases:
            racers.add(asyncio.create_task(manager.rotate_api_key(created["id"], user_id)))
        first, second = [await asyncio.wait_for(started.get(), timeout=5) for _ in releases]
        assert transactions == 0
        first.set()
        done, pending = await asyncio.wait(racers, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert len(done) == 1
        winner = done.pop().result()
        second.set()
        with pytest.raises(ValueError, match="^API key not found or unauthorized$"):
            await pending.pop()
    finally:
        for release in releases:
            release.set()
        await asyncio.gather(*racers, return_exceptions=True)

    rows = await pool.fetchall("SELECT id, status FROM api_keys ORDER BY id")
    assert [(row["id"], row["status"]) for row in rows] == [(created["id"], "rotated"), (winner["id"], "active")]
    assert _audit_rows(user_id).count(("api_key.rotate", str(winner["id"]))) == 1
