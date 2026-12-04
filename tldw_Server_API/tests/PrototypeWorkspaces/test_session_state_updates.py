"""File-backed prototype session updates preserve independently committed state."""

import asyncio
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo

pytestmark = pytest.mark.unit


@pytest.fixture
async def persisted_session(tmp_path, repo, prototype_db):
    workspace = await repo.create_workspace(owner_user_id=1, title="Concurrent edits", creation_source="prompt")
    snapshot = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"], snapshot_id="base", created_by_user_id=1
    )
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=snapshot["id"],
        actor_type="owner",
        actor_user_id=1,
    )
    path = tmp_path / "prototype.db"
    with closing(sqlite3.connect(path)) as file_db:
        prototype_db.backup(file_db)
    pool = database.DatabasePool(settings=SimpleNamespace())
    pool.db_path = str(path)
    pool._initialized = True
    return PrototypeWorkspacesRepo(pool), session, snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [False, True])
async def test_session_write_preserves_an_independent_snapshot_commit(persisted_session, monkeypatch, revoke):
    repo, session, snapshot = persisted_session
    session_id = session["id"]
    write_attempt = asyncio.Event()
    loop = asyncio.get_running_loop()
    configure = database.configure_sqlite_connection_async

    def observe(sql):
        if sql.lstrip().upper().startswith(("BEGIN IMMEDIATE", "UPDATE PROTOTYPE_SESSIONS")):
            loop.call_soon_threadsafe(write_attempt.set)

    async def observe_connection(conn, **kwargs):
        await configure(conn, **kwargs)
        await conn.set_trace_callback(observe)

    async with repo.transaction() as writer:
        await writer.update_session_state(
            session_id,
            last_saved_snapshot_id=snapshot["id"],
            revoked_at="2000-01-02T00:00:00Z" if revoke else None,
        )
        # The first connection has a pending head update. The second can read the old head in WAL mode.
        monkeypatch.setattr(database, "configure_sqlite_connection_async", observe_connection)
        preview = asyncio.create_task(
            repo.update_session_state(session_id, preview_handle="preview", preview_status="ready")
        )
        await asyncio.wait_for(write_attempt.wait(), timeout=5)
    updated = await preview
    saved = await repo.get_session(session_id)
    assert updated == saved
    assert saved["is_revoked"] is revoke
    assert (saved["preview_handle"], saved["preview_status"], saved["last_saved_snapshot_id"]) == (
        "preview",
        "ready",
        snapshot["id"],
    )


@pytest.mark.asyncio
async def test_session_patch_preserves_null_omissions_and_activity_defaults(persisted_session):
    repo, session, _ = persisted_session
    earlier = "2000-01-01T00:00:00+00:00"
    initial = await repo.update_session_state(
        session["id"],
        runtime_status="running",
        acp_session_id="acp",
        last_activity_at=earlier,
    )
    assert initial["last_activity_at"] == earlier
    later = await repo.update_session_state(session["id"], runtime_status=None, last_activity_at=None)
    assert (later["runtime_status"], later["acp_session_id"]) == ("running", "acp")
    assert later["last_activity_at"] == later["updated_at"] != earlier
    assert await repo.update_session_state("missing") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("inactive", ["expired", "revoked"])
async def test_guarded_session_patch_reports_inactive_and_preserves_the_row(persisted_session, inactive):
    repo, session, _ = persisted_session
    if inactive == "expired":
        await repo.update_session_expiry(session["id"], expires_at="2000-01-02 05:30:00+05:30")
    else:
        await repo.update_session_state(session["id"], revoked_at="2000-01-02T00:00:00Z")
    before = await repo.get_session(session["id"])
    assert await repo.update_session_state(session["id"], require_active=True, runtime_status="queued") is None
    assert await repo.get_session(session["id"]) == before
    assert await repo.update_session_state("missing", require_active=True) is None
