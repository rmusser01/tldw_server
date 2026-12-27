"""Tests for workspace deletion hook."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_repo_revokes_workspace_shares_and_tokens(repo):
    # Create a share and a token
    await repo.create_share(
        workspace_id="ws-del",
        owner_user_id=1,
        share_scope_type="team",
        share_scope_id=10,
        created_by=1,
    )
    await repo.create_token(
        token_hash="delhash",
        token_prefix="delpfx",
        resource_type="workspace",
        resource_id="ws-del",
        owner_user_id=1,
    )

    # Verify active
    shares = await repo.list_shares_for_workspace("ws-del", 1)
    assert len(shares) == 1
    tokens = await repo.list_tokens_for_user(1)
    assert len(tokens) == 1

    # Simulate what the deletion hook does: revoke shares and tokens directly
    await repo.revoke_shares_for_workspace("ws-del", 1)
    await repo.revoke_tokens_for_resource("workspace", "ws-del", 1)

    # Verify revoked
    shares_after = await repo.list_shares_for_workspace("ws-del", 1)
    assert len(shares_after) == 0


@pytest.mark.asyncio
async def test_on_workspace_deleted_hook_swallows_errors():
    """Hook should not raise even if DB is unavailable."""
    from tldw_Server_API.app.core.Sharing.workspace_deletion_hook import on_workspace_deleted

    with patch(
        "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
        side_effect=RuntimeError("DB unavailable"),
    ):
        # Should not raise
        await on_workspace_deleted("ws-missing", 999)


@pytest.mark.asyncio
async def test_on_workspace_deleted_hook_awaits_pool_and_revokes_resources():
    from tldw_Server_API.app.core.Sharing import workspace_deletion_hook

    calls: list[tuple[str, str, int]] = []

    class _FakeRepo:
        async def revoke_shares_for_workspace(self, workspace_id: str, owner_user_id: int):
            calls.append(("shares", workspace_id, owner_user_id))

        async def revoke_tokens_for_resource(
            self,
            resource_type: str,
            resource_id: str,
            owner_user_id: int,
        ):
            calls.append((f"tokens:{resource_type}", resource_id, owner_user_id))

    class _FakeAudit:
        def __init__(self, repo):
            self.repo = repo

        async def log(self, *args, **kwargs):
            calls.append(("audit", kwargs["resource_id"], kwargs["owner_user_id"]))

    fake_pool = object()
    get_pool = AsyncMock(return_value=fake_pool)
    fake_repo = _FakeRepo()
    repo_factory = MagicMock(return_value=fake_repo)

    with (
        patch("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", get_pool),
        patch(
            "tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo.SharedWorkspaceRepo",
            repo_factory,
        ),
        patch(
            "tldw_Server_API.app.core.Sharing.share_audit_service.ShareAuditService",
            _FakeAudit,
        ),
    ):
        await workspace_deletion_hook.on_workspace_deleted("ws-del", 1)

    get_pool.assert_awaited_once_with()
    repo_factory.assert_called_once_with(db_pool=fake_pool)
    assert calls == [
        ("shares", "ws-del", 1),
        ("tokens:workspace", "ws-del", 1),
        ("audit", "ws-del", 1),
    ]


@pytest.mark.asyncio
async def test_on_workspace_deleted_hook_failure_log_is_sanitized():
    """Fail-open hook logs should not expose backend exception details."""
    from tldw_Server_API.app.core.Sharing import workspace_deletion_hook

    sensitive_error = RuntimeError(
        "sqlite:///tmp/private/users.db password=supersecret token=abc123"
    )

    with (
        patch(
            "tldw_Server_API.app.core.AuthNZ.database.get_db_pool",
            new=MagicMock(return_value=MagicMock()),
        ),
        patch(
            "tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo.SharedWorkspaceRepo",
            side_effect=sensitive_error,
        ),
        patch.object(workspace_deletion_hook, "logger") as fake_logger,
    ):
        await workspace_deletion_hook.on_workspace_deleted("ws-missing", 999)

    logged_text = " ".join(
        str(part)
        for call in fake_logger.warning.call_args_list
        for part in call.args
    )
    assert "workspace_deletion_hook failed" in logged_text
    assert "workspace_id" in logged_text
    assert "ws-missing" in logged_text
    assert "owner_user_id" in logged_text
    assert "999" in logged_text
    assert "sqlite://" not in logged_text
    assert "/tmp/private/users.db" not in logged_text
    assert "supersecret" not in logged_text
    assert "abc123" not in logged_text


@pytest.mark.asyncio
async def test_workspace_erasure_ends_every_share_before_it_deletes_anything(
    sharing_db, repo, tmp_path, monkeypatch
) -> None:
    """A retry cannot name a workspace that an earlier, failed run already deleted, so shares end by owner."""
    from tldw_Server_API.app.services import admin_data_subject_requests_service as service

    names = ("gone-in-an-earlier-run", "same-id")
    for owner in (7, 8):
        sharing_db.execute(
            "INSERT INTO users (id, username, email, password_hash) VALUES (?, ?, ?, 'hash')",
            (owner, f"user-{owner}", f"user-{owner}@test.com"),
        )
        sharing_db.commit()
        for name in names:
            await repo.create_share(
                workspace_id=name, owner_user_id=owner, share_scope_type="team", share_scope_id=10, created_by=owner
            )
        for kind, name in (*(("workspace", name) for name in names), ("chatbook", "book")):
            await repo.create_token(
                token_hash=f"{owner}-{name}", token_prefix="p", resource_type=kind, resource_id=name, owner_user_id=owner
            )
    library = tmp_path / "library.db"
    library.touch()
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _owner: library)
    connect = "tldw_Server_API.app.core.AuthNZ.database.get_db_pool"
    erase = Mock(side_effect=RuntimeError("disk"))
    monkeypatch.setattr(service, "_with_owner_workspaces", erase)

    # A share that cannot be ended fails the category, and nothing was deleted yet.
    monkeypatch.setattr(connect, AsyncMock(side_effect=RuntimeError("down")))
    with pytest.raises(RuntimeError, match="down"):
        await service._erase_workspaces(7)
    erase.assert_not_called()

    monkeypatch.setattr(connect, AsyncMock(return_value=repo.db_pool))
    with pytest.raises(RuntimeError, match="disk"):
        await service._erase_workspaces(7)

    async def live(owner):
        shares = [share["workspace_id"] for share in await repo.list_active_shares_for_owner(owner)]
        return sorted(shares), sorted(t["resource_id"] for t in await repo.list_tokens_for_user(owner) if not t["revoked_at"])

    assert await live(7) == ([], ["book"])
    assert await live(8) == (sorted(names), ["book", *names])
