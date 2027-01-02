"""Task 4 coverage for brokered preview handles and revocation."""

from __future__ import annotations

import gc
import importlib
import weakref
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

pytestmark = pytest.mark.unit


def _load_attr(module: Any, *names: str) -> Any:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"Module {module.__name__} does not define any of: {', '.join(names)}")


@pytest.fixture
def preview_broker(repo):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.preview_broker")
    broker_cls = _load_attr(module, "PrototypePreviewBroker", "PrototypeWorkspacePreviewBroker")
    return broker_cls(repo=repo)


def test_preview_broker_requires_configured_stable_signing_secret(repo, monkeypatch):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.preview_broker")
    broker_cls = _load_attr(module, "PrototypePreviewBroker", "PrototypeWorkspacePreviewBroker")
    monkeypatch.delenv("PROTOTYPE_PREVIEW_SIGNING_SECRET", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("SINGLE_USER_API_KEY", raising=False)
    monkeypatch.setattr(
        module,
        "get_settings",
        lambda: SimpleNamespace(JWT_SECRET_KEY=None, SINGLE_USER_API_KEY=None),
        raising=False,
    )

    with pytest.raises(RuntimeError, match="stable signing secret"):
        broker_cls(repo=repo)


async def _seed_preview_scope(repo, prototype_db):
    workspace = await repo.create_workspace(
        owner_user_id=1,
        title="Task 4 Preview",
        creation_source="prompt",
        runtime_policy={"external_collaborator_profile": "locked_collab"},
        share_policy={"allow_browser_session_resume": True},
    )
    await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_preview_base",
        created_by_user_id=1,
    )
    actor = await repo.create_shared_actor(
        prototype_workspace_id=workspace["id"],
        share_link_id=11,
        display_name="Stakeholder A",
        runtime_policy_profile="locked_collab",
    )
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id="snap_preview_base",
        actor_type="external_collaborator",
        actor_shared_actor_id=actor["id"],
        share_link_id=11,
    )
    prototype_db.execute(
        """
        UPDATE prototype_workspaces
        SET canonical_snapshot_id = ?, last_known_good_snapshot_id = ?, canonical_preview_status = ?, publish_validation_status = ?
        WHERE id = ?
        """,
        ("snap_preview_base", "snap_preview_base", "ready", "validated", workspace["id"]),
    )
    prototype_db.commit()
    return workspace, actor, session


@pytest.mark.asyncio
async def test_preview_broker_keeps_one_active_target_per_scope(repo, prototype_db, preview_broker):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )
    second = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9012",
    )

    refreshed_session = await repo.get_session(session["id"])

    assert first["preview_handle"] != second["preview_handle"]
    assert not first["preview_handle"].startswith("http")
    assert not second["preview_handle"].startswith("http")
    assert refreshed_session["preview_handle"] == second["preview_handle"]
    assert refreshed_session["preview_status"] != "uninitialized"


@pytest.mark.asyncio
async def test_preview_rotations_release_metadata(repo, prototype_db, preview_broker):
    class Payload(dict):
        """JSON-serializable metadata whose lifetime we can observe."""

    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    payload_refs = []
    for version in range(64):
        payload = Payload(version=version, data="x" * 4096)
        payload_refs.append(weakref.ref(payload))
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url=f"runtime://preview/{version}",
            metadata={"payload": payload},
        )
    del payload
    gc.collect()
    active = await repo.get_active_preview_handle_for_scope(f"session:{session['id']}")
    assert active["metadata"]["payload"]["version"] == 63
    assert sum(ref() is not None for ref in payload_refs) == 0


@pytest.mark.asyncio
async def test_preview_broker_reuses_active_handle_for_same_scope_target_retry(
    repo,
    prototype_db,
    preview_broker,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )
    second = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )
    first_record = await repo.get_preview_handle_record(first["preview_handle"])
    active_record = await repo.get_active_preview_handle_for_scope(f"session:{session['id']}")

    assert second["preview_handle"] == first["preview_handle"]
    assert second["token"]
    assert first_record is not None
    assert active_record is not None
    assert active_record["preview_handle"] == first["preview_handle"]


@pytest.mark.asyncio
async def test_preview_broker_reuses_existing_session_handle_after_workspace_archive(
    repo,
    prototype_db,
    preview_broker,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )
    await repo.archive_workspace(workspace["id"])
    second = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )

    assert second["preview_handle"] == first["preview_handle"]
    assert second["token"]


@pytest.mark.asyncio
async def test_preview_broker_metadata_cannot_override_authoritative_snapshot_id(
    repo,
    prototype_db,
    preview_broker,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    grant = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
        metadata={"snapshot_id": "snap_spoofed", "runtime_profile_version": "v1"},
    )
    record = await repo.get_preview_handle_record(grant["preview_handle"])
    renewed = await preview_broker.renew_preview_grant(grant["preview_handle"])

    assert grant["snapshot_id"] == "snap_preview_base"
    assert renewed["snapshot_id"] == "snap_preview_base"
    assert record is not None
    assert record["metadata"]["snapshot_id"] == "snap_preview_base"


@pytest.mark.asyncio
async def test_preview_broker_replaces_active_handle_when_runtime_profile_version_changes(
    repo,
    prototype_db,
    preview_broker,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
        metadata={"runtime_profile_version": "v1"},
    )
    second = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
        metadata={"runtime_profile_version": "v2"},
    )
    first_record = await repo.get_preview_handle_record(first["preview_handle"])
    second_record = await repo.get_preview_handle_record(second["preview_handle"])

    assert second["preview_handle"] != first["preview_handle"]
    assert first_record["is_active"] is False
    assert second_record["is_active"] is True
    assert second_record["metadata"]["runtime_profile_version"] == "v2"


@pytest.mark.asyncio
async def test_new_broker_recovers_persisted_preview_record(repo, prototype_db, preview_broker):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.preview_broker")
    broker_cls = _load_attr(module, "PrototypePreviewBroker", "PrototypeWorkspacePreviewBroker")
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    grant = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9018",
    )
    parsed = urlparse(grant["preview_url"])
    query = parse_qs(parsed.query)
    exp = int(query["exp"][0])

    recovered_broker = broker_cls(repo=repo)

    renewed = await recovered_broker.renew_preview_grant(grant["preview_handle"])
    validated = await recovered_broker.validate_preview_grant(
        preview_handle=grant["preview_handle"],
        token=grant["token"],
        exp=exp,
        actor_key=f"shared_actor:{session['actor_shared_actor_id']}",
    )

    assert renewed["preview_handle"] == grant["preview_handle"]
    assert validated is not None
    assert validated["preview_handle"] == grant["preview_handle"]


@pytest.mark.asyncio
async def test_revoked_shared_actor_blocks_future_preview_grants(repo, prototype_db, preview_broker):
    workspace, actor, session = await _seed_preview_scope(repo, prototype_db)

    await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9011",
    )
    await repo.revoke_shared_actor(
        actor["id"],
        revoked_at=datetime.now(timezone.utc).isoformat(),
    )

    with pytest.raises(RuntimeError, match="revoked"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url="http://127.0.0.1:9013",
        )


@pytest.mark.asyncio
async def test_expired_session_blocks_preview_grants(repo, prototype_db, preview_broker):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    await repo.update_session_expiry(
        session["id"],
        expires_at=(datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
    )

    with pytest.raises(RuntimeError, match="expired"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url="http://127.0.0.1:9014",
        )


@pytest.mark.asyncio
async def test_revoked_actor_invalidates_existing_preview_grant(repo, prototype_db, preview_broker):
    workspace, actor, session = await _seed_preview_scope(repo, prototype_db)
    grant = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9015",
    )
    parsed = urlparse(grant["preview_url"])
    query = parse_qs(parsed.query)
    exp = int(query["exp"][0])

    await repo.revoke_shared_actor(
        actor["id"],
        revoked_at=datetime.now(timezone.utc).isoformat(),
    )

    record = await preview_broker.validate_preview_grant(
        preview_handle=grant["preview_handle"],
        token=grant["token"],
        exp=exp,
        actor_key=f"shared_actor:{actor['id']}",
    )

    assert record is None


@pytest.mark.asyncio
async def test_preview_rollback_leaves_inactive_session_handle_retired(repo, prototype_db):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    handle = await repo.replace_active_preview_handle_record(
        preview_handle="retired",
        preview_scope="session",
        scope_id=session["id"],
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        actor_key="test",
        target_ref="test",
        runtime_policy_profile="test",
    )
    await repo.revoke_preview_handle_record(handle["id"])
    await repo.update_session_state(session["id"], revoked_at=datetime.now(timezone.utc).isoformat())
    assert await repo.restore_preview_handle_record_if_scope_unclaimed(handle["id"]) is None
    assert await repo.get_active_preview_handle_for_scope(session["id"]) is None


@pytest.mark.asyncio
async def test_failed_preview_persistence_restores_previous_active_handle(
    repo,
    prototype_db,
    preview_broker,
    monkeypatch,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9016",
    )
    parsed = urlparse(first["preview_url"])
    query = parse_qs(parsed.query)
    exp = int(query["exp"][0])
    original_update = repo.update_session_state

    async def fail_update(*args, require_active, **kwargs):
        assert require_active
        return None

    monkeypatch.setattr(repo, "update_session_state", fail_update)

    with pytest.raises(RuntimeError, match="failed to persist preview handle"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url="http://127.0.0.1:9017",
        )

    restored = await preview_broker.validate_preview_grant(
        preview_handle=first["preview_handle"],
        token=first["token"],
        exp=exp,
        actor_key=f"shared_actor:{session['actor_shared_actor_id']}",
    )
    refreshed_session = await repo.get_session(session["id"])
    monkeypatch.setattr(repo, "update_session_state", original_update)

    assert restored is not None
    assert refreshed_session["preview_handle"] == first["preview_handle"]


@pytest.mark.asyncio
async def test_failed_preview_persistence_does_not_restore_previous_after_concurrent_active_change(
    repo,
    prototype_db,
    preview_broker,
    monkeypatch,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)
    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9019",
    )
    scope_id = f"session:{session['id']}"

    async def fail_update(*_args: Any, **_kwargs: Any) -> None:
        # A different worker publishes a replacement before this update fails.
        await repo.replace_active_preview_handle_record(
            preview_handle="pph_concurrent_active",
            preview_scope="session",
            scope_id=scope_id,
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            actor_key=f"shared_actor:{session['actor_shared_actor_id']}",
            target_ref="http://127.0.0.1:9020",
            runtime_policy_profile="locked_collab",
            metadata={"snapshot_id": "snap_preview_base"},
        )
        return None

    monkeypatch.setattr(repo, "update_session_state", fail_update)

    with pytest.raises(RuntimeError, match="failed to persist preview handle"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url="http://127.0.0.1:9021",
        )

    active = await repo.get_active_preview_handle_for_scope(scope_id)
    previous = await preview_broker.get_preview_record_async(first["preview_handle"])
    assert active["preview_handle"] == "pph_concurrent_active"
    assert previous["is_active"] is False


@pytest.mark.asyncio
async def test_branch_owner_must_own_workspace(repo, prototype_db):
    workspace, _, _ = await _seed_preview_scope(repo, prototype_db)
    service = PrototypeWorkspaceService(repo=repo)
    with pytest.raises(ValueError, match="owner actor must match"):
        await service.create_or_reuse_branch_session(
            prototype_workspace_id=workspace["id"], actor_type="owner", actor_user_id=2
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", [False, True])
async def test_preview_requires_workspace_snapshot(repo, prototype_db, preview_broker, branch):
    workspace, _, session = await _seed_preview_scope(repo, prototype_db)
    other = await repo.create_workspace(owner_user_id=2, title="Other", creation_source="prompt")
    await repo.create_snapshot(prototype_workspace_id=other["id"], snapshot_id="other", created_by_user_id=2)
    with pytest.raises(PrototypeTerminalRuntimeError, match="snapshot"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"] if branch else None,
            snapshot_id="other",
            runtime_target_url="http://127.0.0.1:9011",
        )


@pytest.mark.asyncio
async def test_existing_preview_loses_access_after_snapshot_removal(repo, prototype_db, preview_broker):
    workspace, _, session = await _seed_preview_scope(repo, prototype_db)
    await repo.create_snapshot(prototype_workspace_id=workspace["id"], snapshot_id="temporary", created_by_user_id=1)
    grant = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="temporary",
        runtime_target_url="http://127.0.0.1:9011",
    )
    await repo.delete_snapshot("temporary")
    with pytest.raises(PrototypeTerminalRuntimeError, match="no longer authorized"):
        await preview_broker.renew_preview_grant(grant["preview_handle"])
    assert await preview_broker.validate_preview_grant(
        preview_handle=grant["preview_handle"],
        token=grant["token"],
        exp=int(parse_qs(urlparse(grant["preview_url"]).query)["exp"][0]),
        actor_key=f"shared_actor:{session['actor_shared_actor_id']}",
    ) is None


@pytest.mark.asyncio
async def test_failed_preview_persistence_does_not_resurrect_handle_revoked_in_db(
    repo,
    prototype_db,
    preview_broker,
    monkeypatch,
):
    workspace, _actor, session = await _seed_preview_scope(repo, prototype_db)

    first = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="http://127.0.0.1:9022",
    )
    parsed = urlparse(first["preview_url"])
    exp = int(parse_qs(parsed.query)["exp"][0])
    scope_id = f"session:{session['id']}"

    assert await repo.revoke_preview_handle_record(first["preview_handle"]) is True

    async def fail_update(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(repo, "update_session_state", fail_update)

    with pytest.raises(RuntimeError, match="failed to persist preview handle"):
        await preview_broker.issue_preview_grant(
            prototype_workspace_id=workspace["id"],
            prototype_session_id=session["id"],
            snapshot_id="snap_preview_base",
            runtime_target_url="http://127.0.0.1:9023",
        )

    persisted = await repo.get_preview_handle_record(first["preview_handle"])
    assert persisted is not None
    assert persisted["is_active"] is False
    assert await repo.get_active_preview_handle_for_scope(scope_id) is None
    assert (
        await preview_broker.validate_preview_grant(
            preview_handle=first["preview_handle"],
            token=first["token"],
            exp=exp,
            actor_key=f"shared_actor:{session['actor_shared_actor_id']}",
        )
        is None
    )


@pytest.mark.asyncio
async def test_preview_target_requires_current_session_actor(repo, prototype_db, preview_broker):
    workspace, actor, session = await _seed_preview_scope(repo, prototype_db)
    grant = await preview_broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id="snap_preview_base",
        runtime_target_url="runtime://session/private",
    )
    args = {
        "preview_handle": grant["preview_handle"],
        "token": grant["token"],
        "exp": int(parse_qs(urlparse(grant["preview_url"]).query)["exp"][0]),
        "actor_key": f"shared_actor:{actor['id']}",
    }
    target = await preview_broker.resolve_preview_target(**args)
    assert target["runtime_target_url"] == "runtime://session/private"
    replacement = await repo.create_shared_actor(
        prototype_workspace_id=workspace["id"],
        share_link_id=11,
        display_name="Another actor",
        runtime_policy_profile="locked_collab",
    )
    prototype_db.execute(
        "UPDATE prototype_sessions SET actor_shared_actor_id = ? WHERE id = ?",
        (replacement["id"], session["id"]),
    )
    prototype_db.commit()
    assert await preview_broker.resolve_preview_target(**args) is None
