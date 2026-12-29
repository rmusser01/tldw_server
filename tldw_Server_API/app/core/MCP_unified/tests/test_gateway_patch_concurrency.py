"""Concurrent MCP management edits must not overwrite a newer document."""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from mcp_unified.gateway.credential_grants import GatewayCredentialGrantManager
from mcp_unified.gateway.external_registry import GatewayExternalRegistryManager, GatewayStoreMetadata
from mcp_unified.gateway.fastapi import create_gateway_app
from mcp_unified.gateway.profile_governance import PermissionChangeDecision, PermissionChangeRequest
from mcp_unified.gateway.profiles import (
    GatewayProfileManagementError,
    GatewayProfileManager,
    GatewayProfileStoreMetadata,
)
from mcp_unified.interfaces.storage import GatewayPatchConflictError
from mcp_unified.profiles.models import MCPProfile
from mcp_unified.profiles.store import InMemoryProfileStore
from mcp_unified.storage.models import CredentialGrant, ExternalServerDefinition
from mcp_unified.storage.sqlite import SQLiteMCPStore
from sqlalchemy import event as sqlalchemy_event


def _app(store: SQLiteMCPStore, profiles: Any) -> Any:
    """Exercise the same managers as the standalone HTTP API."""
    persistent = store.path != ":memory:"
    kind = "sqlite" if persistent else "memory"
    metadata = GatewayStoreMetadata(kind=kind, persistent=persistent)
    return create_gateway_app(
        SimpleNamespace(name="test", version="1"),
        profile_manager=GatewayProfileManager(
            profile_store=profiles,
            assignment_store=store,
            audit_store=store,
            store_metadata=GatewayProfileStoreMetadata(kind=kind, persistent=persistent),
        ),
        credential_grant_manager=GatewayCredentialGrantManager(
            credential_grant_store=store,
            audit_store=store,
            store_metadata=metadata,
        ),
        external_registry_manager=GatewayExternalRegistryManager(
            external_registry_store=store,
            credential_grant_store=store,
            audit_store=store,
            store_metadata=metadata,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("memory", [False, True], ids=["file", "memory"])
@pytest.mark.parametrize(
    ("resource", "route", "event"),
    [
        ("profile", "profiles", "profile"),
        ("grant", "credential-grants", "credential_grant"),
        ("server", "external-servers", "external_server"),
    ],
)
@pytest.mark.parametrize("delete", [False, True], ids=["patch", "delete"])
async def test_patch_rechecks_its_validated_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory: bool,
    resource: str,
    route: str,
    event: str,
    delete: bool,
) -> None:
    """Pause one caller after its read and commit a second edit before resuming."""
    first = SQLiteMCPStore(":memory:" if memory else tmp_path / "gateway.db")
    second = first if memory else SQLiteMCPStore(first.path)
    profiles = InMemoryProfileStore() if memory else first
    try:
        await first.create_profile(MCPProfile(id="base", name="Base"))
        for key in ("item", "other"):
            if resource == "profile":
                await profiles.create_profile(MCPProfile(id=key, name=key))
            elif resource == "grant":
                await first.create_grant(
                    CredentialGrant(id=key, profile_id="base", broker_id="local", credential_slot="slot")
                )
            else:
                await first.create_server(
                    ExternalServerDefinition(id=key, name=key, transport="stdio", command=["example"])
                )

        first_app = _app(first, profiles)
        second_app = _app(second, profiles if memory else second)
        store = profiles if resource == "profile" else first
        read = getattr(store, f"get_{resource}")
        started = asyncio.Event()
        release = asyncio.Event()

        async def paused_read(key: str) -> Any:
            current = await read(key)
            if key == "item" and not started.is_set():
                started.set()
                await release.wait()
            return current

        monkeypatch.setattr(store, f"get_{resource}", paused_read)
        url = f"/mcp/{route}/item"
        patch = {"metadata": {"label": "revised"}}
        async with (
            AsyncClient(transport=ASGITransport(app=first_app), base_url="http://test") as client,
            AsyncClient(transport=ASGITransport(app=second_app), base_url="http://test") as peer,
        ):
            pending = asyncio.create_task(client.patch(url, json=patch))
            try:
                await asyncio.wait_for(started.wait(), 5)
                independent = await asyncio.wait_for(client.patch(f"/mcp/{route}/other", json=patch), 5)
                assert independent.status_code == 200, independent.text
                competing = peer.delete(url) if delete else peer.patch(url, json={"enabled": False})
                winner = await asyncio.wait_for(competing, 5)
                assert winner.status_code == 200, winner.text
            finally:
                release.set()
                stale = await pending

            if delete:
                assert await read("item") is None
                assert stale.status_code in {404, 409}
            else:
                assert stale.status_code == 409, stale.text
                assert stale.json()["reason_code"] == f"{event}_patch_conflict"
                retry = await client.patch(url, json=patch)
                assert retry.status_code == 200, retry.text
                stored = await read("item")
                assert stored.metadata == patch["metadata"]
                assert stored.enabled is False

            failures = await first.query_events(event_type=f"{event}.patch_failed")
            assert len(failures) == 1
            assert failures[0].payload["reason_code"] == stale.json()["reason_code"]
            successes = await first.query_events(event_type=f"{event}.patched")
            fields = [item.payload["changed_fields"] for item in successes if item.target_id == "item"]
            assert sorted(fields) == ([] if delete else [["enabled"], ["metadata"]])
    finally:
        if second is not first:
            await second.aclose()
        await first.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("memory", [False, True])
async def test_profile_retry_reauthorizes_after_concurrent_governance_edit(tmp_path: Path, memory: bool) -> None:
    """Even a same-timestamp replacement invalidates an in-flight governance decision."""
    db = SQLiteMCPStore(":memory:" if memory else tmp_path / "gateway.db")
    store = InMemoryProfileStore() if memory else db
    original = await store.create_profile(MCPProfile(id="work", name="Initial"))

    class Governor:
        calls = 0

        async def evaluate_permission_change(self, request: PermissionChangeRequest) -> PermissionChangeDecision:
            self.calls += 1
            if self.calls == 1:
                await store.upsert_profile(original.model_copy(update={"name": "Concurrent"}))
                return PermissionChangeDecision(outcome="allow")
            return PermissionChangeDecision(outcome="deny")

    try:
        governor = Governor()
        manager = GatewayProfileManager(
            profile_store=store,
            assignment_store=db,
            permission_governor=governor,
            store_metadata=GatewayProfileStoreMetadata(kind="memory" if memory else "sqlite", persistent=not memory),
            audit_store=db,
        )
        for reason in ("profile_patch_conflict", "permission_change_denied"):
            with pytest.raises(GatewayProfileManagementError) as caught:
                await manager.patch_profile("work", {"description": "update"})
            assert caught.value.reason_code == reason
        assert governor.calls == 2
        assert (await store.get_profile("work")).name == "Concurrent"
        assert not await db.query_events(event_type="profile.patched")
    finally:
        await db.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("memory", [False, True])
async def test_revision_distinguishes_boolean_from_integer(tmp_path: Path, memory: bool) -> None:
    """Python compares 1 and True as equal, even though their JSON is different."""
    store = InMemoryProfileStore() if memory else SQLiteMCPStore(tmp_path / "gateway.db")
    try:
        base = await store.create_profile(MCPProfile(id="work", name="Work", metadata={"flag": 1}))
        await store.upsert_profile(base.model_copy(update={"metadata": {"flag": True}}))
        with pytest.raises(GatewayPatchConflictError):
            await store.upsert_profile(base.model_copy(update={"name": "Late"}), expected=base)
        assert (await store.get_profile("work")).metadata["flag"] is True
    finally:
        if isinstance(store, SQLiteMCPStore):
            await store.aclose()


@pytest.mark.asyncio
async def test_sqlite_compare_is_part_of_the_final_update(tmp_path: Path) -> None:
    """Commit through a second connection after validation but before SQLite executes UPDATE."""
    first = SQLiteMCPStore(tmp_path / "gateway.db")
    peer = SQLiteMCPStore(first.path)
    release = Event()
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()

    def pause_update(conn, cursor, statement, parameters, context, executemany) -> None:
        if context.isupdate:
            loop.call_soon_threadsafe(ready.set)
            if not release.wait(10):
                raise TimeoutError("peer did not finish")

    try:
        base = await first.create_profile(MCPProfile(id="work", name="Initial"))
        sqlalchemy_event.listen(first._engine, "before_cursor_execute", pause_update)
        pending = asyncio.create_task(
            first.upsert_profile(base.model_copy(update={"description": "late"}), expected=base)
        )
        try:
            await asyncio.wait_for(ready.wait(), 5)
            winner = await peer.upsert_profile(base.model_copy(update={"name": "winner"}))
        finally:
            release.set()
            with pytest.raises(GatewayPatchConflictError):
                await pending
        assert await first.get_profile("work") == winner
    finally:
        await first.aclose()
        await peer.aclose()
