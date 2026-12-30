"""Gateway default lookup contracts for first-party and third-party assignment stores."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp_unified.profiles.defaults import load_gateway_default_assignment
from mcp_unified.profiles.models import MCPProfile
from mcp_unified.profiles.resolver import AssignmentBackedProfileResolver
from mcp_unified.profiles.store import InMemoryProfileAssignmentStore, InMemoryProfileStore
from mcp_unified.storage import ProfileAssignment, SQLiteMCPStore
from sqlalchemy import inspect

AssignmentStore = InMemoryProfileAssignmentStore | SQLiteMCPStore


def _default(assignment_id: str, updated: str) -> ProfileAssignment:
    """Build a historical global default with the given offset and precision."""
    return ProfileAssignment(
        id=assignment_id,
        profile_id="target",
        is_default=True,
        updated_at=datetime.fromisoformat(updated),
    )


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[AssignmentStore]:
    """Exercise the same resolver contract on both built-in stores."""
    if request.param == "memory":
        yield InMemoryProfileAssignmentStore()
    else:
        sqlite = SQLiteMCPStore(tmp_path / "profiles.sqlite")
        try:
            yield sqlite
        finally:
            sqlite.close()


@pytest.mark.asyncio
async def test_default_resolution_materializes_only_the_winner(
    store: AssignmentStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten thousand unrelated assignments must not be loaded for a gateway call."""
    target = MCPProfile(id="target", name="Target")
    scoped = [
        ProfileAssignment(
            id=f"scoped-{i}",
            profile_id=target.id,
            principal_id=str(i) if i % 2 else None,
            workspace_id=None if i % 2 else str(i),
            is_default=True,
        )
        for i in range(10_000)
    ]
    if isinstance(store, SQLiteMCPStore):
        await store.upsert_profile(target)
        table = store._table("mcp_profile_assignments")
        with store._engine.begin() as connection:
            connection.execute(
                table.insert(),
                [
                    {
                        "id": row.id,
                        "profile_id": row.profile_id,
                        "principal_id": row.principal_id,
                        "workspace_id": row.workspace_id,
                        "is_default": 1,
                        "enabled": 1,
                        "updated_at": row.updated_at.isoformat(),
                        "payload": row.model_dump_json(),
                    }
                    for row in scoped
                ],
            )
    else:
        store = InMemoryProfileAssignmentStore(scoped)
    await store.upsert_assignment(_default("historical", "2026-02-01T11:00:00+00:00"))
    resolver = AssignmentBackedProfileResolver(InMemoryProfileStore([target]), assignment_store=store)
    materialized: list[str] = []
    copy = ProfileAssignment.model_copy
    parse = ProfileAssignment.model_validate_json

    def count_copy(row: ProfileAssignment, **kwargs: Any) -> ProfileAssignment:
        materialized.append(row.id)
        return copy(row, **kwargs)

    def count_parse(payload: str) -> ProfileAssignment:
        row = parse(payload)
        materialized.append(row.id)
        return row

    monkeypatch.setattr(ProfileAssignment, "model_copy", count_copy)
    monkeypatch.setattr(ProfileAssignment, "model_validate_json", staticmethod(count_parse))
    assert await resolver.resolve_profile("target") == target  # nosec B101
    assert not materialized  # nosec B101
    result = await resolver.resolve_profile_result(None)
    assert result.provenance["default_assignment_id"] == "historical"  # nosec B101
    assert materialized == ["historical"]  # nosec B101


@pytest.mark.asyncio
async def test_default_order_tracks_offsets_ties_and_changes(store: AssignmentStore) -> None:
    """Ignore excluded rows and compare instants to microseconds before ascending id."""
    profiles = InMemoryProfileStore([MCPProfile(id="fallback", name="Fallback")])
    if isinstance(store, SQLiteMCPStore):
        await store.upsert_profile(MCPProfile(id="target", name="Target"))
    older = _default("0-older", "2026-02-01T12:01:00.100000+02:00")
    tied = _default("z-tied", "2026-02-01T10:01:00.100001+00:00")
    winner = _default("a-winner", "2026-02-01T05:01:00.100001-05:00")
    for row in (older, tied, winner):
        await store.upsert_assignment(row)
    chosen = await load_gateway_default_assignment(store)
    assert chosen == winner  # nosec B101
    chosen.binding["changed"] = True
    assert await load_gateway_default_assignment(store) == winner  # nosec B101

    await store.upsert_assignment(winner.model_copy(update={"enabled": False}))
    assert await load_gateway_default_assignment(store) == tied  # nosec B101
    await store.upsert_assignment(tied.model_copy(update={"workspace_id": "workspace"}))
    assert await load_gateway_default_assignment(store) == older  # nosec B101
    await store.delete_assignment(older.id)
    resolver = AssignmentBackedProfileResolver(profiles, assignment_store=store, fallback_default_profile_id="fallback")
    result = await resolver.resolve_profile_result(None)
    assert result.provenance["resolved_profile_id"] == "fallback"  # nosec B101


@pytest.mark.asyncio
async def test_legacy_sqlite_offsets_and_index_survive_reopening(tmp_path: Path) -> None:
    """Version one stored offset ISO strings and had no gateway lookup index."""
    path = tmp_path / "legacy.sqlite"
    store = SQLiteMCPStore(path)
    rows = [
        _default("old", "2025-10-10T14:00:00.000001+04:00"),
        _default("new", "2025-10-10T02:00:00.000002-08:00"),
    ]
    try:
        await store.upsert_profile(MCPProfile(id="target", name="Target"))
        table = store._table("mcp_profile_assignments")
        for row in rows:
            await store.upsert_assignment(row)
        with store._engine.begin() as connection:
            for index in table.indexes:
                if index.name == "idx_mcp_assignments_gateway_default":
                    index.drop(connection, checkfirst=True)
            for row in rows:
                connection.execute(
                    table.update().where(table.c.id == row.id).values(updated_at=row.updated_at.isoformat())
                )
    finally:
        await store.aclose()

    for _ in range(2):
        reopened = SQLiteMCPStore(path)
        try:
            chosen = await load_gateway_default_assignment(reopened)
            assert chosen == rows[1]  # nosec B101
            assert chosen.updated_at.utcoffset() == rows[1].updated_at.utcoffset()  # nosec B101
            names = {index["name"] for index in inspect(reopened._engine).get_indexes(table.name)}
            assert "idx_mcp_assignments_gateway_default" in names  # nosec B101
        finally:
            await reopened.aclose()


@pytest.mark.asyncio
async def test_default_lookup_falls_back_to_third_party_list() -> None:
    """An existing list-only implementation need not implement the new capability."""
    winner = _default("a-default", "2025-10-10T02:00:00-08:00")

    class LegacyStore:
        async def list_assignments(self) -> list[ProfileAssignment]:
            return [winner.model_copy(update={"id": "z-default"}), winner]

    assert await load_gateway_default_assignment(LegacyStore()) == winner  # nosec B101
