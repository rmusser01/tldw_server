from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module import (
    WatchlistsModule,
)


def _ctx(
    tmp_path: Path,
    user_id: object = "1",
    metadata: dict | None = None,
    *,
    db_name: str | None = None,
    include_db_paths: bool = True,
):
    db_paths = None
    if include_db_paths:
        filename = db_name or f"user_{user_id if user_id is not None else 'anon'}_media.db"
        db_paths = {"media": str(tmp_path / filename)}
    return SimpleNamespace(
        user_id=user_id,
        client_id="test_client",
        db_paths=db_paths,
        metadata=metadata if metadata is not None else {},
    )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_module_lifecycle_health_and_tool_metadata() -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    await mod.on_initialize()
    health = await mod.check_health()
    assert health["initialized"] is True
    assert health["driver_available"] is True

    tools = await mod.get_tools()
    by_name = {t["name"]: t for t in tools}
    expected_read = {
        "watchlists.list",
        "watchlists.get",
        "watchlists.sources.list",
        "watchlists.sources.get",
        "watchlists.sources.test",
        "watchlists.starter_lists.list",
        "watchlists.groups.list",
        "watchlists.tags.list",
        "watchlists.items.list",
        "watchlists.items.get",
    }
    expected_write = {
        "watchlists.create",
        "watchlists.update",
        "watchlists.delete",
        "watchlists.restore",
        "watchlists.sources.create",
        "watchlists.sources.create_bulk",
        "watchlists.sources.update",
        "watchlists.sources.delete",
        "watchlists.sources.restore",
        "watchlists.groups.create",
        "watchlists.groups.update",
        "watchlists.groups.delete",
        "watchlists.items.update",
    }
    assert len(tools) == 23
    assert set(by_name) == expected_read | expected_write

    for name in expected_read:
        meta = by_name[name]["metadata"]
        assert meta["auth_required"] is True
        assert meta["readOnlyHint"] is True
        assert meta["category"] == "retrieval"

    for name in expected_write:
        meta = by_name[name]["metadata"]
        assert meta["auth_required"] is True
        assert meta["category"] == "management"

    assert by_name["watchlists.sources.test"]["metadata"].get("openWorldHint") is True
    assert by_name["watchlists.groups.delete"]["metadata"].get("destructiveHint") is True
    assert by_name["watchlists.delete"]["metadata"].get("destructiveHint") is not True
    assert by_name["watchlists.sources.delete"]["metadata"].get("destructiveHint") is not True
    assert by_name["watchlists.groups.update"]["inputSchema"]["properties"]["description"] == {
        "type": "string",
        "maxLength": 5000,
    }

    disabled_mod = WatchlistsModule(
        ModuleConfig(name="watchlists", settings={"allow_network_preview": False})
    )
    disabled_tools = await disabled_mod.get_tools()
    assert len(disabled_tools) == 22
    assert "watchlists.sources.test" not in {t["name"] for t in disabled_tools}

    await mod.on_shutdown()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_module_requires_authenticated_numeric_user(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    for bad_uid in (None, "", "   ", "anonymous", "abc", "0", "-1", "1.5", 0, -5, True, False):
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.list", {}, _ctx(tmp_path, user_id=bad_uid))
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool(
                "watchlists.create",
                {"name": "Blocked"},
                _ctx(tmp_path, user_id=bad_uid),
            )
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.groups.list", {}, _ctx(tmp_path, user_id=bad_uid))
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.tags.list", {}, _ctx(tmp_path, user_id=bad_uid))

    with pytest.raises(ValueError, match="numeric user_id"):
        await mod.execute_tool("watchlists.list", {}, None)

    assert mod._require_user_id(_ctx(tmp_path, user_id=1)) == 1
    assert mod._require_user_id(_ctx(tmp_path, user_id=" 42 ")) == 42


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_crud_soft_delete_restore_and_user_isolation(tmp_path: Path) -> None:
    mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={"default_restore_window_seconds": 120, "default_source_undo_window_seconds": 300},
        )
    )
    assert mod._default_restore_window_seconds() == 120
    assert mod._default_source_undo_window_seconds() == 300

    # Both users share the SAME SQLite file path to verify strict user_id query scoping,
    # and user 3 uses a separate path to verify separate-DB isolation as well.
    ctx1 = _ctx(tmp_path, "1", db_name="shared_media.db")
    ctx2 = _ctx(tmp_path, "2", db_name="shared_media.db")
    ctx3 = _ctx(tmp_path, "3")

    created = await mod.execute_tool(
        "watchlists.create",
        {
            "name": "AI News",
            "description": "Track AI breakthroughs",
            "objective": "Daily signal",
            "domain": "news",
            "priority": "high",
            "tags": ["ai", "news"],
        },
        ctx1,
    )
    wl_id = created["id"]
    assert created["name"] == "AI News"
    assert created["domain"] == "news"
    assert created["status"] == "active"
    assert created["priority"] == "high"
    assert created["tags"] == ["ai", "news"]

    second = await mod.execute_tool("watchlists.create", {"name": "Security Feeds", "status": "paused"}, ctx1)

    listed_default = await mod.execute_tool("watchlists.list", {"limit": 1, "offset": 0}, ctx1)
    assert listed_default["total"] == 2
    assert len(listed_default["items"]) == 1
    assert listed_default["has_more"] is True
    assert listed_default["next_offset"] == 1
    assert "summary" in listed_default["items"][0]
    assert set(listed_default["items"][0]["summary"]) >= {
        "unread",
        "feeds",
        "feed_problems",
        "monitors",
        "failing_monitors",
        "next_run_at",
    }

    listed_no_summary = await mod.execute_tool(
        "watchlists.list",
        {"status": "paused", "include_summary": False},
        ctx1,
    )
    assert listed_no_summary["total"] == 1
    assert listed_no_summary["items"][0]["id"] == second["id"]
    assert listed_no_summary["has_more"] is False
    assert listed_no_summary["next_offset"] is None
    assert "summary" not in listed_no_summary["items"][0]

    fetched = await mod.execute_tool("watchlists.get", {"watchlist_id": wl_id}, ctx1)
    assert fetched["id"] == wl_id
    assert "summary" in fetched

    # Cross-user isolation on shared SQLite DB and separate DB
    for foreign_ctx in (ctx2, ctx3):
        foreign_list = await mod.execute_tool("watchlists.list", {}, foreign_ctx)
        assert foreign_list["total"] == 0
        assert foreign_list["items"] == []
        with pytest.raises(ValueError, match="watchlist_not_found"):
            await mod.execute_tool("watchlists.get", {"watchlist_id": wl_id}, foreign_ctx)
        with pytest.raises(ValueError, match="watchlist_not_found"):
            await mod.execute_tool("watchlists.update", {"watchlist_id": wl_id, "name": "Stolen"}, foreign_ctx)
        foreign_del = await mod.execute_tool("watchlists.delete", {"watchlist_id": wl_id}, foreign_ctx)
        assert foreign_del == {"deleted": False, "watchlist_id": wl_id, "restore_expires_at": None}

    updated = await mod.execute_tool(
        "watchlists.update",
        {
            "watchlist_id": wl_id,
            "priority": "critical",
            "tags": ["ai", "llm"],
            "description": None,
            "objective": None,
        },
        ctx1,
    )
    assert updated["priority"] == "critical"
    assert updated["tags"] == ["ai", "llm"]
    assert updated["description"] is None
    assert updated["objective"] is None

    deleted = await mod.execute_tool("watchlists.delete", {"watchlist_id": wl_id}, ctx1)
    assert deleted["deleted"] is True
    assert deleted["watchlist_id"] == wl_id
    assert deleted["restore_expires_at"] is not None

    # Repeated delete is idempotent and returns deleted=False
    deleted_again = await mod.execute_tool("watchlists.delete", {"watchlist_id": wl_id}, ctx1)
    assert deleted_again == {"deleted": False, "watchlist_id": wl_id, "restore_expires_at": None}

    # Deleted watchlist is accessible only when include_deleted=True
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool("watchlists.get", {"watchlist_id": wl_id}, ctx1)
    deleted_view = await mod.execute_tool(
        "watchlists.get",
        {"watchlist_id": wl_id, "include_deleted": True, "include_summary": False},
        ctx1,
    )
    assert deleted_view["id"] == wl_id
    assert deleted_view["deleted_at"] is not None
    assert "summary" not in deleted_view

    # User 2 cannot restore User 1's deleted watchlist
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool("watchlists.restore", {"watchlist_id": wl_id}, ctx2)

    # Hidden by default when deleted, visible with include_deleted=True
    active_only = await mod.execute_tool("watchlists.list", {}, ctx1)
    assert all(item["id"] != wl_id for item in active_only["items"])
    with_deleted = await mod.execute_tool("watchlists.list", {"include_deleted": True}, ctx1)
    assert any(item["id"] == wl_id for item in with_deleted["items"])

    restored = await mod.execute_tool("watchlists.restore", {"watchlist_id": wl_id}, ctx1)
    assert restored["id"] == wl_id
    assert restored["deleted_at"] is None

    # Restoring an active (never-deleted / non-expired) or missing watchlist fails cleanly
    with pytest.raises(ValueError, match="watchlist_restore_expired"):
        await mod.execute_tool("watchlists.restore", {"watchlist_id": wl_id}, ctx1)
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool("watchlists.restore", {"watchlist_id": 999999}, ctx1)

    # Expired restore window fails cleanly with watchlist_restore_expired
    await mod.execute_tool("watchlists.delete", {"watchlist_id": wl_id, "restore_window_seconds": 60}, ctx1)
    db, owns = mod._open_db(ctx1)
    try:
        expired_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        db.backend.execute(
            "UPDATE watchlists SET restore_expires_at = ? WHERE id = ? AND user_id = ?",
            (expired_iso, wl_id, "1"),
        )
    finally:
        mod._close_db(db, owns)
    with pytest.raises(ValueError, match="watchlist_restore_expired"):
        await mod.execute_tool("watchlists.restore", {"watchlist_id": wl_id}, ctx1)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_groups_lifecycle_isolation_cycles_and_tags_list(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx1 = _ctx(tmp_path, "1", db_name="shared_groups.db")
    ctx2 = _ctx(tmp_path, "2", db_name="shared_groups.db")

    root = await mod.execute_tool("watchlists.groups.create", {"name": "News", "description": "Top level"}, ctx1)
    child = await mod.execute_tool(
        "watchlists.groups.create",
        {"name": "World", "parent_group_id": root["id"]},
        ctx1,
    )
    grandchild = await mod.execute_tool(
        "watchlists.groups.create",
        {"name": "Europe", "parent_group_id": child["id"]},
        ctx1,
    )
    assert child["parent_group_id"] == root["id"]

    # Idempotent by (user_id, name)
    dup_root = await mod.execute_tool("watchlists.groups.create", {"name": "News"}, ctx1)
    assert dup_root["id"] == root["id"]

    # Pagination and query filtering
    groups_page = await mod.execute_tool("watchlists.groups.list", {"limit": 2, "offset": 0}, ctx1)
    assert groups_page["total"] == 3
    assert len(groups_page["items"]) == 2
    assert groups_page["has_more"] is True
    assert groups_page["next_offset"] == 2

    filtered_groups = await mod.execute_tool("watchlists.groups.list", {"q": "Wor"}, ctx1)
    assert filtered_groups["total"] == 1
    assert filtered_groups["items"][0]["id"] == child["id"]

    # Self-parent and ancestor-cycle rejection
    with pytest.raises(ValueError, match="group_self_parent"):
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": root["id"], "parent_group_id": root["id"]},
            ctx1,
        )
    with pytest.raises(ValueError, match="group_parent_cycle"):
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": root["id"], "parent_group_id": grandchild["id"]},
            ctx1,
        )

    # Cross-user parent_group_id & mutation rejection
    with pytest.raises(ValueError, match="parent_group_not_found"):
        await mod.execute_tool(
            "watchlists.groups.create",
            {"name": "ForeignChild", "parent_group_id": root["id"]},
            ctx2,
        )
    ctx2_group = await mod.execute_tool("watchlists.groups.create", {"name": "User2Group"}, ctx2)
    with pytest.raises(ValueError, match="parent_group_not_found"):
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": ctx2_group["id"], "parent_group_id": root["id"]},
            ctx2,
        )
    with pytest.raises(ValueError, match="group_not_found"):
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": root["id"], "name": "Hijacked"},
            ctx2,
        )
    assert await mod.execute_tool("watchlists.groups.delete", {"group_id": root["id"]}, ctx2) == {
        "deleted": False,
        "group_id": root["id"],
    }

    # Explicit parent_group_id=None clears parent back to root
    unnested = await mod.execute_tool(
        "watchlists.groups.update",
        {"group_id": child["id"], "parent_group_id": None, "name": "World Root"},
        ctx1,
    )
    assert unnested["parent_group_id"] is None
    assert unnested["name"] == "World Root"

    # Duplicate rename collides cleanly without leaking SQL or DB paths
    with pytest.raises(ValueError, match="group_name_already_exists") as exc:
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": child["id"], "name": "News"},
            ctx1,
        )
    assert "sqlite" not in str(exc.value).lower()
    assert "UPDATE " not in str(exc.value)

    deleted = await mod.execute_tool("watchlists.groups.delete", {"group_id": child["id"]}, ctx1)
    assert deleted == {"deleted": True, "group_id": child["id"]}

    # Tags list (empty initially, then populated via sources, isolated per user)
    empty_tags = await mod.execute_tool("watchlists.tags.list", {}, ctx1)
    assert empty_tags == {"items": [], "total": 0, "has_more": False, "next_offset": None}

    db1, owns1 = mod._open_db(ctx1)
    try:
        db1.create_source(
            name="Feed 1",
            url="https://example.com/1.xml",
            source_type="rss",
            tags=["cyber", "ai", "news"],
        )
    finally:
        mod._close_db(db1, owns1)

    db2, owns2 = mod._open_db(ctx2)
    try:
        db2.create_source(
            name="Feed 2",
            url="https://example.com/2.xml",
            source_type="rss",
            tags=["cooking"],
        )
    finally:
        mod._close_db(db2, owns2)

    tags_page = await mod.execute_tool("watchlists.tags.list", {"limit": 2, "offset": 0}, ctx1)
    assert tags_page["total"] == 3
    assert len(tags_page["items"]) == 2
    assert tags_page["has_more"] is True
    assert tags_page["next_offset"] == 2

    tags_filtered = await mod.execute_tool("watchlists.tags.list", {"q": "cyb"}, ctx1)
    assert tags_filtered["total"] == 1
    assert [t["name"] for t in tags_filtered["items"]] == ["cyber"]

    ctx2_tags = await mod.execute_tool("watchlists.tags.list", {}, ctx2)
    assert [t["name"] for t in ctx2_tags["items"]] == ["cooking"]


@pytest.mark.unit
def test_watchlists_validate_tool_arguments_rejects_invalid_inputs() -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))

    # Empty patches rejected
    with pytest.raises(ValueError, match="At least one field"):
        mod.validate_tool_arguments("watchlists.update", {"watchlist_id": 1})
    with pytest.raises(ValueError, match="At least one field"):
        mod.validate_tool_arguments("watchlists.groups.update", {"group_id": 1})

    # Out-of-range limits and offsets
    for bad_limit in (0, -1, 101, True, "10"):
        with pytest.raises(ValueError, match="limit"):
            mod.validate_tool_arguments("watchlists.list", {"limit": bad_limit})
        with pytest.raises(ValueError, match="limit"):
            mod.validate_tool_arguments("watchlists.groups.list", {"limit": bad_limit})
        with pytest.raises(ValueError, match="limit"):
            mod.validate_tool_arguments("watchlists.tags.list", {"limit": bad_limit})

    for bad_offset in (-1, True, "0"):
        with pytest.raises(ValueError, match="offset"):
            mod.validate_tool_arguments("watchlists.list", {"offset": bad_offset})

    # Out-of-range restore_window_seconds
    for bad_window in (59, 2592001, True, "60"):
        with pytest.raises(ValueError, match="restore_window_seconds"):
            mod.validate_tool_arguments(
                "watchlists.delete",
                {"watchlist_id": 1, "restore_window_seconds": bad_window},
            )

    # Invalid domain / status / priority enums
    with pytest.raises(ValueError, match="domain"):
        mod.validate_tool_arguments("watchlists.create", {"name": "Test", "domain": "crypto"})
    with pytest.raises(ValueError, match="status"):
        mod.validate_tool_arguments("watchlists.create", {"name": "Test", "status": "deleted"})
    with pytest.raises(ValueError, match="priority"):
        mod.validate_tool_arguments("watchlists.create", {"name": "Test", "priority": "urgent"})
    with pytest.raises(ValueError, match="status"):
        mod.validate_tool_arguments("watchlists.list", {"status": "invalid"})
    with pytest.raises(ValueError, match="domain"):
        mod.validate_tool_arguments("watchlists.update", {"watchlist_id": 1, "domain": "bogus"})

    # Blank or overlong name
    with pytest.raises(ValueError, match="name"):
        mod.validate_tool_arguments("watchlists.create", {"name": "   "})
    with pytest.raises(ValueError, match="name"):
        mod.validate_tool_arguments("watchlists.create", {"name": "x" * 201})
    with pytest.raises(ValueError, match="name"):
        mod.validate_tool_arguments("watchlists.groups.create", {"name": ""})

    # Unknown and forbidden arguments (user_id, db_path) rejected
    with pytest.raises(ValueError, match="unknown arguments"):
        mod.validate_tool_arguments("watchlists.list", {"user_id": "2"})
    with pytest.raises(ValueError, match="unknown arguments"):
        mod.validate_tool_arguments("watchlists.get", {"watchlist_id": 1, "db_path": "/tmp/evil.db"})

    # Explicit clearing of parent_group_id=None is valid on groups.update; bad values rejected
    mod.validate_tool_arguments("watchlists.groups.update", {"group_id": 1, "parent_group_id": None})
    with pytest.raises(ValueError, match="description"):
        mod.validate_tool_arguments("watchlists.groups.update", {"group_id": 1, "description": None})
    for bad_pid in (0, -2, True, "1"):
        with pytest.raises(ValueError, match="parent_group_id"):
            mod.validate_tool_arguments("watchlists.groups.create", {"name": "G", "parent_group_id": bad_pid})
        with pytest.raises(ValueError, match="parent_group_id"):
            mod.validate_tool_arguments("watchlists.groups.update", {"group_id": 1, "parent_group_id": bad_pid})

    # Unknown tool rejected
    with pytest.raises(ValueError, match="Unknown tool"):
        mod.validate_tool_arguments("watchlists.unknown", {})


@pytest.mark.unit
def test_resolve_tenant_id_precedence_and_fallbacks(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))

    assert mod._resolve_tenant_id(None) == "default"
    assert mod._resolve_tenant_id(_ctx(tmp_path, "1", metadata={})) == "default"
    assert mod._resolve_tenant_id(_ctx(tmp_path, "1", metadata={"tenant_id": "  ", "org_id": "org-9"})) == "org-9"
    assert (
        mod._resolve_tenant_id(_ctx(tmp_path, "1", metadata={"tenant_id": "tenant-1", "org_id": "org-9"}))
        == "tenant-1"
    )
    assert mod._resolve_tenant_id(_ctx(tmp_path, "1", metadata={"org_id": 42})) == "42"
    assert mod._resolve_tenant_id(_ctx(tmp_path, "1", metadata={"tenant_id": True, "org_id": ["x"]})) == "default"


@pytest.mark.unit
def test_open_and_close_db_sqlite_and_postgres_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))

    # Default config values
    assert mod._default_restore_window_seconds() == 604800
    assert mod._default_source_undo_window_seconds() == 86400

    # SQLite mode with explicit context.db_paths["media"] closes pool when owns_backend=True
    ctx_explicit = _ctx(tmp_path, "7", db_name="custom_media.db")
    db, owns = mod._open_db(ctx_explicit)
    assert owns is True
    pool = db.backend.get_pool()
    pool.get_connection()
    mod._close_db(db, True)
    assert pool._closed is True

    # SQLite fallback when context.db_paths is missing uses DatabasePaths.get_media_db_path
    fallback_path = tmp_path / "fallback_user_media.db"
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.DatabasePaths.get_media_db_path",
        lambda uid: fallback_path,
    )
    ctx_no_paths = _ctx(tmp_path, "9", include_db_paths=False)
    db_fb, owns_fb = mod._open_db(ctx_no_paths)
    assert owns_fb is True
    assert Path(db_fb.backend.config.sqlite_path).resolve() == fallback_path.resolve()
    mod._close_db(db_fb, True)

    # owns_backend=False leaves pool open
    mock_pool = MagicMock()
    fake_db = SimpleNamespace(backend=SimpleNamespace(get_pool=lambda: mock_pool))
    mod._close_db(fake_db, False)  # type: ignore[arg-type]
    mock_pool.close_all.assert_not_called()

    # PostgreSQL content-backend mode via env opens WatchlistsDatabase.for_user,
    # calls ensure_schema_once(), and returns owns_backend=False
    fake_pg_pool = MagicMock()
    fake_pg_db = MagicMock()
    fake_pg_db.backend.get_pool.return_value = fake_pg_pool
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.WatchlistsDatabase.for_user",
        lambda uid: fake_pg_db,
    )
    pg_db, pg_owns = mod._open_db(_ctx(tmp_path, "11"))
    assert pg_db is fake_pg_db
    assert pg_owns is False
    fake_pg_db.ensure_schema_once.assert_called_once_with()
    mod._close_db(pg_db, pg_owns)
    fake_pg_pool.close_all.assert_not_called()

    # PostgreSQL content-backend mode via config settings
    monkeypatch.delenv("TLDW_CONTENT_DB_BACKEND", raising=False)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.load_comprehensive_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.load_content_db_settings",
        lambda parser: SimpleNamespace(backend_type=BackendType.POSTGRESQL),
    )
    fake_pg_db.ensure_schema_once.reset_mock()
    pg_db2, pg_owns2 = mod._open_db(_ctx(tmp_path, "12"))
    assert pg_db2 is fake_pg_db
    assert pg_owns2 is False
    fake_pg_db.ensure_schema_once.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_open_db_errors_are_sanitized_without_leaking_backend_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1")
    close_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(mod, "_close_db", lambda db, owns: close_calls.append((db, owns)))

    def _raise_db_error(*_args, **_kwargs):
        raise DatabaseError("unable to open sqlite file at /secret/internal/path.db")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.WatchlistsDatabase",
        _raise_db_error,
    )
    with pytest.raises(ValueError, match="^watchlists_storage_unavailable$") as db_exc:
        await mod.execute_tool("watchlists.list", {}, ctx)
    assert "/secret/internal/path.db" not in str(db_exc.value)
    assert close_calls == []

    def _raise_runtime_error(_uid):
        raise RuntimeError("PostgreSQL content backend DSN postgres://user:pass@host/db not initialized")

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.WatchlistsDatabase",
        SimpleNamespace(for_user=_raise_runtime_error),
    )
    with pytest.raises(ValueError, match="^watchlists_storage_unavailable$") as rt_exc:
        await mod.execute_tool("watchlists.list", {}, ctx)
    assert "postgres://" not in str(rt_exc.value)
    assert close_calls == []


@pytest.mark.unit
def test_watchlists_config_bounds_and_clamping() -> None:
    default_mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    assert default_mod._allow_network_preview() is True
    assert default_mod._max_preview_limit() == 20
    assert default_mod._preview_timeout_seconds() == 8.0
    assert default_mod._max_bulk_create() == 25
    assert default_mod._max_settings_bytes() == 16384

    low_mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={
                "allow_network_preview": "false",
                "max_preview_limit": 0,
                "preview_timeout_seconds": 0.2,
                "max_bulk_create": -5,
                "max_settings_bytes": 512,
            },
        )
    )
    assert low_mod._allow_network_preview() is False
    assert low_mod._max_preview_limit() == 1
    assert low_mod._preview_timeout_seconds() == 1.0
    assert low_mod._max_bulk_create() == 1
    assert low_mod._max_settings_bytes() == 512

    high_mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={
                "allow_network_preview": "0",
                "max_preview_limit": 500,
                "preview_timeout_seconds": 99.0,
                "max_bulk_create": 999,
                "max_settings_bytes": 200000,
            },
        )
    )
    assert high_mod._allow_network_preview() is False
    assert high_mod._max_preview_limit() == 20
    assert high_mod._preview_timeout_seconds() == 12.0
    assert high_mod._max_bulk_create() == 25
    assert high_mod._max_settings_bytes() == 65536

    invalid_mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={
                "allow_network_preview": "bogus",
                "max_preview_limit": True,
                "preview_timeout_seconds": float("nan"),
                "max_bulk_create": "invalid",
                "max_settings_bytes": -10,
            },
        )
    )
    assert invalid_mod._allow_network_preview() is False
    assert invalid_mod._max_preview_limit() == 20
    assert invalid_mod._preview_timeout_seconds() == 8.0
    assert invalid_mod._max_bulk_create() == 25
    assert invalid_mod._max_settings_bytes() == 16384

    inf_mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={
                "preview_timeout_seconds": float("inf"),
                "max_settings_bytes": 0,
            },
        )
    )
    assert inf_mod._preview_timeout_seconds() == 8.0
    assert inf_mod._max_settings_bytes() == 16384


async def _assert_source_create_rejections(mod: WatchlistsModule, ctx1: Any, foreign_group: dict[str, Any]) -> None:
    """Unsafe scheme, bad scrape rule, oversized settings, foreign group and missing watchlist are refused."""
    with pytest.raises(ValueError, match="scheme"):
        await mod.execute_tool(
            "watchlists.sources.create",
            {"name": "Evil", "url": "file:///etc/passwd"},
            ctx1,
        )
    with pytest.raises(ValueError, match="scrape_rules.list_url"):
        await mod.execute_tool(
            "watchlists.sources.create",
            {
                "name": "BadRule",
                "url": "https://ok.example.com",
                "source_type": "site",
                "settings": {"scrape_rules": {"list_url": "javascript:alert(1)"}},
            },
            ctx1,
        )
    with pytest.raises(ValueError, match="settings_too_large"):
        await mod.execute_tool(
            "watchlists.sources.create",
            {
                "name": "HugeSettings",
                "url": "https://huge.example.com/rss.xml",
                "settings": {"blob": "x" * 20000},
            },
            ctx1,
        )
    with pytest.raises(ValueError, match="group_not_found"):
        await mod.execute_tool(
            "watchlists.sources.create",
            {
                "name": "ForeignGroupSrc",
                "url": "https://fg.example.com/rss.xml",
                "group_ids": [foreign_group["id"]],
            },
            ctx1,
        )
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool(
            "watchlists.sources.create",
            {
                "name": "MissingWL",
                "url": "https://missingwl.example.com/rss.xml",
                "watchlist_id": 999999,
            },
            ctx1,
        )


async def _assert_bulk_create_mixed_results(
    mod: WatchlistsModule,
    ctx1: Any,
    wl: dict[str, Any],
    wl2: dict[str, Any],
    g1: dict[str, Any],
    g2: dict[str, Any],
    sid: int,
) -> int:
    """Mixed valid, invalid and existing bulk create; returns the id of the newly created source."""
    bulk = await mod.execute_tool(
        "watchlists.sources.create_bulk",
        {
            "watchlist_id": wl["id"],
            "tags": ["batch", "shared"],
            "group_ids": [g1["id"]],
            "source_type": "rss",
            "active": True,
            "sources": [
                {
                    "name": "Good",
                    "url": "https://good.example.com/rss.xml",
                    "tags": ["batch", "extra"],
                    "group_ids": [g2["id"]],
                    "source_type": "site",
                    "active": False,
                    "watchlist_id": wl2["id"],
                },
                {"name": "Bad", "url": "file:///etc/passwd"},
                {"name": "Existing", "url": "https://example.com/rss.xml"},
            ],
        },
        ctx1,
    )
    assert bulk["created_count"] == 1
    assert bulk["existing_count"] == 1
    assert bulk["failed_count"] == 1
    assert len(bulk["results"]) == 3
    good_entry, bad_entry, existing_entry = bulk["results"]
    assert good_entry["created"] is True
    assert good_entry["error"] is None
    assert bad_entry["created"] is False
    assert bad_entry["source_id"] is None
    assert "scheme" in (bad_entry["error"] or "")
    assert existing_entry["created"] is False
    assert existing_entry["source_id"] == sid
    assert existing_entry["error"] is None

    good_id = good_entry["source_id"]
    good_fetched = await mod.execute_tool("watchlists.sources.get", {"source_id": good_id}, ctx1)
    assert good_fetched["source_type"] == "site"
    assert good_fetched["active"] is False
    assert good_fetched["tags"] == ["batch", "shared", "extra"]
    assert set(good_fetched["group_ids"]) == {g1["id"], g2["id"]}
    assert good_fetched["watchlist_ids"] == [wl2["id"]]
    return good_id


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_create_list_get_merge_bulk_update_delete_restore_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx1 = _ctx(tmp_path, "1", db_name="shared_sources.db")
    ctx2 = _ctx(tmp_path, "2", db_name="shared_sources.db")

    # Auth guard for source/item tools
    for bad_uid in (None, "", "anon", 0, -1, True):
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.sources.list", {}, _ctx(tmp_path, user_id=bad_uid))
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.items.list", {}, _ctx(tmp_path, user_id=bad_uid))

    telemetry_calls: list[str] = []
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_source_created",
        lambda **kwargs: telemetry_calls.append(f"create:{kwargs['source'].id}"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_source_updated",
        lambda **kwargs: telemetry_calls.append(f"update:{kwargs['source'].id}"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_source_deleted",
        lambda **kwargs: telemetry_calls.append(f"delete:{kwargs['source'].id}"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_source_restored",
        lambda **kwargs: telemetry_calls.append(f"restore:{kwargs['source'].id}"),
    )

    wl = await mod.execute_tool("watchlists.create", {"name": "Tech"}, ctx1)
    wl2 = await mod.execute_tool("watchlists.create", {"name": "Secondary"}, ctx1)
    g1 = await mod.execute_tool("watchlists.groups.create", {"name": "Group1"}, ctx1)
    g2 = await mod.execute_tool("watchlists.groups.create", {"name": "Group2"}, ctx1)
    foreign_group = await mod.execute_tool("watchlists.groups.create", {"name": "ForeignGroup"}, ctx2)

    # Create with settings, tags, groups, and watchlist attachment
    r1 = await mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "Feed 1",
            "url": "https://example.com/rss.xml",
            "tags": ["tech"],
            "group_ids": [g1["id"]],
            "watchlist_id": wl["id"],
            "settings": {"poll_interval": 3600},
        },
        ctx1,
    )
    assert r1["created"] is True
    assert r1["youtube_normalized"] is False
    sid = r1["source"]["id"]
    assert r1["source"]["settings"] == {"poll_interval": 3600}
    assert r1["source"]["group_ids"] == [g1["id"]]
    assert r1["source"]["watchlist_ids"] == [wl["id"]]
    assert f"create:{sid}" in telemetry_calls

    # YouTube normalization
    yt = await mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "YT Channel",
            "url": "https://www.youtube.com/channel/UC12345",
            "source_type": "rss",
            "watchlist_id": wl["id"],
        },
        ctx1,
    )
    assert yt["created"] is True
    assert yt["youtube_normalized"] is True
    assert yt["source"]["url"] == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"

    # Non-clobbering duplicate merge: preserves original name/settings, merges tags/groups/watchlist_id
    r2 = await mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "Feed 1 Again",
            "url": "https://example.com/rss.xml",
            "tags": ["ai"],
            "group_ids": [g2["id"]],
            "watchlist_id": wl2["id"],
        },
        ctx1,
    )
    assert r2["created"] is False
    assert r2["source"]["id"] == sid
    assert r2["source"]["name"] == "Feed 1"
    assert set(r2["source"]["tags"]) == {"tech", "ai"}
    assert set(r2["source"]["group_ids"]) == {g1["id"], g2["id"]}
    assert set(r2["source"]["watchlist_ids"]) == {wl["id"], wl2["id"]}
    # record_watchlist_source_created is NOT called when created is False
    assert telemetry_calls.count(f"create:{sid}") == 1

    # Default watchlist fallback when watchlist_id is omitted
    unscoped_src = await mod.execute_tool(
        "watchlists.sources.create",
        {"name": "Unscoped Feed", "url": "https://unscoped.example.com/rss.xml"},
        ctx1,
    )
    assert unscoped_src["created"] is True
    assert len(unscoped_src["source"]["watchlist_ids"]) == 1

    # Rejects unsafe schemes, oversized settings, foreign group, foreign watchlist
    await _assert_source_create_rejections(mod, ctx1, foreign_group)

    # sources.list & sources.get + cross-user isolation
    listed = await mod.execute_tool(
        "watchlists.sources.list",
        {"watchlist_id": wl["id"], "tags": ["tech", "ai"], "group_ids": [g1["id"]]},
        ctx1,
    )
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == sid

    fetched = await mod.execute_tool("watchlists.sources.get", {"source_id": sid}, ctx1)
    assert fetched["id"] == sid
    assert fetched["settings"] == {"poll_interval": 3600}

    foreign_list = await mod.execute_tool("watchlists.sources.list", {}, ctx2)
    assert foreign_list["total"] == 0
    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.get", {"source_id": sid}, ctx2)

    # Bulk create: mixed valid, invalid, existing + shared defaults & tag/group union
    good_id = await _assert_bulk_create_mixed_results(mod, ctx1, wl, wl2, g1, g2, sid)

    # 25-item cap enforcement on create_bulk
    with pytest.raises(ValueError, match="1..25"):
        await mod.execute_tool(
            "watchlists.sources.create_bulk",
            {
                "sources": [
                    {"name": f"S{i}", "url": f"https://s{i}.example.com/rss.xml"} for i in range(26)
                ]
            },
            ctx1,
        )

    # Duplicate URL collision on update returns clean error
    with pytest.raises(ValueError, match="source_url_already_exists"):
        await mod.execute_tool(
            "watchlists.sources.update",
            {"source_id": good_id, "url": "https://example.com/rss.xml"},
            ctx1,
        )

    # Non-destructive watchlist attach & cross-user update isolation
    attached = await mod.execute_tool(
        "watchlists.sources.update",
        {"source_id": good_id, "watchlist_id": wl["id"], "tags": ["updated-only"]},
        ctx1,
    )
    assert set(attached["watchlist_ids"]) == {wl["id"], wl2["id"]}
    assert attached["tags"] == ["updated-only"]

    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.update", {"source_id": sid, "name": "Hijacked"}, ctx2)

    # Re-activating a paused source resets consec_errors, defer_until, and status per ADR-116
    await mod.execute_tool("watchlists.sources.update", {"source_id": sid, "active": False}, ctx1)
    db, owns = mod._open_db(ctx1)
    try:
        db.update_source_scrape_meta(
            sid,
            consec_errors=10,
            status="paused:404",
            defer_until="2999-01-01T00:00:00+00:00",
        )
    finally:
        mod._close_db(db, owns)
    resumed = await mod.execute_tool("watchlists.sources.update", {"source_id": sid, "active": True}, ctx1)
    assert resumed["active"] is True
    assert resumed["consec_errors"] == 0
    assert resumed["defer_until"] is None
    assert resumed["status"] is None

    # Cross-user delete & restore rejected
    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.delete", {"source_id": sid}, ctx2)

    # Reversible delete and restore
    deleted = await mod.execute_tool("watchlists.sources.delete", {"source_id": sid}, ctx1)
    assert deleted["deleted"] is True
    assert deleted["source_id"] == sid
    assert deleted["restore_expires_at"] is not None
    assert f"delete:{sid}" in telemetry_calls

    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.get", {"source_id": sid}, ctx1)
    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.restore", {"source_id": sid}, ctx2)

    restored = await mod.execute_tool("watchlists.sources.restore", {"source_id": sid}, ctx1)
    assert restored["id"] == sid
    assert set(restored["tags"]) == {"tech", "ai", "batch", "shared"}
    assert f"restore:{sid}" in telemetry_calls

    # Clearing settings on update works cleanly
    cleared_settings = await mod.execute_tool(
        "watchlists.sources.update", {"source_id": sid, "settings": {}}, ctx1
    )
    assert cleared_settings["settings"] == {}

    # Restoring active source raises source_not_found; expired window raises source_restore_expired
    with pytest.raises(ValueError, match="source_not_found"):
        await mod.execute_tool("watchlists.sources.restore", {"source_id": sid}, ctx1)

    await mod.execute_tool("watchlists.sources.delete", {"source_id": sid, "undo_window_seconds": 60}, ctx1)
    db, owns = mod._open_db(ctx1)
    try:
        expired_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        db.backend.execute(
            "UPDATE deleted_sources SET expires_at = ? WHERE source_id = ? AND user_id = ?",
            (expired_iso, sid, "1"),
        )
    finally:
        mod._close_db(db, owns)
    with pytest.raises(ValueError, match="source_restore_expired"):
        await mod.execute_tool("watchlists.sources.restore", {"source_id": sid}, ctx1)

    # Best-effort telemetry: failing telemetry hook never fails DB mutation
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_source_created",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("telemetry down")),
    )
    resilient = await mod.execute_tool(
        "watchlists.sources.create",
        {"name": "Resilient", "url": "https://resilient.example.com/rss.xml"},
        ctx1,
    )
    assert resilient["created"] is True


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_test_respects_allow_network_preview_xor_and_tenant_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disabled_mod = WatchlistsModule(
        ModuleConfig(name="watchlists", settings={"allow_network_preview": False})
    )
    tool_names = {t["name"] for t in await disabled_mod.get_tools()}
    assert "watchlists.sources.test" not in tool_names
    with pytest.raises(ValueError, match="network_preview_disabled"):
        disabled_mod.validate_tool_arguments(
            "watchlists.sources.test", {"url": "https://example.com/rss.xml"}
        )
    with pytest.raises(ValueError, match="network_preview_disabled"):
        await disabled_mod.execute_tool(
            "watchlists.sources.test", {"url": "https://example.com/rss.xml"}, _ctx(tmp_path)
        )

    enabled_mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={"allow_network_preview": True, "max_preview_limit": 15, "preview_timeout_seconds": 6.5},
        )
    )
    enabled_tools = {t["name"]: t for t in await enabled_mod.get_tools()}
    assert enabled_tools["watchlists.sources.test"]["metadata"]["openWorldHint"] is True

    # XOR validation: neither, both, or source_id + settings/source_type rejected
    for bad_args in (
        {},
        {"url": "https://example.com/rss.xml", "source_id": 1},
        {"source_id": 1, "source_type": "rss"},
        {"source_id": 1, "settings": {"top_n": 3}},
        {"url": "https://example.com/rss.xml", "limit": 16},
    ):
        with pytest.raises(ValueError):
            enabled_mod.validate_tool_arguments("watchlists.sources.test", bad_args)

    captured_calls: list[dict[str, object]] = []

    async def _fake_preview(**kwargs):
        from tldw_Server_API.app.api.v1.schemas.pagination import OffsetPaginationMeta
        from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
            PreviewItem,
            PreviewResponse,
            SourcePreviewDiagnostics,
        )

        captured_calls.append(dict(kwargs))
        return PreviewResponse(
            feed_title="<b>Demo Feed</b>",
            items=[
                PreviewItem(
                    source_id=int(kwargs["source_id"]),
                    source_type=kwargs["source_type"],
                    url="https://example.com/p1",
                    title="<i>Post 1</i>",
                    summary="<b>HTML</b> " + ("x" * 600),
                    published_at="2026-12-07T00:00:00Z",
                    decision="ingest",
                    flagged=False,
                )
            ],
            total=1,
            pagination=OffsetPaginationMeta(
                limit=int(kwargs["limit"]), offset=0, total=1, count=1, has_more=False, next_offset=None
            ),
            ingestable=1,
            filtered=0,
            diagnostics=SourcePreviewDiagnostics(
                fetch_mode="rss",
                fetch_status=200,
                suggested_feed_urls=["https://example.com/rss.xml"],
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.build_source_preview",
        _fake_preview,
    )

    ctx1 = _ctx(tmp_path, "1", db_name="preview_shared.db", metadata={"tenant_id": "acme-org"})
    ctx2 = _ctx(tmp_path, "2", db_name="preview_shared.db", metadata={"tenant_id": "other-org"})

    # URL mode
    res = await enabled_mod.execute_tool(
        "watchlists.sources.test",
        {"url": "https://example.com/rss.xml", "limit": 5},
        ctx1,
    )
    assert captured_calls[-1]["tenant_id"] == "acme-org"
    assert captured_calls[-1]["timeout_seconds"] == 6.5
    assert captured_calls[-1]["clamp_scrape_pages"] is True
    assert captured_calls[-1]["source_id"] == 0
    assert res["resolved_url"] == "https://example.com/rss.xml"
    assert res["source_type"] == "rss"
    assert res["feed_title"] == "Demo Feed"
    assert res["discovered_feeds"] == ["https://example.com/rss.xml"]
    assert res["content_trust"] == "untrusted_external"
    assert res["items"][0]["title"] == "Post 1"
    assert "<b>" not in res["items"][0]["summary"]
    assert len(res["items"][0]["summary"]) <= 400

    # source_id mode + cross-user isolation
    created = await enabled_mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "Saved Site",
            "url": "https://site.example.com",
            "source_type": "site",
            "settings": {"top_n": 3},
        },
        ctx1,
    )
    saved_id = created["source"]["id"]
    with pytest.raises(ValueError, match="source_not_found"):
        await enabled_mod.execute_tool("watchlists.sources.test", {"source_id": saved_id}, ctx2)

    res_saved = await enabled_mod.execute_tool(
        "watchlists.sources.test", {"source_id": saved_id}, ctx1
    )
    assert captured_calls[-1]["source_id"] == saved_id
    assert captured_calls[-1]["source_url"] == "https://site.example.com"
    assert captured_calls[-1]["source_type"] == "site"
    assert captured_calls[-1]["settings"] == {"top_n": 3}
    assert captured_calls[-1]["limit"] == 10
    assert res_saved["resolved_url"] == "https://site.example.com"
    assert res_saved["content_trust"] == "untrusted_external"

    # Verify DB backend pool was closed before build_source_preview executed in source_id mode
    closed_before_network: list[bool] = []
    orig_open_db = enabled_mod._open_db
    opened_pools: list[object] = []

    def _tracking_open(ctx):
        db_obj, owns = orig_open_db(ctx)
        opened_pools.append(db_obj.backend.get_pool())
        return db_obj, owns

    async def _checking_preview(**kwargs):
        closed_before_network.append(bool(getattr(opened_pools[-1], "_closed", False)))
        return await _fake_preview(**kwargs)

    monkeypatch.setattr(enabled_mod, "_open_db", _tracking_open)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.build_source_preview",
        _checking_preview,
    )
    await enabled_mod.execute_tool("watchlists.sources.test", {"source_id": saved_id}, ctx1)
    assert closed_before_network == [True]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_scraped_items_list_get_truncation_update_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx1 = _ctx(tmp_path, "1", db_name="shared_items.db")
    ctx2 = _ctx(tmp_path, "2", db_name="shared_items.db")

    item_updates: list[dict[str, object]] = []
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.record_watchlist_item_updated",
        lambda **kwargs: item_updates.append(kwargs),
    )

    db, owns = mod._open_db(ctx1)
    try:
        wl = db.create_watchlist(name="News")
        src = db.create_source(
            name="S", url="https://example.com/rss", source_type="rss", watchlist_id=wl.id
        )
        job = db.create_job(
            name="J",
            description=None,
            scope_json="{}",
            schedule_expr=None,
            schedule_timezone=None,
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
            watchlist_id=wl.id,
        )
        run = db.create_run(job.id, status="succeeded")
        item = db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=src.id,
            media_id=None,
            media_uuid=None,
            url="https://example.com/a1",
            title="<b>Article 1</b>",
            summary="<p>Summary &amp; details</p>",
            published_at=None,
            tags=["news"],
            status="ingested",
            content="A" * 5000,
        )
        short_item = db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=src.id,
            media_id=None,
            media_uuid=None,
            url="https://example.com/a2",
            title="Article 2",
            summary="Plain",
            published_at=None,
            tags=[],
            status="ingested",
            content="<p>Hello <b>world</b></p>",
        )
    finally:
        mod._close_db(db, owns)

    listed = await mod.execute_tool("watchlists.items.list", {"watchlist_id": wl.id}, ctx1)
    assert listed["content_trust"] == "untrusted_external"
    assert listed["total"] == 2
    by_id = {entry["id"]: entry for entry in listed["items"]}
    assert "content" not in by_id[item.id]
    assert by_id[item.id]["has_content"] is True
    assert by_id[item.id]["title"] == "Article 1"
    assert by_id[item.id]["summary"] == "Summary & details"
    assert by_id[item.id]["tags"] == ["news"]

    # Truncated get
    fetched = await mod.execute_tool(
        "watchlists.items.get", {"item_id": item.id, "max_content_chars": 500}, ctx1
    )
    assert fetched["truncated"] is True
    assert len(fetched["content"]) == 500
    assert fetched["has_content"] is True
    assert fetched["content_trust"] == "untrusted_external"

    # Non-truncated HTML-stripped get
    fetched_short = await mod.execute_tool(
        "watchlists.items.get", {"item_id": short_item.id}, ctx1
    )
    assert fetched_short["truncated"] is False
    assert fetched_short["content"] == "Hello world"
    assert fetched_short["content_trust"] == "untrusted_external"

    # Bounds on max_content_chars
    for bad_chars in (255, 16001, True):
        with pytest.raises(ValueError, match="max_content_chars"):
            mod.validate_tool_arguments(
                "watchlists.items.get", {"item_id": item.id, "max_content_chars": bad_chars}
            )

    # Cross-user isolation on items.list / items.get / items.update
    foreign_items = await mod.execute_tool("watchlists.items.list", {}, ctx2)
    assert foreign_items["total"] == 0
    with pytest.raises(ValueError, match="item_not_found"):
        await mod.execute_tool("watchlists.items.get", {"item_id": item.id}, ctx2)
    with pytest.raises(ValueError, match="item_not_found"):
        await mod.execute_tool(
            "watchlists.items.update", {"item_id": item.id, "reviewed": True}, ctx2
        )

    # Item update & companion hook
    updated = await mod.execute_tool(
        "watchlists.items.update",
        {"item_id": item.id, "reviewed": True, "status": "reviewed", "queued_for_briefing": True},
        ctx1,
    )
    assert updated["reviewed"] is True
    assert updated["status"] == "reviewed"
    assert updated["queued_for_briefing"] is True
    assert "content" not in updated
    assert updated["has_content"] is True
    assert len(item_updates) == 1
    assert item_updates[0]["patch"] == {
        "reviewed": True,
        "status": "reviewed",
        "queued_for_briefing": True,
    }

    with pytest.raises(ValueError, match="status"):
        await mod.execute_tool("watchlists.items.update", {"item_id": item.id, "status": "bogus"}, ctx1)
    with pytest.raises(ValueError, match="At least one field"):
        mod.validate_tool_arguments("watchlists.items.update", {"item_id": item.id})

    # Filtered items.list query
    filtered_items = await mod.execute_tool(
        "watchlists.items.list",
        {"watchlist_id": wl.id, "reviewed": True, "queued_for_briefing": True, "search": "Article 1", "sort": "created_desc"},
        ctx1,
    )
    assert filtered_items["total"] == 1
    assert filtered_items["items"][0]["id"] == item.id


@pytest.mark.asyncio
@pytest.mark.unit
async def test_items_get_truncation_on_whitespace_boundary(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1")
    db, owns = mod._open_db(ctx)
    try:
        wl = db.create_watchlist(name="Boundary")
        src = db.create_source(
            name="S", url="https://example.com/rss", source_type="rss", watchlist_id=wl.id
        )
        job = db.create_job(
            name="J",
            description=None,
            scope_json="{}",
            schedule_expr=None,
            schedule_timezone=None,
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
            watchlist_id=wl.id,
        )
        run = db.create_run(job.id, status="succeeded")
        boundary_item = db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=src.id,
            media_id=None,
            media_uuid=None,
            url="https://example.com/boundary",
            title="Boundary",
            summary="Summary",
            published_at=None,
            tags=[],
            status="ingested",
            content=("A" * 500) + " " + ("B" * 100),
        )
        exact_item = db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=src.id,
            media_id=None,
            media_uuid=None,
            url="https://example.com/exact",
            title="Exact",
            summary="Summary",
            published_at=None,
            tags=[],
            status="ingested",
            content="A" * 500,
        )
    finally:
        mod._close_db(db, owns)

    fetched_boundary = await mod.execute_tool(
        "watchlists.items.get", {"item_id": boundary_item.id, "max_content_chars": 500}, ctx
    )
    assert fetched_boundary["truncated"] is True
    assert len(fetched_boundary["content"]) == 500
    assert fetched_boundary["content"] == "A" * 500

    fetched_exact = await mod.execute_tool(
        "watchlists.items.get", {"item_id": exact_item.id, "max_content_chars": 500}, ctx
    )
    assert fetched_exact["truncated"] is False
    assert len(fetched_exact["content"]) == 500
    assert fetched_exact["content"] == "A" * 500


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_test_uses_network_forwards_max_settings_bytes_and_preserves_draft_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.Watchlists import source_preview

    mod = WatchlistsModule(
        ModuleConfig(
            name="watchlists",
            settings={"allow_network_preview": True, "max_settings_bytes": 32768},
        )
    )
    tools_by_name = {t["name"]: t for t in await mod.get_tools()}
    assert tools_by_name["watchlists.sources.test"]["metadata"].get("uses_network") is True

    ctx = _ctx(tmp_path, "1", db_name="sources_test_draft.db")
    draft_args = {
        "url": "https://news.example.com",
        "source_type": "site",
        "settings": {
            "blob": "x" * 20000,
            "scrape_rules": {
                "list_url": "https://news.example.com/list",
                "entry_selector": "xpath://div[[[",
            },
        },
        "limit": 5,
    }
    mod.validate_tool_arguments("watchlists.sources.test", draft_args)

    with pytest.raises(ValueError, match="settings_too_large"):
        mod.validate_tool_arguments(
            "watchlists.sources.test",
            {
                "url": "https://news.example.com",
                "source_type": "site",
                "settings": {"blob": "x" * 40000},
            },
        )

    async def _fake_scrape_rules(*, base_url: str, rules: dict, tenant_id: str = "default", fetch_diagnostics=None):
        return []

    with monkeypatch.context() as m:
        m.setattr(source_preview, "fetch_site_items_with_rules", _fake_scrape_rules)
        real_preview_res = await mod.execute_tool("watchlists.sources.test", draft_args, ctx)
    assert real_preview_res["diagnostics"]["fetch_mode"] == "scrape_rules"
    assert any("entry_selector" in err for err in real_preview_res["diagnostics"]["selector_errors"])

    captured_kwargs: list[dict[str, object]] = []

    async def _capture_preview(**kwargs):
        from tldw_Server_API.app.api.v1.schemas.pagination import OffsetPaginationMeta
        from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import PreviewResponse

        captured_kwargs.append(dict(kwargs))
        return PreviewResponse(
            feed_title=None,
            items=[],
            total=0,
            pagination=OffsetPaginationMeta(
                limit=int(kwargs["limit"]), offset=0, total=0, count=0, has_more=False, next_offset=None
            ),
            ingestable=0,
            filtered=0,
            diagnostics=None,
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.build_source_preview",
        _capture_preview,
    )
    await mod.execute_tool("watchlists.sources.test", draft_args, ctx)
    assert captured_kwargs[-1]["max_settings_bytes"] == 32768


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_create_bulk_isolates_malformed_scrape_rules_typeerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1", db_name="bulk_typeerror.db")

    bulk = await mod.execute_tool(
        "watchlists.sources.create_bulk",
        {
            "sources": [
                {"name": "Valid A", "url": "https://valid-a.example.com/rss.xml"},
                {
                    "name": "Malformed Rules",
                    "url": "https://bad-rules.example.com",
                    "source_type": "site",
                    "settings": {"scrape_rules": {"entry_selector": 123}},
                },
                {"name": "Valid B", "url": "https://valid-b.example.com/rss.xml"},
            ]
        },
        ctx,
    )
    assert bulk["created_count"] == 2
    assert bulk["existing_count"] == 0
    assert bulk["failed_count"] == 1
    assert len(bulk["results"]) == 3
    assert bulk["results"][0]["created"] is True
    assert bulk["results"][1]["created"] is False
    assert bulk["results"][1]["source_id"] is None
    assert "invalid_scrape_rules" in (bulk["results"][1]["error"] or "")
    assert bulk["results"][2]["created"] is True

    orig_create_single = mod._create_single_source_in_db

    def _raise_typeerror_on_bad(db, **kwargs):
        if kwargs.get("raw_url") == "https://typeerror.example.com/rss.xml":
            raise TypeError("raw unexpected type error")
        return orig_create_single(db, **kwargs)

    monkeypatch.setattr(mod, "_create_single_source_in_db", _raise_typeerror_on_bad)
    bulk2 = await mod.execute_tool(
        "watchlists.sources.create_bulk",
        {
            "sources": [
                {"name": "TypeError Entry", "url": "https://typeerror.example.com/rss.xml"},
                {"name": "Valid C", "url": "https://valid-c.example.com/rss.xml"},
            ]
        },
        ctx,
    )
    assert bulk2["created_count"] == 1
    assert bulk2["failed_count"] == 1
    assert bulk2["results"][0]["error"] == "invalid_source_configuration"
    assert bulk2["results"][1]["created"] is True


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_starter_lists_tool_filters_annotates_and_isolates_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    from tldw_Server_API.app.core.Watchlists.starter_lists import (
        STARTER_LISTS_ENV_VAR,
        clear_starter_lists_cache,
    )

    def _fail_network(*_args: object, **_kwargs: object) -> None:  # pragma: no cover
        raise AssertionError("watchlists.starter_lists.list must not perform network or DNS I/O")

    monkeypatch.setattr(socket, "socket", _fail_network)
    monkeypatch.setattr(socket, "create_connection", _fail_network)
    monkeypatch.delenv(STARTER_LISTS_ENV_VAR, raising=False)
    clear_starter_lists_cache()

    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx1 = _ctx(tmp_path, "1", db_name="shared_starter.db")
    ctx2 = _ctx(tmp_path, "2", db_name="shared_starter.db")

    # Auth & validation guards
    with pytest.raises(ValueError, match="numeric user_id"):
        await mod.execute_tool("watchlists.starter_lists.list", {}, _ctx(tmp_path, user_id="bad"))
    with pytest.raises(ValueError, match="domain"):
        mod.validate_tool_arguments("watchlists.starter_lists.list", {"domain": "invalid"})
    with pytest.raises(ValueError, match="q"):
        mod.validate_tool_arguments("watchlists.starter_lists.list", {"q": "x" * 201})
    with pytest.raises(ValueError, match="watchlist_id"):
        mod.validate_tool_arguments("watchlists.starter_lists.list", {"watchlist_id": 0})
    with pytest.raises(ValueError, match="unknown arguments"):
        mod.validate_tool_arguments("watchlists.starter_lists.list", {"extra": True})

    wl_a = await mod.execute_tool("watchlists.create", {"name": "WL A"}, ctx1)
    wl_b = await mod.execute_tool("watchlists.create", {"name": "WL B"}, ctx1)

    await mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "BBC World Variant",
            "url": "HTTPS://FEEDS.BBCI.CO.UK:443/news/world/rss.xml/",
            "source_type": "rss",
            "watchlist_id": wl_a["id"],
        },
        ctx1,
    )
    await mod.execute_tool(
        "watchlists.sources.create",
        {
            "name": "Guardian Variant",
            "url": "https://www.theguardian.com/world/rss/",
            "source_type": "rss",
            "watchlist_id": wl_b["id"],
        },
        ctx1,
    )

    # Filter by domain + query + watchlist_id
    res_world = await mod.execute_tool(
        "watchlists.starter_lists.list",
        {"domain": "news", "q": "world", "watchlist_id": wl_a["id"]},
        ctx1,
    )
    assert res_world["schema_version"] == 1
    assert res_world["total"] >= 1
    world_pack = next(p for p in res_world["packs"] if p["id"] == "world-news")
    assert world_pack["subscribed_count"] == 2
    assert world_pack["in_watchlist_count"] == 1
    bbc = next(f for f in world_pack["feeds"] if "feeds.bbci.co.uk" in f["url"])
    guardian = next(f for f in world_pack["feeds"] if "theguardian.com" in f["url"])
    npr = next(f for f in world_pack["feeds"] if "feeds.npr.org" in f["url"])
    assert bbc["already_subscribed"] is True
    assert bbc["already_in_watchlist"] is True
    assert guardian["already_subscribed"] is True
    assert guardian["already_in_watchlist"] is False
    assert npr["already_subscribed"] is False
    assert npr["already_in_watchlist"] is False

    # Missing watchlist_id -> watchlist_not_found
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool("watchlists.starter_lists.list", {"watchlist_id": 999999}, ctx1)

    # Cross-user isolation: ctx2 cannot scope by ctx1's watchlist_id and sees 0 subscribed feeds
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool(
            "watchlists.starter_lists.list", {"watchlist_id": wl_a["id"]}, ctx2
        )
    res_u2 = await mod.execute_tool("watchlists.starter_lists.list", {"domain": "cti_osint"}, ctx2)
    assert [p["id"] for p in res_u2["packs"]] == ["cybersecurity-osint"]
    assert res_u2["packs"][0]["subscribed_count"] == 0
    assert res_u2["packs"][0]["in_watchlist_count"] == 0

    # Malformed override YAML -> starter_lists_unavailable
    broken = tmp_path / "broken_mcp_starter.yaml"
    broken.write_text("schema_version: [bad\n", encoding="utf-8")
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(broken))
    clear_starter_lists_cache()
    with pytest.raises(ValueError, match="starter_lists_unavailable"):
        await mod.execute_tool("watchlists.starter_lists.list", {}, ctx1)
    clear_starter_lists_cache()
