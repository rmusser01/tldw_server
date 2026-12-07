from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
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
        "watchlists.groups.list",
        "watchlists.tags.list",
    }
    expected_write = {
        "watchlists.create",
        "watchlists.update",
        "watchlists.delete",
        "watchlists.restore",
        "watchlists.groups.create",
        "watchlists.groups.update",
        "watchlists.groups.delete",
    }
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

    assert by_name["watchlists.groups.delete"]["metadata"].get("destructiveHint") is True
    assert by_name["watchlists.delete"]["metadata"].get("destructiveHint") is not True
    assert by_name["watchlists.groups.update"]["inputSchema"]["properties"]["description"] == {
        "type": "string",
        "maxLength": 5000,
    }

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
    with pytest.raises(ValueError, match="group_name_already_exists") as dup_exc:
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": child["id"], "name": "News"},
            ctx1,
        )
    assert "sqlite" not in str(dup_exc.value).lower()
    assert "UPDATE " not in str(dup_exc.value)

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
