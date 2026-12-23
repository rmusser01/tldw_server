from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tldw_Server_API.app.api.v1.endpoints.persona import (
    _persona_visual_override_payload_from_tool_result,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.persona_visuals_module import (
    PersonaVisualsModule,
)


pytestmark = pytest.mark.unit


@pytest.fixture()
def chacha_db(tmp_path: Path):
    db_path = tmp_path / "persona_visuals_mcp.sqlite"
    db = CharactersRAGDB(db_path, "persona-visuals-mcp-tests")
    yield db, db_path
    db.close_connection()


class FakeJobManager:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    def create_job(self, **kwargs: Any) -> dict[str, Any]:
        self.created.append(kwargs)
        return {"id": "job-visual-1", "status": "queued", **kwargs}


def _context(db_path: Path, persona_id: str | None = None) -> SimpleNamespace:
    metadata: dict[str, Any] = {}
    if persona_id:
        metadata["persona_scope"] = {"persona_id": persona_id}
    return SimpleNamespace(
        user_id="1",
        session_id="session-visuals",
        db_paths={"chacha": str(db_path)},
        metadata=metadata,
        persona_scope=metadata.get("persona_scope"),
    )


def _create_persona(db: CharactersRAGDB, *, user_id: str = "1", name: str = "Visual MCP Persona") -> str:
    return db.create_persona_profile({"user_id": user_id, "name": name})


def _activate_pack(db: CharactersRAGDB, persona_id: str, pack: dict) -> dict:
    """Review and activate a draft pack (790b6d1073 forbids status="active" on create)."""
    review = db.create_persona_visual_pack_review(
        pack_id=pack["id"], user_id="1", reviewer_user_id="1",
        fingerprint="a" * 64, expected_pack_version=int(pack["version"]),
    )
    return db.activate_persona_visual_pack(
        persona_id=persona_id, user_id="1", pack_id=pack["id"],
        expected_version=int(pack["version"]), reviewed_fingerprint=review["fingerprint"],
    )


def _create_active_pack(db: CharactersRAGDB, persona_id: str, *, title: str, manifest: dict) -> dict:
    pack = db.create_persona_visual_pack(persona_id=persona_id, user_id="1", title=title, manifest=manifest)
    return _activate_pack(db, persona_id, pack)


def _custom_visual_state_manifest() -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "state_catalog": {
            "tool.notes_search": {
                "label": "Searching notes",
                "kind": "tool_variant",
            },
        },
        "states": {
            "idle": {"animation_id": "idle"},
            "tool.notes_search": {"animation_id": "tool-notes-search"},
        },
        "animations": {
            "idle": {"frames": [{"asset_id": "idle-asset", "duration_ms": 100}]},
            "tool-notes-search": {
                "frames": [{"asset_id": "tool-notes-search-asset", "duration_ms": 100}]
            },
        },
    }


def test_visual_state_override_payload_helper_clamps_and_labels_tool() -> None:
    payload = _persona_visual_override_payload_from_tool_result(
        tool_name="persona_visuals.trigger_state",
        result={
            "ok": True,
            "output": {
                "type": "visual_state_override",
                "persona_id": "persona-1",
                "session_id": "session-1",
                "state": "speaking",
                "duration_ms": 999_999,
                "reason": "demo",
            },
        },
        persona_id="persona-1",
        session_id="session-1",
    )

    assert payload == {
        "type": "visual_state_override",
        "persona_id": "persona-1",
        "session_id": "session-1",
        "state": "speaking",
        "duration_ms": 30_000,
        "reason": "demo",
        "tool": "persona_visuals.trigger_state",
    }
    assert (
        _persona_visual_override_payload_from_tool_result(
            tool_name="notes.search",
            result={"ok": True, "output": {"type": "visual_state_override"}},
            persona_id="persona-1",
            session_id="session-1",
        )
        is None
    )


def test_visual_state_override_payload_helper_accepts_safe_custom_states() -> None:
    payload = _persona_visual_override_payload_from_tool_result(
        tool_name="persona_visuals.trigger_state",
        result={
            "ok": True,
            "output": {
                "type": "visual_state_override",
                "persona_id": "persona-1",
                "session_id": "session-1",
                "state": "tool.notes_search",
                "duration_ms": 1200,
                "reason": "mcp_runtime.notes.search",
            },
        },
        persona_id="persona-1",
        session_id="session-1",
    )

    assert payload == {
        "type": "visual_state_override",
        "persona_id": "persona-1",
        "session_id": "session-1",
        "state": "tool.notes_search",
        "duration_ms": 1200,
        "reason": "mcp_runtime.notes.search",
        "tool": "persona_visuals.trigger_state",
    }
    assert (
        _persona_visual_override_payload_from_tool_result(
            tool_name="persona_visuals.trigger_state",
            result={
                "ok": True,
                "output": {
                    "type": "visual_state_override",
                    "state": "file:/tmp/secret",
                },
            },
            persona_id="persona-1",
            session_id="session-1",
        )
        is None
    )


def test_persona_visuals_module_config_is_present_and_disabled() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    config_path = repo_root / "tldw_Server_API" / "Config_Files" / "mcp_modules.yaml"
    config = yaml.safe_load(config_path.read_text())
    modules = config.get("modules") if isinstance(config, dict) else []
    module = next(
        (item for item in modules if isinstance(item, dict) and item.get("id") == "persona_visuals"),
        None,
    )

    assert module is not None
    assert module["enabled"] is False
    assert (
        module["class"]
        == "tldw_Server_API.app.core.MCP_unified.modules.implementations.persona_visuals_module:PersonaVisualsModule"
    )


@pytest.mark.asyncio
async def test_capabilities_returns_active_and_draft_pack_summaries(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    active = db.create_persona_visual_pack(
        persona_id=persona_id,
        user_id="1",
        title="Active Pack",
        manifest=_custom_visual_state_manifest(),
    )
    draft = db.create_persona_visual_pack(
        persona_id=persona_id,
        user_id="1",
        title="Draft Pack",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames"},
    )
    db.create_persona_visual_asset(
        pack_id=active["id"],
        persona_id=persona_id,
        user_id="1",
        asset_role="frame",
        storage_key=f"persona_visuals/{persona_id}/{active['id']}/asset.png",
        original_filename="asset.png",
        mime_type="image/png",
        byte_size=12,
        checksum_sha256="a" * 64,
        width=64,
        height=64,
    )
    # Active pack assets are immutable, so attach the asset before activating.
    _activate_pack(db, persona_id, active)

    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))
    result = await module.execute_tool(
        "persona_visuals.capabilities",
        {},
        context=_context(db_path, persona_id),
    )

    assert result["persona_id"] == persona_id
    assert result["active_pack"]["id"] == active["id"]
    assert result["active_pack"]["assets_count"] == 1
    assert [pack["id"] for pack in result["draft_packs"]] == [draft["id"]]
    assert "thinking" in result["states"]
    assert "tool.notes_search" in result["states"]



@pytest.mark.asyncio
async def test_capabilities_pages_only_owned_live_drafts(chacha_db) -> None:
    db, path = chacha_db
    persona = _create_persona(db)
    other = _create_persona(db, user_id="2", name="Other persona")
    ids = [f"draft-{index:03}" for index in range(105)]
    with db.transaction() as conn:
        # Tied timestamps exercise the ID tie-breaker on both pages.
        conn.executemany(
            """INSERT INTO persona_visual_packs
               (id, persona_id, user_id, title, status, deleted, last_modified)
               VALUES (?, ?, ?, 'Pack', ?, ?, ?)""",
            [(key, persona, "1", "draft", False, "2025-01-01") for key in ids]
            + [(f"archived-{i}", persona, "1", "archived", False, "2025-01-02") for i in range(101)]
            + [("deleted", persona, "1", "draft", True, "2025-01-03"),
               ("other", other, "2", "draft", False, "2025-01-03")],
        )
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))
    context = _context(path, persona)
    first = await module.execute_tool("persona_visuals.capabilities", {}, context)
    assert [pack["id"] for pack in first["draft_packs"]] == ids[:100]
    assert first["next_offset"] == 100
    last = await module.execute_tool(
        "persona_visuals.capabilities", {"limit": 5, "offset": first["next_offset"]}, context
    )
    assert [pack["id"] for pack in last["draft_packs"]] == ids[100:]
    assert last["next_offset"] is None
    empty = await module.execute_tool("persona_visuals.capabilities", {"offset": 105}, context)
    assert empty["draft_packs"] == []
    assert empty["next_offset"] is None


@pytest.mark.asyncio
async def test_capabilities_counts_only_live_assets_without_loading_asset_rows(chacha_db, monkeypatch) -> None:
    db, path = chacha_db
    persona = _create_persona(db)
    active = _create_active_pack(db, persona, title="Active", manifest=_custom_visual_state_manifest())
    with db.transaction() as conn:
        conn.executemany(
            """INSERT INTO persona_visual_packs (id, persona_id, user_id, title, last_modified)
               VALUES (?, ?, '1', 'Draft', '2025-01-01')""",
            [(f"draft-{index:03}", persona) for index in range(50)],
        )
        conn.executemany(
            """INSERT INTO persona_visual_assets
               (id, pack_id, persona_id, user_id, asset_role, storage_key, mime_type, byte_size, checksum_sha256, deleted)
               VALUES (?, ?, ?, '1', 'frame', 'frame.png', 'image/png', 1, ?, ?)""",
            [(f"{pack_id}-{i}", pack_id, persona, "a" * 64, i == 501)
             for pack_id in ("draft-000", active["id"]) for i in range(502)],
        )
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))
    queries = []
    original_open = module._open_db

    def trace_open(context):
        handle = original_open(context)
        handle.get_connection().set_trace_callback(queries.append)
        return handle

    monkeypatch.setattr(module, "_open_db", trace_open)
    for limit in (1, 50):
        queries.clear()
        page = await module.execute_tool("persona_visuals.capabilities", {"limit": limit}, _context(path, persona))
        assert page["active_pack"]["assets_count"] == 501
        assert page["draft_packs"][0]["assets_count"] == 501
        assert len(page["draft_packs"]) == limit
        assert all(pack["assets_count"] == 0 for pack in page["draft_packs"][1:])
        assert "tool.notes_search" in page["states"]
        asset_reads = [stmt.lower() for stmt in queries if "persona_visual_assets" in stmt.lower()]
        assert 1 <= len(asset_reads) <= 2
        assert all("count(" in stmt for stmt in asset_reads)

    updated = await module.execute_tool(
        "persona_visuals.update_manifest",
        {"pack_id": "draft-000", "manifest": {"manifest_version": 1, "renderer_type": "sprite_frames"}},
        _context(path, persona),
    )
    assert updated["pack"]["assets_count"] == 501



@pytest.mark.parametrize("other_status", ["archived", "draft"], ids=["archived", "lookahead"])
def test_capabilities_asset_reads_are_bounded_to_the_selected_packs(chacha_db, other_status: str) -> None:
    db, _ = chacha_db
    persona = _create_persona(db)
    other = db.persona_state_store.create_persona_visual_pack(
        persona_id=persona, user_id="1", pack_id="z-other", title="Other", status=other_status,
    )
    visible = db.persona_state_store.create_persona_visual_pack(persona_id=persona, user_id="1", pack_id="a-page", title="Draft")
    conn = db.get_connection()

    def read_cost() -> int:
        callbacks = 0

        def progress() -> int:
            nonlocal callbacks
            callbacks += 1
            return 0

        conn.set_progress_handler(progress, 100)
        try:
            packs, more = db.persona_state_store.list_persona_visual_capability_packs(
                persona_id=persona, user_id="1", draft_limit=1, draft_offset=0
            )
        finally:
            conn.set_progress_handler(None, 0)
        assert [(pack["id"], pack["assets_count"]) for pack in packs] == [(visible["id"], 0)]
        assert more is (other_status == "draft")
        return callbacks

    baseline = read_cost()
    with db.transaction() as tx:
        tx.executemany(
            """INSERT INTO persona_visual_assets
               (id, pack_id, persona_id, user_id, asset_role, storage_key, mime_type, byte_size, checksum_sha256)
               VALUES (?, ?, ?, '1', 'frame', 'frame.png', 'image/png', 1, ?)""",
            [(f"other-frame-{i}", other["id"], persona, "b" * 64) for i in range(4_000)],
        )
    # Allow plan overhead but rule out walking thousands of unrelated asset rows.
    assert read_cost() <= baseline + 50


@pytest.mark.parametrize("args", [{"limit": 0}, {"limit": 501}, {"limit": True}, {"offset": -1}, {"offset": 1 << 63}])
@pytest.mark.asyncio
async def test_capabilities_rejects_invalid_paging(args) -> None:
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))
    with pytest.raises(ValueError, match="limit|offset"):
        await module.execute_tool("persona_visuals.capabilities", args, None)


@pytest.mark.asyncio
async def test_library_items_lists_reference_backed_personal_library_entries(chacha_db) -> None:
    db, db_path = chacha_db
    source_persona_id = _create_persona(db, name="Source Persona")
    source_pack = db.create_persona_visual_pack(
        persona_id=source_persona_id,
        user_id="1",
        title="Reusable Source Pack",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames"},
    )
    item = db.upsert_persona_visual_library_item(
        user_id="1",
        source_persona_id=source_persona_id,
        source_pack_id=source_pack["id"],
        title="Reusable Library Item",
        notes="Use this across personas",
        tags=["Idle", "Reusable"],
    )
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    result = await module.execute_tool(
        "persona_visuals.library_items",
        {},
        context=_context(db_path),
    )

    assert result["count"] == 1
    assert result["items"] == [
        {
            "id": item["id"],
            "title": "Reusable Library Item",
            "notes": "Use this across personas",
            "tags": ["idle", "reusable"],
            "source_persona_id": source_persona_id,
            "source_pack_id": source_pack["id"],
            "source_persona_name": "Source Persona",
            "source_pack_title": "Reusable Source Pack",
            "source_pack_version": source_pack["version"],
            "source_current_version": source_pack["version"],
            "source_available": True,
            "source_changed": False,
            "version": item["version"],
        }
    ]


@pytest.mark.asyncio
async def test_library_items_rejects_out_of_range_offset(chacha_db) -> None:
    _db, db_path = chacha_db
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    with pytest.raises(ValueError, match="offset must be between 0 and 1000000"):
        await module.execute_tool(
            "persona_visuals.library_items",
            {"offset": 1_000_001},
            context=_context(db_path),
        )


@pytest.mark.asyncio
async def test_trigger_state_requires_context_rejects_unknown_states_and_clamps_duration(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    payload = await module.execute_tool(
        "persona_visuals.trigger_state",
        {"state": "speaking", "duration_ms": 99_999, "reason": "mcp_runtime"},
        context=_context(db_path, persona_id),
    )
    assert payload["type"] == "visual_state_override"
    assert payload["persona_id"] == persona_id
    assert payload["session_id"] == "session-visuals"
    assert payload["duration_ms"] == 30_000

    minimum = await module.execute_tool(
        "persona_visuals.trigger_state",
        {"persona_id": persona_id, "state": "thinking", "duration_ms": 1},
        context=_context(db_path),
    )
    assert minimum["duration_ms"] == 100

    long_reason = "  " + ("reason detail " * 30) + "\nextra"
    long_reason_payload = await module.execute_tool(
        "persona_visuals.trigger_state",
        {"state": "speaking", "reason": long_reason},
        context=_context(db_path, persona_id),
    )
    assert long_reason_payload["reason"] == " ".join(long_reason.split())[:200]
    assert len(long_reason_payload["reason"]) == 200
    assert "\n" not in long_reason_payload["reason"]

    with pytest.raises(ValueError, match="not available in the active Persona Visual pack"):
        await module.execute_tool(
            "persona_visuals.trigger_state",
            {"state": "dancing"},
            context=_context(db_path, persona_id),
        )

    with pytest.raises(ValueError, match="Missing persona context"):
        await module.execute_tool(
            "persona_visuals.trigger_state",
            {"state": "speaking"},
            context=_context(db_path),
        )

    with pytest.raises(ValueError, match="Missing user context"):
        await module.execute_tool(
            "persona_visuals.trigger_state",
            {"persona_id": persona_id, "state": "speaking"},
            context=SimpleNamespace(
                session_id="session-visuals",
                db_paths={"chacha": str(db_path)},
                metadata={},
            ),
        )


@pytest.mark.asyncio
async def test_trigger_state_accepts_custom_state_declared_by_active_pack(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    _create_active_pack(db, persona_id, title="Active Custom Pack", manifest=_custom_visual_state_manifest())
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    payload = await module.execute_tool(
        "persona_visuals.trigger_state",
        {
            "state": "tool.notes_search",
            "duration_ms": 1200,
            "reason": "mcp_runtime.notes.search",
        },
        context=_context(db_path, persona_id),
    )

    assert payload == {
        "type": "visual_state_override",
        "persona_id": persona_id,
        "session_id": "session-visuals",
        "state": "tool.notes_search",
        "duration_ms": 1200,
        "reason": "mcp_runtime.notes.search",
    }


@pytest.mark.asyncio
async def test_trigger_state_rejects_custom_state_missing_from_active_pack(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    _create_active_pack(db, persona_id, title="Active Custom Pack", manifest=_custom_visual_state_manifest())
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    with pytest.raises(ValueError, match="not available in the active Persona Visual pack"):
        await module.execute_tool(
            "persona_visuals.trigger_state",
            {"state": "tool.other_search"},
            context=_context(db_path, persona_id),
        )


@pytest.mark.asyncio
async def test_draft_tools_mutate_drafts_without_activating(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    created = await module.execute_tool(
        "persona_visuals.create_draft_pack",
        {
            "title": "MCP Draft",
            "manifest": {"manifest_version": 1, "renderer_type": "sprite_frames"},
        },
        context=_context(db_path, persona_id),
    )

    assert created["pack"]["status"] == "draft"
    assert db.get_active_persona_visual_pack(persona_id=persona_id, user_id="1") is None

    updated = await module.execute_tool(
        "persona_visuals.update_manifest",
        {
            "pack_id": created["pack"]["id"],
            "manifest": {
                "manifest_version": 1,
                "renderer_type": "sprite_frames",
                "states": {},
                "animations": {},
            },
            "expected_version": created["pack"]["version"],
        },
        context=_context(db_path, persona_id),
    )

    assert updated["pack"]["status"] == "draft"
    assert updated["pack"]["version"] == created["pack"]["version"] + 1
    assert db.get_active_persona_visual_pack(persona_id=persona_id, user_id="1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("version_input", ["omitted", "null", "current", "future"])
@pytest.mark.parametrize("next_status", ["active", "review"])
async def test_intervening_pack_transition_invalidates_mcp_draft_edit(
    chacha_db, monkeypatch, next_status, version_input
):
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    pack = db.persona_state_store.create_persona_visual_pack(persona_id=persona_id, user_id="1", title="Draft")
    scope = {"pack_id": pack["id"], "persona_id": persona_id, "user_id": "1"}
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))
    open_db = module._open_db

    def open_with_concurrent_writer(context):
        client = open_db(context)
        read = client.get_persona_visual_pack

        def transition_after_read(**kwargs):
            current = read(**kwargs)
            monkeypatch.setattr(client, "get_persona_visual_pack", read)
            if next_status == "active":
                _activate_pack(db, persona_id, current)
            else:
                db.persona_state_store.update_persona_visual_pack_status(**scope, status="review", expected_version=current["version"])
            return current

        monkeypatch.setattr(client, "get_persona_visual_pack", transition_after_read)
        return client

    monkeypatch.setattr(module, "_open_db", open_with_concurrent_writer)
    args = {"pack_id": pack["id"], "manifest": {"states": {"changed": {}}}}
    if version_input != "omitted":
        args["expected_version"] = {"current": pack["version"], "future": pack["version"] + 1, "null": None}[version_input]
    with pytest.raises((ConflictError, InputError)):
        await module.execute_tool(
            "persona_visuals.update_manifest", args, context=_context(db_path, persona_id),
        )
    stored = db.persona_state_store.get_persona_visual_pack(**scope)
    assert (stored["manifest"], stored["version"], stored["status"]) == (
        pack["manifest"], pack["version"] + 1, next_status,
    )


@pytest.mark.asyncio
async def test_use_library_item_creates_target_draft_without_activation(chacha_db) -> None:
    db, db_path = chacha_db
    source_persona_id = _create_persona(db, name="Source Persona")
    target_persona_id = _create_persona(db, name="Target Persona")
    source_pack = db.create_persona_visual_pack(
        persona_id=source_persona_id,
        user_id="1",
        title="Reusable Source Pack",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames"},
    )
    item = db.upsert_persona_visual_library_item(
        user_id="1",
        source_persona_id=source_persona_id,
        source_pack_id=source_pack["id"],
        title="Reusable Library Item",
    )
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    result = await module.execute_tool(
        "persona_visuals.use_library_item",
        {"item_id": item["id"], "target_persona_id": target_persona_id, "title": "Target Draft"},
        context=_context(db_path),
    )

    assert result["library_item_id"] == item["id"]
    assert result["review_required"] is True
    assert result["pack"]["persona_id"] == target_persona_id
    assert result["pack"]["title"] == "Target Draft"
    assert result["pack"]["status"] == "draft"
    assert result["pack"]["parent_pack_id"] == source_pack["id"]
    assert db.get_active_persona_visual_pack(persona_id=target_persona_id, user_id="1") is None


@pytest.mark.asyncio
async def test_use_library_item_rejects_missing_target_and_unavailable_sources(chacha_db) -> None:
    db, db_path = chacha_db
    source_persona_id = _create_persona(db, name="Source Persona")
    target_persona_id = _create_persona(db, name="Target Persona")
    source_pack = db.create_persona_visual_pack(
        persona_id=source_persona_id,
        user_id="1",
        title="Reusable Source Pack",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames"},
    )
    item = db.upsert_persona_visual_library_item(
        user_id="1",
        source_persona_id=source_persona_id,
        source_pack_id=source_pack["id"],
        title="Reusable Library Item",
    )
    module = PersonaVisualsModule(ModuleConfig(name="persona_visuals"))

    with pytest.raises(ValueError, match="Missing target persona context"):
        await module.execute_tool(
            "persona_visuals.use_library_item",
            {"item_id": item["id"]},
            context=_context(db_path),
        )

    with pytest.raises(ValueError, match="target_persona_id cannot be empty"):
        await module.execute_tool(
            "persona_visuals.use_library_item",
            {"item_id": item["id"], "target_persona_id": "   "},
            context=_context(db_path, target_persona_id),
        )

    db.soft_delete_persona_visual_pack_with_assets(
        pack_id=source_pack["id"],
        persona_id=source_persona_id,
        user_id="1",
    )

    with pytest.raises(ValueError, match="Source Persona Visual pack is no longer available"):
        await module.execute_tool(
            "persona_visuals.use_library_item",
            {"item_id": item["id"], "target_persona_id": target_persona_id},
            context=_context(db_path),
        )

    with pytest.raises(ValueError, match="Persona Visual library item not found"):
        await module.execute_tool(
            "persona_visuals.use_library_item",
            {"item_id": "missing-item", "target_persona_id": target_persona_id},
            context=_context(db_path),
        )


@pytest.mark.asyncio
async def test_enqueue_generation_creates_persona_visual_job(chacha_db) -> None:
    db, db_path = chacha_db
    persona_id = _create_persona(db)
    pack = db.create_persona_visual_pack(
        persona_id=persona_id,
        user_id="1",
        title="Generation Draft",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames"},
    )
    manager = FakeJobManager()
    module = PersonaVisualsModule(
        ModuleConfig(name="persona_visuals", settings={"jobs_manager": manager})
    )

    result = await module.execute_tool(
        "persona_visuals.enqueue_generation",
        {
            "pack_id": pack["id"],
            "prompt": "Create a thoughtful thinking pose",
            "target_state": "thinking",
            "backend": "fake",
        },
        context=_context(db_path, persona_id),
    )

    assert result["job_id"] == "job-visual-1"
    assert result["status"] == "queued"
    assert result["review_required"] is True
    assert manager.created[0]["domain"] == "persona_visuals"
    assert manager.created[0]["payload"]["target_state"] == "thinking"
