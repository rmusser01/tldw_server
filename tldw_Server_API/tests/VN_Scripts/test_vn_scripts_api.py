from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, get_ident
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.vn_capabilities import router as vn_capabilities_router
from tldw_Server_API.app.api.v1.endpoints.vn_scripts import _resolve_accessible_audio_refs
from tldw_Server_API.app.api.v1.endpoints.vn_scripts import router as vn_scripts_router
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import (
    VNAssetPackCreate,
    VNAssetReviewRequest,
    VNAssetSlotCreate,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import (
    LOCAL_DEFAULT_POLICY_DEFINITION,
    STORY_DEFAULT_GENERATION_DEFINITION,
    VNPolicyProfileStore,
    VNProfileSnapshotRepository,
)
from tldw_Server_API.app.core.DB_Management.VNScripts_DB import VNScriptsRepository
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Scripts import service as script_service
from tldw_Server_API.app.core.VN_Scripts.templates import list_template_catalog

pytestmark = pytest.mark.integration


@pytest.fixture
def chacha_dbs(tmp_path) -> Iterator[dict[int, CharactersRAGDB]]:
    databases = {
        42: CharactersRAGDB(str(tmp_path / "user-42" / "ChaChaNotes.db"), client_id="vn-scripts-user-42"),
        7: CharactersRAGDB(str(tmp_path / "user-7" / "ChaChaNotes.db"), client_id="vn-scripts-user-7"),
    }
    yield databases
    for database in databases.values():
        database.close_connection()


@pytest.fixture
def current_user() -> dict[str, Any]:
    return {
        "id": 42,
        "username": "user-42",
        "role": "user",
        "roles": ["user"],
        "permissions": [],
        "is_admin": False,
    }


@pytest.fixture
def authnz_pool(tmp_path) -> Iterator[DatabasePool]:
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'authnz.db'}"))
    yield pool
    asyncio.run(pool.close())


@pytest.fixture
def scripts_app(
    chacha_dbs: dict[int, CharactersRAGDB],
    current_user: dict[str, Any],
    authnz_pool: DatabasePool,
) -> FastAPI:
    app = FastAPI()
    app.include_router(vn_capabilities_router, prefix="/api/v1/vn")
    app.include_router(vn_scripts_router, prefix="/api/v1/vn")

    async def override_user() -> User:
        return User(**current_user)

    async def override_chacha_db() -> CharactersRAGDB:
        return chacha_dbs[int(current_user["id"])]

    async def override_db_pool() -> DatabasePool:
        return authnz_pool

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db
    app.dependency_overrides[get_db_pool] = override_db_pool

    return app


@pytest.fixture
def client(scripts_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(scripts_app) as test_client:
        yield test_client


def _create_asset_pack(chacha_db: CharactersRAGDB, *, owner_user_id: int = 42) -> tuple[int, str]:
    character_id = chacha_db.add_character_card(
        {
            "name": "Mira",
            "description": "A careful archivist.",
            "personality": "Patient and exacting.",
            "scenario": "Cataloging an orbital library.",
        }
    )
    service = VNAssetPackService(chacha_db, owner_user_id=owner_user_id)
    pack = service.create_pack(VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id))
    slot = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type="background",
            slot_key="background.archive.default",
            variant_count=1,
        ),
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item = repo.create_item(
        pack_id=pack.id,
        slot_id=slot.id,
        variant_index=0,
        generated_file_id=1001,
        mime_type="image/png",
    )
    service.review_item(item["id"], VNAssetReviewRequest(review_status="approved"))
    return pack.id, slot.slot_key


def _program(asset_pack_id: int, *, slot_key: str | None = None) -> dict:
    body = [{"op": "narrate", "text": "The archive door hums."}, {"op": "end"}]
    if slot_key is not None:
        body.insert(0, {"op": "set_background", "slot_key": slot_key})
    return {
        "schema_version": "vn_script_program.v1",
        "title": "Archive Door",
        "primary_asset_pack_id": asset_pack_id,
        "entry_label": "start",
        "variables": {},
        "generation_defaults": {"profile_id": "story_default", "persist_model_outputs": True},
        "labels": {"start": body},
    }


def _create_script(client: TestClient, *, asset_pack_id: int) -> int:
    response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "description": "A short route.",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "local_default",
            "generation_profile_id": "story_default",
            "content_rating": "general",
        },
    )
    assert response.status_code == 201
    return int(response.json()["id"])


def _contains_key(value: Any, key: str) -> bool:
    """Return true when a nested dict or list contains the requested dictionary key."""
    if isinstance(value, dict):
        return key in value or any(_contains_key(child, key) for child in value.values())
    if isinstance(value, list):
        return any(_contains_key(child, key) for child in value)
    return False


def test_template_catalog_lists_preview_safe_starter_templates(client: TestClient) -> None:
    response = client.get("/api/v1/vn/vn-scripts/templates")

    assert response.status_code == 200
    payload = response.json()
    template_ids = {item["id"] for item in payload["items"]}
    assert template_ids == {
        "linear_scene",
        "authored_choices",
        "generated_choice_set",
        "scene_update",
        "confirm_gated_generation",
    }
    for item in payload["items"]:
        assert set(item) == {
            "id",
            "label",
            "description",
            "category",
            "recommended_content_rating",
            "required_capabilities",
            "preview",
            "default_title",
            "default_description",
        }
        assert "draft" not in item
        assert "raw_prompt" not in item
        assert "policy_profile_id" not in item
        assert "generation_profile_id" not in item
        assert "generation_profiles" not in item


def test_template_catalog_returns_isolated_preview_payloads() -> None:
    first_catalog = list_template_catalog()
    first_catalog[0]["preview"]["flow"].append("mutated")

    second_catalog = list_template_catalog()

    assert "mutated" not in second_catalog[0]["preview"]["flow"]


def test_authoring_catalog_returns_preview_safe_metadata(client: TestClient) -> None:
    response = client.get("/api/v1/vn/vn-scripts/vn-authoring-catalog")

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "vn_script_authoring_catalog.v1"
    assert "script_authoring_catalog" in payload["capability_tokens"]
    assert {operation["op"] for operation in payload["operations"]} >= {"narrate", "generate", "choice"}
    assert {snippet["id"] for snippet in payload["snippets"]} >= {"narration", "generated_choice_set"}
    assert _contains_key(payload, "api_key") is False
    assert _contains_key(payload, "provider") is False
    assert _contains_key(payload, "model") is False
    assert _contains_key(payload, "raw_prompt") is False


def test_snippet_preview_supports_stored_and_supplied_draft(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )
    stored_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "op_index": 0, "mode": "after"},
            "parameters": {"text": "Stored draft line."},
        },
    )
    supplied_draft = _program(asset_pack_id)
    supplied_draft["labels"]["start"][0]["text"] = "Supplied opening."
    supplied_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "op_index": 0, "mode": "after"},
            "parameters": {"text": "Supplied draft line."},
            "draft": supplied_draft,
            "draft_revision": 1,
        },
    )

    assert stored_response.status_code == 200
    stored_payload = stored_response.json()
    assert stored_payload["base_revision"] == 1
    assert stored_payload["draft"]["labels"]["start"][1] == {"op": "narrate", "text": "Stored draft line."}
    assert stored_payload["diagnostics"]["valid"] is True
    assert stored_payload["patch_summary"]["inserted_ops"] == 1
    assert supplied_response.status_code == 200
    supplied_payload = supplied_response.json()
    assert supplied_payload["base_revision"] == 1
    assert supplied_payload["draft"]["labels"]["start"][0]["text"] == "Supplied opening."
    assert supplied_payload["draft"]["labels"]["start"][1] == {"op": "narrate", "text": "Supplied draft line."}


def test_snippet_preview_is_non_mutating(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )
    before = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {"text": "Preview only."},
        },
    )
    after = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()

    assert response.status_code == 200
    assert after["revision"] == before["revision"]
    assert after["draft"] == before["draft"]
    assert after["diagnostics"] == before["diagnostics"]


def test_snippet_apply_requires_revision_persists_patch_and_returns_diagnostics(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )

    missing_revision_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-apply",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {"text": "Missing revision."},
        },
    )
    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-apply",
        json={
            "if_revision": 1,
            "snippet_id": "narration",
            "anchor": {"label": "start", "op_index": 0, "mode": "after"},
            "parameters": {"text": "Applied line."},
        },
    )
    stored = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()

    assert missing_revision_response.status_code == 422
    assert response.status_code == 200
    payload = response.json()
    assert payload["revision"] == 2
    assert payload["draft"]["labels"]["start"][1] == {"op": "narrate", "text": "Applied line."}
    assert payload["diagnostics"]["valid"] is True
    assert payload["patch_summary"]["inserted_ops"] == 1
    assert stored["revision"] == 2
    assert stored["draft"] == payload["draft"]
    assert stored["diagnostics"] == payload["diagnostics"]


def test_snippet_preview_unknown_snippet_returns_not_found(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "missing_snippet",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {},
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"]["details"]["reason"] == "snippet_not_found"


def test_snippet_preview_parameter_errors_return_field_path(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )
    too_deep: dict[str, Any] = {}
    cursor = too_deep
    for depth in range(10):
        cursor[f"level_{depth}"] = {}
        cursor = cursor[f"level_{depth}"]
    cases = [
        {"text": "Line.", "unexpected": True},
        {"text": "x" * 9000},
        too_deep,
    ]

    for parameters in cases:
        response = client.post(
            f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
            json={
                "snippet_id": "narration",
                "anchor": {"label": "start", "mode": "append"},
                "parameters": parameters,
            },
        )
        assert response.status_code == 400
        details = response.json()["detail"]["details"]
        assert details["reason"] == "snippet_parameter_invalid"
        assert details["field_path"].startswith("$.parameters")


def test_snippet_preview_anchor_errors_return_anchor_details(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )
    cases = [
        ({"label": "missing", "mode": "append"}, "snippet_anchor_not_found"),
    ]

    for anchor, expected_reason in cases:
        response = client.post(
            f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
            json={
                "snippet_id": "narration",
                "anchor": anchor,
                "parameters": {"text": "Line."},
            },
        )
        assert response.status_code == 400
        details = response.json()["detail"]["details"]
        assert details["reason"] == expected_reason
        assert details["anchor"] == anchor


def test_snippet_preview_schema_rejects_invalid_anchor_shape(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )

    invalid_mode = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "beside"},
            "parameters": {"text": "Line."},
        },
    )
    missing_index = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "before"},
            "parameters": {"text": "Line."},
        },
    )

    assert invalid_mode.status_code == 422
    assert missing_index.status_code == 422


def test_snippet_preview_schema_requires_revision_for_supplied_draft(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview",
        json={
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {"text": "Line."},
            "draft": _program(asset_pack_id),
        },
    )

    assert response.status_code == 422


def test_snippet_apply_stale_revision_returns_current_revision(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-apply",
        json={
            "if_revision": 0,
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {"text": "Stale line."},
        },
    )

    assert response.status_code == 409
    details = response.json()["detail"]["details"]
    assert details["reason"] == "draft_revision_conflict"
    assert details["current_revision"] == 1


def test_snippet_apply_stale_revision_conflicts_before_anchor_validation(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    revision_one_draft = _program(asset_pack_id)
    revision_two_draft = {
        **_program(asset_pack_id),
        "entry_label": "renamed",
        "labels": {"renamed": [{"op": "narrate", "text": "Renamed opening."}, {"op": "end"}]},
    }
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": revision_one_draft},
    )
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 1, "draft": revision_two_draft},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-apply",
        json={
            "if_revision": 1,
            "snippet_id": "narration",
            "anchor": {"label": "start", "mode": "append"},
            "parameters": {"text": "Line for stale draft."},
        },
    )

    assert response.status_code == 409
    details = response.json()["detail"]["details"]
    assert details["reason"] == "draft_revision_conflict"
    assert details["current_revision"] == 2


@pytest.fixture
def script_selects(chacha_dbs: dict[int, CharactersRAGDB], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Trace VN reads on each thread-local connection acquired for this test database."""
    statements: list[str] = []
    db = chacha_dbs[42]
    get_connection = db.get_connection

    def record(sql: str) -> None:
        normalized = " ".join(sql.lower().split())
        if normalized.startswith("select ") and ("vn_scripts" in normalized or "vn_script_drafts" in normalized):
            statements.append(normalized)

    def traced_connection() -> Any:
        connection = get_connection()
        connection.set_trace_callback(record)
        return connection

    monkeypatch.setattr(db, "get_connection", traced_connection)
    return statements


def test_metadata_page_uses_two_reads_without_draft_data(
    client: TestClient, chacha_dbs: dict[int, CharactersRAGDB], script_selects: list[str]
) -> None:
    db = chacha_dbs[42]
    repo = VNScriptsRepository.initialized(db)
    fields = {
        "primary_asset_pack_id": 7,
        "policy_profile_id": "local_default",
        "generation_profile_id": "story_default",
        "generation_profiles": {"voice": "alternate"},
        "initial_draft": {"note": "stored program"},
        "initial_diagnostics": {"valid": False, "errors": [{"code": "stored"}], "warnings": []},
    }
    ids = [repo.create_script(owner_user_id=42, title=f"Script {n}", **fields)["id"] for n in range(100)]
    repo.create_script(owner_user_id=7, title="Other owner", **fields)
    deleted = repo.create_script(owner_user_id=42, title="Deleted", **fields)
    repo.soft_delete_script(deleted["id"], owner_user_id=42)
    with db.transaction() as conn:
        conn.execute("UPDATE vn_scripts SET updated_at = '2025-01-01'")
        conn.execute("UPDATE vn_scripts SET updated_at = '2025-02-01' WHERE id = ?", (ids[0],))
    ordered = [ids[0], *reversed(ids[1:])]
    for limit, offset in ((100, 0), (1, 0), (3, 98), (3, 100)):
        script_selects.clear()
        response = client.get("/api/v1/vn/vn-scripts/scripts", params={"limit": limit, "offset": offset})
        assert response.status_code == 200
        page = response.json()
        assert len(script_selects) == 2, script_selects
        assert all("vn_script_drafts" not in query for query in script_selects)
        assert [item["id"] for item in page["items"]] == ordered[offset : offset + limit]
        next_offset = offset + limit if offset + limit < 100 else None
        assert (page["total"], page["next_offset"], page["has_more"]) == (100, next_offset, next_offset is not None)
        if page["items"] and offset == 0:
            assert page["items"][0] == {
                "id": ids[0],
                "title": "Script 0",
                "description": None,
                "status": "draft",
                "primary_asset_pack_id": 7,
                "policy_profile_id": "local_default",
                "generation_profile_id": "story_default",
                "generation_profiles": {"default": "story_default", "voice": "alternate"},
                "content_rating": "general",
            }

    detailed, total = repo.list_scripts(owner_user_id=42, limit=1)
    assert total == 100
    assert detailed[0]["draft"] == repo.get_draft(ids[0], owner_user_id=42)
    assert detailed[0]["draft"]["draft"] == fields["initial_draft"]
    assert detailed[0]["draft"]["diagnostics"] == fields["initial_diagnostics"]
    assert detailed[0]["draft"]["revision"] == 1


def test_stored_graph_reads_one_authoritative_script_and_draft(
    client: TestClient, chacha_dbs: dict[int, CharactersRAGDB], script_selects: list[str]
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    url = f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft"
    saved = client.put(url, json={"if_revision": 0, "draft": _program(asset_pack_id)})
    assert saved.status_code == 200
    script_selects.clear()
    response = client.get(f"{url}/graph")
    assert response.status_code == 200
    assert response.json()["base_revision"] == saved.json()["revision"]
    assert len(script_selects) == 1, script_selects
    assert "vn_scripts" in script_selects[0] and "vn_script_drafts" in script_selects[0]


def test_stored_graph_reuses_revision_while_audio_lookup_is_suspended(
    client: TestClient, chacha_dbs: dict[int, CharactersRAGDB], monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.api.v1.endpoints.vn_scripts import _generated_files_repo

    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    url = f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft"
    pause = Event()
    started = Event()
    release = Event()

    class AudioFiles:
        async def get_files_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
            if ids == [11] and pause.is_set():
                started.set()
                if not await asyncio.to_thread(release.wait, 10):
                    pytest.fail("Graph audio lookup never resumed")
            return [{"id": file_id, "user_id": 42, "mime_type": "audio/mpeg"} for file_id in ids]

    def program(label: str, file_id: int) -> dict[str, Any]:
        return {
            **_program(asset_pack_id),
            "entry_label": label,
            "labels": {label: [{"op": "play_bgm", "media_ref": label}, {"op": "end"}]},
            "media_refs": {label: {"generated_file_id": file_id, "mime_type": "audio/mpeg"}},
        }

    monkeypatch.setitem(client.app.dependency_overrides, _generated_files_repo, AudioFiles)
    first = client.put(url, json={"if_revision": 0, "draft": program("first", 11)})
    assert first.json()["diagnostics"]["valid"] is True
    original = client.get(f"{url}/graph").json()
    pause.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.get, f"{url}/graph")
        try:
            assert started.wait(10), "Graph did not reach its audio lookup"
            edited = client.put(url, json={"if_revision": 1, "draft": program("second", 22)})
            assert edited.status_code == 200
            assert edited.json()["revision"] == 2
        finally:
            release.set()
        observed = pending.result(timeout=10)
    assert observed.status_code == 200
    assert observed.json() == original
    assert (
        original["base_revision"],
        original["outline"]["entry_label"],
        original["validation_diagnostics"]["valid"],
    ) == (1, "first", True)
    latest = client.get(f"{url}/graph").json()
    assert (latest["base_revision"], latest["outline"]["entry_label"], latest["validation_diagnostics"]["valid"]) == (
        2,
        "second",
        True,
    )
    assert client.get(url).json() == edited.json()


def test_stored_graph_requires_an_owned_draft(client: TestClient, chacha_dbs: dict[int, CharactersRAGDB]) -> None:
    db = chacha_dbs[42]
    asset_pack_id, _ = _create_asset_pack(db)
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    url = f"/api/v1/vn/vn-scripts/scripts/{script_id}"
    with db.transaction() as conn:
        conn.execute("UPDATE vn_script_drafts SET owner_user_id = 7 WHERE script_id = ?", (script_id,))
    assert client.get(url).status_code == 200
    assert client.get(f"{url}/draft").status_code == 404
    assert client.get(f"{url}/draft/graph").status_code == 404


def test_draft_graph_endpoint_returns_stored_graph(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )

    response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph")

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "vn_script_authoring_graph.v1"
    assert payload["graph_semantics_version"] == "vn_script_authoring_graph_edges.v1"
    assert payload["source"] == "stored_draft"
    assert payload["script_id"] == script_id
    assert payload["base_revision"] == 1
    assert payload["version_id"] is None
    assert payload["outline"]["entry_label"] == "start"
    assert payload["outline"]["labels"]
    assert payload["graph"]["nodes"][0]["id"] == "label:start"
    assert payload["validation_context_source"] == "current_draft_context"


def test_graph_preview_accepts_supplied_draft_without_persisting(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    stored = _program(asset_pack_id)
    supplied = _program(asset_pack_id)
    supplied["labels"]["start"][0]["text"] = "Unsaved opening."
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": stored},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": supplied, "draft_revision": 1},
    )
    draft_after = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "supplied_draft"
    assert payload["base_revision"] == 1
    assert payload["outline"]["labels"][0]["summary"] == "2 operations."
    assert draft_after["revision"] == 1
    assert draft_after["draft"] == stored


def test_graph_endpoints_use_resolved_authnz_profile_context(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    authnz_pool: DatabasePool,
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    async def seed_profiles() -> None:
        store = VNPolicyProfileStore(authnz_pool)
        await store.initialize()
        await store.create_policy_profile(
            profile_id="custom_local",
            display_name="Custom Local",
            description=None,
            definition=LOCAL_DEFAULT_POLICY_DEFINITION,
            created_by_user_id=42,
        )
        await store.create_generation_profile(
            profile_id="custom_story",
            display_name="Custom Story",
            description=None,
            definition=STORY_DEFAULT_GENERATION_DEFINITION,
            created_by_user_id=42,
        )

    asyncio.run(seed_profiles())
    create_response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "custom_local",
            "generation_profile_id": "custom_story",
            "content_rating": "general",
        },
    )
    script_id = int(create_response.json()["id"])
    draft = _program(asset_pack_id)
    draft["generation_defaults"]["profile_id"] = "custom_story"
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": draft},
    )

    stored_graph_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph")
    preview_graph_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": draft, "draft_revision": 1},
    )

    assert create_response.status_code == 201
    assert stored_graph_response.status_code == 200
    assert stored_graph_response.json()["validation_diagnostics"]["valid"] is True
    assert preview_graph_response.status_code == 200
    assert preview_graph_response.json()["validation_diagnostics"]["valid"] is True


def test_version_graph_endpoint_returns_published_version_graph(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, slot_key = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id, slot_key=slot_key)},
    )
    publish_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "v1",
            "idempotency_key": "publish-graph-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )
    version_id = publish_response.json()["version_id"]

    response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}/graph")

    assert publish_response.status_code == 201
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "published_version"
    assert payload["script_id"] == script_id
    assert payload["version_id"] == version_id
    assert payload["base_revision"] is None
    assert payload["validation_context_source"] == "published_version_snapshot"
    assert payload["validation_diagnostics"]["valid"] is True


def test_draft_playtest_endpoint_returns_runtime_readiness(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    draft = _program(asset_pack_id)
    draft["labels"] = {
        "start": [
            {
                "op": "choice",
                "id": "door",
                "choices": [{"id": "open", "text": "Open", "target": "open"}],
            }
        ],
        "open": [{"op": "end"}],
    }
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": draft},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/playtest",
        json={"max_steps": 50, "max_paths": 10},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "vn_script_playtest.v1"
    assert payload["source"] == "stored_draft"
    assert payload["runtime_ready"] is True
    assert payload["summary"]["choice_boundary_count"] == 1
    assert payload["summary"]["ending_count"] == 1


def test_draft_playtest_accepts_supplied_draft_without_persisting(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    stored = _program(asset_pack_id)
    supplied = _program(asset_pack_id)
    supplied["labels"]["start"] = [
        {
            "op": "generate",
            "id": "intro",
            "prompt": "Write an intro.",
            "output_schema": "narrative_dialogue",
        }
    ]
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": stored},
    )

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/playtest",
        json={"draft": supplied, "draft_revision": 1},
    )
    draft_after = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "supplied_draft"
    assert payload["summary"]["generation_boundary_count"] == 1
    assert draft_after["draft"] == stored


def test_version_playtest_endpoint_uses_published_snapshot(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, slot_key = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    draft = _program(asset_pack_id, slot_key=slot_key)
    draft["labels"] = {
        "start": [{"op": "jump", "target": "middle"}],
        "middle": [{"op": "jump", "target": "ending"}],
        "ending": draft["labels"]["start"],
    }
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": draft},
    )
    draft_response = client.post(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/playtest", json={})
    publish_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "v1",
            "idempotency_key": "publish-playtest-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )
    version_id = publish_response.json()["version_id"]

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}/playtest",
        json={},
    )

    assert publish_response.status_code == 201
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "published_version"
    assert payload["version_id"] == version_id
    assert payload["validation_context_source"] == "published_version_snapshot"
    assert payload["runtime_ready"] is True
    assert draft_response.status_code == 200
    for report in (draft_response.json(), payload):
        assert report["visited_labels"] == ["ending", "middle", "start"]
        assert report["unvisited_labels"] == []
        assert report["summary"]["visited_label_count"] == 3
        assert report["summary"]["unvisited_label_count"] == 0
        assert report["summary"]["execution_segments"] == 1


def test_graph_preview_malformed_supplied_draft_shape_returns_vn_error(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": ["not", "a", "mapping"]},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "supplied_draft_invalid_shape"


def test_graph_preview_oversized_supplied_draft_returns_vn_error(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    oversized = {"schema_version": "vn_script_program.v1", "blob": "x" * 1_048_576}

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": oversized},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["details"]["reason"] == "supplied_draft_too_large"


def test_graph_problems_return_success_with_diagnostics(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    supplied = _program(asset_pack_id)
    supplied["labels"]["start"][1] = {"op": "jump", "target": "missing"}

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": supplied},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["diagnostics"]["errors"][0]["code"] == "graph_target_missing"
    assert payload["graph"]["edges"][0]["missing_target"] is True
    assert payload["validation_diagnostics"]["valid"] is False


def test_graph_response_does_not_leak_full_op_payloads_or_provider_secrets(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    supplied = _program(asset_pack_id)
    supplied["labels"]["start"] = [
        {
            "op": "generate",
            "prompt": "secret prompt text",
            "raw_prompt": "raw secret prompt",
            "provider": "secret-provider",
            "model": "secret-model",
            "api_key": "sk-secret",
            "provider_config": {"base_url": "https://secret.example"},
            "output_schema": "choice_set",
            "on_generated_choice": "after_generation",
        }
    ]
    supplied["labels"]["after_generation"] = [{"op": "end"}]

    response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph-preview",
        json={"draft": supplied},
    )

    assert response.status_code == 200
    payload = response.json()
    operation_nodes = [node for node in payload["graph"]["nodes"] if node["type"] == "operation"]
    assert operation_nodes
    assert all("prompt" not in node for node in operation_nodes)
    assert all("provider_config" not in node for node in operation_nodes)
    serialized = response.text
    for leaked_value in (
        "secret prompt text",
        "raw secret prompt",
        "secret-provider",
        "secret-model",
        "sk-secret",
        "https://secret.example",
    ):
        assert leaked_value not in serialized


def test_vn_capabilities_include_script_authoring_catalog_when_scripts_routes_registered(
    client: TestClient,
) -> None:
    response = client.get("/api/v1/vn/vn-capabilities")

    assert response.status_code == 200
    assert response.json()["features"]["script_authoring_catalog"] is True


def test_create_script_from_template_stores_valid_draft(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    response = client.post(
        "/api/v1/vn/vn-scripts/templates/linear_scene/scripts",
        json={
            "title": "Template Route",
            "primary_asset_pack_id": asset_pack_id,
            "content_rating": "general",
        },
    )

    assert response.status_code == 201
    script = response.json()["script"]
    draft_response = response.json()["draft"]
    script_id = script["id"]
    stored_draft = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft").json()
    assert script["title"] == "Template Route"
    assert draft_response["revision"] == 1
    assert draft_response["diagnostics"]["valid"] is True
    assert stored_draft["revision"] == 1
    assert stored_draft["diagnostics"]["valid"] is True
    assert stored_draft["draft"]["primary_asset_pack_id"] == asset_pack_id
    assert _contains_key(stored_draft["draft"], "provider") is False
    assert _contains_key(stored_draft["draft"], "model") is False
    assert _contains_key(stored_draft["draft"], "policy_profile_id") is False


def test_create_script_from_unknown_template_returns_not_found(client: TestClient) -> None:
    response = client.post(
        "/api/v1/vn/vn-scripts/templates/missing-template/scripts",
        json={
            "title": "Template Route",
            "primary_asset_pack_id": 1,
            "content_rating": "general",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"]["details"]["reason"] == "template_not_found"


def test_create_script_from_template_rejects_unknown_profiles(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    response = client.post(
        "/api/v1/vn/vn-scripts/templates/linear_scene/scripts",
        json={
            "title": "Template Route",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "missing_policy",
            "generation_profile_id": "story_default",
            "content_rating": "general",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "policy_profile_not_found"


def test_create_script_from_template_does_not_persist_script_when_validation_fails(client: TestClient) -> None:
    response = client.post(
        "/api/v1/vn/vn-scripts/templates/linear_scene/scripts",
        json={
            "title": "Invalid Template Route",
            "primary_asset_pack_id": 999_999,
            "content_rating": "general",
        },
    )
    scripts_response = client.get("/api/v1/vn/vn-scripts/scripts")

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "pack_not_found"
    assert scripts_response.status_code == 200
    assert scripts_response.json()["total"] == 0
    assert scripts_response.json()["items"] == []


def test_generated_choice_template_validates_and_publishes(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    create_response = client.post(
        "/api/v1/vn/vn-scripts/templates/generated_choice_set/scripts",
        json={
            "title": "Generated Choice Route",
            "primary_asset_pack_id": asset_pack_id,
            "content_rating": "general",
        },
    )
    script_id = create_response.json()["script"]["id"]

    diagnostics_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/diagnostics")
    publish_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "template-v1",
            "idempotency_key": "generated-choice-template-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )

    assert create_response.status_code == 201
    assert diagnostics_response.status_code == 200
    assert diagnostics_response.json()["diagnostics"]["valid"] is True
    assert publish_response.status_code == 201
    assert publish_response.json()["validation"]["valid"] is True


def test_create_rejects_unknown_profiles(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "missing_policy",
            "generation_profile_id": "story_default",
            "content_rating": "general",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "policy_profile_not_found"


def test_create_accepts_admin_created_profile_rows(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    authnz_pool: DatabasePool,
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    async def seed_profiles() -> None:
        store = VNPolicyProfileStore(authnz_pool)
        await store.initialize()
        await store.create_policy_profile(
            profile_id="custom_local",
            display_name="Custom Local",
            description=None,
            definition=LOCAL_DEFAULT_POLICY_DEFINITION,
            created_by_user_id=42,
        )
        await store.create_generation_profile(
            profile_id="custom_story",
            display_name="Custom Story",
            description=None,
            definition=STORY_DEFAULT_GENERATION_DEFINITION,
            created_by_user_id=42,
        )

    asyncio.run(seed_profiles())

    response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "custom_local",
            "generation_profile_id": "custom_story",
            "content_rating": "general",
        },
    )

    assert response.status_code == 201
    assert response.json()["policy_profile_id"] == "custom_local"
    assert response.json()["generation_profile_id"] == "custom_story"


@pytest.mark.parametrize("named_count", [15, 16, 17])
@pytest.mark.parametrize("explicit_default", [False, True])
def test_generation_profile_alias_boundaries(client, chacha_dbs, named_count, explicit_default):
    pack_id, _ = _create_asset_pack(chacha_dbs[42])
    scripts_url = "/api/v1/vn/vn-scripts/scripts"
    script_id = _create_script(client, asset_pack_id=pack_id)
    original = client.get(f"{scripts_url}/{script_id}").json()
    aliases = {f"alias_{n}": "story_default" for n in range(named_count)}
    canonical_map = {"default": "story_default", **aliases}
    request_map = canonical_map if explicit_default else aliases
    fields = {"title": "Profile boundary", "generation_profiles": request_map}
    payload = {**fields, "primary_asset_pack_id": pack_id}
    create = client.post(scripts_url, json=payload)
    patch = client.patch(f"{scripts_url}/{script_id}", json=fields)
    template = client.post("/api/v1/vn/vn-scripts/templates/linear_scene/scripts", json=payload)

    if named_count > 16 or explicit_default:
        reason = "generation_profile_map_too_large" if named_count > 16 else "generation_profile_default_reserved"
        for response in (create, patch, template):
            assert (response.status_code, response.json()["detail"]["details"]["reason"]) == (400, reason)
        assert client.get(scripts_url).json()["items"] == [original]
        assert client.get(f"{scripts_url}/{script_id}").json() == original
        assert chacha_dbs[42].execute_query("SELECT COUNT(*) FROM vn_script_drafts").fetchone()[0] == 1
        return

    assert (create.status_code, patch.status_code, template.status_code) == (201, 200, 201)
    expected_scripts = [create.json(), patch.json(), template.json()["script"]]
    for script in expected_scripts:
        assert script["generation_profiles"] == canonical_map
        assert client.get(f"{scripts_url}/{script['id']}").json()["generation_profiles"] == canonical_map
    listed = client.get(scripts_url).json()
    assert listed["total"] == 3
    assert [item["generation_profiles"] for item in listed["items"]] == [canonical_map] * 3


def test_read_legacy_script_with_sixteen_distinct_aliases(client, chacha_dbs):
    from json import dumps

    db = chacha_dbs[42]
    pack_id, _ = _create_asset_pack(db)
    script_id = _create_script(client, asset_pack_id=pack_id)
    stored = {"default": "story_default", **{f"alias_{n}": f"old_profile_{n}" for n in range(16)}}
    with db.transaction() as conn:
        conn.execute("UPDATE vn_scripts SET generation_profile_ids_json = ? WHERE id = ?", (dumps(stored), script_id))
    url = "/api/v1/vn/vn-scripts/scripts"
    assert client.get(f"{url}/{script_id}").json()["generation_profiles"] == stored
    assert client.get(url).json()["items"][0]["generation_profiles"] == stored


@pytest.fixture
def generation_profile_reads(authnz_pool, monkeypatch) -> list[str]:
    store = VNPolicyProfileStore(authnz_pool)

    async def seed():
        await store.initialize()
        for profile_id in ("alternate", "disabled"):
            await store.create_generation_profile(
                profile_id=profile_id,
                display_name=profile_id,
                definition=STORY_DEFAULT_GENERATION_DEFINITION,
            )
        await store.disable_generation_profile("disabled")

    asyncio.run(seed())
    reads = []
    get_profile = VNPolicyProfileStore.get_generation_profile

    async def record_read(self, profile_id, *, include_disabled=False):
        # Definition bootstrap checks also see disabled records. Authoring only reads enabled ones.
        if not include_disabled:
            reads.append(profile_id)
        return await get_profile(self, profile_id, include_disabled=include_disabled)

    monkeypatch.setattr(VNPolicyProfileStore, "get_generation_profile", record_read)
    return reads


def test_authoring_reads_each_distinct_generation_profile_once(client, chacha_dbs, generation_profile_reads):
    reads = generation_profile_reads
    pack_id, _ = _create_asset_pack(chacha_dbs[42])
    url = "/api/v1/vn/vn-scripts/scripts"
    aliases = {f"alias_{n}": "story_default" for n in range(16)}
    payload = {"title": "Repeated profiles", "primary_asset_pack_id": pack_id, "generation_profiles": aliases}
    created = client.post(url, json=payload)
    assert reads == ["story_default"]
    assert created.status_code == 201
    assert created.json()["generation_profiles"] == {"default": "story_default", **aliases}

    reads.clear()
    template = client.post("/api/v1/vn/vn-scripts/templates/linear_scene/scripts", json=payload)
    assert template.status_code == 201
    assert reads == ["story_default"]

    reads.clear()
    target = f"{url}/{created.json()['id']}"
    mixed = {"one": "alternate", "two": "story_default", "three": "alternate"}
    patched = client.patch(target, json={"generation_profile_id": "story_default", "generation_profile_ids": mixed})
    assert patched.json()["generation_profiles"] == {"default": "story_default", **mixed}
    assert reads == ["story_default", "alternate"]

    reads.clear()
    assert client.get(f"{target}/draft/graph").status_code == 200
    assert sorted(reads) == ["alternate", "story_default"]

    reads.clear()
    assert (
        client.patch(target, json={"generation_profiles": {"one": "alternate", "two": "alternate"}}).status_code == 200
    )
    assert reads == ["alternate"]


@pytest.mark.parametrize(
    ("bad_map", "reason", "expected_reads"),
    [
        ({"one": "disabled", "unused": "alternate"}, "generation_profile_not_found", ["disabled"]),
        ({"one": "missing", "unused": "alternate"}, "generation_profile_not_found", ["missing"]),
        ({"first": "alternate", "Bad key": "missing"}, "generation_profile_key_invalid", []),
        ({"one": ""}, "generation_profile_id_invalid", []),
        ({"one": "p" * 81}, "generation_profile_id_invalid", []),
        ({"default": "alternate"}, "generation_profile_default_reserved", []),
    ],
)
def test_invalid_profile_map_reads_only_needed_ids_and_keeps_data(
    client,
    chacha_dbs,
    generation_profile_reads,
    bad_map,
    reason,
    expected_reads,
):
    reads = generation_profile_reads
    pack_id, _ = _create_asset_pack(chacha_dbs[42])
    url = "/api/v1/vn/vn-scripts/scripts"
    script_id = _create_script(client, asset_pack_id=pack_id)
    before = client.get(f"{url}/{script_id}").json()
    fields = {"title": "Rejected", "generation_profiles": bad_map}
    reads.clear()
    create = client.post(url, json={**fields, "primary_asset_pack_id": pack_id})
    assert (create.status_code, create.json()["detail"]["details"]["reason"]) == (400, reason)
    assert reads == (["story_default", *expected_reads] if expected_reads else [])
    reads.clear()
    patch = client.patch(f"{url}/{script_id}", json=fields)
    assert (patch.status_code, patch.json()["detail"]["details"]["reason"]) == (400, reason)
    assert reads == expected_reads
    assert client.get(url).json()["items"] == [before]


@pytest.mark.parametrize("malformed", [["story_default"], {"alias": 42}])
def test_malformed_profile_map_types_fail_request_validation(client, chacha_dbs, generation_profile_reads, malformed):
    pack_id, _ = _create_asset_pack(chacha_dbs[42])
    url = "/api/v1/vn/vn-scripts/scripts"
    response = client.post(
        url, json={"title": "Invalid map", "primary_asset_pack_id": pack_id, "generation_profiles": malformed}
    )
    assert response.status_code == 422
    assert generation_profile_reads == []
    assert client.get(url).json()["total"] == 0


def test_script_api_round_trips_authored_generation_profile_map(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    authnz_pool: DatabasePool,
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    async def seed_profiles() -> None:
        store = VNPolicyProfileStore(authnz_pool)
        await store.initialize()
        await store.create_generation_profile(
            profile_id="choice_profile",
            display_name="Choice Writer",
            description=None,
            definition=STORY_DEFAULT_GENERATION_DEFINITION | {"supported_output_schemas": ["choice_set"]},
            created_by_user_id=42,
        )
        await store.create_generation_profile(
            profile_id="scene_profile",
            display_name="Scene Director",
            description=None,
            definition=STORY_DEFAULT_GENERATION_DEFINITION | {"supported_output_schemas": ["scene_update"]},
            created_by_user_id=42,
        )

    asyncio.run(seed_profiles())

    create_response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "description": "A short route.",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "local_default",
            "generation_profile_id": "story_default",
            "generation_profiles": {"choice_writer": "choice_profile"},
            "content_rating": "general",
        },
    )
    script_id = int(create_response.json()["id"])
    patch_response = client.patch(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}",
        json={"generation_profiles": {"choice_writer": "choice_profile", "scene_director": "scene_profile"}},
    )
    detail_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}")
    list_response = client.get("/api/v1/vn/vn-scripts/scripts?limit=20&offset=0")

    assert create_response.status_code == 201
    assert create_response.json()["generation_profiles"] == {
        "default": "story_default",
        "choice_writer": "choice_profile",
    }
    assert patch_response.status_code == 200
    assert patch_response.json()["generation_profiles"] == {
        "default": "story_default",
        "choice_writer": "choice_profile",
        "scene_director": "scene_profile",
    }
    assert detail_response.json()["generation_profiles"] == patch_response.json()["generation_profiles"]
    assert list_response.json()["items"][0]["generation_profiles"] == patch_response.json()["generation_profiles"]


def test_script_api_rejects_invalid_generation_profile_map_key(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    authnz_pool: DatabasePool,
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    async def seed_profiles() -> None:
        store = VNPolicyProfileStore(authnz_pool)
        await store.initialize()
        await store.create_generation_profile(
            profile_id="choice_profile",
            display_name="Choice Writer",
            description=None,
            definition=STORY_DEFAULT_GENERATION_DEFINITION | {"supported_output_schemas": ["choice_set"]},
            created_by_user_id=42,
        )

    asyncio.run(seed_profiles())

    response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "local_default",
            "generation_profile_id": "story_default",
            "generation_profiles": {"Bad Key!": "choice_profile"},
            "content_rating": "general",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "generation_profile_key_invalid"


def test_script_api_rejects_default_generation_profile_map_key(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])

    response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "local_default",
            "generation_profile_id": "story_default",
            "generation_profiles": {"default": "story_default"},
            "content_rating": "general",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["details"]["reason"] == "generation_profile_default_reserved"


def test_draft_and_publish_use_custom_authnz_profile_versions(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    authnz_pool: DatabasePool,
) -> None:
    asset_pack_id, slot_key = _create_asset_pack(chacha_dbs[42])

    async def seed_profiles() -> None:
        store = VNPolicyProfileStore(authnz_pool)
        await store.initialize()
        await store.create_policy_profile(
            profile_id="custom_local",
            display_name="Custom Local",
            description=None,
            definition=LOCAL_DEFAULT_POLICY_DEFINITION,
            created_by_user_id=42,
        )
        await store.update_policy_profile(
            "custom_local",
            display_name="Custom Local V2",
            description=None,
            definition=LOCAL_DEFAULT_POLICY_DEFINITION,
            updated_by_user_id=42,
        )
        generation_definition = dict(STORY_DEFAULT_GENERATION_DEFINITION)
        generation_definition["max_choices"] = 2
        await store.create_generation_profile(
            profile_id="custom_story",
            display_name="Custom Story",
            description=None,
            definition=generation_definition,
            created_by_user_id=42,
        )
        generation_definition["max_choices"] = 3
        await store.update_generation_profile(
            "custom_story",
            display_name="Custom Story V2",
            description=None,
            definition=generation_definition,
            updated_by_user_id=42,
        )

    asyncio.run(seed_profiles())
    create_response = client.post(
        "/api/v1/vn/vn-scripts/scripts",
        json={
            "title": "Archive Door",
            "primary_asset_pack_id": asset_pack_id,
            "policy_profile_id": "custom_local",
            "generation_profile_id": "custom_story",
            "content_rating": "general",
        },
    )
    script_id = int(create_response.json()["id"])
    program = _program(asset_pack_id, slot_key=slot_key)
    program["generation_defaults"]["profile_id"] = "custom_story"
    save_response = client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": program},
    )
    publish_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "custom-v2",
            "idempotency_key": "custom-publish-v2",
            "acknowledgements": ["character_safety_missing"],
        },
    )
    snapshots = VNProfileSnapshotRepository.initialized(chacha_dbs[42])

    assert create_response.status_code == 201
    assert save_response.status_code == 200
    assert publish_response.status_code == 201
    policy_snapshot = snapshots.get_profile_snapshot(publish_response.json()["policy_snapshot_id"], owner_user_id=42)
    generation_snapshot = snapshots.get_profile_snapshot(
        publish_response.json()["generation_profile_snapshot_id"],
        owner_user_id=42,
    )
    assert policy_snapshot["profile_id"] == "custom_local"
    assert policy_snapshot["profile_version"] == 2
    assert generation_snapshot["profile_id"] == "custom_story"
    assert generation_snapshot["profile_version"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "operation", "method", "suffix"),
    [
        (VNScriptsRepository, "list_scripts", "GET", ""),
        (VNScriptsRepository, "get_script", "GET", "/{script_id}/draft/graph"),
        (script_service, "build_script_authoring_graph", "GET", "/{script_id}/draft/graph"),
        (script_service, "build_script_playtest", "POST", "/{script_id}/draft/playtest"),
    ],
)
async def test_authoring_keeps_heartbeat_responsive(
    scripts_app: FastAPI,
    chacha_dbs: dict[int, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    target: Any,
    operation: str,
    method: str,
    suffix: str,
) -> None:
    """A heartbeat must finish while an owned script read or traversal is paused."""
    db = chacha_dbs[42]
    asset, _ = _create_asset_pack(db)
    script = script_service.VNScriptService(db, owner_user_id=42).create_script(
        title="Archive Door", primary_asset_pack_id=asset, initial_draft=_program(asset)
    )
    loop = asyncio.get_running_loop()
    loop_thread = get_ident()
    entered = asyncio.Event()
    release = Event()
    original = getattr(target, operation)

    def paused(*args: Any, **kwargs: Any) -> Any:
        loop.call_soon_threadsafe(entered.set)
        assert get_ident() != loop_thread, f"{operation} blocked the API event loop"
        assert release.wait(10)
        return original(*args, **kwargs)

    @scripts_app.get("/heartbeat")
    async def heartbeat() -> bool:
        return True

    monkeypatch.setattr(target, operation, paused)
    async with AsyncClient(transport=ASGITransport(app=scripts_app), base_url="http://test") as api:
        url = "/api/v1/vn/vn-scripts/scripts" + suffix.format(script_id=script["id"])
        pending = asyncio.create_task(api.request(method, url, json={} if method == "POST" else None))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            response = await asyncio.wait_for(api.get("/heartbeat"), timeout=5)
            assert response.json() is True
        finally:
            release.set()
            result = await pending
        assert result.status_code == 200


@pytest.mark.asyncio
async def test_cancelled_save_finishes_only_the_owners_sqlite_transaction(
    scripts_app: FastAPI,
    chacha_dbs: dict[int, CharactersRAGDB],
    current_user: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during a write leaves a complete revision and no lingering lock."""
    db = chacha_dbs[42]
    asset, _ = _create_asset_pack(db)
    script = script_service.VNScriptService(db, owner_user_id=42).create_script(
        title="Archive Door", primary_asset_pack_id=asset
    )
    url = f"/api/v1/vn/vn-scripts/scripts/{script['id']}/draft"
    payload = {"draft": _program(asset), "if_revision": 0}
    loop = asyncio.get_running_loop()
    main_connection = db.get_connection()
    writing, committed = asyncio.Event(), asyncio.Event()
    release = Event()
    transaction = db.transaction

    @contextmanager
    def pause_before_commit(**kwargs: Any) -> Iterator[Any]:
        with transaction(**kwargs) as conn:
            before = conn.total_changes
            yield conn
            if conn.total_changes == before or release.is_set():
                return
            loop.call_soon_threadsafe(writing.set)
            assert conn is not main_connection and conn.in_transaction
            assert release.wait(10)
        assert not conn.in_transaction
        loop.call_soon_threadsafe(committed.set)

    monkeypatch.setattr(db, "transaction", pause_before_commit)
    async with AsyncClient(transport=ASGITransport(app=scripts_app), base_url="http://test") as api:
        pending = asyncio.create_task(api.put(url, json=payload))
        try:
            await asyncio.wait_for(writing.wait(), timeout=10)
            pending.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(committed.wait(), timeout=10)
        current_user["id"] = 7
        assert (await api.get(url)).status_code == 404
        current_user["id"] = 42
        saved = (await api.get(url)).json()
        assert saved["revision"] == 1 and saved["draft"] == payload["draft"]
        stale = await api.put(url, json=payload)
        assert stale.status_code == 409
        assert stale.json()["detail"]["details"]["reason"] == "draft_revision_conflict"
        updated = await api.put(url, json={**payload, "if_revision": 1})
        assert updated.json()["revision"] == 2


def test_script_crud_delete_and_owner_scoping(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
    current_user: dict[str, Any],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    list_response = client.get("/api/v1/vn/vn-scripts/scripts?limit=20&offset=0")
    patch_response = client.patch(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}",
        json={"title": "Archive Door Revised", "status": "draft"},
    )
    get_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}")

    current_user["id"] = 7
    other_user_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}")
    current_user["id"] = 42
    delete_response = client.delete(f"/api/v1/vn/vn-scripts/scripts/{script_id}")
    deleted_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}")

    assert list_response.status_code == 200
    assert list_response.json()["items"][0]["id"] == script_id
    assert get_response.status_code == 200
    assert patch_response.status_code == 200
    assert patch_response.json()["title"] == "Archive Door Revised"
    assert other_user_response.status_code == 404
    assert delete_response.status_code == 204
    assert deleted_response.status_code == 404


def test_draft_save_validate_and_diagnostics(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    stale_response = client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 2, "draft": _program(asset_pack_id)},
    )
    save_response = client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id)},
    )
    get_draft_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft")
    invalid_program = _program(asset_pack_id)
    invalid_program["labels"]["start"][1] = {"op": "jump", "target": "missing"}
    validate_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/validate",
        json={"draft": invalid_program},
    )
    diagnostics_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft/diagnostics")

    assert stale_response.status_code == 409
    assert stale_response.json()["detail"]["details"]["reason"] == "draft_revision_conflict"
    assert save_response.status_code == 200
    assert save_response.json()["revision"] == 1
    assert get_draft_response.status_code == 200
    assert get_draft_response.json()["revision"] == 1
    assert validate_response.status_code == 200
    assert validate_response.json()["valid"] is False
    assert validate_response.json()["errors"][0]["code"] == "jump_target_missing"
    assert diagnostics_response.status_code == 200
    assert diagnostics_response.json()["revision"] == 1
    assert diagnostics_response.json()["diagnostics"] == save_response.json()["diagnostics"]


def test_saved_validation_refreshes_only_the_current_revision(
    client: TestClient, chacha_dbs: dict[int, CharactersRAGDB], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import vn_scripts

    asset, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset)
    url = f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft"
    program = _program(asset)
    program["media_refs"] = {"opening": {"generated_file_id": 15}}
    program["labels"]["start"].insert(0, {"op": "play_bgm", "media_ref": "opening"})
    files = AsyncMock()
    files.get_files_by_ids.return_value = []
    monkeypatch.setitem(client.app.dependency_overrides, vn_scripts._generated_files_repo, lambda: files)
    saved = client.put(url, json={"if_revision": 0, "draft": program}).json()
    assert saved["diagnostics"]["valid"] is False

    files.get_files_by_ids.return_value = [{"id": 15, "mime_type": "audio/mpeg", "user_id": 42, "is_deleted": False}]
    response = client.post(url + "/validate", json={})
    assert response.status_code == 200 and response.json()["valid"]
    current = client.get(url).json()
    assert current["revision"] == saved["revision"] and current["diagnostics"] == response.json()


@pytest.mark.parametrize("change", ["save", "delete"])
def test_saved_validation_interleaved_with_another_request(
    client: TestClient, chacha_dbs: dict[int, CharactersRAGDB], current_user: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import vn_scripts

    asset, _ = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset)
    script_url = f"/api/v1/vn/vn-scripts/scripts/{script_id}"
    url = script_url + "/draft"
    original = _program(asset)
    assert client.put(url, json={"if_revision": 0, "draft": original}).json()["diagnostics"]["valid"]
    current_user["id"] = 7
    assert client.post(url + "/validate", json={}).status_code == 404
    current_user["id"] = 42
    loaded, resume = Event(), Event()
    resolve = vn_scripts._resolve_accessible_audio_refs

    async def pause_after_snapshot(program, **kwargs):
        if program == original:
            loaded.set()
            assert await asyncio.to_thread(resume.wait, 10)
        return await resolve(program, **kwargs)

    monkeypatch.setattr(vn_scripts, "_resolve_accessible_audio_refs", pause_after_snapshot)
    with ThreadPoolExecutor(max_workers=1) as worker:
        validation = worker.submit(client.post, url + "/validate", json={})
        try:
            assert loaded.wait(10)
            if change == "save":
                newer = _program(asset)
                newer["entry_label"] = "missing"
                changed = client.put(url, json={"if_revision": 1, "draft": newer}).json()
                assert changed["revision"] == 2 and changed["diagnostics"]["valid"] is False
            else:
                assert client.delete(script_url).status_code == 204
        finally:
            resume.set()
        response = validation.result(timeout=10)
    if change == "save":
        assert response.status_code == 409
        assert response.json()["detail"]["details"] == {"reason": "draft_revision_conflict", "current_revision": 2}
        assert client.get(url).json() == changed
    else:
        assert response.status_code == 404
        assert client.post(url + "/validate", json={"draft": original}).status_code == 404


@pytest.mark.parametrize("field", ["primary_asset_pack_id", "generation_profiles", "policy_profile_id", "content_rating", "title"])
def test_saved_validation_checks_concurrent_script_metadata(client, chacha_dbs, monkeypatch, field):
    from tldw_Server_API.app.api.v1.endpoints import vn_scripts

    db = chacha_dbs[42]
    asset, _ = _create_asset_pack(db)
    script_id = _create_script(client, asset_pack_id=asset)
    script_url = f"/api/v1/vn/vn-scripts/scripts/{script_id}"
    draft_url = script_url + "/draft"
    saved = client.put(draft_url, json={"if_revision": 0, "draft": _program(asset)}).json()
    assert saved["revision"] == 1 and saved["diagnostics"]["valid"]
    if field == "primary_asset_pack_id":
        pack = VNAssetPacksRepository.initialized(db).get_pack(asset)
        value = VNAssetPackService(db, owner_user_id=42).create_pack(
            VNAssetPackCreate(title="Other pack", primary_character_id=pack["primary_character_id"])
        ).id
    else:
        value = {
            "generation_profiles": {"voice": "story_default"},
            "policy_profile_id": "strict_hosted",
            "content_rating": "teen",
            "title": "Renamed",
        }[field]

    loaded, resume = Event(), Event()
    resolve = vn_scripts._resolve_accessible_audio_refs

    async def pause_first_read(program, **kwargs):
        if not loaded.is_set():
            loaded.set()
            assert await asyncio.to_thread(resume.wait, 10)
        return await resolve(program, **kwargs)

    monkeypatch.setattr(vn_scripts, "_resolve_accessible_audio_refs", pause_first_read)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(client.post, draft_url + "/validate", json={})
        try:
            assert loaded.wait(10)
            client.patch(script_url, json={field: value}).raise_for_status()
            fresh = client.post(draft_url + "/validate", json={}).raise_for_status().json()
        finally:
            resume.set()
        response = pending.result(timeout=10)

    if field == "title":
        assert response.status_code == 200
    else:
        assert response.status_code == 409
        assert response.json()["detail"]["details"] == {
            "reason": "draft_validation_context_changed", "current_revision": 1,
        }
    if field == "primary_asset_pack_id":
        assert not fresh["valid"]
    current = client.get(draft_url).json()
    assert current["revision"] == 1 and current["diagnostics"] == fresh


def test_publish_versions_manifest_snapshot_and_policy_evaluate(
    client: TestClient,
    chacha_dbs: dict[int, CharactersRAGDB],
) -> None:
    asset_pack_id, slot_key = _create_asset_pack(chacha_dbs[42])
    script_id = _create_script(client, asset_pack_id=asset_pack_id)
    client.put(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/draft",
        json={"if_revision": 0, "draft": _program(asset_pack_id, slot_key=slot_key)},
    )

    publish_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "v1",
            "idempotency_key": "publish-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )
    replay_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "v1",
            "idempotency_key": "publish-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )
    conflict_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/publish",
        json={
            "draft_revision": 1,
            "label": "v1-conflict",
            "idempotency_key": "publish-v1",
            "acknowledgements": ["character_safety_missing"],
        },
    )

    version_id = publish_response.json()["version_id"]
    versions_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions")
    version_response = client.get(f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}")
    manifest_response = client.get(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}/manifest-snapshot"
    )
    policy_response = client.post(
        f"/api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}/policy/evaluate",
        json={"context": {"character_safety": {"metadata_status": "adult"}}},
    )

    assert publish_response.status_code == 201
    assert replay_response.status_code == 200
    assert replay_response.json() == publish_response.json()
    assert conflict_response.status_code == 409
    assert versions_response.status_code == 200
    assert versions_response.json()["items"][0]["id"] == version_id
    assert version_response.status_code == 200
    assert manifest_response.status_code == 200
    assert manifest_response.json()["manifest"]["assets"]["backgrounds"][0]["slot_key"] == slot_key
    assert policy_response.status_code == 200
    assert policy_response.json()["decision"] == "allow"


@pytest.mark.asyncio
async def test_audio_ref_resolver_requires_generated_file_ownership_and_audio_mime() -> None:
    class FakeFilesRepo:
        async def get_files_by_ids(self, file_ids: list[int]) -> list[dict[str, Any]]:
            return [
                {"id": 1, "user_id": 42, "mime_type": "audio/mpeg", "is_deleted": False},
                {"id": 2, "user_id": 7, "mime_type": "audio/mpeg", "is_deleted": False},
                {"id": 3, "user_id": 42, "mime_type": "image/png", "is_deleted": False},
            ]

    program = {
        "media_refs": {
            "valid": {"generated_file_id": 1},
            "wrong_owner": {"generated_file_id": 2},
            "wrong_type": {"generated_file_id": 3},
            "missing": {"generated_file_id": 4},
        }
    }

    resolved = await _resolve_accessible_audio_refs(program, files_repo=FakeFilesRepo(), owner_user_id=42)

    assert resolved == {"valid": {"generated_file_id": 1, "mime_type": "audio/mpeg", "owner_user_id": 42}}
