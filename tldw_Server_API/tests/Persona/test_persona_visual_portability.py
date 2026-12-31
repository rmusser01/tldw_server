from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
    PersonaVisualPortabilityRepository,
)
from tldw_Server_API.app.core.exception_types import PersonaArtworkValidationError
from tldw_Server_API.app.core.Persona.visual_portability import codex_pet, importer
from tldw_Server_API.app.core.Persona.visual_portability import preview as preview_module
from tldw_Server_API.app.core.Persona.visual_portability.archive import (
    DEFAULT_MAX_MEMBER_SIZE_BYTES,
    validate_archive_members,
)
from tldw_Server_API.app.core.Persona.visual_portability.constants import (
    ASSET_BYTES_STATUS_MISSING,
    ASSET_BYTES_STATUS_PRESENT,
    CHECKSUMS_PATH,
    MANIFEST_PATH,
    PERSONA_VISUAL_PACK_SCHEMA_VERSION,
    REQUIRED_MEMBERS,
)
from tldw_Server_API.app.core.Persona.visual_portability.exporter import (
    PersonaVisualPackExporter,
    PersonaVisualPackExportError,
)
from tldw_Server_API.app.core.Persona.visual_portability.fingerprints import (
    build_persona_visual_pack_fingerprint,
    sha256_bytes,
    sha256_file,
)
from tldw_Server_API.app.core.Persona.visual_portability.importer import (
    PersonaVisualPackImporter,
)
from tldw_Server_API.app.core.Persona.visual_portability.models import (
    PersonaVisualPackExportOptions,
)
from tldw_Server_API.app.core.Persona.visual_portability.preview import (
    PersonaVisualPackImportPreviewer,
)
from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService

pytestmark = pytest.mark.unit

ARTWORK_CREDITS = {
    "version": 1,
    "creator": "tldw-project",
    "license": "Apache-2.0",
    "source_url": "https://github.com/rmusser01/tldw-stuff/tree/main/buddy-packs/trenchcoat",
    "notices": "Artwork credit: tldw-project\nLicense notice — retain on redistribution.\n",
}


def _png_bytes(width: int = 2, height: int = 3) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (width, height), (24, 120, 200, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _codex_pet_spritesheet_bytes(image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGBA", (1536, 1872), (0, 0, 0, 0))
    for row in range(9):
        for col in range(8):
            x = col * 192 + 80
            y = row * 208 + 72
            image.putpixel((x, y), (24, 120, 200, 255))
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _codex_pet_archive(tmp_path: Path, suffix: str = "png", image_format: str = "PNG", folder: str = "") -> Path:
    archive_path = tmp_path / "terminal-tile-codex-pet.zip"
    sprite_bytes = _codex_pet_spritesheet_bytes(image_format)
    pet_payload = {
        "id": "terminal-tile",
        "displayName": "Terminal Tile",
        "description": "A terminal tile Codex pet.",
        "spritesheetPath": f"spritesheet.{suffix}",
    }
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{folder}pet.json", _json_bytes(pet_payload))
        archive.writestr(f"{folder}spritesheet.{suffix}", sprite_bytes)
    return archive_path


def _petdex_alias_archive(tmp_path: Path) -> Path:
    archive_path = tmp_path / "petdex-alias-codex-pet.zip"
    sprite_bytes = _codex_pet_spritesheet_bytes()
    pet_payload = {
        "id": "petdex-alias",
        "displayName": "Petdex Alias",
        "description": "A Codex pet using the Petdex manifest alias.",
        "spritesheetPath": "spritesheet.png",
    }
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("petjson.json", _json_bytes(pet_payload))
        archive.writestr("sprite.png", sprite_bytes)
    return archive_path


def _valid_manifest(asset_id: str) -> dict[str, object]:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {
            "idle": {"animation_id": "idle"},
            "wake_armed": {"animation_id": "idle"},
            "listening": {"animation_id": "idle"},
            "thinking": {"animation_id": "idle"},
            "speaking": {"animation_id": "idle"},
            "tool_running": {"animation_id": "idle"},
            "approval_needed": {"animation_id": "idle"},
            "error": {"animation_id": "idle"},
            "offline": {"animation_id": "idle"},
        },
        "animations": {
            "idle": {
                "frames": [{"asset_id": asset_id, "duration_ms": 100}],
                "frame_rate": 1,
                "preview_frame": 0,
            }
        },
    }


def _json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


_REMOVE_BEHAVIOR = object()


def _rewrite_native_behavior(
    source_path: Path,
    target_path: Path,
    behavior: object,
) -> Path:
    with zipfile.ZipFile(source_path, "r") as source:
        members = {info.filename: source.read(info.filename) for info in source.infolist()}
    pack_payload = json.loads(members["metadata/pack.json"])
    if behavior is _REMOVE_BEHAVIOR:
        pack_payload["pack"].pop("companion_behavior", None)
    else:
        pack_payload["pack"]["companion_behavior"] = behavior
    members["metadata/pack.json"] = _json_bytes(pack_payload)
    checksums = json.loads(members[CHECKSUMS_PATH])
    checksums["metadata/pack.json"] = sha256_bytes(members["metadata/pack.json"])
    members[CHECKSUMS_PATH] = _json_bytes(checksums)
    with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for member_name, member_bytes in members.items():
            target.writestr(member_name, member_bytes)
    return target_path


def _commit_native_archive(
    db: CharactersRAGDB,
    *,
    archive_path: Path,
    target_persona_id: str,
    job_id: str,
) -> dict[str, object]:
    preview_result = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id=target_persona_id,
    )
    repo = PersonaVisualPortabilityRepository.initialized(db)
    preview = repo.create_import_preview(
        owner_user_id="user-1",
        job_id=job_id,
        status="completed",
        stage="completed",
        archive_path=str(archive_path),
        archive_sha256=preview_result["archive_sha256"],
        canonical_payload_fingerprint=preview_result["canonical_payload_fingerprint"],
        schema_version=preview_result["schema_version"],
        target_persona_id=target_persona_id,
        bundle_summary=preview_result["bundle_summary"],
        proposed_plan=preview_result["proposed_plan"],
        required_choices=preview_result["required_choices"],
    )
    return PersonaVisualPackImporter(db=db, repo=repo, user_id="user-1").import_preview(
        preview_id=str(preview["id"]),
        target_persona_id=target_persona_id,
        trust_mode="untrusted_import",
    )


def _live2d_v2_manifest() -> dict[str, object]:
    return {
        "manifest_version": 2,
        "renderer_type": "live2d",
        "renderer_contract_version": 1,
        "renderer_assets": {
            "fallback_preview_asset_id": "asset-fallback",
            "source_manifest_asset_id": "asset-model",
        },
        "states": {
            "idle": {"animation_id": "idle"},
        },
        "animations": {
            "idle": {
                "renderer_action": {
                    "motion_group": "Idle",
                    "loop": True,
                },
            },
        },
    }


def _buddy_pipeline_manifest() -> dict[str, object]:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "state_catalog": {
            "tool.notes_search": {
                "label": "Notes search",
                "kind": "tool_variant",
                "description": "Used when the notes search tool is running.",
                "tags": ["tool", "search"],
            },
            "reaction.cheer": {
                "label": "Cheer",
                "kind": "reaction",
                "description": "Short positive response animation.",
                "tags": ["reaction"],
            },
        },
        "states": {
            "idle": {"animation_id": "idle-loop"},
            "listening": {"animation_id": "listening-loop"},
            "thinking": {"animation_id": "thinking-loop"},
            "speaking": {"animation_id": "speaking-loop"},
            "error": {"animation_id": "error-loop"},
            "tool.notes_search": {"animation_id": "tool-notes-search-loop"},
            "reaction.cheer": {"animation_id": "reaction-cheer-loop"},
        },
        "fallbacks": {
            "tool.notes_search": ["tool_running", "thinking", "idle"],
            "reaction.cheer": ["speaking", "idle"],
        },
        "authored_triggers": [
            {
                "id": "notes-search-exact-tool",
                "source": "tool_name",
                "match": "notes.search",
                "state": "tool.notes_search",
                "duration_ms": 2400,
                "priority": 80,
            },
            {
                "id": "cheer-reaction",
                "source": "live_state",
                "match": "positive_response",
                "state": "reaction.cheer",
                "duration_ms": 1200,
                "priority": 40,
            },
        ],
        "animations": {
            "idle-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 0, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 180,
                    },
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 4, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 180,
                    },
                ],
                "frame_rate": 6,
                "preview_frame": 0,
            },
            "listening-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 0, "y": 4, "width": 4, "height": 4},
                        "duration_ms": 120,
                    },
                ],
                "frame_rate": 8,
                "preview_frame": 0,
            },
            "thinking-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-strip-required",
                        "region": {"x": 0, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 160,
                    },
                    {
                        "asset_id": "buddy-strip-required",
                        "region": {"x": 4, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 160,
                    },
                ],
                "frame_rate": 6,
                "preview_frame": 0,
            },
            "speaking-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-strip-required",
                        "region": {"x": 0, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 90,
                    },
                    {
                        "asset_id": "buddy-strip-required",
                        "region": {"x": 4, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 90,
                    },
                ],
                "frame_rate": 12,
                "preview_frame": 1,
            },
            "error-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 4, "y": 4, "width": 4, "height": 4},
                        "duration_ms": 300,
                    },
                ],
                "frame_rate": 4,
                "preview_frame": 0,
            },
            "tool-notes-search-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 0, "y": 4, "width": 4, "height": 4},
                        "duration_ms": 140,
                    },
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 4, "y": 4, "width": 4, "height": 4},
                        "duration_ms": 140,
                    },
                ],
                "frame_rate": 10,
                "preview_frame": 0,
            },
            "reaction-cheer-loop": {
                "frames": [
                    {
                        "asset_id": "buddy-animation-atlas",
                        "region": {"x": 4, "y": 0, "width": 4, "height": 4},
                        "duration_ms": 120,
                    },
                ],
                "frame_rate": 8,
                "preview_frame": 0,
            },
        },
    }


def _renderer_preview_archive(
    tmp_path: Path,
    *,
    title: str,
    visual_manifest: dict[str, object],
    assets: list[dict[str, object]],
    asset_files: dict[str, bytes] | None = None,
) -> Path:
    archive_path = tmp_path / f"{title.lower().replace(' ', '-')}.tldw-persona-vpack"
    asset_files = asset_files or {}
    archive_manifest = {
        "schema_version": PERSONA_VISUAL_PACK_SCHEMA_VERSION,
        "archive_profile": "backup",
        "pack_title": title,
        "renderer_type": visual_manifest.get("renderer_type"),
        "counts": {
            "assets": len(assets),
            "assets_with_bytes": sum(
                1 for asset in assets if asset.get("asset_bytes_status") == ASSET_BYTES_STATUS_PRESENT
            ),
        },
    }
    pack_payload = {
        "pack": {
            "title": title,
            "source_persona_id": "source-persona-v2",
            "renderer_type": visual_manifest.get("renderer_type"),
            "visual_manifest": visual_manifest,
        }
    }
    entries: dict[str, bytes] = {
        MANIFEST_PATH: _json_bytes(archive_manifest),
        "metadata/pack.json": _json_bytes(pack_payload),
        "metadata/assets.json": _json_bytes({"assets": assets}),
        **asset_files,
    }
    checksums = {member_path: sha256_bytes(member_bytes) for member_path, member_bytes in entries.items()}
    entries[CHECKSUMS_PATH] = _json_bytes(dict(sorted(checksums.items())))

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member_path, member_bytes in entries.items():
            archive.writestr(member_path, member_bytes)
    return archive_path


def _buddy_pipeline_assets() -> tuple[list[dict[str, object]], dict[str, bytes]]:
    asset_specs = [
        (
            "buddy-neutral-anchor",
            "still_pose",
            "neutral_anchor",
            "neutral.png",
            _png_bytes(width=4, height=4),
        ),
        (
            "buddy-static-talking-sheet",
            "sprite_sheet",
            "static_talking_sheet",
            "static-talking.png",
            _png_bytes(width=8, height=4),
        ),
        (
            "buddy-static-reaction-sheet",
            "sprite_sheet",
            "static_reaction_sheet",
            "static-reactions.png",
            _png_bytes(width=8, height=4),
        ),
        (
            "buddy-strip-required",
            "sprite_sheet",
            "animation_strips",
            "required-state-strip.png",
            _png_bytes(width=8, height=4),
        ),
        (
            "buddy-animation-atlas",
            "sprite_sheet",
            "animation_atlas",
            "animation-atlas.png",
            _png_bytes(width=8, height=8),
        ),
    ]
    assets: list[dict[str, object]] = []
    asset_files: dict[str, bytes] = {}
    for source_asset_id, asset_role, asset_group, filename, content in asset_specs:
        asset_path = f"assets/persona_visuals/{filename}"
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
        assets.append(
            {
                "source_asset_id": source_asset_id,
                "asset_role": asset_role,
                "asset_group": asset_group,
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": asset_path,
                "asset_sha256": sha256_bytes(content),
                "mime_type": "image/png",
                "width": width,
                "height": height,
                "original_filename": filename,
            }
        )
        asset_files[asset_path] = content
    return assets, asset_files


def _live2d_preview_assets(
    *,
    include_fallback: bool = True,
) -> tuple[list[dict[str, object]], dict[str, bytes]]:
    fallback_bytes = _png_bytes()
    model_bytes = b'{"Version":3,"FileReferences":{}}'
    assets: list[dict[str, object]] = [
        {
            "source_asset_id": "asset-model",
            "asset_role": "live2d_model_manifest",
            "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
            "asset_path": "assets/persona_visuals/model.model3.json",
            "asset_sha256": sha256_bytes(model_bytes),
            "mime_type": "application/json",
            "original_filename": "model.model3.json",
        },
    ]
    asset_files = {
        "assets/persona_visuals/model.model3.json": model_bytes,
    }
    if include_fallback:
        assets.append(
            {
                "source_asset_id": "asset-fallback",
                "asset_role": "fallback_preview",
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": "assets/persona_visuals/fallback.png",
                "asset_sha256": sha256_bytes(fallback_bytes),
                "mime_type": "image/png",
                "width": 2,
                "height": 3,
                "original_filename": "fallback.png",
            }
        )
        asset_files["assets/persona_visuals/fallback.png"] = fallback_bytes
    return assets, asset_files


def _patch_visuals_dir(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    def _fake_visuals_dir(user_id: str) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        return root

    monkeypatch.setattr(
        DatabasePaths,
        "get_user_persona_visuals_dir",
        staticmethod(_fake_visuals_dir),
    )


def _create_pack_with_asset(
    db: CharactersRAGDB,
    *,
    visuals_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    user_id: str = "user-1",
) -> tuple[str, dict[str, object], dict[str, object]]:
    _patch_visuals_dir(monkeypatch, visuals_root)
    persona_id = db.create_persona_profile({"user_id": user_id, "name": "Portable Persona"})
    pack = db.create_persona_visual_pack(
        persona_id=persona_id,
        user_id=user_id,
        title="Portable Visuals",
        companion_behavior={
            "schema_version": 1,
            "entries": [{
                "state": "idle",
                "trigger": "ambient",
                "category": "idle_variant",
                "suggested_weight": 1,
            }],
        },
        manifest={
            "manifest_version": 1,
            "renderer_type": "sprite_frames",
            "states": {},
            "animations": {},
        },
    )
    service = PersonaVisualService(db)
    asset = service.create_asset_from_upload(
        persona_id=persona_id,
        user_id=user_id,
        pack_id=str(pack["id"]),
        content=_png_bytes(),
        mime_type="image/png",
        original_filename="idle.png",
        asset_role="frame",
    )
    db.update_persona_visual_pack_manifest(
        pack_id=str(pack["id"]),
        persona_id=persona_id,
        user_id=user_id,
        manifest=_valid_manifest(str(asset["id"])),
    )
    return persona_id, pack, asset


@pytest.fixture()
def db_instance(tmp_path: Path):
    db = CharactersRAGDB(tmp_path / "persona_visual_portability.sqlite", "persona-visual-portability-test")
    yield db
    db.close_connection()


def test_validate_archive_members_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "bad.tldw-persona-vpack"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for member in REQUIRED_MEMBERS:
            archive.writestr(member, b"{}")
        archive.writestr("../escape.png", b"data")

    with pytest.raises(ValueError, match="unsafe_archive_member"):
        validate_archive_members(archive_path)


def test_validate_archive_members_allows_zip_directory_entries(tmp_path: Path) -> None:
    archive_path = tmp_path / "with-directories.tldw-persona-vpack"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("metadata/", b"")
        archive.writestr("assets/", b"")
        archive.writestr("assets/persona_visuals/", b"")
        for member in REQUIRED_MEMBERS:
            archive.writestr(member, b"{}")

    members = validate_archive_members(archive_path)

    assert set(members) >= REQUIRED_MEMBERS  # nosec B101
    assert "metadata/" not in members  # nosec B101


def test_complete_pack_fingerprint_covers_payload_assets_and_provenance_but_not_lifecycle() -> None:
    pack = {
        "renderer_type": "sprite_frames",
        "manifest_version": 1,
        "manifest": _valid_manifest("asset-1"),
        "companion_behavior": {"schema_version": 1, "entries": []},
        "provenance": "uploaded",
        "provenance_version": "converter-v1",
        "status": "draft",
        "created_at": "2026-01-01T00:00:00Z",
        "last_modified": "2026-01-01T00:00:00Z",
    }
    assets = [{
        "id": "asset-1",
        "asset_role": "frame",
        "mime_type": "image/png",
        "byte_size": 10,
        "checksum_sha256": "a" * 64,
        "width": 1,
        "height": 1,
        "provenance": "uploaded",
    }]
    baseline = build_persona_visual_pack_fingerprint(pack, assets)

    lifecycle_only = {**pack, "status": "review", "created_at": "later", "last_modified": "later"}
    assert build_persona_visual_pack_fingerprint(lifecycle_only, assets) == baseline

    mutations = [
        ({**pack, "manifest": {**pack["manifest"], "fallbacks": {"offline": ["idle"]}}}, assets),
        ({**pack, "companion_behavior": {"schema_version": 1, "entries": [{"state": "idle"}]}}, assets),
        ({**pack, "provenance_version": "converter-v2"}, assets),
        (pack, [{**assets[0], "checksum_sha256": "b" * 64}]),
        (pack, [{**assets[0], "width": 2}]),
    ]
    assert all(build_persona_visual_pack_fingerprint(changed_pack, changed_assets) != baseline for changed_pack, changed_assets in mutations)


@pytest.fixture
def large_pack(db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Store 501 real PNGs and reference the last asset in database order."""
    persona_id, pack, _ = _create_pack_with_asset(
        db_instance, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch
    )
    scope = {"persona_id": persona_id, "pack_id": pack["id"], "user_id": "user-1"}
    service = PersonaVisualService(db_instance)
    png = _png_bytes()
    with db_instance.transaction():
        for index in range(500):
            service.create_asset_from_upload(
                **scope, content=png, mime_type="image/png", original_filename=f"extra-{index}.png"
            )
    (last,) = db_instance.list_persona_visual_assets(**scope, offset=500)
    return db_instance.update_persona_visual_pack_manifest(**scope, manifest=_valid_manifest(last["id"]))


def test_export_beyond_first_asset_page(
    db_instance: CharactersRAGDB, large_pack: dict[str, Any], tmp_path: Path
) -> None:
    """Public paging stays bounded while backup includes the full ordered inventory."""
    scope = {"persona_id": large_pack["persona_id"], "pack_id": large_pack["id"]}
    first = db_instance.list_persona_visual_assets(**scope, user_id="user-1")
    assert len(first) == 500  # nosec B101
    last_id = large_pack["manifest"]["animations"]["idle"]["frames"][0]["asset_id"]
    result = PersonaVisualPackExporter(db=db_instance, user_id="user-1", staging_root=tmp_path).export_pack(
        **scope, options=PersonaVisualPackExportOptions()
    )
    with zipfile.ZipFile(result.archive_path) as archive:
        counts = json.loads(archive.read(MANIFEST_PATH))["counts"]
        assert counts == {"assets": 501, "assets_with_bytes": 501, "missing_assets": 0}  # nosec B101
        assets = json.loads(archive.read("metadata/assets.json"))["assets"]
        assert [item["source_asset_id"] for item in assets] == [row["id"] for row in first] + [last_id]  # nosec B101
        assert archive.read(assets[-1]["asset_path"]) == _png_bytes()  # nosec B101


@pytest.mark.parametrize("operation", ["duplicate", "fork"])
def test_copy_beyond_first_asset_page(db_instance: CharactersRAGDB, large_pack: dict[str, Any], operation: str) -> None:
    """Both copy operations retain unreferenced artwork and remap the last frame."""
    service = PersonaVisualService(db_instance)
    if operation == "duplicate":
        target = db_instance.create_persona_profile({"user_id": "user-1", "name": "Target"})
        copied = service.duplicate_pack_to_persona(
            source_persona_id=large_pack["persona_id"],
            target_persona_id=target,
            user_id="user-1",
            pack_id=large_pack["id"],
        )
    else:
        copied = service.fork_pack_revision(
            pack_id=large_pack["id"],
            user_id="user-1",
            expected_version=large_pack["version"],
            manifest=large_pack["manifest"],
            companion_behavior=large_pack["companion_behavior"],
        )
    assert len(copied["assets"]) == len(copied["assets_by_id"]) == 501  # nosec B101
    frame_id = copied["manifest"]["animations"]["idle"]["frames"][0]["asset_id"]
    assert frame_id in copied["assets_by_id"]  # nosec B101


def test_export_pack_writes_manifest_metadata_checksums_and_asset_bytes(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )

    result = exporter.export_pack(
        persona_id=persona_id,
        pack_id=str(pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )

    assert result.archive_sha256 == sha256_file(result.archive_path)  # nosec B101
    assert result.file_size_bytes == result.archive_path.stat().st_size  # nosec B101
    assert result.warnings == []  # nosec B101

    with zipfile.ZipFile(result.archive_path) as archive:
        names = set(archive.namelist())
        assert names >= REQUIRED_MEMBERS  # nosec B101

        archive_manifest = json.loads(archive.read(MANIFEST_PATH))
        assert archive_manifest["schema_version"] == PERSONA_VISUAL_PACK_SCHEMA_VERSION  # nosec B101
        assert archive_manifest["archive_profile"] == "backup"  # nosec B101
        assert archive_manifest["pack_title"] == "Portable Visuals"  # nosec B101
        assert archive_manifest["renderer_type"] == "sprite_frames"  # nosec B101
        assert archive_manifest["counts"]["assets"] == 1  # nosec B101
        assert archive_manifest["counts"]["assets_with_bytes"] == 1  # nosec B101
        assert "canonical_payload_fingerprint" in archive_manifest  # nosec B101

        pack_payload = json.loads(archive.read("metadata/pack.json"))["pack"]
        assert pack_payload["title"] == "Portable Visuals"  # nosec B101
        assert pack_payload["companion_behavior"]["entries"][0]["state"] == "idle"  # nosec B101
        assert (
            pack_payload["visual_manifest"]["animations"]["idle"]["frames"][0]["asset_id"] == asset["id"]
        )  # nosec B101

        assets = json.loads(archive.read("metadata/assets.json"))["assets"]
        assert len(assets) == 1  # nosec B101
        exported_asset = assets[0]
        assert exported_asset["source_asset_id"] == asset["id"]  # nosec B101
        assert exported_asset["asset_bytes_status"] == ASSET_BYTES_STATUS_PRESENT  # nosec B101
        assert exported_asset["asset_path"].startswith("assets/persona_visuals/")  # nosec B101
        assert archive.read(exported_asset["asset_path"]) == _png_bytes()  # nosec B101

        checksums = json.loads(archive.read(CHECKSUMS_PATH))
        assert "metadata/pack.json" in checksums  # nosec B101
        assert "metadata/assets.json" in checksums  # nosec B101
        assert exported_asset["asset_path"] in checksums  # nosec B101


def test_export_pack_strict_mode_rejects_missing_asset_bytes(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    Path(str(asset["storage_path"])).unlink()
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )

    with pytest.raises(ValueError, match="missing_asset_bytes"):
        exporter.export_pack(
            persona_id=persona_id,
            pack_id=str(pack["id"]),
            options=PersonaVisualPackExportOptions(strict=True),
        )


def test_export_pack_rejects_oversized_asset_before_archive_validation(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    asset_path = Path(str(asset["storage_path"]))
    with asset_path.open("wb") as handle:
        handle.seek(DEFAULT_MAX_MEMBER_SIZE_BYTES)
        handle.write(b"x")
    db_instance.execute_query(
        "UPDATE persona_visual_assets SET checksum_sha256 = '' WHERE id = ?",
        (asset["id"],),
    )
    staging_root = tmp_path / "exports"
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=staging_root,
    )

    with pytest.raises(PersonaVisualPackExportError, match="asset_too_large"):
        exporter.export_pack(
            persona_id=persona_id,
            pack_id=str(pack["id"]),
            options=PersonaVisualPackExportOptions(),
        )

    assert list(staging_root.glob("*.tldw-persona-vpack")) == []  # nosec B101


def test_import_preview_validates_archive_without_mutating_packs(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )
    result = exporter.export_pack(
        persona_id=persona_id,
        pack_id=str(pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    packs_before = db_instance.list_persona_visual_packs(persona_id=persona_id, user_id="user-1")

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=result.archive_path,
        owner_user_id="user-1",
        target_persona_id=persona_id,
    )

    assert preview["status"] == "completed"  # nosec B101
    assert preview["schema_version"] == PERSONA_VISUAL_PACK_SCHEMA_VERSION  # nosec B101
    assert preview["archive_sha256"] == result.archive_sha256  # nosec B101
    assert preview["canonical_payload_fingerprint"] == result.canonical_payload_fingerprint  # nosec B101
    assert preview["bundle_summary"]["pack_title"] == "Portable Visuals"  # nosec B101
    assert preview["bundle_summary"]["asset_count"] == 1  # nosec B101
    assert preview["bundle_summary"]["assets_with_bytes"] == 1  # nosec B101
    assert preview["quota_estimate"]["asset_bytes"] == len(_png_bytes())  # nosec B101
    assert preview["required_choices"] == []  # nosec B101
    assert preview["proposed_plan"]["target_mode"] == "create_new"  # nosec B101
    assert preview["proposed_plan"]["trust_modes"] == ["trusted_restore", "untrusted_import"]  # nosec B101
    assert db_instance.list_persona_visual_packs(persona_id=persona_id, user_id="user-1") == packs_before  # nosec B101


def test_import_preview_reports_target_pack_conflicts_and_choices(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_persona_id, pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    target_persona_id = db_instance.create_persona_profile({"user_id": "user-1", "name": "Target Persona"})
    active_pack = db_instance.create_persona_visual_pack(
        persona_id=target_persona_id,
        user_id="user-1",
        title="Portable Visuals",
        status="draft",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames", "states": {}, "animations": {}},
    )
    active_pack = {**active_pack, "status": "active"}
    draft_pack = db_instance.create_persona_visual_pack(
        persona_id=target_persona_id,
        user_id="user-1",
        title="Portable Visuals",
        status="draft",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames", "states": {}, "animations": {}},
    )
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )
    result = exporter.export_pack(
        persona_id=source_persona_id,
        pack_id=str(pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=result.archive_path,
        owner_user_id="user-1",
        target_persona_id=target_persona_id,
        target_packs=[
            active_pack,
            {**draft_pack, "id": "archived", "title": " PORTABLE VISUALS ", "status": "archived"},
            draft_pack,
        ],
    )

    from tldw_Server_API.app.core.Persona.visual_portability.preview import iter_target_packs

    assert not list(iter_target_packs(db_instance, persona_id=target_persona_id, user_id="other"))  # nosec B101
    conflict_ids = {conflict["conflict_id"] for conflict in preview["conflicts"]}
    assert [c["conflict_id"] for c in preview["conflicts"]] == sorted(conflict_ids)  # nosec B101
    assert conflict_ids == {  # nosec B101
        "target_pack_title_match:archived",
        f"target_pack_title_match:{active_pack['id']}",
        f"target_pack_title_match:{draft_pack['id']}",
    }
    active_conflict = next(conflict for conflict in preview["conflicts"] if conflict["pack_id"] == active_pack["id"])
    draft_conflict = next(conflict for conflict in preview["conflicts"] if conflict["pack_id"] == draft_pack["id"])
    assert active_conflict["pack_status"] == "active"  # nosec B101
    assert active_conflict["allowed_choices"] == ["create_new"]  # nosec B101
    assert draft_conflict["pack_status"] == "draft"  # nosec B101
    assert draft_conflict["allowed_choices"] == ["create_new", "replace_draft"]  # nosec B101
    assert preview["proposed_plan"]["target_modes"] == ["create_new", "replace_draft"]  # nosec B101
    assert preview["proposed_plan"]["replaceable_pack_ids"] == [draft_pack["id"]]  # nosec B101
    assert preview["required_choices"] == [  # nosec B101
        {
            "choice_id": "import_target_mode",
            "reason": "target_pack_conflicts",
            "default_target_mode": "create_new",
            "allowed_target_modes": ["create_new", "replace_draft"],
            "replaceable_pack_ids": [draft_pack["id"]],
        }
    ]


def test_import_preview_reports_missing_asset_bytes_as_warning(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    Path(str(asset["storage_path"])).unlink()
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )
    result = exporter.export_pack(
        persona_id=persona_id,
        pack_id=str(pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=result.archive_path,
        owner_user_id="user-1",
        target_persona_id=persona_id,
    )

    assert preview["bundle_summary"]["missing_asset_items"] == 1  # nosec B101
    assert preview["validation_warnings"] == [f"missing_asset_bytes:frame:{asset['id']}"]  # nosec B101
    exported_assets = preview["bundle_summary"]["assets"]
    assert exported_assets[0]["asset_bytes_status"] == ASSET_BYTES_STATUS_MISSING  # nosec B101
    assert preview["status"] == "blocked"  # nosec B101
    assert preview["proposed_plan"]["commit_eligible"] is False  # nosec B101
    assert "missing_referenced_asset_bytes" in preview["proposed_plan"]["commit_blockers"]  # nosec B101
    target = db_instance.create_persona_profile({"user_id": "user-1", "name": "Blocked import"})
    with pytest.raises(ValueError, match="import_preview_not_commit_eligible"):
        _commit_native_archive(
            db_instance, archive_path=result.archive_path, target_persona_id=target, job_id="blocked"
        )
    assert (
        db_instance.list_persona_visual_packs(persona_id=target, user_id="user-1", include_deleted=True)  # nosec B101
        == []
    )


def test_preview_skips_only_unreferenced_missing_bytes(db_instance, tmp_path, monkeypatch) -> None:
    persona_id, pack, frame = _create_pack_with_asset(
        db_instance, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch
    )
    unused = PersonaVisualService(db_instance).create_asset_from_upload(
        persona_id=persona_id,
        user_id="user-1",
        pack_id=str(pack["id"]),
        content=_png_bytes(4, 4),
        mime_type="image/png",
        original_filename="unused.png",
        asset_role="frame",
    )
    Path(unused["storage_path"]).unlink()
    result = PersonaVisualPackExporter(db=db_instance, user_id="user-1", staging_root=tmp_path / "exports").export_pack(
        persona_id=persona_id, pack_id=str(pack["id"]), options=PersonaVisualPackExportOptions()
    )
    target = db_instance.create_persona_profile({"user_id": "user-1", "name": "Import target"})
    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=result.archive_path, owner_user_id="user-1", target_persona_id=target
    )
    assert preview["status"] == "completed"  # nosec B101
    assert preview["proposed_plan"]["missing_asset_policy"] == "skip_unreferenced_block_referenced"  # nosec B101
    assert preview["quota_estimate"]["missing_asset_items"] == 1  # nosec B101
    imported = _commit_native_archive(
        db_instance, archive_path=result.archive_path, target_persona_id=target, job_id="skip"
    )
    assert set(imported["id_maps"]["assets"]) == {str(frame["id"])}  # nosec B101


@pytest.mark.parametrize("corrupt", [None, "ledger", "metadata"])
def test_preview_checks_both_digest_claims_once_per_member(db_instance, tmp_path, monkeypatch, corrupt) -> None:
    persona_id, pack, _ = _create_pack_with_asset(
        db_instance, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch
    )
    result = PersonaVisualPackExporter(db=db_instance, user_id="user-1", staging_root=tmp_path / "exports").export_pack(
        persona_id=persona_id, pack_id=str(pack["id"]), options=PersonaVisualPackExportOptions()
    )
    with zipfile.ZipFile(result.archive_path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    data = json.loads(members["metadata/assets.json"])
    asset = data["assets"][0]
    path = asset["asset_path"]
    ledger = json.loads(members[CHECKSUMS_PATH])
    assert ledger[path] == asset["asset_sha256"]  # nosec B101
    if corrupt == "ledger":
        ledger[path] = "0" * 64
    if corrupt == "metadata":
        asset["asset_sha256"] = "0" * 64
        members["metadata/assets.json"] = _json_bytes(data)
        ledger["metadata/assets.json"] = sha256_bytes(members["metadata/assets.json"])
    members[CHECKSUMS_PATH] = _json_bytes(ledger)
    archive_path = tmp_path / "verification.zip"
    with zipfile.ZipFile(archive_path, "w") as output:
        for name, contents in members.items():
            output.writestr(name, contents)

    opened = []
    original = zipfile.ZipFile.open

    def observe(self, name, *args, **kwargs):
        if getattr(name, "filename", name) == path:
            opened.append(path)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", observe)
    previewer = PersonaVisualPackImportPreviewer()
    if corrupt:
        expected = "asset_checksum_mismatch" if corrupt == "metadata" else "checksum_mismatch"
        with pytest.raises(ValueError, match=f"^{expected}:"):
            previewer.create_preview(archive_path=archive_path, owner_user_id="user-1")
        assert opened == [path]  # nosec B101
    else:
        first = previewer.create_preview(archive_path=archive_path, owner_user_id="user-1")
        assert opened == [path]  # nosec B101
        second = previewer.create_preview(archive_path=archive_path, owner_user_id="user-1")
        assert opened == [path, path]  # nosec B101
        assert first == second  # nosec B101
        assert first["canonical_payload_fingerprint"] == result.canonical_payload_fingerprint  # nosec B101


def test_import_preview_accepts_buddy_pipeline_packet_with_source_sheet_diagnostics(
    tmp_path: Path,
) -> None:
    assets, asset_files = _buddy_pipeline_assets()
    archive_path = _renderer_preview_archive(
        tmp_path,
        title="Buddy Pipeline Packet",
        visual_manifest=_buddy_pipeline_manifest(),
        assets=assets,
        asset_files=asset_files,
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    summary = preview["bundle_summary"]
    assets_by_id = {asset["source_asset_id"]: asset for asset in summary["assets"]}
    assert preview["status"] == "completed"  # nosec B101
    assert summary["renderer_type"] == "sprite_frames"  # nosec B101
    assert summary["asset_count"] == 5  # nosec B101
    assert summary["state_count"] == 7  # nosec B101
    assert summary["animation_count"] == 7  # nosec B101
    assert summary["manifest_asset_references"] == [  # nosec B101
        "buddy-animation-atlas",
        "buddy-strip-required",
    ]
    assert assets_by_id["buddy-neutral-anchor"]["asset_group"] == "neutral_anchor"  # nosec B101
    assert assets_by_id["buddy-neutral-anchor"]["manifest_referenced"] is False  # nosec B101
    assert assets_by_id["buddy-static-talking-sheet"]["asset_group"] == "static_talking_sheet"  # nosec B101
    assert assets_by_id["buddy-static-talking-sheet"]["manifest_referenced"] is False  # nosec B101
    assert assets_by_id["buddy-static-reaction-sheet"]["asset_group"] == "static_reaction_sheet"  # nosec B101
    assert assets_by_id["buddy-static-reaction-sheet"]["manifest_referenced"] is False  # nosec B101
    assert assets_by_id["buddy-strip-required"]["asset_group"] == "animation_strips"  # nosec B101
    assert assets_by_id["buddy-strip-required"]["manifest_referenced"] is True  # nosec B101
    assert assets_by_id["buddy-animation-atlas"]["asset_group"] == "animation_atlas"  # nosec B101
    assert assets_by_id["buddy-animation-atlas"]["manifest_referenced"] is True  # nosec B101
    assert preview["proposed_plan"]["review_before_commit"] is True  # nosec B101
    assert preview["validation_warnings"] == []  # nosec B101


def test_codex_pet_dimensions_checked_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive_path = _codex_pet_archive(tmp_path)
    image = MagicMock(size=(192, 208), format="PNG")
    image.__enter__.return_value = image
    monkeypatch.setattr(Image, "open", lambda *_: image)
    with pytest.raises(ValueError, match="unsupported_codex_pet_spritesheet_dimensions"):
        codex_pet.load_codex_pet_archive(archive_path)
    image.load.assert_not_called()


@pytest.mark.parametrize(("suffix", "actual"), [("png", "WEBP"), ("webp", "PNG")])
def test_codex_pet_preview_rejects_mismatched_format(tmp_path: Path, suffix: str, actual: str) -> None:
    archive_path = _codex_pet_archive(tmp_path, suffix, actual)
    with pytest.raises(ValueError, match="unsupported_codex_pet_sprite_type"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive_path, owner_user_id="user-1", target_persona_id="target-persona"
        )


@pytest.mark.parametrize(
    ("limits", "error"),
    [
        ({"max_member_size_bytes": 1}, "archive_member_too_large"),
        ({"max_archive_size_bytes": 3}, "archive_too_large"),
    ],
)
def test_visual_member_limits_agree(tmp_path: Path, limits: dict[str, int], error: str) -> None:
    path = tmp_path / "members.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(REQUIRED_MEMBERS):
            archive.writestr(name, b"{}")
    for validate in (validate_archive_members, codex_pet.validate_codex_pet_archive_members):
        with pytest.raises(ValueError, match=error):
            validate(path, **limits)


def test_codex_pet_nested_load_indexes_one_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _codex_pet_archive(tmp_path, folder="pets/tile/")
    opened = []
    indexed = []

    class RecordingZip(zipfile.ZipFile):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

        def infolist(self) -> list[zipfile.ZipInfo]:
            indexed.append(self)
            return super().infolist()

    monkeypatch.setattr(zipfile, "ZipFile", RecordingZip)
    payload = codex_pet.load_codex_pet_archive(path)
    assert payload.assets[0]["asset_path"] == "pets/tile/spritesheet.png"
    assert len(opened) == len(indexed) == 1


def test_codex_pet_preview_validates_source_once(tmp_path: Path) -> None:
    path = _codex_pet_archive(tmp_path)
    validate = codex_pet.validate_visual_manifest
    with patch.object(codex_pet, "validate_visual_manifest", wraps=validate) as spy:
        with patch.object(preview_module, "validate_visual_manifest", spy):
            preview = PersonaVisualPackImportPreviewer().create_preview(archive_path=path, owner_user_id="user-1")
    spy.assert_called_once()
    result = validate(*spy.call_args.args, **spy.call_args.kwargs)
    assert preview["bundle_summary"]["resolved_required_states"] == result.resolved_required_states


def test_import_preview_accepts_codex_pet_archive_as_atlas_pack(tmp_path: Path) -> None:
    archive_path = _codex_pet_archive(tmp_path)

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    summary = preview["bundle_summary"]
    asset = summary["assets"][0]
    assert preview["status"] == "completed"  # nosec B101
    assert preview["schema_version"] == "codex.pet.v1"  # nosec B101
    assert preview["proposed_plan"]["source_format"] == "codex_pet"  # nosec B101
    assert preview["proposed_plan"]["review_before_commit"] is True  # nosec B101
    assert preview["validation_warnings"] == []  # nosec B101
    assert summary["pack_title"] == "Terminal Tile"  # nosec B101
    assert summary["renderer_type"] == "sprite_frames"  # nosec B101
    assert summary["source_format"] == "codex_pet"  # nosec B101
    assert summary["asset_count"] == 1  # nosec B101
    assert summary["assets_with_bytes"] == 1  # nosec B101
    assert summary["resolved_required_states"] == {  # nosec B101
        "idle": "idle-loop",
        "listening": "codex-waiting-loop",
        "thinking": "codex-review-loop",
        "speaking": "codex-waving-loop",
        "error": "codex-failed-loop",
    }
    assert summary["manifest_asset_references"] == ["codex-pet-spritesheet"]  # nosec B101
    assert asset["source_asset_id"] == "codex-pet-spritesheet"  # nosec B101
    assert asset["asset_role"] == "sprite_sheet"  # nosec B101
    assert asset["asset_group"] == "animation_atlas"  # nosec B101
    assert asset["width"] == 1536  # nosec B101
    assert asset["height"] == 1872  # nosec B101
    assert asset["manifest_referenced"] is True  # nosec B101


def test_import_preview_codex_pet_without_target_requires_target_selection(tmp_path: Path) -> None:
    archive_path = _codex_pet_archive(tmp_path)

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
    )

    assert preview["required_choices"] == [  # nosec B101
        {
            "choice_id": "target_persona",
            "resource": "persona",
            "source_persona_id": None,
            "allowed_actions": ["select_existing_persona"],
            "default_action": "select_existing_persona",
            "required": True,
        }
    ]


def test_import_preview_accepts_petdex_petjson_manifest_alias(tmp_path: Path) -> None:
    archive_path = _petdex_alias_archive(tmp_path)

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    asset = preview["bundle_summary"]["assets"][0]
    assert preview["status"] == "completed"  # nosec B101
    assert preview["schema_version"] == "codex.pet.v1"  # nosec B101
    assert preview["bundle_summary"]["pack_title"] == "Petdex Alias"  # nosec B101
    assert asset["source_asset_id"] == "codex-pet-spritesheet"  # nosec B101
    assert asset["width"] == 1536  # nosec B101
    assert asset["height"] == 1872  # nosec B101


def _fail_completed_progress(stage: str, payload: dict) -> None:
    if stage == "completed":
        raise OSError("completion notification unavailable")


@pytest.mark.parametrize("suffix", ["png", "webp"])
def test_import_commit_accepts_codex_pet_archive_as_inactive_draft(
    db_instance: CharactersRAGDB,
    suffix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.importer import (
        PersonaVisualPackImporter,
    )

    _patch_visuals_dir(monkeypatch, tmp_path / "visuals")
    persona_id = db_instance.create_persona_profile({"user_id": "user-1", "name": "Codex Pet Target"})
    archive_path = _codex_pet_archive(tmp_path, suffix, suffix.upper())
    validate_destination = MagicMock(wraps=importer.validate_visual_manifest)
    monkeypatch.setattr(importer, "validate_visual_manifest", validate_destination)
    preview_result = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id=persona_id,
    )
    repo = PersonaVisualPortabilityRepository.initialized(db_instance)
    preview = repo.create_import_preview(
        owner_user_id="user-1",
        job_id="job-preview-codex-pet",
        status="completed",
        stage="completed",
        archive_path=str(archive_path),
        archive_sha256=preview_result["archive_sha256"],
        canonical_payload_fingerprint=preview_result["canonical_payload_fingerprint"],
        schema_version=preview_result["schema_version"],
        target_persona_id=persona_id,
        bundle_summary=preview_result["bundle_summary"],
        proposed_plan=preview_result["proposed_plan"],
        required_choices=preview_result["required_choices"],
    )

    imported = PersonaVisualPackImporter(
        db=db_instance,
        repo=repo,
        user_id="user-1",
    ).import_preview(
        preview_id=str(preview["id"]),
        target_persona_id=persona_id,
        trust_mode="untrusted_import",
        progress=_fail_completed_progress,
    )

    pack = db_instance.get_persona_visual_pack(
        pack_id=imported["pack_id"],
        persona_id=persona_id,
        user_id="user-1",
    )
    assets = db_instance.list_persona_visual_assets(
        pack_id=imported["pack_id"],
        persona_id=persona_id,
        user_id="user-1",
    )
    assert imported["status"] == "imported"  # nosec B101
    assert pack is not None  # nosec B101
    assert pack["title"] == "Terminal Tile"  # nosec B101
    assert pack["status"] == "draft"  # nosec B101
    assert len(assets) == 1  # nosec B101
    assert assets[0]["asset_role"] == "sprite_sheet"  # nosec B101
    assert assets[0]["width"] == 1536  # nosec B101
    assert assets[0]["height"] == 1872  # nosec B101
    validate_destination.assert_called_once()
    assert validate_destination.call_args.kwargs["available_asset_ids"] == {assets[0]["id"]}
    assert assets[0]["mime_type"] == f"image/{suffix}"
    idle_frame = pack["manifest"]["animations"]["idle-loop"]["frames"][0]
    assert idle_frame["asset_id"] == assets[0]["id"]  # nosec B101
    assert idle_frame["region"] == {"x": 0, "y": 0, "width": 192, "height": 208}  # nosec B101
    assert pack["manifest"]["states"]["tool_running"]["animation_id"] == "codex-running-loop"  # nosec B101
    assert pack["manifest"]["states"]["moving_right"]["animation_id"] == "codex-moving-right-loop"  # nosec B101
    assert pack["manifest"]["states"]["moving_left"]["animation_id"] == "codex-moving-left-loop"  # nosec B101
    assert "moving_right" in pack["manifest"]["state_catalog"]  # nosec B101
    assert "moving_left" in pack["manifest"]["state_catalog"]  # nosec B101


def test_import_commit_codex_pet_cleans_up_failed_manifest_update(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.importer import (
        PersonaVisualPackImporter,
    )

    _patch_visuals_dir(monkeypatch, tmp_path / "visuals")
    persona_id = db_instance.create_persona_profile({"user_id": "user-1", "name": "Codex Pet Target"})
    archive_path = _codex_pet_archive(tmp_path)
    preview_result = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id=persona_id,
    )
    repo = PersonaVisualPortabilityRepository.initialized(db_instance)
    preview = repo.create_import_preview(
        owner_user_id="user-1",
        job_id="job-preview-codex-pet-cleanup",
        status="completed",
        stage="completed",
        archive_path=str(archive_path),
        archive_sha256=preview_result["archive_sha256"],
        canonical_payload_fingerprint=preview_result["canonical_payload_fingerprint"],
        schema_version=preview_result["schema_version"],
        target_persona_id=persona_id,
        bundle_summary=preview_result["bundle_summary"],
        proposed_plan=preview_result["proposed_plan"],
        required_choices=preview_result["required_choices"],
    )
    original_update = db_instance.update_persona_visual_pack_manifest

    def fail_manifest_update(*args: object, **kwargs: object) -> object:
        if kwargs.get("persona_id") == persona_id:
            raise RuntimeError("injected manifest failure")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(db_instance, "update_persona_visual_pack_manifest", fail_manifest_update)

    with pytest.raises(RuntimeError, match="injected manifest failure"):
        PersonaVisualPackImporter(
            db=db_instance,
            repo=repo,
            user_id="user-1",
        ).import_preview(
            preview_id=str(preview["id"]),
            target_persona_id=persona_id,
            trust_mode="untrusted_import",
        )

    active_packs = db_instance.list_persona_visual_packs(
        persona_id=persona_id,
        user_id="user-1",
    )
    deleted_packs = db_instance.list_persona_visual_packs(
        persona_id=persona_id,
        user_id="user-1",
        include_deleted=True,
    )
    asset_rows = db_instance.execute_query(
        """
        SELECT deleted
          FROM persona_visual_assets
         WHERE persona_id = ?
           AND user_id = ?
        """,
        (persona_id, "user-1"),
    ).fetchall()
    assert active_packs == []  # nosec B101
    assert len(deleted_packs) == 1  # nosec B101
    assert deleted_packs[0]["deleted"] is True  # nosec B101
    assert len(asset_rows) == 1  # nosec B101
    assert bool(asset_rows[0]["deleted"]) is True  # nosec B101


@pytest.mark.parametrize(
    "behavior",
    [
        {"schema_version": 2, "entries": []},
        [],
        {
            "schema_version": 1,
            "entries": [{
                "state": "ambient.missing",
                "trigger": "ambient",
                "category": "idle_variant",
            }],
        },
    ],
)
def test_native_import_preview_rejects_invalid_companion_behavior(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    behavior: object,
) -> None:
    source_persona_id, source_pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    export_result = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    ).export_pack(
        persona_id=source_persona_id,
        pack_id=str(source_pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    archive_path = _rewrite_native_behavior(
        export_result.archive_path,
        tmp_path / "invalid-behavior.tldw-persona-vpack",
        behavior,
    )

    with pytest.raises(ValueError, match="malformed_companion_behavior"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive_path,
            owner_user_id="user-1",
        )


def test_native_export_import_preserves_canonical_companion_behavior(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_persona_id, source_pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    export_result = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    ).export_pack(
        persona_id=source_persona_id,
        pack_id=str(source_pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    target_persona_id = db_instance.create_persona_profile(
        {"user_id": "user-1", "name": "Native Import Target"}
    )
    imported = _commit_native_archive(
        db_instance,
        archive_path=export_result.archive_path,
        target_persona_id=target_persona_id,
        job_id="job-preview-native-behavior",
    )

    assert imported["pack"]["companion_behavior"] == {
        "schema_version": 1,
        "entries": [{
            "state": "idle",
            "trigger": "ambient",
            "category": "idle_variant",
            "suggested_weight": 1,
        }],
    }
    assert type(imported["pack"]["companion_behavior"]["entries"][0]["suggested_weight"]) is float


def test_native_export_import_accepts_archive_without_companion_behavior(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_persona_id, source_pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    export_result = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    ).export_pack(
        persona_id=source_persona_id,
        pack_id=str(source_pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    archive_path = _rewrite_native_behavior(
        export_result.archive_path,
        tmp_path / "legacy-no-behavior.tldw-persona-vpack",
        _REMOVE_BEHAVIOR,
    )
    target_persona_id = db_instance.create_persona_profile(
        {"user_id": "user-1", "name": "Legacy Native Import Target"}
    )

    imported = _commit_native_archive(
        db_instance,
        archive_path=archive_path,
        target_persona_id=target_persona_id,
        job_id="job-preview-native-no-behavior",
    )

    assert imported["pack"]["companion_behavior"] is None


@pytest.mark.parametrize("failure", ["second_asset", "manifest", "replacing_draft"])
def test_native_import_can_retry_after_staging_failure(
    failure: str,
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
        PersonaVisualPortabilityRepository,
    )
    from tldw_Server_API.app.core.Persona.visual_portability.importer import (
        PersonaVisualPackImporter,
    )

    _patch_visuals_dir(monkeypatch, tmp_path / "visuals")
    source_persona_id, source_pack, _source_asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "source-visuals",
        monkeypatch=monkeypatch,
    )
    PersonaVisualService(db_instance).create_asset_from_upload(
        persona_id=source_persona_id, user_id="user-1", pack_id=str(source_pack["id"]),
        content=_png_bytes(width=3), mime_type="image/png", original_filename="second.png",
        asset_role="frame",
    )
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )
    export_result = exporter.export_pack(
        persona_id=source_persona_id,
        pack_id=str(source_pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    target_persona_id = db_instance.create_persona_profile({"user_id": "user-1", "name": "Native Import Target"})
    original = db_instance.create_persona_visual_pack(
        persona_id=target_persona_id, user_id="user-1", title=str(source_pack["title"]),
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames", "states": {}, "animations": {}},
    )
    preview_result = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=export_result.archive_path,
        owner_user_id="user-1",
        target_persona_id=target_persona_id,
        target_packs=[original],
    )
    repo = PersonaVisualPortabilityRepository.initialized(db_instance)
    preview = repo.create_import_preview(
        owner_user_id="user-1",
        job_id="job-preview-native-cleanup",
        status="completed",
        stage="completed",
        archive_path=str(export_result.archive_path),
        archive_sha256=preview_result["archive_sha256"],
        canonical_payload_fingerprint=preview_result["canonical_payload_fingerprint"],
        schema_version=preview_result["schema_version"],
        target_persona_id=target_persona_id,
        bundle_summary=preview_result["bundle_summary"],
        proposed_plan=preview_result["proposed_plan"],
        required_choices=preview_result["required_choices"],
        conflicts=preview_result["conflicts"],
    )
    importer = PersonaVisualPackImporter(db=db_instance, repo=repo, user_id="user-1")
    arguments = {
        "preview_id": str(preview["id"]), "target_persona_id": target_persona_id,
        "trust_mode": "untrusted_import", "target_mode": "replace_draft",
        "target_pack_id": str(original["id"]), "conflict_choice_explicit": True,
    }
    uploads = 0
    upload = importer.service.create_asset_from_upload

    def fail_second_upload(**kwargs):
        nonlocal uploads
        uploads += 1
        if uploads == 2:
            raise OSError("second_asset")
        return upload(**kwargs)

    def fail_manifest(**kwargs):
        raise OSError("manifest")

    def progress(stage, payload):
        if stage == "replacing_draft" and failure == stage:
            raise OSError(stage)

    with monkeypatch.context() as patch:
        if failure == "second_asset":
            patch.setattr(importer.service, "create_asset_from_upload", fail_second_upload)
        elif failure == "manifest":
            patch.setattr(db_instance, "update_persona_visual_pack_payload", fail_manifest)
        with pytest.raises(OSError, match=failure):
            importer.import_preview(**arguments, progress=progress)

    def visible_packs():
        return db_instance.list_persona_visual_packs(persona_id=target_persona_id, user_id="user-1")

    assert [row["id"] for row in visible_packs()] == [original["id"]]
    staged, = [
        row for row in db_instance.list_persona_visual_packs(
            persona_id=target_persona_id, user_id="user-1", include_deleted=True,
        ) if row["id"] != original["id"]
    ]
    assert staged["deleted"]
    assert db_instance.list_persona_visual_assets(
        persona_id=target_persona_id, pack_id=staged["id"], user_id="user-1",
    ) == []
    result = importer.import_preview(**arguments, progress=_fail_completed_progress)
    assert [row["id"] for row in visible_packs()] == [result["pack_id"]]
    assert len(db_instance.list_persona_visual_assets(
        persona_id=target_persona_id, pack_id=result["pack_id"], user_id="user-1",
    )) == 2


def test_import_preview_reports_v2_live2d_renderer_diagnostics_without_activation(
    tmp_path: Path,
) -> None:
    assets, asset_files = _live2d_preview_assets()
    archive_path = _renderer_preview_archive(
        tmp_path,
        title="Live2D Preview",
        visual_manifest=_live2d_v2_manifest(),
        assets=assets,
        asset_files=asset_files,
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    renderer_preview = preview["proposed_plan"]["renderer_import_preview"]
    assert preview["status"] == "blocked"  # nosec B101
    assert preview["bundle_summary"]["renderer_type"] == "live2d"  # nosec B101
    assert preview["proposed_plan"]["commit_eligible"] is False  # nosec B101
    assert preview["proposed_plan"]["activation_eligible"] is False  # nosec B101
    assert renderer_preview["status"] == "unsupported_renderer"  # nosec B101
    assert renderer_preview["setup_status"] == "unsupported_renderer"  # nosec B101
    assert renderer_preview["can_commit"] is False  # nosec B101
    assert renderer_preview["activation_eligible"] is False  # nosec B101
    assert "runtime_adapter_not_implemented" in renderer_preview["blockers"]  # nosec B101
    assert renderer_preview["normalized_role_categories"]["fallback_preview"] == ["asset-fallback"]  # nosec B101
    assert renderer_preview["normalized_role_categories"]["source_manifest"] == ["asset-model"]  # nosec B101


@pytest.mark.parametrize("manifest_version", [2.0, "+2"])
def test_import_preview_routes_integer_like_v2_manifest_versions_to_renderer_diagnostics(
    tmp_path: Path,
    manifest_version: object,
) -> None:
    assets, asset_files = _live2d_preview_assets()
    visual_manifest = _live2d_v2_manifest()
    visual_manifest["manifest_version"] = manifest_version
    archive_path = _renderer_preview_archive(
        tmp_path,
        title=f"Live2D Version {manifest_version}",
        visual_manifest=visual_manifest,
        assets=assets,
        asset_files=asset_files,
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    renderer_preview = preview["proposed_plan"]["renderer_import_preview"]
    assert preview["status"] == "blocked"  # nosec B101
    assert renderer_preview["manifest_version"] == 2  # nosec B101
    assert renderer_preview["status"] == "unsupported_renderer"  # nosec B101


def test_import_preview_reports_v2_missing_required_role_category(
    tmp_path: Path,
) -> None:
    assets, asset_files = _live2d_preview_assets(include_fallback=False)
    archive_path = _renderer_preview_archive(
        tmp_path,
        title="Live2D Missing Fallback",
        visual_manifest=_live2d_v2_manifest(),
        assets=assets,
        asset_files=asset_files,
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    renderer_preview = preview["proposed_plan"]["renderer_import_preview"]
    assert preview["status"] == "blocked"  # nosec B101
    assert "missing_required_role_category:fallback_preview" in renderer_preview["blockers"]  # nosec B101
    assert renderer_preview["normalized_role_categories"]["fallback_preview"] == []  # nosec B101
    assert renderer_preview["normalized_role_categories"]["source_manifest"] == ["asset-model"]  # nosec B101


def test_import_preview_reports_v2_unknown_renderer_safely(
    tmp_path: Path,
) -> None:
    visual_manifest = {
        "manifest_version": 2,
        "renderer_type": "unknown\nrenderer\\token",
        "renderer_contract_version": 1,
        "states": {},
        "animations": {},
    }
    archive_path = _renderer_preview_archive(
        tmp_path,
        title="Unknown Renderer Preview",
        visual_manifest=visual_manifest,
        assets=[],
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    renderer_preview = preview["proposed_plan"]["renderer_import_preview"]
    assert preview["status"] == "blocked"  # nosec B101
    assert preview["proposed_plan"]["commit_eligible"] is False  # nosec B101
    assert renderer_preview["status"] == "unsupported_renderer"  # nosec B101
    assert renderer_preview["blockers"] == ["unknown_renderer:unknown\\nrenderer\\\\token"]  # nosec B101
    assert "\n" not in renderer_preview["blockers"][0]  # nosec B101


def test_import_preview_counts_null_v2_manifest_sections_as_empty(
    tmp_path: Path,
) -> None:
    assets, asset_files = _live2d_preview_assets()
    visual_manifest = _live2d_v2_manifest()
    visual_manifest["states"] = None
    visual_manifest["animations"] = None
    archive_path = _renderer_preview_archive(
        tmp_path,
        title="Live2D Null Sections",
        visual_manifest=visual_manifest,
        assets=assets,
        asset_files=asset_files,
    )

    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id="target-persona",
    )

    assert preview["status"] == "blocked"  # nosec B101
    assert preview["bundle_summary"]["state_count"] == 0  # nosec B101
    assert preview["bundle_summary"]["animation_count"] == 0  # nosec B101


def test_import_preview_rejects_unsupported_renderer_type_in_visual_manifest(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_id, pack, _asset = _create_pack_with_asset(
        db_instance,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    exporter = PersonaVisualPackExporter(
        db=db_instance,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    )
    result = exporter.export_pack(
        persona_id=persona_id,
        pack_id=str(pack["id"]),
        options=PersonaVisualPackExportOptions(),
    )
    mutated_archive_path = tmp_path / "unsupported-renderer.tldw-persona-vpack"

    with zipfile.ZipFile(result.archive_path, "r") as source_archive:
        pack_payload = json.loads(source_archive.read("metadata/pack.json"))
        pack_payload["pack"]["visual_manifest"]["renderer_type"] = "live2d"
        mutated_pack_bytes = json.dumps(
            pack_payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        checksums = json.loads(source_archive.read(CHECKSUMS_PATH))
        checksums["metadata/pack.json"] = sha256_bytes(mutated_pack_bytes)
        mutated_checksums_bytes = json.dumps(
            dict(sorted(checksums.items())),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")

        with zipfile.ZipFile(mutated_archive_path, "w", compression=zipfile.ZIP_DEFLATED) as target_archive:
            for member in source_archive.infolist():
                if member.filename == "metadata/pack.json":
                    target_archive.writestr(member.filename, mutated_pack_bytes)
                elif member.filename == CHECKSUMS_PATH:
                    target_archive.writestr(member.filename, mutated_checksums_bytes)
                else:
                    target_archive.writestr(member, source_archive.read(member.filename))

    with pytest.raises(ValueError, match="malformed_visual_manifest"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=mutated_archive_path,
            owner_user_id="user-1",
            target_persona_id=persona_id,
        )


def _credited_archive(
    db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artwork: dict[str, Any],
    *,
    extension: dict[str, Any] | None = None,
    carrier: str | None = None,
    context: object = ...,
    title: str | None = None,
    compression: int = zipfile.ZIP_DEFLATED,
) -> Path:
    """Build a native archive with the same credit carrier as collection packs."""
    persona_id, pack, _ = _create_pack_with_asset(
        db,
        visuals_root=tmp_path / "visuals",
        monkeypatch=monkeypatch,
    )
    exported = PersonaVisualPackExporter(
        db=db,
        user_id="user-1",
        staging_root=tmp_path / "exports",
    ).export_pack(persona_id=persona_id, pack_id=pack["id"], options=PersonaVisualPackExportOptions())
    with zipfile.ZipFile(exported.archive_path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    payload = json.loads(entries["metadata/pack.json"])
    payload["pack"]["source_context"] = {
        "artwork": _json_bytes(artwork).decode() if carrier is None else carrier,
        "unrelated_private_context": "must not be copied",
    }
    if extension is not None:
        payload["pack"]["visual_manifest"]["tldw/artwork"] = extension
    if context is not Ellipsis:
        payload["pack"]["source_context"] = context
    if title is not None:
        payload["pack"]["title"] = title
    entries["metadata/pack.json"] = _json_bytes(payload)
    entries[CHECKSUMS_PATH] = _json_bytes(
        {name: sha256_bytes(content) for name, content in entries.items() if name != CHECKSUMS_PATH}
    )
    path = tmp_path / "credited.tldw-persona-vpack"
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path


@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_direct_buddy_import_rejects_unsupported_zip_compression(
    db_instance, tmp_path, monkeypatch, compression
):
    from tldw_Server_API.app.core.Buddy.native_pack import read_buddy_archive

    archive = _credited_archive(
        db_instance, tmp_path, monkeypatch, ARTWORK_CREDITS, compression=compression
    )
    with archive.open("rb") as handle, pytest.raises(ValueError, match="ZIP compression"):
        read_buddy_archive(handle)


@pytest.mark.parametrize("metadata", [chr(0xD800), float("inf")], ids=["unicode", "nonfinite"])
def test_buddy_snapshot_rejects_invalid_json_metadata(db_instance, tmp_path, monkeypatch, metadata):
    from tldw_Server_API.app.core.Buddy.service import BuddyService

    monkeypatch.setattr(
        DatabasePaths, "get_user_base_directory", staticmethod(lambda user_id: tmp_path / user_id)
    )
    service = BuddyService(db_instance, "user-1")
    manifest = {**_valid_manifest("asset"), "extensions": {"caption": metadata}}

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        service._create_snapshot(
            name="Invalid metadata",
            manifest=manifest,
            source_assets=[("asset", _png_bytes(), "image/png")],
            attribution={},
        )
    assert service.list_profiles(limit=10, offset=0) == {"buddies": []}
    assert not list((tmp_path / "user-1").rglob("*.png"))


@pytest.mark.parametrize("depth", [300, 800])
def test_buddy_snapshot_rejects_excessive_manifest_nesting(db_instance, depth):
    from tldw_Server_API.app.core.Buddy.service import BuddyService

    nested = {}
    for _ in range(depth):
        nested = {"child": nested}
    manifest = {**_valid_manifest("asset"), "extensions": nested}

    with pytest.raises(ValueError, match="nested too deeply"):
        BuddyService(db_instance, "user-1")._validate_snapshot(
            manifest, [("asset", _png_bytes(), "image/png")]
        )


def test_direct_buddy_import_rejects_an_invalid_title_during_review(db_instance, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Buddy.native_pack import read_buddy_archive

    archive = _credited_archive(db_instance, tmp_path, monkeypatch, ARTWORK_CREDITS, title="Bad\x00name")
    with archive.open("rb") as handle, pytest.raises(ValueError, match="invalid name"):
        read_buddy_archive(handle)


@pytest.mark.parametrize(
    "section",
    [
        {"state_catalog": {"mood.focused": {"label": "Focused", "kind": []}}},
        {"fallbacks": {"listening": [{}]}},
        {"animations": {"idle": {**_valid_manifest("a")["animations"]["idle"], "preview_asset_id": []}}},
        {"authored_triggers": [{"id": "a", "source": [], "match": "any", "state": "idle"}]},
        {"authored_triggers": [{"id": "a", "source": "live_state", "match": "any", "state": {}}]},
    ],
)
def test_native_manifest_rejects_non_string_state_fields(section):
    from tldw_Server_API.app.core.Persona.visuals import PersonaVisualManifestError, validate_visual_manifest

    with pytest.raises(PersonaVisualManifestError):
        validate_visual_manifest(
            {**_valid_manifest("a"), **section}, available_asset_ids={"a"}, require_activatable=True
        )


def _commit_archive(db: CharactersRAGDB, archive_path: Path, persona_id: str) -> dict[str, Any]:
    """Preview and commit a credited native archive into a new SQLite draft pack."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
    from tldw_Server_API.app.core.Persona.visual_portability.importer import PersonaVisualPackImporter

    result = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=archive_path,
        owner_user_id="user-1",
        target_persona_id=persona_id,
    )
    repo = PersonaVisualPortabilityRepository.initialized(db)
    preview = repo.create_import_preview(
        owner_user_id="user-1",
        job_id="credits-preview",
        status="completed",
        stage="completed",
        archive_path=str(archive_path),
        target_persona_id=persona_id,
        **{
            key: result[key]
            for key in (
                "archive_sha256",
                "canonical_payload_fingerprint",
                "schema_version",
                "bundle_summary",
                "proposed_plan",
                "required_choices",
            )
        },
    )
    return PersonaVisualPackImporter(db=db, repo=repo, user_id="user-1").import_preview(
        preview_id=preview["id"],
        target_persona_id=persona_id,
        trust_mode="untrusted_import",
    )["pack"]


@pytest.mark.integration
@pytest.mark.parametrize("database", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_direct_buddy_import_reviews_and_saves_owned_artwork(database, request, tmp_path, monkeypatch):
    """Install credited artwork through the same independent API on both databases."""
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_request_user
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import buddies
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware

    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if database == "postgres"
        else None
    )
    db = CharactersRAGDB(tmp_path / "direct-import.db", "direct-import", backend=backend)
    try:
        monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(lambda user_id: tmp_path / user_id))
        archive = _credited_archive(db, tmp_path, monkeypatch, ARTWORK_CREDITS)
        app = FastAPI()
        app.add_middleware(ChaChaOperationMiddleware)
        app.include_router(buddies.router, prefix="/api/v1/buddies")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="import-owner")
        app.dependency_overrides[check_rate_limit] = lambda: None
        path = "/api/v1/buddies"
        files = {"archive": (archive.name, archive.read_bytes(), "application/zip")}
        with TestClient(app) as client:
            review = client.post(f"{path}/import-preview", files=files)
            assert review.status_code == 200, review.text
            assert review.json()["artwork"] == ARTWORK_CREDITS
            assert review.json()["asset_count"] == 1
            assert client.get(path).json() == {"buddies": []}

            invalid = b"Invalid archive"
            rejected = client.post(
                f"{path}/import",
                files={"archive": ("invalid.tldw-persona-vpack", invalid, "application/zip")},
                data={"reviewed_sha256": sha256_bytes(invalid)},
            )
            assert rejected.status_code == 422
            assert client.get(path).json() == {"buddies": []}

            changed = client.post(f"{path}/import", files=files, data={"reviewed_sha256": "0" * 64})
            assert changed.status_code == 409
            assert client.get(path).json() == {"buddies": []}

            imported = client.post(
                f"{path}/import", files=files, data={"reviewed_sha256": review.json()["archive_sha256"]}
            )
            assert imported.status_code == 201, imported.text
            profile = imported.json()
            assert profile["optional_persona_id"] is None
            assert profile["attribution"]["artwork"] == ARTWORK_CREDITS
            assert profile["manifest"]["states"]["idle"]
            assert client.get(profile["assets"][0]["content_url"]).content == _png_bytes()
            assert client.get(f"{path}/attachment").json()["attachment"] is None

            app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="other-owner")
            assert client.get(profile["assets"][0]["content_url"]).status_code == 404
    finally:
        db.close_connection()


def test_artwork_credits_survive_import_copy_source_deletion_and_export(
    db_instance: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve exact credits and bytes across import, owned copy and native export."""
    from tldw_Server_API.app.api.v1.schemas.buddies import BuddyCreate
    from tldw_Server_API.app.core.Buddy.service import BuddyService

    db = db_instance
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(lambda user_id: tmp_path))
    archive = _credited_archive(db, tmp_path, monkeypatch, ARTWORK_CREDITS)
    target = db.create_persona_profile({"user_id": "user-1", "name": "Imported credits"})
    pack = _commit_archive(db, archive, target)
    assert pack["manifest"].get("tldw/artwork") == ARTWORK_CREDITS
    service = BuddyService(db, "user-1")
    buddy = service.create(
        BuddyCreate(
            name="Independent credited art",
            optional_persona_id=None,
            source={"kind": "persona_pack", "persona_id": target, "pack_id": pack["id"]},
        )
    )
    assert buddy["attribution"]["artwork"] == ARTWORK_CREDITS
    exported = PersonaVisualPackExporter(
        db=db,
        user_id="user-1",
        staging_root=tmp_path / "roundtrip",
    ).export_pack(persona_id=target, pack_id=pack["id"], options=PersonaVisualPackExportOptions())
    with zipfile.ZipFile(exported.archive_path) as archive:
        payload = json.loads(archive.read("metadata/pack.json"))["pack"]
        assert payload["source_context"] == {"artwork": _json_bytes(ARTWORK_CREDITS).decode()}
        assert "tldw/artwork" not in payload["visual_manifest"]
        assert b"must not be copied" not in archive.read("metadata/pack.json")
    assert (
        db.get_persona_visual_pack(pack_id=pack["id"], persona_id=target, user_id="user-1")["manifest"]["tldw/artwork"]
        == ARTWORK_CREDITS
    )
    restored_target = db.create_persona_profile({"user_id": "user-1", "name": "Round trip"})
    restored = _commit_archive(db, exported.archive_path, restored_target)
    assert restored["manifest"]["tldw/artwork"] == ARTWORK_CREDITS
    profile = db.get_persona_profile(target, user_id="user-1")
    db.soft_delete_persona_profile(persona_id=target, user_id="user-1", expected_version=profile["version"])
    assert service.get(buddy["id"])["attribution"]["artwork"] == ARTWORK_CREDITS
    assert service.read_asset(buddy["id"], buddy["assets"][0]["id"])[0] == _png_bytes()


@pytest.mark.parametrize(
    "changes",
    [
        {"version": True},
        {"version": 2},
        {"policy": "execute this"},
        {"notices": "x" * (64 * 1024 + 1)},
        {"creator": "x" * 513},
        {"creator": "bad\u0000credit"},
        {"source_url": "https://user:password@example.com/art"},
        {"source_url": "file:///private/art"},
        {"source_url": "https://127.0.0.1/art"},
    ],
)
def test_import_preview_rejects_invalid_artwork_credits(
    db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    """Reject unsupported or unsafe records before a pack can be imported."""
    archive = _credited_archive(db_instance, tmp_path, monkeypatch, {**ARTWORK_CREDITS, **changes})
    with pytest.raises(PersonaArtworkValidationError, match="artwork"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive,
            owner_user_id="user-1",
            target_persona_id="target",
        )


@pytest.mark.parametrize(
    "carrier", ["{}", "not JSON", "[]", " " + _json_bytes(ARTWORK_CREDITS).decode(), "x" * (512 * 1024 + 1)]
)
def test_import_preview_rejects_malformed_artwork_carrier(
    db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, carrier: str
) -> None:
    """Reject malformed and oversized canonical credit carriers."""
    archive = _credited_archive(db_instance, tmp_path, monkeypatch, ARTWORK_CREDITS, carrier=carrier)
    with pytest.raises(PersonaArtworkValidationError, match="artwork"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive,
            owner_user_id="user-1",
            target_persona_id="target",
        )


def test_import_preview_rejects_conflicting_artwork_carriers(
    db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject contradictory credit claims in otherwise valid carriers."""
    archive = _credited_archive(
        db_instance,
        tmp_path,
        monkeypatch,
        ARTWORK_CREDITS,
        extension={**ARTWORK_CREDITS, "creator": "different creator"},
    )
    with pytest.raises(PersonaArtworkValidationError, match="artwork_attribution_conflict"):
        PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive,
            owner_user_id="user-1",
            target_persona_id="target",
        )


def test_manifest_edits_cannot_bypass_artwork_validation() -> None:
    """Apply the artwork contract to direct visual-manifest edits as well as imports."""
    from tldw_Server_API.app.core.Persona.visuals import PersonaVisualManifestError, validate_visual_manifest

    manifest = {**_valid_manifest("asset"), "tldw/artwork": {**ARTWORK_CREDITS, "policy": "run"}}
    with pytest.raises(PersonaVisualManifestError, match="artwork"):
        validate_visual_manifest(manifest, available_asset_ids={"asset"}, require_activatable=True)


@pytest.mark.parametrize("context", [None, [], "legacy context", {"unrelated": "context"}])
def test_credit_free_legacy_source_context_remains_importable(
    db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: object
) -> None:
    """Keep unrelated legacy source context from preventing credit-free imports."""
    archive = _credited_archive(db_instance, tmp_path, monkeypatch, ARTWORK_CREDITS, context=context)
    target = db_instance.create_persona_profile({"user_id": "user-1", "name": "Credit-free import"})
    pack = _commit_archive(db_instance, archive, target)
    assert "tldw/artwork" not in pack["manifest"]


def test_export_fingerprint_includes_artwork_credits(
    db_instance: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Change export identity when only the authored credits change."""
    archive = _credited_archive(db_instance, tmp_path, monkeypatch, ARTWORK_CREDITS)
    target = db_instance.create_persona_profile({"user_id": "user-1", "name": "Credited fingerprint"})
    pack = _commit_archive(db_instance, archive, target)
    exporter = PersonaVisualPackExporter(db=db_instance, user_id="user-1", staging_root=tmp_path / "exports")
    first = exporter.export_pack(persona_id=target, pack_id=pack["id"], options=PersonaVisualPackExportOptions())
    manifest = {**pack["manifest"], "tldw/artwork": {**ARTWORK_CREDITS, "creator": "Updated attribution"}}
    db_instance.update_persona_visual_pack_manifest(
        pack_id=pack["id"],
        persona_id=target,
        user_id="user-1",
        manifest=manifest,
    )
    second = exporter.export_pack(persona_id=target, pack_id=pack["id"], options=PersonaVisualPackExportOptions())
    assert first.canonical_payload_fingerprint != second.canonical_payload_fingerprint


@pytest.mark.integration
def test_postgres_artwork_snapshot_and_native_export(
    pg_database_config: DatabaseConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain PostgreSQL snapshot credits and export JSON-compatible timestamps."""
    from tldw_Server_API.app.api.v1.schemas.buddies import BuddyCreate
    from tldw_Server_API.app.core.Buddy.service import BuddyService
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", "artwork-pg-test", backend=backend)
    try:
        monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(lambda user_id: tmp_path))
        persona, pack, asset = _create_pack_with_asset(db, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch)
        manifest = {**_valid_manifest(asset["id"]), "tldw/artwork": ARTWORK_CREDITS}
        db.update_persona_visual_pack_manifest(
            pack_id=pack["id"], persona_id=persona, user_id="user-1", manifest=manifest
        )
        buddy = BuddyService(db, "user-1").create(
            BuddyCreate(
                name="PostgreSQL credited art",
                source={"kind": "persona_pack", "persona_id": persona, "pack_id": pack["id"]},
            )
        )
        assert buddy["attribution"]["artwork"] == ARTWORK_CREDITS
        exported = PersonaVisualPackExporter(db=db, user_id="user-1", staging_root=tmp_path / "exports").export_pack(
            persona_id=persona,
            pack_id=pack["id"],
            options=PersonaVisualPackExportOptions(),
        )
        with zipfile.ZipFile(exported.archive_path) as archive:
            payload = json.loads(archive.read("metadata/pack.json"))["pack"]
            assets = json.loads(archive.read("metadata/assets.json"))["assets"]
            assert payload["source_context"] == {"artwork": _json_bytes(ARTWORK_CREDITS).decode()}
            assert "tldw/artwork" not in payload["visual_manifest"]
            assert isinstance(payload["created_at"], str)
            assert isinstance(assets[0]["created_at"], str)
            assert archive.read(assets[0]["asset_path"]) == _png_bytes()
        assert (
            PersonaVisualPackImportPreviewer().create_preview(
                archive_path=exported.archive_path,
                owner_user_id="user-1",
                target_persona_id="target",
            )["validation_warnings"]
            == []
        )
    finally:
        db.close_connection()


@pytest.mark.parametrize("failure", ["validate_archive_members", "sha256_file", "completed"])
def test_export_removes_staged_archive_on_final_failure(db_instance, tmp_path, monkeypatch, failure):
    from unittest.mock import create_autospec

    staging = tmp_path / "exports"
    from tldw_Server_API.app.core.Persona.visual_portability import exporter as module

    persona_id, pack, _ = _create_pack_with_asset(db_instance, visuals_root=tmp_path / "visuals", monkeypatch=monkeypatch)
    exporter = PersonaVisualPackExporter(db=db_instance, user_id="user-1", staging_root=staging)

    error = RuntimeError(failure)

    def progress(stage, detail):
        if stage == failure:
            raise error

    if failure != "completed":
        monkeypatch.setattr(module, failure, create_autospec(getattr(module, failure), side_effect=error))
    with pytest.raises(RuntimeError, match=failure) as raised:
        exporter.export_pack(
            persona_id=persona_id, pack_id=str(pack["id"]), options=PersonaVisualPackExportOptions(), progress=progress,
        )
    assert raised.value is error
    assert list(staging.iterdir()) == []
