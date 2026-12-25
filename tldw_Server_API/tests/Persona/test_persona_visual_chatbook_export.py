"""Contract and archive tests for the Chatbook raster fallback edition."""

import io
import json
import zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona.visual_portability.exporter import PersonaVisualPackExporter
from tldw_Server_API.app.core.Persona.visual_portability.fingerprints import (
    build_persona_visual_pack_fingerprint,
    sha256_bytes,
)
from tldw_Server_API.app.core.Persona.visual_portability.models import PersonaVisualPackExportOptions
from tldw_Server_API.app.core.Persona.visual_portability.preview import PersonaVisualPackImportPreviewer
from tldw_Server_API.app.core.Persona.visuals import validate_visual_manifest

pytestmark = pytest.mark.unit

_STATES = (
    "idle",
    "wake_armed",
    "listening",
    "thinking",
    "speaking",
    "tool_running",
    "approval_needed",
    "error",
    "offline",
)
_ACTIONS = (
    {"state": "reaction.cheer", "trigger": "click", "category": "reaction"},
    {"state": "idle", "trigger": "ambient", "category": "idle_variant"},
)
# The archive fingerprints source bytes. Equivalent PNG encoders can produce
# different IDAT streams for this same 2x3 translucent pose.
_STILL_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000002000000030806000000b9eade81"
    "0000001549444154789c63b409486960606060600211280c002334017679ec8598"
    "0000000049454e44ae426082"
)
_FRAME_PATH = "assets/persona_visuals/000.png"
_GOLDEN = Path(__file__).parent / "fixtures" / "chatbook" / "video-fallback-golden.tldw-persona-vpack"


def test_chatbook_source_pose_pixels():
    with Image.open(io.BytesIO(_STILL_PNG)) as pose:
        assert pose.mode == "RGBA" and pose.size == (2, 3)  # nosec B101 - pytest assertion
        assert pose.tobytes() == bytes((60, 80, 100, 128)) * 6  # nosec B101 - pytest assertion


@pytest.fixture
def video_pack(tmp_path, monkeypatch):
    """Supply stable pack rows and on-disk asset bytes to the real ZIP exporter."""
    still = _STILL_PNG
    storage = tmp_path / "visuals"
    storage.mkdir()
    monkeypatch.setattr(DatabasePaths, "get_user_persona_visuals_dir", lambda user_id: storage)

    assets = []
    for asset_id, mime, role, payload in (
        ("clip", "video/webm", "video_clip", b"sample clip inventory payload"),
        ("still", "image/png", "still_pose", still),
        ("unreachable", "image/png", "frame", still),
        ("spare", "image/png", "frame", still),
    ):
        filename = f"{asset_id}.data"
        (storage / filename).write_bytes(payload)
        assets.append(
            {
                "id": asset_id,
                "pack_id": "source-pack",
                "persona_id": "source-persona",
                "asset_role": role,
                "mime_type": mime,
                "storage_key": f"persona_visuals/{filename}",
                "original_filename": "file:///private/internal.data",
                "checksum_sha256": sha256_bytes(payload),
                "byte_size": len(payload),
                "width": 2,
                "height": 3,
                "duration_ms": 100 if role == "video_clip" else None,
                "provenance": "converted",
                "created_at": "2026-08-23T12:00:00+00:00",
                "last_modified": "2026-08-23T12:00:00+00:00",
                "version": 1,
            }
        )
    manifest = {
        "renderer_type": "video_clips",
        "manifest_version": 1,
        "states": {
            "idle": {"animation_id": "video"},
            "reaction.cheer": {"animation_id": "video"},
        },
        "animations": {
            "video": {"asset_id": "clip", "loop": False, "alignment": {"baseline": 0.9}},
        },
        "fallback_manifest": {
            "renderer_type": "sprite_frames",
            "manifest_version": 1,
            "states": {state: {"animation_id": "pose"} for state in _STATES if state != "offline"},
            "animations": {
                "pose": {
                    "asset_ids": ["still"],
                    "loop": False,
                    "alignment": {"x": 0.5, "y": 0.9},
                    "preview_frame": 0,
                },
                "orphan": {"frames": [{"asset_id": "unreachable"}]},
            },
            "fallbacks": {"offline": ["idle"]},
        },
    }
    pack = {
        "id": "source-pack",
        "persona_id": "source-persona",
        "title": "Northern Lights",
        "renderer_type": "video_clips",
        "manifest_version": 1,
        "status": "review",
        "manifest": manifest,
        "companion_behavior": {"schema_version": 1, "entries": [dict(action) for action in _ACTIONS]},
        "provenance": "converted",
        "revision_number": 2,
        "version": 1,
    }
    db = SimpleNamespace(
        get_persona_visual_pack=lambda **kwargs: pack,
        list_persona_visual_assets=lambda **kwargs: assets,
    )
    exporter = PersonaVisualPackExporter(db=db, user_id="owner", staging_root=tmp_path / "exports")
    return exporter, pack, assets, storage


def _export_fallback(exporter):
    return exporter.export_pack(
        persona_id="source-persona",
        pack_id="source-pack",
        options=PersonaVisualPackExportOptions(chatbook_fallback=True, include_full_provenance=True),
    )


def _archive_contents(path: Path) -> dict:
    """Verify exact byte inventory and remove only the volatile export timestamp."""
    with zipfile.ZipFile(path) as archive:
        members = {
            name: json.loads(archive.read(name)) if name.endswith(".json") else archive.read(name)
            for name in archive.namelist()
        }
        manifest = members["manifest.json"]
        checksums = members["checksums/sha256.json"]
        assert set(members) == {*checksums, "checksums/sha256.json"}
        assert checksums == {
            name: sha256_bytes(archive.read(name))
            for name in (_FRAME_PATH, "metadata/pack.json", "metadata/assets.json", "manifest.json")
        }
        assert manifest["sections"] == [
            {"path": name, "sha256": checksums[name]} for name in sorted(checksums.keys() - {"manifest.json"})
        ]
        manifest.pop("exported_at")
        checksums.pop("manifest.json")
        return members


def test_chatbook_fallback_matches_golden_archive(video_pack):
    exporter, pack, assets, storage = video_pack
    original_pack, original_assets = deepcopy(pack), deepcopy(assets)
    result = _export_fallback(exporter)
    contents = _archive_contents(result.archive_path)
    assert contents["metadata/pack.json"] == {
        "pack": {
            "source_pack_id": "source-pack",
            "source_persona_id": "source-persona",
            "title": "Northern Lights (Fallback Edition)",
            "renderer_type": "sprite_frames",
            "manifest_version": 1,
            "visual_manifest": {
                "renderer_type": "sprite_frames",
                "manifest_version": 1,
                "states": {state: {"animation_id": "pose"} for state in _STATES},
                "animations": {
                    "pose": {
                        "frames": [{"asset_id": "still"}],
                        "loop": False,
                        "alignment": {"x": 0.5, "y": 0.9},
                        "preview_frame": 0,
                    }
                },
            },
        }
    }
    assert contents["metadata/assets.json"] == {
        "assets": [
            {
                "source_asset_id": "still",
                "asset_role": "still_pose",
                "mime_type": "image/png",
                "width": 2,
                "height": 3,
                "asset_bytes_status": "present",
                "asset_path": _FRAME_PATH,
                "asset_sha256": assets[1]["checksum_sha256"],
                "asset_size_bytes": assets[1]["byte_size"],
            }
        ]
    }
    assert contents[_FRAME_PATH] == (storage / "still.data").read_bytes()
    assert pack == original_pack
    assert assets == original_assets
    assert contents == _archive_contents(_GOLDEN)


def test_chatbook_fallback_records_native_source_and_omissions(video_pack):
    exporter, pack, assets, _ = video_pack
    result = _export_fallback(exporter)
    manifest = validate_visual_manifest(
        pack["manifest"],
        available_asset_ids={"clip", "still", "unreachable"},
        require_activatable=False,
    ).manifest
    native_fingerprint = build_persona_visual_pack_fingerprint({**pack, "manifest": manifest}, assets[:3])
    outer = _archive_contents(result.archive_path)["manifest.json"]
    assert result.source_pack_fingerprint == outer["source_pack_fingerprint"] == native_fingerprint
    assert outer["canonical_payload_fingerprint"] != native_fingerprint
    assert result.omitted_states == ("reaction.cheer",)
    assert result.omitted_actions == _ACTIONS


def test_chatbook_fallback_opens_in_server_import_preview(video_pack):
    exporter, _, _, _ = video_pack
    result = _export_fallback(exporter)
    preview = PersonaVisualPackImportPreviewer().create_preview(
        archive_path=result.archive_path,
        owner_user_id="owner",
        target_persona_id="source-persona",
    )
    assert preview["status"] == "completed"
    summary = preview["bundle_summary"]
    assert summary["source_persona_id"] == "source-persona"
    assert summary["state_count"] == 9
    assert summary["manifest_asset_references"] == ["still"]


@pytest.mark.parametrize(
    "failure",
    ("unresolved_state", "video_fallback", "missing_bytes", "misdeclared_raster", "animated_still"),
)
def test_chatbook_fallback_rejects_incompatible_projection(video_pack, failure):
    exporter, pack, assets, storage = video_pack
    if failure == "unresolved_state":
        pack["manifest"]["fallback_manifest"].pop("fallbacks")
        expected_error = "Unresolved video fallback states: offline"
    elif failure == "video_fallback":
        assets[1]["mime_type"] = "video/webm"
        expected_error = "invalid_chatbook_raster_asset"
    elif failure == "missing_bytes":
        (storage / "still.data").unlink()
        expected_error = "missing_asset_bytes"
    elif failure == "misdeclared_raster":
        payload = (storage / "clip.data").read_bytes()
        (storage / "still.data").write_bytes(payload)
        assets[1]["checksum_sha256"] = sha256_bytes(payload)
        assets[1]["byte_size"] = len(payload)
        expected_error = "invalid_chatbook_raster_asset"
    else:
        image = io.BytesIO()
        frame = Image.new("RGBA", (2, 3), (60, 80, 100, 128))
        second_frame = Image.new("RGBA", (2, 3), (100, 80, 60, 128))
        frame.save(image, format="PNG", save_all=True, append_images=[second_frame], duration=100)
        payload = image.getvalue()
        (storage / "still.data").write_bytes(payload)
        assets[1]["checksum_sha256"] = sha256_bytes(payload)
        assets[1]["byte_size"] = len(payload)
        expected_error = "invalid_chatbook_static_coverage"
    with pytest.raises(ValueError, match=expected_error):
        _export_fallback(exporter)
    assert not list(exporter.staging_root.glob("*.tldw-persona-vpack"))


def test_native_video_archive_keeps_webm_and_companion_behavior(video_pack):
    exporter, pack, _, storage = video_pack
    result = exporter.export_pack(
        persona_id="source-persona",
        pack_id="source-pack",
        options=PersonaVisualPackExportOptions(),
    )
    with zipfile.ZipFile(result.archive_path) as archive:
        assert archive.read("assets/persona_visuals/clip.webm") == (storage / "clip.data").read_bytes()
        native_pack = json.loads(archive.read("metadata/pack.json"))["pack"]
    assert native_pack["visual_manifest"] == pack["manifest"]
    assert native_pack["companion_behavior"] == pack["companion_behavior"]
