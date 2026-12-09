"""Exercise the native video contract through the shared Persona validator."""

from copy import deepcopy

import pytest

from tldw_Server_API.app.core.Persona.visual_manifest_assets import (
    collect_visual_manifest_asset_ids,
    remap_visual_manifest_assets,
)
from tldw_Server_API.app.core.Persona.visual_renderer_capabilities import (
    get_persona_visual_renderer_capability,
)
from tldw_Server_API.app.core.Persona.visuals import (
    VISUAL_STATE_IDS,
    PersonaVisualManifestError,
    resolved_visual_state_ids,
    validate_visual_manifest,
)

pytestmark = pytest.mark.unit


def _manifest() -> dict:
    """Give each built-in state the same reviewed still and idle a video."""
    return {
        "renderer_type": "video_clips",
        "manifest_version": 1,
        "states": {"idle": {"animation_id": "loop"}, "reaction.click": {"animation_id": "loop"}},
        "animations": {
            "loop": {
                "asset_id": "webm",
                "preview_asset_id": "poster",
                "loop": True,
                "alignment": {"baseline": 0.9},
            }
        },
        "fallback_manifest": {
            "renderer_type": "sprite_frames",
            "manifest_version": 1,
            "states": {state: {"animation_id": "still"} for state in VISUAL_STATE_IDS},
            "animations": {"still": {"frame_rate": 1, "frames": [{"asset_id": "png"}]}},
        },
    }


def _validate(manifest: dict) -> dict:
    """Invoke the same dispatch used by review, activation, and import."""
    return validate_visual_manifest(
        manifest,
        available_asset_ids={"webm", "png", "poster"},
        require_activatable=True,
    ).manifest


def test_video_dispatch_resolves_native_and_fallback_states() -> None:
    """A valid video pack exposes built-in fallbacks plus native actions."""
    manifest = _validate(_manifest())
    assert resolved_visual_state_ids(manifest) == VISUAL_STATE_IDS | {"reaction.click"}
    assert manifest["animations"]["loop"].get("mirror_safe", False) is False
    capability = get_persona_visual_renderer_capability("video_clips")
    assert capability is not None
    assert capability.can_activate and capability.requires_static_fallback
    assert "video_clip" in capability.supported_asset_roles


@pytest.mark.parametrize(
    ("target", "key", "value", "message"),
    [
        ("manifest", "manifest_version", True, "manifest_version"),
        ("manifest", "manifest_version", 2, "manifest_version"),
        ("manifest", "states", {}, "idle"),
        ("animation", "asset_id", "unknown", "asset"),
        ("animation", "asset_id", " webm ", "asset"),
        ("animation", "loop", 1, "loop"),
        ("animation", "alignment", {"baseline": 1.25}, "baseline"),
        ("animation", "audio", False, "audio"),
        ("fallback", "renderer_type", "video_clips", "sprite_frames"),
        ("fallback", "states", {"idle": {"animation_id": "still"}}, "offline"),
        ("fallback", "video", {"asset_id": "webm"}, "fallback"),
        ("fallback_animation", "loop", "false", "fallback"),
        ("fallback_animation", "frame_rate", True, "fallback"),
        (
            "fallback_animation",
            "frames",
            [
                {"asset_id": "png", "region": {"x": 0, "y": 0, "width": 1, "height": 1, "side": 3}},
            ],
            "fallback",
        ),
    ],
)
def test_video_rejects_invalid_manifest_parts(
    target: str,
    key: str,
    value: object,
    message: str,
) -> None:
    """Invalid clip metadata or incomplete fallback cannot reach review."""
    manifest = _manifest()
    obj = {
        "manifest": manifest,
        "animation": manifest["animations"]["loop"],
        "fallback": manifest["fallback_manifest"],
        "fallback_animation": manifest["fallback_manifest"]["animations"]["still"],
    }[target]
    obj[key] = value
    with pytest.raises(PersonaVisualManifestError, match=message):
        _validate(manifest)


def test_video_manifest_asset_traversal_and_remapping_are_complete() -> None:
    """Native clip, poster and nested raster are all linked and remapped."""
    manifest = _manifest()
    original = deepcopy(manifest)
    assert collect_visual_manifest_asset_ids(manifest) == {"webm", "png", "poster"}
    remapped = remap_visual_manifest_assets(manifest, {"webm": "a", "png": "b", "poster": "c"})
    assert collect_visual_manifest_asset_ids(remapped) == {"a", "b", "c"}
    assert manifest == original
