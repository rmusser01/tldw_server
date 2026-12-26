from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from tldw_Server_API.app.core.Persona.visual_artwork import ARTWORK_MANIFEST_KEY, validate_artwork_record
from tldw_Server_API.app.core.Persona.visual_renderer_capabilities import (
    get_persona_visual_renderer_capability,
)
from tldw_Server_API.app.core.Persona.visual_video import VideoClipManifest

VISUAL_STATE_IDS = {
    "idle",
    "wake_armed",
    "listening",
    "thinking",
    "speaking",
    "tool_running",
    "approval_needed",
    "error",
    "offline",
}
REQUIRED_VISUAL_STATES = {"idle", "listening", "thinking", "speaking", "error"}
SUPPORTED_TRIGGER_SOURCES = {"live_state", "tool_category", "mcp_runtime", "tool_name"}
SUPPORTED_STATE_CATALOG_KINDS = {
    "tool_variant",
    "reaction",
    "live_variant",
    "mcp_runtime",
    "mood",
    "pack_private",
}

MAX_FRAMES_PER_ANIMATION = 240
MAX_CUSTOM_VISUAL_STATES = 256
MAX_AUTHORED_TRIGGERS = 512
MAX_FALLBACK_DEPTH = 8
MIN_FRAME_DURATION_MS = 16
MAX_FRAME_DURATION_MS = 30_000
MIN_TRIGGER_DURATION_MS = 100
MAX_TRIGGER_DURATION_MS = 30_000
MAX_RENDERER_TYPE_ERROR_LENGTH = 100
MAX_STATE_CATALOG_LABEL_LENGTH = 80
MAX_STATE_CATALOG_DESCRIPTION_LENGTH = 280
MAX_STATE_CATALOG_TAGS = 16
MAX_STATE_CATALOG_TAG_LENGTH = 32
CUSTOM_VISUAL_STATE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_.:-]{0,95}$")
UNSAFE_CUSTOM_STATE_MARKERS = (
    "access_token",
    "api_key",
    "apikey",
    "auth_token",
    "authorization",
    "bearer_token",
    "client_secret",
    "password",
    "passwd",
    "private_key",
    "refresh_token",
    "secret",
    "secret_key",
)
UNSAFE_CUSTOM_STATE_PREFIXES = (
    "env:",
    "file:",
    "ftp:",
    "http:",
    "https:",
    "proc:",
    "ssh:",
)


class PersonaVisualManifestError(ValueError):
    """Raised when a persona visual-pack manifest is invalid."""


@dataclass(frozen=True)
class PersonaVisualManifestValidation:
    manifest: dict[str, Any]
    resolved_required_states: dict[str, str]


@dataclass(frozen=True)
class PersonaVisualValidationResult:
    """Pure validation outcome for activation-only visual requirements."""

    is_valid: bool
    errors: tuple[dict[str, str], ...] = ()


def validate_sprite_static_coverage(
    manifest: Mapping[str, Any],
    assets: Sequence[Mapping[str, Any]],
) -> PersonaVisualValidationResult:
    """Validate deterministic one-frame PNG coverage for all built-in states."""
    manifest_value = dict(manifest)
    manifest_value["states"] = manifest.get("states", {})
    manifest_value["animations"] = manifest.get("animations", {})
    manifest_value["fallbacks"] = manifest.get("fallbacks", {})
    assets_by_id = {str(asset.get("id") or ""): asset for asset in assets}
    errors: list[dict[str, str]] = []
    for state in sorted(VISUAL_STATE_IDS):
        animation_id = _resolve_state(state, manifest_value)
        if not animation_id:
            errors.append({"code": "static_state_unresolved", "state": state})
            continue
        animation = manifest_value["animations"].get(animation_id)
        if not isinstance(animation, Mapping):
            errors.append({"code": "static_state_unresolved", "state": state})
            continue
        asset_id = _static_asset_id(animation)
        asset = assets_by_id.get(asset_id)
        if (
            asset is None
            or asset.get("detected_mime_type") != "image/png"
            or asset.get("decoded_frame_count") != 1
        ):
            errors.append(
                {"code": "static_asset_invalid", "state": state, "asset_id": asset_id}
            )
    return PersonaVisualValidationResult(is_valid=not errors, errors=tuple(errors))


def _static_asset_id(animation: Mapping[str, Any]) -> str:
    """Resolve the preferred static asset identifier for an animation."""
    frames = animation.get("frames")
    if not isinstance(frames, list) or not frames:
        return ""
    preview_frame = animation.get("preview_frame")
    if isinstance(preview_frame, int) and not isinstance(preview_frame, bool):
        if 0 <= preview_frame < len(frames) and isinstance(frames[preview_frame], Mapping):
            return str(frames[preview_frame].get("asset_id") or "")
    preview_asset_id = animation.get("preview_asset_id")
    if isinstance(preview_asset_id, str) and preview_asset_id:
        return preview_asset_id
    first = frames[0]
    return str(first.get("asset_id") or "") if isinstance(first, Mapping) else ""


def validate_visual_manifest(
    manifest: dict[str, Any],
    *,
    available_asset_ids: set[str],
    require_activatable: bool,
    available_asset_dimensions: dict[str, tuple[int, int]] | None = None,
) -> PersonaVisualManifestValidation:
    if isinstance(manifest, dict) and manifest.get("renderer_type") == "video_clips":
        return validate_video_clips_manifest(
            manifest,
            available_asset_ids=available_asset_ids,
            available_asset_dimensions=available_asset_dimensions,
        )
    normalized = _normalize_manifest_shape(
        manifest,
        require_activatable=require_activatable,
    )
    dimensions = available_asset_dimensions or {}

    for animation_id, animation in normalized["animations"].items():
        _validate_animation(
            animation_id,
            animation,
            available_asset_ids=available_asset_ids,
            available_asset_dimensions=dimensions,
        )

    allowed_states = _allowed_visual_state_ids(normalized)
    _validate_state_references(normalized, allowed_states=allowed_states)
    _validate_fallbacks(normalized.get("fallbacks", {}), allowed_states=allowed_states)
    _validate_authored_triggers(
        normalized.get("authored_triggers", []),
        allowed_states=allowed_states,
    )

    resolved_required = {state: _resolve_state(state, normalized) for state in REQUIRED_VISUAL_STATES}
    if require_activatable:
        missing = sorted(state for state, animation_id in resolved_required.items() if not animation_id)
        if missing:
            raise PersonaVisualManifestError("Required visual states do not resolve: " + ", ".join(missing))

    return PersonaVisualManifestValidation(
        manifest=normalized,
        resolved_required_states={
            state: animation_id for state, animation_id in resolved_required.items() if animation_id
        },
    )


def validate_video_clips_manifest(
    manifest: dict[str, Any],
    *,
    available_asset_ids: set[str],
    available_asset_dimensions: dict[str, tuple[int, int]] | None = None,
) -> PersonaVisualManifestValidation:
    """Validate a video manifest and its nine-state strict sprite v1 fallback."""
    if type(manifest.get("manifest_version")) is not int:
        raise PersonaVisualManifestError("Invalid video manifest_version")
    try:
        video = VideoClipManifest.model_validate(manifest)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.errors(include_input=False)[0]["loc"])
        raise PersonaVisualManifestError(f"Invalid video field: {location}") from exc

    fallback = video.fallback_manifest
    if fallback.get("renderer_type") != "sprite_frames" or type(fallback.get("manifest_version")) is not int:
        raise PersonaVisualManifestError("Video fallback must use sprite_frames manifest version 1")
    fallback_validation = validate_visual_manifest(
        fallback,
        available_asset_ids=available_asset_ids,
        available_asset_dimensions=available_asset_dimensions,
        require_activatable=False,
    )
    _validate_strict_video_fallback(fallback_validation.manifest)
    missing = sorted(VISUAL_STATE_IDS - resolved_visual_state_ids(fallback_validation.manifest))
    if missing:
        raise PersonaVisualManifestError("Unresolved video fallback states: " + ", ".join(missing))
    if "idle" not in video.states:
        raise PersonaVisualManifestError("Video manifest requires a native idle clip")
    for animation in video.animations.values():
        for asset_id in (animation.asset_id, animation.preview_asset_id, animation.poster_asset_id):
            if asset_id is not None and asset_id not in available_asset_ids:
                raise PersonaVisualManifestError("Video animation references an unavailable asset")
    for state, mapping in video.states.items():
        if state not in VISUAL_STATE_IDS and custom_visual_state_id_error(state):
            raise PersonaVisualManifestError("Invalid native video state")
        if mapping.animation_id not in video.animations:
            raise PersonaVisualManifestError("Native video state references an unknown animation")

    normalized = video.model_dump(exclude_none=True)
    normalized["fallback_manifest"] = fallback_validation.manifest
    return PersonaVisualManifestValidation(
        manifest=normalized,
        resolved_required_states={
            state: video.states[state].animation_id if state in video.states
            else fallback_validation.resolved_required_states[state]
            for state in REQUIRED_VISUAL_STATES
        },
    )


def _validate_strict_video_fallback(fallback: dict[str, Any]) -> None:
    """Use only current sprite v1 fields and types inside a video manifest."""
    if fallback.keys() - {
        "renderer_type", "manifest_version", "states", "animations", "fallbacks",
        "state_catalog", "authored_triggers", ARTWORK_MANIFEST_KEY,
    }:
        raise PersonaVisualManifestError("Unsupported video fallback field")
    if any(mapping.keys() != {"animation_id"} for mapping in fallback["states"].values()):
        raise PersonaVisualManifestError("Unsupported video fallback state field")
    for animation in fallback["animations"].values():
        if animation.keys() - {
            "frames", "asset_ids", "frame_rate", "loop", "alignment", "preview_frame", "preview_asset_id",
        } or (
            ("loop" in animation and type(animation["loop"]) is not bool)
            or isinstance(animation.get("frame_rate"), bool)
            or isinstance(animation.get("preview_frame"), bool)
        ):
            raise PersonaVisualManifestError("Invalid video fallback animation field")
        for frame in animation["frames"]:
            region = frame.get("region")
            if frame.keys() - {"asset_id", "duration_ms", "region"} or (
                region is not None and (
                    region.keys() != {"x", "y", "width", "height"}
                    or any(type(value) is not int for value in region.values())
                )
            ):
                raise PersonaVisualManifestError("Unsupported video fallback frame field")


def _normalize_manifest_shape(
    manifest: dict[str, Any],
    *,
    require_activatable: bool,
) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise PersonaVisualManifestError("Manifest must be an object")

    artwork_record = None
    has_artwork = ARTWORK_MANIFEST_KEY in manifest
    if has_artwork:
        try:
            artwork_record = validate_artwork_record(manifest[ARTWORK_MANIFEST_KEY])
        except ValueError as exc:
            raise PersonaVisualManifestError("artwork_attribution_invalid") from exc
    renderer_type = manifest.get("renderer_type")
    renderer_type_for_error = _format_renderer_type_for_error(renderer_type)
    capability = get_persona_visual_renderer_capability(str(renderer_type or ""))
    if capability is None or not capability.can_validate:
        raise PersonaVisualManifestError(f"unsupported renderer_type: {renderer_type_for_error}")
    if require_activatable and not capability.can_activate:
        raise PersonaVisualManifestError(f"unsupported renderer_type for activation: {renderer_type_for_error}")
    if manifest.get("manifest_version") not in capability.manifest_versions:
        raise PersonaVisualManifestError(
            "manifest_version must be one of " f"{', '.join(str(version) for version in capability.manifest_versions)}"
        )

    if "states" in manifest and not isinstance(manifest["states"], dict):
        raise PersonaVisualManifestError("states must be an object")
    if "fallbacks" in manifest and not isinstance(manifest["fallbacks"], dict):
        raise PersonaVisualManifestError("fallbacks must be an object")
    if "authored_triggers" in manifest and not isinstance(manifest["authored_triggers"], list):
        raise PersonaVisualManifestError("authored_triggers must be a list")
    if "state_catalog" in manifest and not isinstance(manifest["state_catalog"], dict):
        raise PersonaVisualManifestError("state_catalog must be an object")

    _check_animation_sequences(manifest.get("animations", {}))
    normalized = deepcopy(manifest)
    if has_artwork:
        normalized[ARTWORK_MANIFEST_KEY] = artwork_record

    normalized.setdefault("states", {})
    animations = normalized.setdefault("animations", {})
    normalized.setdefault("fallbacks", {})
    normalized.setdefault("authored_triggers", [])
    state_catalog = normalized.setdefault("state_catalog", {})

    for animation in animations.values():
        if animation.get("frames") is None:
            animation["frames"] = [{"asset_id": asset_id} for asset_id in animation["asset_ids"]]

    _validate_state_catalog(state_catalog)

    return normalized


def _format_renderer_type_for_error(renderer_type: Any) -> str:
    value = str(renderer_type or "")
    value = value.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    if len(value) > MAX_RENDERER_TYPE_ERROR_LENGTH:
        return value[:MAX_RENDERER_TYPE_ERROR_LENGTH] + "..."
    return value or "<empty>"


def _check_animation_sequences(animations: Any) -> None:
    """Bound each sequence before copying the input or expanding legacy asset IDs."""
    if not isinstance(animations, dict):
        raise PersonaVisualManifestError("animations must be an object")
    for animation_id, animation in animations.items():
        if not isinstance(animation_id, str) or not animation_id:
            raise PersonaVisualManifestError("Animation ids must be non-empty strings")
        if not isinstance(animation, dict):
            raise PersonaVisualManifestError(f"Animation {animation_id} must be an object")
        field = "frames" if animation.get("frames") is not None else "asset_ids"
        sequence = animation.get(field)
        if sequence is None:
            raise PersonaVisualManifestError(f"Animation {animation_id} must define frames or asset_ids")
        if not isinstance(sequence, list):
            raise PersonaVisualManifestError(f"Animation {animation_id} {field} must be a list")
        if len(sequence) > MAX_FRAMES_PER_ANIMATION:
            raise PersonaVisualManifestError(
                f"Animation {animation_id} may reference at most {MAX_FRAMES_PER_ANIMATION} frames"
            )


def _validate_animation(
    animation_id: str,
    animation: dict[str, Any],
    *,
    available_asset_ids: set[str],
    available_asset_dimensions: dict[str, tuple[int, int]],
) -> None:
    frame_rate = animation.get("frame_rate", 1)
    if not isinstance(frame_rate, (int, float)) or not 1 <= frame_rate <= 60:
        raise PersonaVisualManifestError(f"Animation {animation_id} frame_rate must be between 1 and 60")

    alignment = animation.get("alignment")
    if alignment is not None:
        _validate_alignment(animation_id, alignment)

    frames = animation["frames"]
    if not frames:
        raise PersonaVisualManifestError(f"Animation {animation_id} must contain frames")

    frame_asset_ids: set[str] = set()
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} must be an object")
        asset_id = frame.get("asset_id")
        if not isinstance(asset_id, str) or not asset_id:
            raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} asset_id is required")
        if asset_id not in available_asset_ids:
            raise PersonaVisualManifestError(f"Animation {animation_id} references unknown asset_id {asset_id}")
        frame_asset_ids.add(asset_id)
        _validate_frame_duration(animation_id, index, frame)
        _validate_frame_region(
            animation_id,
            index,
            frame,
            asset_id=asset_id,
            available_asset_dimensions=available_asset_dimensions,
        )

    preview_frame = animation.get("preview_frame")
    if preview_frame is not None:
        if not isinstance(preview_frame, int) or not 0 <= preview_frame < len(frames):
            raise PersonaVisualManifestError(f"Animation {animation_id} preview_frame must be a valid frame index")

    preview_asset_id = animation.get("preview_asset_id")
    if preview_asset_id is not None and (
        not isinstance(preview_asset_id, str) or preview_asset_id not in frame_asset_ids
    ):
        raise PersonaVisualManifestError(
            f"Animation {animation_id} preview_asset_id must reference an animation asset"
        )


def _validate_alignment(animation_id: str, alignment: Any) -> None:
    if not isinstance(alignment, dict):
        raise PersonaVisualManifestError(f"Animation {animation_id} alignment must be an object")
    for axis in ("x", "y"):
        value = alignment.get(axis)
        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise PersonaVisualManifestError(f"Animation {animation_id} alignment.{axis} must be between 0 and 1")


def _validate_frame_duration(
    animation_id: str,
    index: int,
    frame: dict[str, Any],
) -> None:
    duration_ms = frame.get("duration_ms")
    if duration_ms is None:
        return
    if not isinstance(duration_ms, int) or not MIN_FRAME_DURATION_MS <= duration_ms <= MAX_FRAME_DURATION_MS:
        raise PersonaVisualManifestError(
            f"Animation {animation_id} frame {index} duration_ms must be between "
            f"{MIN_FRAME_DURATION_MS} and {MAX_FRAME_DURATION_MS}"
        )


def _validate_frame_region(
    animation_id: str,
    index: int,
    frame: dict[str, Any],
    *,
    asset_id: str,
    available_asset_dimensions: dict[str, tuple[int, int]],
) -> None:
    region = frame.get("region")
    if region is None:
        return
    if not isinstance(region, dict):
        raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} region must be an object")

    for key in ("x", "y", "width", "height"):
        value = region.get(key)
        if not isinstance(value, int):
            raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} region.{key} must be an integer")

    if region["x"] < 0 or region["y"] < 0 or region["width"] <= 0 or region["height"] <= 0:
        raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} region has invalid bounds")

    dimensions = available_asset_dimensions.get(asset_id)
    if not dimensions:
        return
    width, height = dimensions
    if region["x"] + region["width"] > width or region["y"] + region["height"] > height:
        raise PersonaVisualManifestError(f"Animation {animation_id} frame {index} region exceeds asset bounds")


def _validate_state_catalog(state_catalog: dict[str, Any]) -> None:
    """Validate optional custom visual states declared by a sprite manifest."""
    if len(state_catalog) > MAX_CUSTOM_VISUAL_STATES:
        raise PersonaVisualManifestError(f"state_catalog may define at most {MAX_CUSTOM_VISUAL_STATES} custom states")

    for state_id, entry in state_catalog.items():
        state_id_error = _custom_state_id_error(state_id)
        if state_id_error:
            raise PersonaVisualManifestError(state_id_error)
        if state_id in VISUAL_STATE_IDS:
            raise PersonaVisualManifestError(f"state_catalog custom state {state_id} is reserved")
        if not isinstance(entry, dict):
            raise PersonaVisualManifestError(f"state_catalog[{state_id}] must be an object")

        label = entry.get("label")
        if (
            not isinstance(label, str)
            or not label.strip()
            or len(label) > MAX_STATE_CATALOG_LABEL_LENGTH
            or _contains_control_character(label)
        ):
            raise PersonaVisualManifestError(
                f"state_catalog[{state_id}].label must be a non-empty string up to "
                f"{MAX_STATE_CATALOG_LABEL_LENGTH} characters"
            )

        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in SUPPORTED_STATE_CATALOG_KINDS:
            raise PersonaVisualManifestError(
                f"state_catalog[{state_id}].kind must be one of " f"{sorted(SUPPORTED_STATE_CATALOG_KINDS)}"
            )

        description = entry.get("description")
        if description is not None and (
            not isinstance(description, str)
            or len(description) > MAX_STATE_CATALOG_DESCRIPTION_LENGTH
            or _contains_control_character(description)
        ):
            raise PersonaVisualManifestError(
                f"state_catalog[{state_id}].description must be a string up to "
                f"{MAX_STATE_CATALOG_DESCRIPTION_LENGTH} characters"
            )

        tags = entry.get("tags")
        if tags is not None:
            _validate_state_catalog_tags(state_id, tags)


def _validate_state_catalog_tags(state_id: str, tags: Any) -> None:
    """Validate bounded user-facing tags for a custom visual state."""
    if not isinstance(tags, list) or len(tags) > MAX_STATE_CATALOG_TAGS:
        raise PersonaVisualManifestError(
            f"state_catalog[{state_id}].tags must be a list of at most " f"{MAX_STATE_CATALOG_TAGS} strings"
        )
    for index, tag in enumerate(tags):
        if (
            not isinstance(tag, str)
            or not tag.strip()
            or len(tag) > MAX_STATE_CATALOG_TAG_LENGTH
            or _contains_control_character(tag)
        ):
            raise PersonaVisualManifestError(
                f"state_catalog[{state_id}].tags[{index}] must be a non-empty string "
                f"up to {MAX_STATE_CATALOG_TAG_LENGTH} characters"
            )


def _allowed_visual_state_ids(manifest: dict[str, Any]) -> set[str]:
    """Return built-in states plus declared custom state_catalog keys."""
    return VISUAL_STATE_IDS | manifest.get("state_catalog", {}).keys()


def resolved_visual_state_ids(manifest: Mapping[str, Any]) -> set[str]:
    """Return built-in and declared custom states that resolve to animations."""
    if manifest.get("renderer_type") == "video_clips":
        fallback = manifest.get("fallback_manifest")
        return set(manifest.get("states", {})) | (
            resolved_visual_state_ids(fallback) if isinstance(fallback, Mapping) else set()
        )
    manifest_value = dict(manifest)
    manifest_value["states"] = manifest.get("states", {})
    manifest_value["animations"] = manifest.get("animations", {})
    manifest_value["fallbacks"] = manifest.get("fallbacks", {})
    return {
        state
        for state in _allowed_visual_state_ids(manifest_value)
        if _resolve_state(state, manifest_value)
    }


def _custom_state_id_error(state_id: Any) -> str | None:
    """Return a specific custom state ID validation error, or None if valid."""
    if not isinstance(state_id, str):
        return "state_catalog custom state ids must be strings"
    if not CUSTOM_VISUAL_STATE_ID_PATTERN.fullmatch(state_id):
        return "state_catalog custom state ids must match " f"{CUSTOM_VISUAL_STATE_ID_PATTERN.pattern}"
    lowered = state_id.lower()
    if lowered.startswith(UNSAFE_CUSTOM_STATE_PREFIXES):
        return "state_catalog custom state ids must not use unsafe prefixes"
    compact = re.sub(r"[._:-]+", "_", lowered)
    if any(marker in compact for marker in UNSAFE_CUSTOM_STATE_MARKERS):
        return "state_catalog custom state ids must not contain unsafe markers"
    return None


def custom_visual_state_id_error(state_id: Any) -> str | None:
    """Return a validation error for a custom runtime visual state ID, if any."""
    return _custom_state_id_error(state_id)


def _contains_control_character(value: str) -> bool:
    """Return whether user-facing manifest text contains ASCII control codes."""
    return any(ord(character) < 32 or ord(character) == 127 for character in value)


def _validate_state_references(
    manifest: dict[str, Any],
    *,
    allowed_states: set[str],
) -> None:
    animations = manifest["animations"]
    for state, mapping in manifest["states"].items():
        if state not in allowed_states:
            raise PersonaVisualManifestError(f"Unknown visual state {state}")
        if not isinstance(mapping, dict):
            raise PersonaVisualManifestError(f"State {state} mapping must be an object")
        animation_id = mapping.get("animation_id")
        if not isinstance(animation_id, str) or not animation_id:
            raise PersonaVisualManifestError(f"State {state} animation_id is required")
        if animation_id not in animations:
            raise PersonaVisualManifestError(f"State {state} references unknown animation_id {animation_id}")


def _validate_fallbacks(
    fallbacks: dict[str, Any],
    *,
    allowed_states: set[str],
) -> None:
    for state, fallback_chain in fallbacks.items():
        if state not in allowed_states:
            raise PersonaVisualManifestError(f"Unknown fallback state {state}")
        if not isinstance(fallback_chain, list):
            raise PersonaVisualManifestError(f"Fallback {state} must be a list")
        for fallback_state in fallback_chain:
            if not isinstance(fallback_state, str):
                raise PersonaVisualManifestError(f"Fallback {state} entries must be strings")
            if fallback_state not in allowed_states:
                raise PersonaVisualManifestError(f"Fallback {state} references unknown state {fallback_state}")

    # Each prefix and suffix is at most MAX_FALLBACK_DEPTH states long.
    # Remember the entire longest suffix so shared paths count toward the
    # limit and diagnostics include the complete route regardless of key order.
    suffixes: dict[str, tuple[str, ...]] = {}

    def visit(state: str, path: tuple[str, ...]) -> tuple[str, ...]:
        cached = suffixes.get(state)
        route = path + (cached or (state,))
        if len(route) > MAX_FALLBACK_DEPTH:
            raise PersonaVisualManifestError(
                f"Fallback chain depth exceeds {MAX_FALLBACK_DEPTH}: " + " -> ".join(route)
            )
        if cached is not None:
            return cached
        if state in path:
            raise PersonaVisualManifestError("Fallback cycle detected: " + " -> ".join(route))
        longest = max((visit(child, route) for child in fallbacks.get(state, [])), key=len, default=())
        suffixes[state] = (state, *longest)
        return suffixes[state]

    for state in fallbacks:
        visit(state, ())


def _validate_authored_triggers(
    triggers: list[Any],
    *,
    allowed_states: set[str],
) -> None:
    if len(triggers) > MAX_AUTHORED_TRIGGERS:
        raise PersonaVisualManifestError(f"authored_triggers may define at most {MAX_AUTHORED_TRIGGERS} triggers")
    for index, trigger in enumerate(triggers):
        if not isinstance(trigger, dict):
            raise PersonaVisualManifestError(f"authored_triggers[{index}] must be an object")
        trigger_id = trigger.get("id")
        if not isinstance(trigger_id, str) or not trigger_id:
            raise PersonaVisualManifestError(f"authored_triggers[{index}].id is required")
        source = trigger.get("source")
        if not isinstance(source, str) or source not in SUPPORTED_TRIGGER_SOURCES:
            raise PersonaVisualManifestError(
                f"authored_triggers[{index}].source must be one of " f"{sorted(SUPPORTED_TRIGGER_SOURCES)}"
            )
        match = trigger.get("match")
        if not isinstance(match, str) or not match:
            raise PersonaVisualManifestError(f"authored_triggers[{index}].match is required")
        state = trigger.get("state")
        if not isinstance(state, str) or state not in allowed_states:
            raise PersonaVisualManifestError(f"authored_triggers[{index}].state must be a known visual state")
        duration_ms = trigger.get("duration_ms")
        if not isinstance(duration_ms, int) or not MIN_TRIGGER_DURATION_MS <= duration_ms <= MAX_TRIGGER_DURATION_MS:
            raise PersonaVisualManifestError(
                f"authored_triggers[{index}].duration_ms must be between "
                f"{MIN_TRIGGER_DURATION_MS} and {MAX_TRIGGER_DURATION_MS}"
            )
        priority = trigger.get("priority")
        if not isinstance(priority, int) or not 0 <= priority <= 100:
            raise PersonaVisualManifestError(f"authored_triggers[{index}].priority must be between 0 and 100")


def _resolve_state(
    state: str,
    manifest: dict[str, Any],
    *,
    seen: set[str] | None = None,
) -> str:
    seen = seen or set()
    if state in seen:
        return ""
    seen.add(state)

    state_mapping = manifest["states"].get(state)
    if state_mapping:
        animation_id = state_mapping.get("animation_id")
        if animation_id in manifest["animations"]:
            return animation_id

    for fallback_state in manifest.get("fallbacks", {}).get(state, []):
        animation_id = _resolve_state(fallback_state, manifest, seen=seen)
        if animation_id:
            return animation_id
    return ""


__all__ = [
    "MAX_FRAMES_PER_ANIMATION",
    "REQUIRED_VISUAL_STATES",
    "VISUAL_STATE_IDS",
    "PersonaVisualManifestError",
    "PersonaVisualManifestValidation",
    "PersonaVisualValidationResult",
    "custom_visual_state_id_error",
    "resolved_visual_state_ids",
    "validate_sprite_static_coverage",
    "validate_video_clips_manifest",
    "validate_visual_manifest",
]
