"""Resolve authored VN cues once, before appending replayable events."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tldw_Server_API.app.core.VN_Play.assets import resolve_visual_directive
from tldw_Server_API.app.core.VN_Play.constants import (
    EVENT_AUDIO_DIRECTIVE_APPLIED,
    EVENT_AUDIO_DIRECTIVE_REJECTED,
    EVENT_VISUAL_DIRECTIVE_APPLIED,
    EVENT_VISUAL_DIRECTIVE_REJECTED,
)
from tldw_Server_API.app.core.VN_Play.script_runtime import AUDIO_ASSETS, VISUAL_ASSETS
from tldw_Server_API.app.core.VN_Scripts.audio import resolve_accessible_audio_refs

CueEvent = tuple[str, dict[str, Any]]


async def resolve_script_cues(
    cues: Sequence[dict[str, Any]],
    *,
    program: Mapping[str, Any],
    owner_user_id: int,
    seed: str,
    manifest: Mapping[str, Any],
    live_items: Mapping[int, dict[str, Any]],
) -> list[CueEvent]:
    """Check only the executed cues. Preserve source order and one-shot repeats."""
    refs = program.get("media_refs")
    audio: dict[str, dict[str, Any]] = {}
    requested = {cue["media_ref"] for cue in cues if cue["op"] in AUDIO_ASSETS and "media_ref" in cue}
    if requested and isinstance(refs, Mapping):
        audio = await resolve_accessible_audio_refs(
            {"media_refs": {key: refs.get(key) for key in requested}},
            owner_user_id=owner_user_id,
        )

    events: list[CueEvent] = []
    for cue in cues:
        op = cue["op"]
        if op in AUDIO_ASSETS:
            metadata = audio.get(cue.get("media_ref", ""))
            if metadata is None:
                events.append(
                    (
                        EVENT_AUDIO_DIRECTIVE_REJECTED,
                        {
                            "directive": cue,
                            "code": "audio_directive_rejected",
                            "reason": "audio_media_ref_inaccessible",
                        },
                    )
                )
                continue
            cue = {**cue, "generated_file_id": metadata["generated_file_id"]}
        if op in AUDIO_ASSETS or op == "stop_bgm":
            events.append((EVENT_AUDIO_DIRECTIVE_APPLIED, {"directive": cue}))
        elif op in VISUAL_ASSETS:
            events.append(_resolve_visual_cue(cue, manifest, live_items, seed))
        else:
            events.append((EVENT_VISUAL_DIRECTIVE_APPLIED, {"directive": cue}))
    return events


def _resolve_visual_cue(
    cue: dict[str, Any],
    manifest: Mapping[str, Any],
    live_items: Mapping[int, dict[str, Any]],
    seed: str,
) -> CueEvent:
    """Resolve the pinned variant and require it to still be approved in the live pack."""
    asset_type = VISUAL_ASSETS[cue["op"]]
    directive = {**cue, "asset_type": asset_type}
    payload: dict[str, Any] = {"directive": directive, "asset_type": asset_type}
    if cue.get("slot_key"):
        selected = resolve_visual_directive(manifest, directive, seed=seed).item
        if selected is not None:
            current = live_items.get(selected["item_id"])
            identity = ("slot_key", "asset_type", "generated_file_id", "file_artifact_id", "member_key")
            if current and all(current.get(key) == selected.get(key) for key in identity):
                item = dict(selected)
                if item.get("depth_companion_item_id") != current.get("depth_companion_item_id"):
                    item.pop("depth_companion_item_id", None)
                    item.pop("depth_companion_status", None)
                return EVENT_VISUAL_DIRECTIVE_APPLIED, {**payload, "item": item}
    return EVENT_VISUAL_DIRECTIVE_REJECTED, {
        **payload,
        "code": "visual_directive_rejected",
        "reason": "asset_not_found",
    }
