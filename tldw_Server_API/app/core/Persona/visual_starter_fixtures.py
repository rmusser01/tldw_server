"""Bundled Persona Visual starter-pack fixtures.

The fixtures in this module are immutable server-owned source material. Runtime
code must copy their assets and manifests into normal user-owned draft visual
packs before a persona can use them. Bundled artwork includes PNG sequences
and region-based sprite atlases.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from importlib import resources
from threading import Lock
from typing import Any, overload

from tldw_Server_API.app.core.Persona.visual_artwork import ARTWORK_MANIFEST_KEY

DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID = "search-lens-basic"
LEGACY_PERSONA_VISUAL_STARTER_PACK_ID = "research-buddy-starter"
_REQUIRED_STATE_IDS = ("idle", "listening", "thinking", "speaking", "error")
_BUILTIN_FALLBACKS = {
    "wake_armed": ["listening"],
    "tool_running": ["thinking"],
    "approval_needed": ["thinking"],
    "offline": ["idle"],
}
_AUTHORED_ARTWORK_LICENSE = "AGPL-3.0-only"
_BASIC_EXPECTED_ASSET_GROUPS = (
    "identity_brief",
    "neutral_anchor",
    "preview_image",
    "required_state_loops",
)
_INTERMEDIATE_EXPECTED_ASSET_GROUPS = (
    "identity_brief",
    "neutral_anchor",
    "static_talking_sheet",
    "static_reaction_sheet",
    "required_state_loops",
    "custom_state_variants",
)
_INTRICATE_EXPECTED_ASSET_GROUPS = (
    "identity_brief",
    "neutral_anchor",
    "model_sheet",
    "static_talking_sheet",
    "static_reaction_sheet",
    "required_state_loops",
    "animation_strips",
    "animation_atlas",
    "custom_state_variants",
)
_BASIC_ANIMATION_NOTES = ("Reviewed bundled basic default with neutral-anchor-derived required-state loops.",)
_RECIPE_REVIEW_CHECKS = (
    "neutral_identity_consistency",
    "transparent_background",
    "one_subject_per_frame",
    "state_manifest_alignment",
)


@dataclass(frozen=True)
class PersonaVisualStarterProductionRecipe:
    """Authored-asset handoff recipe for one bundled starter scaffold."""

    identity_brief: str
    neutral_anchor: str
    static_sheet: str
    animation_outputs: tuple[str, ...]
    review_checks: tuple[str, ...] = _RECIPE_REVIEW_CHECKS


def _production_recipe(
    *,
    identity_brief: str,
    neutral_anchor: str,
    static_sheet: str,
    animation_outputs: tuple[str, ...],
    review_checks: tuple[str, ...] = _RECIPE_REVIEW_CHECKS,
) -> PersonaVisualStarterProductionRecipe:
    """Create one immutable starter production-recipe metadata block."""
    return PersonaVisualStarterProductionRecipe(
        identity_brief=identity_brief,
        neutral_anchor=neutral_anchor,
        static_sheet=static_sheet,
        animation_outputs=animation_outputs,
        review_checks=review_checks,
    )


def _default_basic_production_recipe() -> PersonaVisualStarterProductionRecipe:
    """Return the default low-complexity starter production recipe."""
    return _production_recipe(
        identity_brief="Simple readable buddy with one strong silhouette and limited props.",
        neutral_anchor="Create one front-facing neutral pose used as the identity anchor.",
        static_sheet=("Optional small mouth or expression sheet; keep it separate from timed loops."),
        animation_outputs=("required_state_loops",),
    )


@dataclass(frozen=True)
class PersonaVisualStarterAsset:
    """One immutable asset included in a bundled Persona Visual starter pack."""

    asset_key: str
    filename: str
    mime_type: str
    content: bytes
    asset_role: str = "frame"


@dataclass(frozen=True)
class PersonaVisualStarterPack:
    """Immutable bundled starter-pack definition using local fixture asset keys."""

    id: str
    title: str
    description: str
    renderer_type: str
    manifest: dict[str, Any]
    assets: tuple[PersonaVisualStarterAsset, ...]
    companion_behavior: dict[str, Any] = field(
        default_factory=lambda: {"schema_version": 1, "entries": []}
    )
    tags: tuple[str, ...] = field(default_factory=tuple)
    license_label: str = "bundled"
    complexity_tier: str = "basic"
    production_status: str = "scaffold"
    neutral_anchor_required: bool = True
    expected_asset_groups: tuple[str, ...] = _BASIC_EXPECTED_ASSET_GROUPS
    animation_coverage_notes: tuple[str, ...] = _BASIC_ANIMATION_NOTES
    production_recipe: PersonaVisualStarterProductionRecipe = field(default_factory=_default_basic_production_recipe)


def _state_loop_animation(
    state: str,
    *,
    duration_ms: int = 220,
) -> dict[str, Any]:
    """Create a two-frame basic-tier animation loop."""
    frame_keys = (f"{state}-1", f"{state}-2")
    return {
        "frames": [
            {"asset_id": frame_keys[0], "duration_ms": duration_ms},
            {"asset_id": frame_keys[1], "duration_ms": duration_ms},
        ],
        "frame_rate": 4,
        "preview_asset_id": frame_keys[0],
    }


def _basic_art_manifest() -> dict[str, Any]:
    """Create a reviewed basic-tier sprite manifest with required-state loops."""
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {state: {"animation_id": f"{state}-loop"} for state in _REQUIRED_STATE_IDS},
        "animations": {f"{state}-loop": _state_loop_animation(state) for state in _REQUIRED_STATE_IDS},
        "fallbacks": {state: targets.copy() for state, targets in _BUILTIN_FALLBACKS.items()},
    }


def _success_reaction_art_manifest(success_description: str) -> dict[str, Any]:
    """Create a basic-tier manifest with required loops and success reaction."""
    manifest = _basic_art_manifest()
    manifest["state_catalog"] = {
        "reaction.success": {
            "label": "Success reaction",
            "kind": "reaction",
            "description": success_description,
            "tags": ["reaction"],
        }
    }
    manifest["states"]["reaction.success"] = {"animation_id": "reaction-success-loop"}
    manifest["fallbacks"]["reaction.success"] = ["speaking", "idle"]
    manifest["animations"]["reaction-success-loop"] = {
        "frames": [{"asset_id": "reaction-success-1", "duration_ms": 700}],
        "frame_rate": 1,
        "preview_asset_id": "reaction-success-1",
    }
    return manifest


def _search_lens_art_manifest() -> dict[str, Any]:
    """Create the Search Lens manifest with required loops and success reaction."""
    return _success_reaction_art_manifest("Single celebratory pose derived from the Search Lens source sheet.")


_BASIC_FRAME_FILES: tuple[tuple[str, str, str], ...] = (
    ("neutral-anchor", "00_neutral_anchor.png", "still_pose"),
    ("preview", "00_neutral_anchor.png", "preview"),
    ("idle-1", "01_idle_a.png", "frame"),
    ("idle-2", "02_idle_b.png", "frame"),
    ("listening-1", "03_listening_a.png", "frame"),
    ("listening-2", "04_listening_b.png", "frame"),
    ("thinking-1", "05_thinking_a.png", "frame"),
    ("thinking-2", "06_thinking_b.png", "frame"),
    ("speaking-1", "07_speaking_a.png", "frame"),
    ("speaking-2", "08_speaking_b.png", "frame"),
    ("reaction-success-1", "09_success.png", "frame"),
    ("error-1", "10_error_a.png", "frame"),
    ("error-2", "11_error_b.png", "frame"),
)


@cache
def _starter_resource_bytes(starter_id: str, filename: str) -> bytes:
    """Share source bytes when preview and anchor refer to the same file."""
    return resources.files(__package__).joinpath("assets", "starter_packs", starter_id, "frames", filename).read_bytes()


def _resource_png_asset(
    starter_id: str,
    key: str,
    filename: str,
    *,
    role: str,
) -> PersonaVisualStarterAsset:
    """Create one starter asset backed by a reviewed package PNG resource."""
    return PersonaVisualStarterAsset(
        asset_key=key,
        filename=f"{starter_id}-{key}.png",
        mime_type="image/png",
        content=_starter_resource_bytes(starter_id, filename),
        asset_role=role,
    )


def _basic_frame_assets(starter_id: str) -> tuple[PersonaVisualStarterAsset, ...]:
    """Resolve the shared 13-frame layout within one starter's own resource directory."""
    return tuple(
        _resource_png_asset(starter_id, key, filename, role=role) for key, filename, role in _BASIC_FRAME_FILES
    )


def _search_lens_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Search Lens low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Search Lens Basic",
        description=(
            "Bundled art-ready basic Buddy default: friendly magnifying-glass "
            "research helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_search_lens_art_manifest(),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "search",
            "research",
            "object-buddy",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Friendly magnifying-glass buddy with a teal-blue lens face, "
                "charcoal rim, short handle body, tiny arms, and two short legs."
            ),
            neutral_anchor=(
                "Neutral anchor: mostly front-facing round lens, charcoal rim, "
                "handle body, dot eyes, smile, arms at sides, and two short legs."
            ),
            static_sheet=(
                "Recreate state loops from the neutral lens pose by changing lens "
                "tilt, arm gesture, mouth shape, and accents while preserving the same legs."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _index_card_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Index Card low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Index Card Basic",
        description=(
            "Bundled art-ready basic Buddy default: animated tabbed index-card "
            "research helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_success_reaction_art_manifest("Single celebratory pose derived from the Index Card source sheet."),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "index-card",
            "notes",
            "paper-buddy",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Friendly index card buddy with a cream ruled-card body, tabbed top, "
                "paper lines, dot eyes, smile, tiny arms, and two short legs."
            ),
            neutral_anchor=(
                "Neutral anchor: front-facing ruled card with tabbed top, dot eyes, "
                "small smile, tiny arms, and two short legs on a transparent canvas."
            ),
            static_sheet=(
                "Recreate state loops from the neutral card by changing page tilt, "
                "mouth shape, paper lines, tab motion, and small accent marks."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _archive_cube_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Archive Cube low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Archive Cube Basic",
        description=(
            "Bundled art-ready basic Buddy default: compact archive cube "
            "helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_success_reaction_art_manifest("Single celebratory pose derived from the Archive Cube source sheet."),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "archive",
            "storage",
            "object-buddy",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Friendly archive cube buddy with muted teal-blue sides, a cream "
                "drawer panel, tab slot, dot eyes, simple mouth, tiny arms, and two short legs."
            ),
            neutral_anchor=(
                "Neutral anchor: front-facing cube body with cream drawer panel, "
                "small label slot, dot eyes, relaxed arms, and two short legs."
            ),
            static_sheet=(
                "Recreate state loops from the neutral cube by changing cube tilt, "
                "mouth shape, drawer-panel emphasis, arm gesture, and alert corner marks."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _paperclip_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Paperclip low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Paperclip Basic",
        description=(
            "Bundled art-ready basic Buddy default: expressive paperclip "
            "helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_success_reaction_art_manifest("Single celebratory pose derived from the Paperclip source sheet."),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "paperclip",
            "office",
            "object-buddy",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Friendly paperclip buddy with a looped wire body, pale metal linework, "
                "small face, tiny arms, and two short legs."
            ),
            neutral_anchor=(
                "Neutral anchor: front-facing looped clip silhouette, simple face, "
                "relaxed arms, and two short legs on a transparent canvas."
            ),
            static_sheet=(
                "Recreate state loops from the neutral clip by changing clip tilt, "
                "wire loop squash, mouth shape, arm gesture, and small alert marks."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _terminal_tile_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Terminal Tile low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Terminal Tile Basic",
        description=(
            "Bundled art-ready basic Buddy default: compact terminal-window "
            "tile helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_success_reaction_art_manifest("Single celebratory pose derived from the Terminal Tile source sheet."),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "terminal",
            "cli",
            "object-buddy",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Friendly terminal-window tile buddy with a charcoal rounded-square "
                "body, subtle title bar, mint cursor-face accents, tiny arms, and two short legs."
            ),
            neutral_anchor=(
                "Neutral anchor: front-facing charcoal tile with a subtle "
                "top bar, mint cursor-like face, relaxed arms, and two short legs."
            ),
            static_sheet=(
                "Recreate state loops from the neutral terminal tile by changing "
                "cursor face expression, arm gesture, tiny bounce, and mint accent marks "
                "while preserving the same tile body and legs."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _migu_marker_basic_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Create the reviewed Migu Marker low-complexity starter."""
    return PersonaVisualStarterPack(
        id=starter_id,
        title="Migu Marker Basic",
        description=(
            "Bundled art-ready basic Buddy default: playful marker-line Migu "
            "helper with approved 3x4 source-sheet frames."
        ),
        renderer_type="sprite_frames",
        manifest=_success_reaction_art_manifest("Single celebratory pose derived from the Migu Marker source sheet."),
        assets=_basic_frame_assets(starter_id),
        tags=(
            "starter",
            "sprite_frames",
            "catalog:art-ready",
            "tier:basic",
            "user-art",
            "marker",
        ),
        complexity_tier="basic",
        production_status="art_ready",
        neutral_anchor_required=True,
        expected_asset_groups=_BASIC_EXPECTED_ASSET_GROUPS,
        animation_coverage_notes=_BASIC_ANIMATION_NOTES,
        production_recipe=_production_recipe(
            identity_brief=(
                "Playful marker-line Migu with tiny gray body, cream oval face, "
                "cyan twin tails, magenta ties, headset mic, split shirt line, and sketchy charm."
            ),
            neutral_anchor=(
                "Neutral anchor: front-facing chibi pose with cream oval face, gray body, "
                "black marker limbs, headset mic, split shirt line, and wide twin-tail silhouette."
            ),
            static_sheet=(
                "Recreate state loops from neutral by preserving rough asymmetry; hair bob, "
                "mouth changes, headset position, and teal marks carry animation."
            ),
            animation_outputs=("required_state_loops",),
        ),
    )


def _pixel_migu_pack(starter_id: str) -> PersonaVisualStarterPack:
    """Load the user-supplied pixel-art Buddy without changing the default."""
    root = resources.files(__package__).joinpath("assets", "starter_packs", starter_id)
    manifest = json.loads(root.joinpath("manifest.json").read_text(encoding="utf-8"))
    asset_keys = sorted(
        {frame["asset_id"] for animation in manifest["animations"].values() for frame in animation["frames"]}
    )
    return PersonaVisualStarterPack(
        id=starter_id,
        title="pixel-migu",
        description="Turquoise pixel-art robot companion with twin tails, state loops and expression poses.",
        renderer_type="sprite_frames",
        manifest=manifest,
        assets=tuple(
            _resource_png_asset(starter_id, key, f"{key}.png", role="preview" if key == "pose-neutral" else "frame")
            for key in asset_keys
        ),
        tags=("starter", "sprite_frames", "catalog:art-ready", "tier:basic", "pixel-art", "user-art"),
        license_label="LicenseRef-User-Supplied",
        production_status="art_ready",
        animation_coverage_notes=("Reviewed user-supplied art: twelve four-frame sequences and sixteen static poses.",),
        production_recipe=_production_recipe(
            identity_brief="Turquoise pixel-art robot with rectangular face, black outlines and long twin tails.",
            neutral_anchor="Use the supplied neutral pose; retain the pixel grid, silhouette and turquoise palette.",
            static_sheet="Sixteen supplied expression poses complement the timed state sequences.",
            animation_outputs=("required_state_loops",),
        ),
    )


def _authored_sprite_pack(
    starter_id: str,
    *,
    title: str,
    identity: str,
    tags: tuple[str, ...],
    complexity_tier: str = "intermediate",
    custom_states: dict[str, dict[str, Any]] | None = None,
    authored_triggers: list[dict[str, Any]] | None = None,
    fallbacks: dict[str, list[str]] | None = None,
) -> PersonaVisualStarterPack:
    """Bind reviewed package artwork to the established starter states."""
    uses_atlas = complexity_tier == "intricate"
    states: dict[str, dict[str, str]] = {}
    animations: dict[str, Any] = {}
    assets: list[PersonaVisualStarterAsset] = []
    if uses_atlas:
        assets.append(_resource_png_asset(starter_id, "atlas", "atlas.png", role="sprite_sheet"))

    durations = {
        "idle": (1500, 150),
        "listening": (360, 360),
        "thinking": (480, 480),
        "speaking": (140, 140),
        "error": (430, 430),
    }
    for row, state in enumerate((*_REQUIRED_STATE_IDS, *(custom_states or {}))):
        key = state.replace(".", "-")
        animation_id = f"{key}-loop"
        states[state] = {"animation_id": animation_id}
        frames: list[dict[str, Any]] = []
        for index, duration in enumerate(durations.get(state, (380, 420))):
            if uses_atlas:
                frames.append(
                    {
                        "asset_id": "atlas",
                        "duration_ms": duration,
                        "region": {"x": index * 128, "y": row * 128, "width": 128, "height": 128},
                    }
                )
            else:
                asset_key = f"{key}-{index + 1}"
                assets.append(_resource_png_asset(starter_id, asset_key, f"{asset_key}.png", role="frame"))
                frames.append({"asset_id": asset_key, "duration_ms": duration})
        animations[animation_id] = {
            "frames": frames,
            **({"preview_frame": 0} if uses_atlas else {"preview_asset_id": frames[0]["asset_id"]}),
        }

    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": states,
        "animations": animations,
        "fallbacks": {
            **{state: targets.copy() for state, targets in _BUILTIN_FALLBACKS.items()},
            **(fallbacks or {}),
        },
        ARTWORK_MANIFEST_KEY: {
            "version": 1,
            "creator": "tldw-project",
            "license": _AUTHORED_ARTWORK_LICENSE,
            "source_url": "https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/Buddy_Starter_Artwork.md",
            "notices": "Original AI-assisted Buddy artwork prepared by tldw-project.",
        },
    }
    if custom_states:
        manifest["state_catalog"] = custom_states
    if authored_triggers:
        manifest["authored_triggers"] = authored_triggers

    outputs = ["required_state_loops"]
    if uses_atlas:
        outputs.extend(("animation_strips", "animation_atlas"))
    # Recipes can generate custom states even when the starter ships without any.
    outputs.append("custom_state_variants")
    return PersonaVisualStarterPack(
        id=starter_id,
        title=title,
        description=identity,
        renderer_type="sprite_frames",
        manifest=manifest,
        assets=tuple(assets),
        tags=("starter", "sprite_frames", "catalog:art-ready", f"tier:{complexity_tier}", *tags),
        license_label=_AUTHORED_ARTWORK_LICENSE,
        complexity_tier=complexity_tier,
        production_status="art_ready",
        expected_asset_groups=(
            _INTRICATE_EXPECTED_ASSET_GROUPS if uses_atlas else _INTERMEDIATE_EXPECTED_ASSET_GROUPS
        ),
        animation_coverage_notes=("Reviewed two-pose loops aligned to a fixed neutral anchor.",),
        production_recipe=_production_recipe(
            identity_brief=identity,
            neutral_anchor="The neutral pose fixes the position and scale on the 128 × 128 canvas.",
            static_sheet="Separate static mouth and reaction pose sheets provide the source for the timed loops.",
            animation_outputs=tuple(outputs),
        ),
    )


_STARTER_BUILDERS: dict[str, Callable[[str], PersonaVisualStarterPack]] = {
    "search-lens-basic": _search_lens_basic_pack,
    "index-card-basic": _index_card_basic_pack,
    "archive-cube-basic": _archive_cube_basic_pack,
    "paperclip-basic": _paperclip_basic_pack,
    "terminal-tile-basic": _terminal_tile_basic_pack,
    "migu-marker-basic": _migu_marker_basic_pack,
    "pixel-migu": _pixel_migu_pack,
    "study-desk-intermediate": partial(
        _authored_sprite_pack,
        title="Study Desk Intermediate",
        identity="Bespectacled study companion with an open book on a walnut desk.",
        tags=("study", "desk"),
    ),
    "tool-helper-intermediate": partial(
        _authored_sprite_pack,
        title="Tool Helper Intermediate",
        identity="Teal utility toolbox with two rubber feet and a notes-search magnifier.",
        tags=("tool", "variant"),
        custom_states={
            "tool.notes_search": {
                "label": "Searching notes",
                "kind": "tool_variant",
                "description": "Used when a notes search tool is running.",
                "tags": ["tool", "notes"],
            }
        },
        authored_triggers=[
            {
                "id": "notes-search-tool",
                "source": "tool_name",
                "match": "notes.search",
                "state": "tool.notes_search",
                "duration_ms": 2400,
                "priority": 80,
            }
        ],
        fallbacks={"tool.notes_search": ["tool_running", "thinking", "idle"]},
    ),
    "object-creature-intermediate": partial(
        _authored_sprite_pack,
        title="Object Creature Intermediate",
        identity="Coral enamel teapot with a cream lid and a small celebration pose.",
        tags=("object", "creature"),
        custom_states={
            "reaction.success": {
                "label": "Success reaction",
                "kind": "reaction",
                "description": "Small celebratory reaction for completed work.",
                "tags": ["reaction"],
            }
        },
        fallbacks={"reaction.success": ["speaking", "idle"]},
    ),
    "lofi-study-intricate": partial(
        _authored_sprite_pack,
        title="Lo-fi Study Intricate",
        identity="Amber fox student in violet headphones and an indigo hoodie.",
        tags=("atlas", "lofi", "study"),
        complexity_tier="intricate",
        custom_states={
            "tool.research": {
                "label": "Researching",
                "kind": "tool_variant",
                "description": "Used while research or retrieval tools are running.",
                "tags": ["tool", "search"],
            }
        },
        authored_triggers=[
            {
                "id": "research-tool-category",
                "source": "tool_category",
                "match": "search",
                "state": "tool.research",
                "duration_ms": 2400,
                "priority": 70,
            }
        ],
        fallbacks={"tool.research": ["tool_running", "thinking", "idle"]},
    ),
    "action-guide-intricate": partial(
        _authored_sprite_pack,
        title="Action Guide Intricate",
        identity="Moss-green lizard guide in an orange neckerchief with anticipation and success poses.",
        tags=("atlas", "action", "reaction"),
        complexity_tier="intricate",
        custom_states={
            "reaction.anticipation": {
                "label": "Anticipation",
                "kind": "reaction",
                "description": "Short anticipation beat before high-energy responses.",
                "tags": ["reaction", "motion"],
            },
            "reaction.success": {
                "label": "Success",
                "kind": "reaction",
                "description": "Celebratory response after successful tool completion.",
                "tags": ["reaction"],
            },
        },
        fallbacks={
            "reaction.anticipation": ["thinking", "idle"],
            "reaction.success": ["speaking", "idle"],
        },
    ),
    "elaborate-persona-intricate": partial(
        _authored_sprite_pack,
        title="Elaborate Persona Intricate",
        identity="Cloaked stargazer with a gold star clasp, focused expression and floating media cards.",
        tags=("atlas", "fantasy", "sci-fi"),
        complexity_tier="intricate",
        custom_states={
            "mood.focused": {
                "label": "Focused mood",
                "kind": "mood",
                "description": "A concentrated state for deep work sessions.",
                "tags": ["mood"],
            },
            "tool.media_import": {
                "label": "Importing media",
                "kind": "tool_variant",
                "description": "Used while media import or ingestion tools are running.",
                "tags": ["tool", "media"],
            },
        },
        authored_triggers=[
            {
                "id": "media-import-category",
                "source": "tool_category",
                "match": "ingestion",
                "state": "tool.media_import",
                "duration_ms": 2400,
                "priority": 75,
            }
        ],
        fallbacks={
            "mood.focused": ["thinking", "idle"],
            "tool.media_import": ["tool_running", "thinking", "idle"],
        },
    ),
}
DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS = tuple(_STARTER_BUILDERS)


class _BundledStarterPacks(Sequence[PersonaVisualStarterPack]):
    """Read-only, ordered fixture access without loading unrelated packs."""

    def __init__(self) -> None:
        self._loaded: dict[str, PersonaVisualStarterPack] = {}
        self._lock = Lock()

    def __len__(self) -> int:
        return len(DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS)

    @overload
    def __getitem__(self, index: int) -> PersonaVisualStarterPack: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[PersonaVisualStarterPack, ...]: ...

    def __getitem__(self, index: int | slice) -> PersonaVisualStarterPack | tuple[PersonaVisualStarterPack, ...]:
        if isinstance(index, slice):
            return tuple(self._load(key) for key in DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS[index])
        return self._load(DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS[index])

    def get(self, starter_id: str) -> PersonaVisualStarterPack | None:
        """Look up a known ID without walking the catalog or caching misses."""
        return self._load(starter_id) if starter_id in _STARTER_BUILDERS else None

    def _load(self, starter_id: str) -> PersonaVisualStarterPack:
        # Serialize cold requests so concurrent calls cannot read the same PNG twice.
        with self._lock:
            if starter_id not in self._loaded:
                self._loaded[starter_id] = _STARTER_BUILDERS[starter_id](starter_id)
            return self._loaded[starter_id]


DEFAULT_PERSONA_VISUAL_STARTER_PACKS = _BundledStarterPacks()


__all__ = [
    "DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID",
    "DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS",
    "DEFAULT_PERSONA_VISUAL_STARTER_PACKS",
    "LEGACY_PERSONA_VISUAL_STARTER_PACK_ID",
    "PersonaVisualStarterAsset",
    "PersonaVisualStarterPack",
    "PersonaVisualStarterProductionRecipe",
]
