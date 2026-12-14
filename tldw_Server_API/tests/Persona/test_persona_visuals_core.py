from unittest.mock import Mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Persona import visuals as visuals_module
from tldw_Server_API.app.core.Persona.visual_renderer_capabilities import (
    PersonaVisualRendererCapability,
    get_persona_visual_renderer_capability,
    list_persona_visual_renderer_capabilities,
)
from tldw_Server_API.app.core.Persona.visuals import (
    MAX_FRAMES_PER_ANIMATION,
    REQUIRED_VISUAL_STATES,
    VISUAL_STATE_IDS,
    PersonaVisualManifestError,
    validate_sprite_static_coverage,
    validate_visual_manifest,
)

pytestmark = pytest.mark.unit


def _activatable_manifest() -> dict:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {
            "idle": {"animation_id": "idle"},
            "listening": {"animation_id": "listen"},
            "thinking": {"animation_id": "think"},
            "speaking": {"animation_id": "speak"},
            "error": {"animation_id": "error"},
        },
        "animations": {
            "idle": {"asset_ids": ["asset-idle"], "frame_rate": 1, "loop": True},
            "listen": {"asset_ids": ["asset-listen"], "frame_rate": 8, "loop": True},
            "think": {"asset_ids": ["asset-think"], "frame_rate": 8, "loop": True},
            "speak": {"asset_ids": ["asset-speak"], "frame_rate": 12, "loop": True},
            "error": {"asset_ids": ["asset-error"], "frame_rate": 1, "loop": False},
        },
        "fallbacks": {"tool_running": ["thinking", "idle"]},
    }


def _all_state_static_manifest(asset_id: str = "asset-still") -> dict:
    return {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {
            state: {"animation_id": "still"}
            for state in VISUAL_STATE_IDS
        },
        "animations": {
            "still": {
                "frames": [{"asset_id": asset_id}],
                "preview_frame": 0,
            }
        },
    }


def test_static_coverage_accepts_one_frame_png_for_all_nine_states() -> None:
    result = validate_sprite_static_coverage(
        _all_state_static_manifest(),
        [{"id": "asset-still", "detected_mime_type": "image/png", "decoded_frame_count": 1}],
    )

    assert result.is_valid is True
    assert result.errors == ()


@pytest.mark.parametrize(
    ("detected_mime_type", "decoded_frame_count"),
    [("image/gif", 1), ("image/gif", 2), ("image/webp", 2), ("image/png", 2)],
)
def test_static_coverage_rejects_non_png_or_animated_bytes(
    detected_mime_type: str,
    decoded_frame_count: int,
) -> None:
    result = validate_sprite_static_coverage(
        _all_state_static_manifest(),
        [
            {
                "id": "asset-still",
                "mime_type": "image/png",
                "detected_mime_type": detected_mime_type,
                "decoded_frame_count": decoded_frame_count,
            }
        ],
    )

    assert result.is_valid is False
    assert {error["code"] for error in result.errors} == {"static_asset_invalid"}


def test_static_coverage_uses_preview_frame_then_preview_asset_then_first_frame() -> None:
    manifest = _all_state_static_manifest("first")
    manifest["animations"]["still"] = {
        "frames": [{"asset_id": "first"}, {"asset_id": "preferred"}],
        "preview_frame": 1,
        "preview_asset_id": "first",
    }
    assets = [
        {"id": "first", "detected_mime_type": "image/gif", "decoded_frame_count": 2},
        {"id": "preferred", "detected_mime_type": "image/png", "decoded_frame_count": 1},
    ]

    assert validate_sprite_static_coverage(manifest, assets).is_valid is True


def test_static_coverage_requires_all_nine_builtin_states_to_resolve() -> None:
    manifest = _all_state_static_manifest()
    manifest["states"].pop("offline")

    result = validate_sprite_static_coverage(
        manifest,
        [{"id": "asset-still", "detected_mime_type": "image/png", "decoded_frame_count": 1}],
    )

    assert result.is_valid is False
    assert result.errors == ({"code": "static_state_unresolved", "state": "offline"},)


def test_renderer_capability_registry_exposes_v2_metadata_without_enabling_live2d() -> None:
    capabilities = list_persona_visual_renderer_capabilities()

    assert [cap.renderer_type for cap in capabilities] == ["sprite_frames", "live2d", "video_clips"]
    by_renderer = {cap.renderer_type: cap for cap in capabilities}
    sprite_frames = by_renderer["sprite_frames"]
    assert sprite_frames.display_name == "Sprite frames"
    assert sprite_frames.manifest_versions == (1,)
    assert sprite_frames.renderer_contract_versions == (1,)
    assert "frame" in sprite_frames.supported_asset_roles
    assert "sprite_sheet" in sprite_frames.supported_asset_roles
    assert "image/gif" in sprite_frames.allowed_mime_types
    assert ".gif" in sprite_frames.allowed_extensions
    assert sprite_frames.required_role_categories == ()
    assert sprite_frames.can_validate is True
    assert sprite_frames.can_activate is True
    assert sprite_frames.buddy_runtime_supported is True
    assert sprite_frames.import_supported is True
    assert sprite_frames.export_supported is True
    assert sprite_frames.setup_status == "supported"
    assert sprite_frames.setup_blockers == ()
    assert sprite_frames.disabled_reason is None

    live2d = by_renderer["live2d"]
    assert live2d.manifest_versions == (2,)
    assert live2d.renderer_contract_versions == (1,)
    assert "live2d_model_manifest" in live2d.supported_asset_roles
    assert live2d.required_role_categories == ("fallback_preview", "source_manifest")
    assert live2d.role_category_map["source_manifest"] == ("live2d_model_manifest",)
    assert live2d.can_validate is False
    assert live2d.can_activate is False
    assert live2d.buddy_runtime_supported is False
    assert live2d.import_supported is False
    assert live2d.export_supported is False
    assert live2d.requires_static_fallback is True
    assert live2d.setup_status == "unsupported_renderer"
    assert "runtime_adapter_not_implemented" in live2d.setup_blockers
    assert live2d.disabled_reason == "runtime_adapter_not_implemented"


def test_renderer_capability_role_category_map_is_immutable() -> None:
    live2d = get_persona_visual_renderer_capability("live2d")

    assert live2d is not None
    with pytest.raises(TypeError):
        live2d.role_category_map["source_manifest"] = ("source_manifest",)


def test_renderer_capability_rejects_unknown_setup_status() -> None:
    with pytest.raises(ValueError, match="setup_status"):
        PersonaVisualRendererCapability(
            renderer_type="broken",
            display_name="Broken",
            manifest_versions=(2,),
            can_validate=False,
            can_activate=False,
            buddy_runtime_supported=False,
            import_supported=False,
            export_supported=False,
            setup_status="not_real",
        )


def test_renderer_capability_lookup_keeps_live2d_non_activatable() -> None:
    assert get_persona_visual_renderer_capability("sprite_frames") is not None
    assert get_persona_visual_renderer_capability(" sprite_frames ") is None
    live2d = get_persona_visual_renderer_capability("live2d")
    assert live2d is not None
    assert live2d.can_validate is False
    assert live2d.can_activate is False
    assert get_persona_visual_renderer_capability("sprite_sheet") is None
    assert get_persona_visual_renderer_capability("not_real") is None


def test_valid_manifest_resolves_required_states_and_normalizes_frames() -> None:
    result = validate_visual_manifest(
        _activatable_manifest(),
        available_asset_ids={
            "asset-idle",
            "asset-listen",
            "asset-think",
            "asset-speak",
            "asset-error",
        },
        require_activatable=True,
    )

    assert set(result.resolved_required_states) == REQUIRED_VISUAL_STATES
    assert result.manifest["animations"]["idle"]["frames"] == [
        {"asset_id": "asset-idle"}
    ]


def test_manifest_accepts_declared_custom_state_catalog_references() -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {
        "tool.notes_search": {
            "label": "Searching notes",
            "kind": "tool_variant",
            "description": "Shown while the notes search tool runs.",
            "tags": ["tool", "notes"],
        }
    }
    manifest["states"]["tool.notes_search"] = {"animation_id": "tool-notes-search"}
    manifest["animations"]["tool-notes-search"] = {
        "asset_ids": ["asset-tool-notes-search"],
        "frame_rate": 8,
        "loop": True,
    }
    manifest["fallbacks"]["tool.notes_search"] = ["tool_running", "thinking", "idle"]
    manifest["authored_triggers"] = [
        {
            "id": "notes-search-tool",
            "source": "tool_name",
            "match": "notes.search",
            "state": "tool.notes_search",
            "duration_ms": 2400,
            "priority": 80,
        }
    ]

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={
            "asset-idle",
            "asset-listen",
            "asset-think",
            "asset-speak",
            "asset-error",
            "asset-tool-notes-search",
        },
        require_activatable=True,
    )

    assert set(result.resolved_required_states) == REQUIRED_VISUAL_STATES
    assert (
        result.manifest["states"]["tool.notes_search"]["animation_id"]
        == "tool-notes-search"
    )
    assert result.manifest["authored_triggers"][0]["source"] == "tool_name"


def test_manifest_rejects_builtin_state_catalog_redeclarations() -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {
        "idle": {
            "label": "Custom idle",
            "kind": "reaction",
        }
    }

    with pytest.raises(PersonaVisualManifestError, match="reserved"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


@pytest.mark.parametrize(
    ("state_id", "catalog_entry", "message"),
    [
        ("Tool.Search", {"label": "Bad case", "kind": "tool_variant"}, "state_catalog"),
        (
            "tool/search",
            {"label": "Bad slash", "kind": "tool_variant"},
            "state_catalog",
        ),
        ("tool.notes_search", {"label": "No kind"}, "kind"),
        ("tool.notes_search", {"label": "Bad kind", "kind": "unknown"}, "kind"),
        ("tool.notes_search", {"label": "", "kind": "tool_variant"}, "label"),
    ],
)
def test_manifest_rejects_invalid_state_catalog_entries(
    state_id: str,
    catalog_entry: dict[str, object],
    message: str,
) -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {state_id: catalog_entry}

    with pytest.raises(PersonaVisualManifestError, match=message):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


@pytest.mark.parametrize(
    ("state_id", "message"),
    [
        ("http:avatar", "unsafe prefix"),
        ("tool.api_key", "unsafe marker"),
    ],
)
def test_manifest_rejects_unsafe_state_catalog_ids_with_specific_messages(
    state_id: str,
    message: str,
) -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {
        state_id: {"label": "Unsafe identifier", "kind": "tool_variant"}
    }

    with pytest.raises(PersonaVisualManifestError, match=message):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


@pytest.mark.parametrize(
    ("catalog_entry", "message"),
    [
        ({"label": "Bad\x7fLabel", "kind": "tool_variant"}, "label"),
        (
            {
                "label": "Valid label",
                "kind": "tool_variant",
                "description": "Bad\x7fDescription",
            },
            "description",
        ),
        (
            {
                "label": "Valid label",
                "kind": "tool_variant",
                "tags": ["Bad\x7fTag"],
            },
            "tags",
        ),
    ],
)
def test_manifest_rejects_state_catalog_text_with_ascii_control_characters(
    catalog_entry: dict[str, object],
    message: str,
) -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {"tool.notes_search": catalog_entry}

    with pytest.raises(PersonaVisualManifestError, match=message):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_rejects_excessive_state_catalog_size() -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {
        f"tool.extra_{index}": {"label": f"Extra {index}", "kind": "tool_variant"}
        for index in range(257)
    }

    with pytest.raises(PersonaVisualManifestError, match="state_catalog"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_rejects_excessive_authored_triggers() -> None:
    manifest = _activatable_manifest()
    manifest["authored_triggers"] = [
        {
            "id": f"trigger-{index}",
            "source": "live_state",
            "match": "thinking",
            "state": "thinking",
            "duration_ms": 1000,
            "priority": 10,
        }
        for index in range(513)
    ]

    with pytest.raises(PersonaVisualManifestError, match="authored_triggers"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


_FALLBACK_STATES = (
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


@example(order=_FALLBACK_STATES)
@example(order=_FALLBACK_STATES[::-1])
@given(order=st.permutations(_FALLBACK_STATES))
def test_manifest_depth_is_independent_of_fallback_key_order(order) -> None:
    """A shortcut must not hide a longer path that shares the same suffix."""
    manifest = _all_state_static_manifest()
    graph = {key: [value] for key, value in zip(_FALLBACK_STATES, _FALLBACK_STATES[1:])}
    graph["offline"] = []
    graph["idle"].insert(0, "thinking")
    manifest["fallbacks"] = {key: graph[key] for key in order}
    with pytest.raises(PersonaVisualManifestError, match="depth"):
        validate_visual_manifest(manifest, available_asset_ids={"asset-still"}, require_activatable=True)

    # Both starting states now share the same eight-state path.
    graph["idle"].remove("wake_armed")
    validate_visual_manifest(manifest, available_asset_ids={"asset-still"}, require_activatable=True)


def test_depth_check_keeps_first_resolving_fallback() -> None:
    manifest = _activatable_manifest()
    del manifest["states"]["speaking"]
    manifest["fallbacks"]["speaking"] = ["tool_running", "idle"]
    result = validate_visual_manifest(
        manifest,
        available_asset_ids={"asset-idle", "asset-listen", "asset-think", "asset-speak", "asset-error"},
        require_activatable=True,
    )
    assert result.resolved_required_states["speaking"] == "think"


@pytest.mark.parametrize("value", [[], {}], ids=["array", "object"])
@pytest.mark.parametrize(
    ("path", "field"),
    [
        (("animations", "still", "preview_asset_id"), "preview_asset_id"),
        (("animations", "still", "frames", 0, "asset_id"), "asset_id"),
        (("states", "idle", "animation_id"), "animation_id"),
        (("state_catalog", "reaction.test", "kind"), "state_catalog[reaction.test].kind"),
        (("fallbacks", "idle", 0), "Fallback idle"),
        (("authored_triggers", 0, "source"), "authored_triggers[0].source"),
        (("authored_triggers", 0, "state"), "authored_triggers[0].state"),
    ],
)
def test_nested_manifest_references_report_the_field(path, field, value) -> None:
    manifest = _all_state_static_manifest()
    manifest["state_catalog"] = {"reaction.test": {"label": "Test", "kind": "reaction"}}
    manifest["fallbacks"] = {"idle": ["thinking"]}
    manifest["authored_triggers"] = [
        {
            "id": "reading",
            "source": "tool_name",
            "match": "read",
            "state": "thinking",
            "duration_ms": 500,
            "priority": 1,
        }
    ]
    target = manifest
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(PersonaVisualManifestError) as error:
        validate_visual_manifest(manifest, available_asset_ids={"asset-still"}, require_activatable=True)
    assert field in str(error.value)


@pytest.mark.parametrize("legacy", [False, True])
def test_frame_validation_has_one_isolation_boundary(monkeypatch, legacy: bool) -> None:
    manifest = _all_state_static_manifest()
    ids = [f"frame-{i}" for i in range(MAX_FRAMES_PER_ANIMATION)]
    frames = [{"asset_id": name} for name in ids]
    manifest["animations"]["still"] = {"asset_ids": ids} if legacy else {"frames": frames}
    copy = Mock(wraps=visuals_module.deepcopy)
    monkeypatch.setattr(visuals_module, "deepcopy", copy)
    result = validate_visual_manifest(manifest, available_asset_ids=set(ids), require_activatable=True)
    copy.assert_called_once_with(manifest)
    normalized = result.manifest["animations"]["still"]
    assert normalized["frames"] == frames
    normalized["frames"][0]["asset_id"] = "edited"
    assert frames[0]["asset_id"] == "frame-0"
    if legacy:
        normalized["asset_ids"].clear()
        assert len(ids) == MAX_FRAMES_PER_ANIMATION
        assert "frames" not in manifest["animations"]["still"]


@pytest.mark.parametrize("key", ["frames", "asset_ids"])
def test_oversize_frame_list_is_rejected_before_copy_or_expansion(monkeypatch, key: str) -> None:
    manifest = _all_state_static_manifest()
    item = {"asset_id": "asset-still"} if key == "frames" else "asset-still"
    manifest["animations"]["still"] = {key: [item] * (MAX_FRAMES_PER_ANIMATION + 1)}
    copy = Mock(wraps=visuals_module.deepcopy)
    monkeypatch.setattr(visuals_module, "deepcopy", copy)
    with pytest.raises(PersonaVisualManifestError, match="at most 240 frames"):
        validate_visual_manifest(manifest, available_asset_ids={"asset-still"}, require_activatable=True)
    copy.assert_not_called()


@pytest.mark.parametrize("reverse_order", [False, True], ids=["root-first", "leaf-first"])
def test_manifest_rejects_fallback_depth_over_eight(reverse_order: bool) -> None:
    manifest = _activatable_manifest()
    manifest["fallbacks"] = {
        "idle": ["wake_armed"],
        "wake_armed": ["listening"],
        "listening": ["thinking"],
        "thinking": ["speaking"],
        "speaking": ["tool_running"],
        "tool_running": ["approval_needed"],
        "approval_needed": ["error"],
        "error": ["offline"],
        "offline": [],
    }
    if reverse_order:
        manifest["fallbacks"] = dict(reversed(manifest["fallbacks"].items()))

    with pytest.raises(PersonaVisualManifestError, match="depth"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_accepts_shared_fallback_depth_of_eight() -> None:
    manifest = _all_state_static_manifest()
    manifest["fallbacks"] = {
        "idle": ["speaking", "wake_armed"],
        "wake_armed": ["listening"],
        "listening": ["thinking"],
        "thinking": ["speaking"],
        "speaking": ["tool_running"],
        "tool_running": ["approval_needed"],
        "approval_needed": ["error"],
    }

    validate_visual_manifest(manifest, available_asset_ids={"asset-still"}, require_activatable=True)


def test_manifest_rejects_custom_fallback_cycles() -> None:
    manifest = _activatable_manifest()
    manifest["state_catalog"] = {
        "reaction.one": {"label": "One", "kind": "reaction"},
        "reaction.two": {"label": "Two", "kind": "reaction"},
    }
    manifest["fallbacks"] = {
        "reaction.one": ["reaction.two"],
        "reaction.two": ["reaction.one"],
    }

    with pytest.raises(PersonaVisualManifestError, match="cycle"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


@pytest.mark.parametrize(
    "renderer_type",
    ["live2d", "static_image", "sprite_sheet", "not_real"],
)
def test_manifest_rejects_unsupported_renderer_types(renderer_type: str) -> None:
    manifest = _activatable_manifest()
    manifest["renderer_type"] = renderer_type

    with pytest.raises(PersonaVisualManifestError, match="unsupported renderer_type"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_rejects_whitespace_padded_renderer_type() -> None:
    manifest = _activatable_manifest()
    manifest["renderer_type"] = " sprite_frames "

    with pytest.raises(PersonaVisualManifestError, match="unsupported renderer_type"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_rejects_validation_only_capability_for_activation(monkeypatch) -> None:
    manifest = _activatable_manifest()
    validation_only_capability = PersonaVisualRendererCapability(
        renderer_type="sprite_frames",
        display_name="Sprite frames",
        manifest_versions=(1,),
        can_validate=True,
        can_activate=False,
        buddy_runtime_supported=True,
        import_supported=True,
        export_supported=True,
    )
    monkeypatch.setattr(
        visuals_module,
        "get_persona_visual_renderer_capability",
        lambda renderer_type: validation_only_capability,
    )

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={
            "asset-idle",
            "asset-listen",
            "asset-think",
            "asset-speak",
            "asset-error",
        },
        require_activatable=False,
    )
    assert result.manifest["renderer_type"] == "sprite_frames"

    with pytest.raises(
        PersonaVisualManifestError,
        match="unsupported renderer_type for activation",
    ):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_manifest_error_sanitizes_renderer_type_for_messages() -> None:
    manifest = _activatable_manifest()
    manifest["renderer_type"] = "live2d\nsecret"

    with pytest.raises(PersonaVisualManifestError) as exc_info:
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )

    message = str(exc_info.value)
    assert "\n" not in message
    assert "live2d\\nsecret" in message


def test_activation_rejects_missing_required_state() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {"idle": {"asset_ids": ["asset-idle"], "frame_rate": 1}},
        "fallbacks": {},
    }

    with pytest.raises(PersonaVisualManifestError, match="listening"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={"asset-idle"},
            require_activatable=True,
        )


def test_rejects_fallback_cycles() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {"idle": {"asset_ids": ["asset-idle"], "frame_rate": 1}},
        "fallbacks": {"thinking": ["tool_running"], "tool_running": ["thinking"]},
    }

    with pytest.raises(PersonaVisualManifestError, match="cycle"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={"asset-idle"},
            require_activatable=False,
        )


def test_accepts_sprite_sheet_regions_and_preview_frame() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "frames": [
                    {
                        "asset_id": "sheet-asset",
                        "region": {"x": 0, "y": 0, "width": 128, "height": 128},
                        "duration_ms": 120,
                    },
                    {
                        "asset_id": "sheet-asset",
                        "region": {"x": 128, "y": 0, "width": 128, "height": 128},
                        "duration_ms": 120,
                    },
                ],
                "frame_rate": 8,
                "preview_frame": 1,
            }
        },
    }

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={"sheet-asset"},
        available_asset_dimensions={"sheet-asset": (256, 128)},
        require_activatable=False,
    )

    assert result.manifest["animations"]["idle"]["frames"][1]["region"]["x"] == 128
    assert result.manifest["animations"]["idle"]["preview_frame"] == 1


def test_activatable_manifest_accepts_sprite_sheet_regions_with_known_dimensions() -> None:
    manifest = _activatable_manifest()
    for index, animation in enumerate(manifest["animations"].values()):
        animation.pop("asset_ids", None)
        animation["frames"] = [
            {
                "asset_id": "sheet-asset",
                "region": {
                    "x": index * 64,
                    "y": 0,
                    "width": 64,
                    "height": 64,
                },
                "duration_ms": 120,
            }
        ]

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={"sheet-asset"},
        available_asset_dimensions={"sheet-asset": (512, 128)},
        require_activatable=True,
    )

    assert set(result.resolved_required_states) == REQUIRED_VISUAL_STATES
    assert result.manifest["renderer_type"] == "sprite_frames"
    for animation in result.manifest["animations"].values():
        frame = animation["frames"][0]
        assert frame["asset_id"] == "sheet-asset"
        assert frame["region"]["width"] == 64
        assert frame["region"]["height"] == 64


def test_accepts_atlas_regions_without_known_dimensions_for_activation() -> None:
    """Accept atlas regions during activation before asset dimensions are known."""
    manifest = _activatable_manifest()
    manifest["animations"] = {
        animation_id: {
            "frames": [
                {
                    "asset_id": "atlas",
                    "region": {"x": index * 64, "y": 0, "width": 64, "height": 64},
                    "duration_ms": 100,
                }
            ],
            "frame_rate": 8,
            "preview_frame": 0,
        }
        for index, animation_id in enumerate(
            ["idle", "listen", "think", "speak", "error"]
        )
    }

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={"atlas"},
        available_asset_dimensions={},
        require_activatable=True,
    )

    assert set(result.resolved_required_states) == REQUIRED_VISUAL_STATES
    assert result.manifest["animations"]["idle"]["frames"][0]["region"]["width"] == 64


def test_rejects_sprite_sheet_regions_outside_asset_bounds() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "frames": [
                    {
                        "asset_id": "sheet-asset",
                        "region": {"x": 200, "y": 0, "width": 128, "height": 128},
                    }
                ],
                "frame_rate": 8,
            }
        },
    }

    with pytest.raises(PersonaVisualManifestError, match="region"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={"sheet-asset"},
            available_asset_dimensions={"sheet-asset": (256, 128)},
            require_activatable=False,
        )


def test_accepts_sprite_sheet_regions_without_dimensions_until_asset_metadata_exists() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "frames": [
                    {
                        "asset_id": "sheet-asset",
                        "region": {"x": 200, "y": 0, "width": 128, "height": 128},
                    }
                ],
                "frame_rate": 8,
            }
        },
    }

    result = validate_visual_manifest(
        manifest,
        available_asset_ids={"sheet-asset"},
        available_asset_dimensions={},
        require_activatable=False,
    )

    assert result.manifest["animations"]["idle"]["frames"][0]["region"] == {
        "x": 200,
        "y": 0,
        "width": 128,
        "height": 128,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("x", 1.5),
        ("y", "0"),
        ("width", 0),
        ("height", -1),
    ],
)
def test_rejects_malformed_atlas_region_values(field: str, value: object) -> None:
    """Reject atlas region coordinates or dimensions with invalid value shapes."""
    region = {"x": 0, "y": 0, "width": 64, "height": 64}
    region[field] = value
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "frames": [{"asset_id": "atlas", "region": region}],
            }
        },
    }

    with pytest.raises(PersonaVisualManifestError, match="region"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={"atlas"},
            available_asset_dimensions={"atlas": (256, 256)},
            require_activatable=False,
        )


def test_rejects_preview_frame_out_of_range() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "asset_ids": ["asset-idle"],
                "frame_rate": 1,
                "preview_frame": 2,
            }
        },
    }

    with pytest.raises(PersonaVisualManifestError, match="preview_frame"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={"asset-idle"},
            require_activatable=False,
        )


def test_rejects_too_many_frames() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {
            "idle": {
                "asset_ids": [
                    f"asset-{index}"
                    for index in range(MAX_FRAMES_PER_ANIMATION + 1)
                ],
                "frame_rate": 1,
            }
        },
    }

    with pytest.raises(PersonaVisualManifestError, match="240"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                f"asset-{index}" for index in range(MAX_FRAMES_PER_ANIMATION + 1)
            },
            require_activatable=False,
        )


def test_rejects_invalid_authored_triggers() -> None:
    manifest = _activatable_manifest()
    manifest["authored_triggers"] = [
        {
            "id": "bad-trigger",
            "source": "unknown",
            "match": "notes",
            "state": "tool_running",
            "duration_ms": 2500,
            "priority": 20,
        }
    ]

    with pytest.raises(PersonaVisualManifestError, match="source"):
        validate_visual_manifest(
            manifest,
            available_asset_ids={
                "asset-idle",
                "asset-listen",
                "asset-think",
                "asset-speak",
                "asset-error",
            },
            require_activatable=True,
        )


def test_rejects_unknown_assets() -> None:
    manifest = {
        "manifest_version": 1,
        "renderer_type": "sprite_frames",
        "states": {"idle": {"animation_id": "idle"}},
        "animations": {"idle": {"asset_ids": ["missing-asset"], "frame_rate": 1}},
    }

    with pytest.raises(PersonaVisualManifestError, match="missing-asset"):
        validate_visual_manifest(
            manifest,
            available_asset_ids=set(),
            require_activatable=False,
        )
