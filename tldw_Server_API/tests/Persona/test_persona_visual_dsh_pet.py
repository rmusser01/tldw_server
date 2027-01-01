"""Declarative dsh-pet import previews use synthetic, local-only assets."""

import io
import json
import tarfile
import zipfile

import pytest

from tldw_Server_API.app.core.Persona.companion_behavior import normalize_companion_behavior
from tldw_Server_API.app.core.Persona.visual_portability.dsh_pet import (
    DshPetImportError,
    inspect_dsh_pet_archive,
    materialize_dsh_pet_media,
)
from tldw_Server_API.app.core.Persona.visual_portability.safe_archive import SafeArchiveError
from tldw_Server_API.app.core.Persona.visuals import custom_visual_state_id_error


def _write_dsh_archive(tmp_path, config, assets, *, npm=False, extra=None):
    path = tmp_path / "dsh-upload.data"
    root = "package/assets/" if npm else ""
    entries = {root + "config.jsonc": ("// authored data\n" + json.dumps(config, ensure_ascii=False)).encode()}
    entries.update({root + f"webm/{name}.webm": b"\x1a\x45\xdf\xa3" + name.encode() for name in assets})
    entries.update(extra or {})
    if npm:
        with tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            for name, content in entries.items():
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
    else:
        with zipfile.ZipFile(path, "w") as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
    return path


@pytest.mark.parametrize("npm", [False, True])
def test_plural_pools_relative_weights_and_unicode_map_to_native_review(tmp_path, npm):
    names = ["静か", "Café", "Cafe", "look over", "step", "fast step", "tap", "lift", "書く"]
    config = {
        "pets": [{"size": 462, "position": {"corner": "top-right"}}, {"size": 240}],
        "animationWeights": {"idle": 10, "turn": 4, "move": 6},
        "animations": {
            "idle": names[:3],
            "turn": ["look over"],
            "moves": {
                "default": {"leadSec": 1, "tailSec": 2, "minDist": 20},
                "actions": [{"name": "step"}, {"name": "fast step", "params": {"leadSec": 5}}],
            },
            "clicks": ["tap"],
            "drag": ["lift"],
            "categories": [{"id": "文字", "noMirror": True, "weight": 7, "actions": ["書く"]}],
            "events": {},
        },
    }
    proposal = inspect_dsh_pet_archive(_write_dsh_archive(tmp_path, config, names, npm=npm))
    rows = {item.label: item for item in proposal.mappings}
    assert len(rows) == len(names)
    assert rows["静か"].native_state == "idle"
    assert rows["Café"].native_state.startswith("ambient.idle.cafe-")
    assert rows["Cafe"].native_state.startswith("ambient.idle.cafe-")
    assert rows["Café"].native_state != rows["Cafe"].native_state
    assert rows["look over"].native_state.startswith("ambient.turn.")
    assert rows["step"].native_state.startswith("ambient.move.")
    assert rows["tap"].native_state.startswith("reaction.click.")
    assert rows["lift"].native_state.startswith("reaction.drag.")
    assert rows["書く"].native_state.startswith("ambient.category.")
    assert rows["書く"].mirror_policy == "prohibited"
    assert rows["書く"].source_category == "文字"
    assert rows["書く"].weight == 7
    assert rows["step"].weight == rows["fast step"].weight == 3

    durations = {rows["step"].member_name: 5000, rows["fast step"].member_name: 2500}
    review = proposal.to_review_dict(durations_ms=durations)
    review_rows = {item["label"]: item for item in review["mappings"]}
    assert review_rows["step"]["movement"] == {
        "direction": "horizontal",
        "motion_start_ratio": 0.2,
        "motion_end_ratio": 0.6,
    }
    assert review_rows["fast step"]["movement"] == {
        "direction": "horizontal",
        "motion_start_ratio": 1.0,
        "motion_end_ratio": 1.0,
    }
    assert review["clamps"][0]["state"] == rows["fast step"].native_state
    assert review["first_size_hint"] == 462
    assert set(review["ignored_fields"]) >= {"pets[].position", "pets.multiplicity", "animations.events"}
    assert review["fallback_required"] is True
    assert len(review["source_fingerprint"]) == 64
    states = {item.native_state for item in proposal.mappings}
    assert normalize_companion_behavior(review["companion_behavior"], resolvable_state_ids=states)
    assert inspect_dsh_pet_archive(proposal.archive.path).mappings == proposal.mappings


@pytest.mark.parametrize("invalid", [-1, True, "3", float("inf"), float("nan"), 10001])
def test_invalid_relative_weights_are_rejected(tmp_path, invalid):
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": ["a"]}, "animationWeights": {"idle": invalid}}, ["a"])

    with pytest.raises(DshPetImportError, match="invalid_dsh_pet_(?:number|config)"):
        inspect_dsh_pet_archive(path)


@pytest.mark.parametrize("name", ["https://example.invalid/idle.webm", "//example.invalid/idle.webm", "file:idle.webm"])
def test_non_local_media_references_are_rejected(tmp_path, name):
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": [name]}}, [])

    with pytest.raises(DshPetImportError, match="non_local_dsh_pet_media"):
        inspect_dsh_pet_archive(path)


def test_explicit_remote_source_is_rejected_even_when_a_local_name_exists(tmp_path):
    config = {"animations": {"idle": [{"name": "a", "src": "https://example.invalid/clip.webm"}]}}
    path = _write_dsh_archive(tmp_path, config, ["a"])

    with pytest.raises(DshPetImportError, match="non_local_dsh_pet_media"):
        inspect_dsh_pet_archive(path)


def test_native_id_omits_reserved_markers_and_preserves_the_display_label(tmp_path):
    names = ["idle", "password dance"]
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": names}}, names)

    _, variant = inspect_dsh_pet_archive(path).mappings

    assert variant.label == "password dance"
    assert custom_visual_state_id_error(variant.native_state) is None


def test_repeated_pool_entries_remain_distinct_and_keep_their_relative_weight(tmp_path):
    config = {"animations": {"idle": ["a"], "clicks": ["a", "a"]}}
    path = _write_dsh_archive(tmp_path, config, ["a"])

    _, first, second = inspect_dsh_pet_archive(path).mappings

    assert first.native_state != second.native_state
    assert first.weight == second.weight == 0.5


def test_multiple_conventionally_named_configs_are_ambiguous(tmp_path):
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": ["a"]}}, ["a"], extra={"package/config.json": b"{}"})

    with pytest.raises(DshPetImportError, match="ambiguous_dsh_pet_config"):
        inspect_dsh_pet_archive(path)


def test_multiple_candidates_for_local_media_are_ambiguous(tmp_path):
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": ["a"]}}, ["a"], extra={"a.webm": b"video"})

    with pytest.raises(DshPetImportError, match="ambiguous_dsh_pet_media"):
        inspect_dsh_pet_archive(path)


def test_materialization_streams_unique_members_into_server_named_files(tmp_path):
    config = {"animations": {"idle": ["静か"], "clicks": ["静か"]}}
    proposal = inspect_dsh_pet_archive(_write_dsh_archive(tmp_path, config, ["静か"], npm=True))
    private = tmp_path / "private"
    private.mkdir(mode=0o700)

    files = materialize_dsh_pet_media(proposal, private)

    assert set(files) == {"package/assets/webm/静か.webm"}
    assert list(private.iterdir()) == [private / "dsh-media-0.webm"]
    assert files["package/assets/webm/静か.webm"].read_bytes() == b"\x1a\x45\xdf\xa3" + "静か".encode()


def test_cancelled_materialization_removes_its_partial_files(tmp_path):
    path = _write_dsh_archive(tmp_path, {"animations": {"idle": ["a"]}}, ["a"])
    proposal = inspect_dsh_pet_archive(path)
    private = tmp_path / "private"
    private.mkdir(mode=0o700)

    with pytest.raises(SafeArchiveError, match="cancelled"):
        materialize_dsh_pet_media(proposal, private, cancelled=lambda: any(private.iterdir()))

    assert not list(private.iterdir())
