"""Preserve VN Play's seeded choices while bounding scene candidate work."""

import hashlib
from collections import Counter
from collections.abc import Iterator, Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.VN_Play import assets
from tldw_Server_API.app.core.VN_Play.service import VNPlayService

pytestmark = pytest.mark.unit


def _legacy_choice(rows: list[dict[str, Any]], directive: dict[str, Any], seed: str) -> dict[str, Any] | None:
    """The original ranking on approved rows supplied in their original traversal order."""
    matches = [
        row
        for row in rows
        if (not directive.get("slot_key") or row.get("slot_key") == directive["slot_key"])
        and all(row.get("labels", {}).get(k) == v for k, v in directive.get("labels", {}).items())
    ]

    def key(row: dict[str, Any]) -> tuple[int, str]:
        identity = "|".join([seed, *(str(row.get(k, "")) for k in ("slot_key", "item_id", "variant_index"))])
        return (0 if row.get("preferred") else 1, hashlib.sha256(identity.encode()).hexdigest())

    return sorted(matches, key=key)[0] if matches else None


@pytest.mark.parametrize("seed", ["", "session-42", "夜|day:3"])
def test_scene_choices_match_original_stable_sort(seed: str) -> None:
    """Include broad, repeated, filtered, raw alias and unmatched directives."""
    rows: list[dict[str, Any]] = [
        {
            "item_id": n,
            "slot_key": f"pose.{n % 3}",
            "variant_index": n % 5,
            "labels": {"mood": n % 2},
            "preferred": n in (3, 9, 11),
        }
        for n in range(15)
    ]
    manifest = {
        "assets": {
            "sprite": rows[:5] + [None, {"item_id": 20, "approved": False}],
            "sprites": rows[5:10] + [{"item_id": 21, "review_status": "draft"}],
            " Sprite ": rows[10:12] + [{"item_id": 22, "status": "pending"}],
            "depth_companions": tuple(rows[12:]),
            "bad": "skip",
        }
    }
    sprites = rows[5:10] + rows[:5]
    cases: list[tuple[dict[str, Any], list[dict[str, Any]]]] = [
        ({}, rows),
        ({"asset_type": "sprite"}, sprites),
        ({"asset_type": "sprites"}, sprites),
        ({"asset_type": " Sprite "}, sprites + rows[10:12]),
        ({"labels": {"mood": 0}}, rows),
        ({"asset_type": "depth", "slot_key": "pose.1"}, rows[12:]),
        ({"asset_type": "depth_companion"}, rows[12:]),
        ({"slot_key": "missing"}, rows),
    ] * 3
    actual = assets.resolve_scene_directives(manifest, [directive for directive, _ in cases], seed=seed)
    for index, (result, (directive, eligible)) in enumerate(zip(actual, cases, strict=True)):
        expected = _legacy_choice(eligible, directive, f"{seed}:{index}")
        assert result.item == expected  # nosec B101
        assert result.directive == directive  # nosec B101
        assert result.reason == ("asset_not_found" if expected is None else None)  # nosec B101


def test_equal_rank_preserves_alias_order_and_independent_result_records() -> None:
    """Broad lookups visit manifest order, typed lookups visit plural before singular."""
    manifest = {"assets": {"cg": [{"item_id": 1, "label": "first"}], "cgs": [{"item_id": 1, "label": "second"}]}}
    first, second, again = assets.resolve_scene_directives(manifest, [{}, {"asset_type": "cg"}, {}], seed="s")
    assert first.item and second.item and again.item  # nosec B101
    assert [first.item["label"], second.item["label"], again.item["label"]] == [
        "first",
        "second",
        "first",
    ]  # nosec B101
    first.item["label"] = "mutated"
    assert again.item == manifest["assets"]["cg"][0] == {"item_id": 1, "label": "first"}  # nosec B101


@pytest.mark.parametrize("runtime", [False, True])
def test_repeated_directives_index_once_and_select_in_linear_comparisons(
    monkeypatch: pytest.MonkeyPatch, runtime: bool
) -> None:
    """Count manifest row copies, indexed field reads and actual digest comparisons."""
    counts: Counter[str] = Counter()

    class Row(Mapping[str, Any]):
        def __init__(self, number: int) -> None:
            self.data = {"item_id": number, "slot_key": "front", "asset_type": "sprite"}

        def __getitem__(self, key: str) -> Any:
            counts[key] += 1
            return self.data[key]

        def __iter__(self) -> Iterator[str]:
            counts["copy"] += 1
            return iter(self.data)

        def __len__(self) -> int:
            return len(self.data)

    class Digest(str):
        def __lt__(self, other: str) -> bool:
            counts["comparisons"] += 1
            return super().__lt__(other)

    def sha256(value: bytes) -> Any:
        digest = hashlib.sha256(value).hexdigest()
        return SimpleNamespace(hexdigest=lambda: Digest(digest))

    monkeypatch.setattr(assets, "hashlib", SimpleNamespace(sha256=sha256))
    manifest = {"assets": {"sprites": [Row(n) for n in range(300)]}}
    directives = [{"asset_type": "sprite"}, {}, {"slot_key": "front"}] * 2
    if runtime:
        service = VNPlayService(repo=Mock(), owner_user_id=1)
        monkeypatch.setattr(service, "_build_pack_manifest", lambda _: manifest)
        events, _, warnings = service._prepare_visual_directives(
            session=Mock(seed="session", vn_asset_pack_id=1),
            session_id=1,
            turn_request_id=1,
            directives=directives,
            scene_version=2,
        )
        assert not warnings and len(events) == 2 * len(directives)  # nosec B101
    else:
        results = assets.resolve_scene_directives(manifest, directives, seed="session")
        assert all(result.applied for result in results)  # nosec B101
    assert counts["copy"] <= len(directives)  # nosec B101
    assert counts["approved"] == 300  # nosec B101
    assert counts["item_id"] <= 300 + len(directives)  # nosec B101
    assert counts["comparisons"] == 299 * len(directives)  # nosec B101


def test_runtime_keeps_seed_position_across_casting_directives(monkeypatch: pytest.MonkeyPatch) -> None:
    """An intervening Visual Identity rejection still occupies its directive index."""
    rows: list[dict[str, Any]] = [{"item_id": n, "asset_type": "sprite"} for n in range(12)]
    service = VNPlayService(repo=Mock(), owner_user_id=1)
    monkeypatch.setattr(service, "_build_pack_manifest", lambda _: {"assets": {"sprites": rows}})
    directives = [{}, {"actor_kind": "character", "actor_id": 42}, {}]
    _, updates, warnings = service._prepare_visual_directives(
        session=Mock(seed="scene", vn_asset_pack_id=1),
        session_id=1,
        turn_request_id=1,
        directives=directives,
        scene_version=2,
    )
    assert updates["active_sprite_items"] == [_legacy_choice(rows, {}, f"scene:{i}") for i in (0, 2)]  # nosec B101
    assert [entry["reason"] for entry in warnings] == ["visual_identity_resolver_unavailable"]  # nosec B101


def test_scene_index_respects_cast_members_across_repeated_directives() -> None:
    """A preferred guest cannot replace the lead or bypass an explicit slot."""
    lead = {"asset_type": "sprite", "member_key": "lead", "slot_key": "left"}
    guest = {"asset_type": "sprite", "member_key": "guest", "slot_key": "right", "preferred": True}
    invalid = {"asset_type": "sprite", "slot_key": "unknown"}
    manifest = {"schema_version": "vn_asset_manifest.v2", "assets": {"sprites": [lead, guest, invalid]}}
    directives = [
        {"asset_type": "sprite"},
        {"asset_type": "sprite", "member_key": "lead"},
        {"slot_key": "right"},
        {"slot_key": "right", "member_key": "lead"},
        {"slot_key": "unknown"},
    ]
    results = assets.resolve_scene_directives(manifest, directives, seed="cast")
    assert [result.item for result in results] == [None, lead, guest, None, None]
