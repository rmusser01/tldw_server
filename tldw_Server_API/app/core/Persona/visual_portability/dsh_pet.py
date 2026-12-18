"""Map declarative dsh-pet assets into an owner-reviewed Persona video proposal."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from tldw_Server_API.app.core.Persona.companion_behavior import MAX_BEHAVIOR_ENTRIES, MAX_BEHAVIOR_WEIGHT
from tldw_Server_API.app.core.Persona.visuals import MAX_STATE_CATALOG_LABEL_LENGTH, custom_visual_state_id_error
from tldw_Server_API.app.core.Utils.jsonc import strip_jsonc_comments

from .archive import normalize_member_name
from .safe_archive import (
    ARCHIVE_CHUNK_BYTES,
    SafeArchiveError,
    SafeArchiveIndex,
    SafeArchiveLimits,
    inspect_safe_archive,
    open_archive_member,
    open_archive_members,
)

_MAX_CONFIG_BYTES = 256 * 1024
_CONFIG_NAMES = {"config.json", "config.jsonc", "main-config.json", "main-config.jsonc"}
_CONFIG_DIRECTORIES = {".", "assets", "package", "package/assets"}
_VIDEO_SUFFIXES = {".webm", ".mp4", ".mov", ".mkv", ".m4v"}
_MOTION_KEYS = {"leadSec", "tailSec"}
_SOURCE_FIELDS = {"path", "src", "file", "url"}
_URI_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_NON_SLUG = re.compile(r"[^a-z0-9]+")


class DshPetImportError(ValueError):
    """The declarative dsh-pet configuration cannot be proposed for review."""


@dataclass(frozen=True)
class DshPetMapping:
    """A display label, local source, and proposed native animation behavior."""

    native_state: str
    label: str
    member_name: str
    trigger: str
    category: str
    weight: float
    mirror_policy: Literal["allowed", "prohibited"]
    pool_weight: float
    pool_size: int
    source_category: str | None = None
    motion_lead_ms: float | None = None
    motion_tail_ms: float | None = None

    @property
    def mirror_safe(self) -> bool:
        """Return the proposed native mirroring flag."""
        return self.mirror_policy == "allowed"


@dataclass(frozen=True)
class DshPetImportProposal:
    """Source-bound mapping whose media still needs inspection and fallback review."""

    archive: SafeArchiveIndex
    config_member: str
    mappings: tuple[DshPetMapping, ...]
    ignored_fields: tuple[str, ...]
    first_size_hint: float | None

    @property
    def source_fingerprint(self) -> str:
        """Return the SHA-256 digest of the staged source archive."""
        return self.archive.sha256

    def to_review_dict(self, *, durations_ms: Mapping[str, int] | None = None) -> dict[str, Any]:
        """Describe the proposed states and apply motion clamps using inspected durations."""
        durations_ms = durations_ms or {}
        rows: list[dict[str, Any]] = []
        behavior_entries: list[dict[str, Any]] = []
        clamps: list[dict[str, Any]] = []
        unresolved_motion = False
        for mapping in self.mappings:
            row = asdict(mapping)
            row["mirror_safe"] = mapping.mirror_safe
            rows.append(row)
            behavior_entry = {
                "state": mapping.native_state,
                "trigger": mapping.trigger,
                "category": mapping.category,
                "suggested_weight": mapping.weight,
            }
            if mapping.motion_lead_ms is not None and mapping.motion_tail_ms is not None:
                duration = durations_ms.get(mapping.member_name)
                if duration is None:
                    unresolved_motion = True
                    continue
                if type(duration) is not int or duration <= 0:
                    raise DshPetImportError("invalid_dsh_pet_duration")
                requested_start = mapping.motion_lead_ms / duration
                requested_end = 1 - mapping.motion_tail_ms / duration
                start = min(1.0, requested_start)
                end = max(start, requested_end)
                movement = {"direction": "horizontal", "motion_start_ratio": start, "motion_end_ratio": end}
                row["movement"] = behavior_entry["movement"] = movement
                if start != requested_start or end != requested_end:
                    clamps.append(
                        {
                            "state": mapping.native_state,
                            "duration_ms": duration,
                            "requested": {"motion_start_ratio": requested_start, "motion_end_ratio": requested_end},
                            "applied": movement,
                        }
                    )
            behavior_entries.append(behavior_entry)
        return {
            "config_member": self.config_member,
            "mappings": rows,
            "clamps": clamps,
            "first_size_hint": self.first_size_hint,
            "ignored_fields": list(self.ignored_fields),
            "warnings": ["native_calm_scheduling_applies"],
            "fallback_required": True,
            "source_fingerprint": self.source_fingerprint,
            "companion_behavior": None if unresolved_motion else {"schema_version": 1, "entries": behavior_entries},
            "proposed_manifest": {
                "renderer_type": "video_clips",
                "manifest_version": 1,
                "states": {item.native_state: {"animation_id": item.native_state} for item in self.mappings},
            },
        }


def _never_cancelled() -> bool:
    return False


def inspect_dsh_pet_archive(
    path: Path,
    limits: SafeArchiveLimits = SafeArchiveLimits(),
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> DshPetImportProposal:
    """Read one supported configuration and map every supported plural pool."""
    archive = inspect_safe_archive(path, limits, cancelled=cancelled)
    configs = []
    for name in archive.members:
        member_path = PurePosixPath(name)
        if member_path.name in _CONFIG_NAMES and member_path.parent.as_posix() in _CONFIG_DIRECTORIES:
            configs.append(member_path)
    if not configs:
        raise DshPetImportError("missing_dsh_pet_config")
    if len(configs) != 1:
        raise DshPetImportError("ambiguous_dsh_pet_config")
    config_path = configs[0]
    config_member = config_path.as_posix()
    config = _read_config(archive, config_member, cancelled)
    ignored = set(config) - {"animations", "animationWeights", "pets", "noMirror"}
    size_hint = _first_size_hint(config, ignored)
    mappings: list[DshPetMapping] = []
    for pool in _pools(config, ignored):
        if len(mappings) + len(pool.values) > MAX_BEHAVIOR_ENTRIES:
            raise DshPetImportError("too_many_dsh_pet_mappings")
        mappings.extend(_map_pool(pool, archive, config_path, ignored))
    if not mappings or mappings[0].native_state != "idle":
        raise DshPetImportError("missing_dsh_pet_idle_pool")
    if len({item.native_state for item in mappings}) != len(mappings):
        raise DshPetImportError("duplicate_dsh_pet_mapping")
    return DshPetImportProposal(archive, config_member, tuple(mappings), tuple(sorted(ignored)), size_hint)


def materialize_dsh_pet_media(
    proposal: DshPetImportProposal,
    work_dir: Path,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> dict[str, Path]:
    """Copy each referenced member once into the caller's private work directory."""
    names = dict.fromkeys(mapping.member_name for mapping in proposal.mappings)
    destinations = {
        name: work_dir / f"dsh-media-{index}{PurePosixPath(name).suffix.lower()}" for index, name in enumerate(names)
    }
    created: list[Path] = []
    try:
        with open_archive_members(proposal.archive, destinations, cancelled=cancelled) as members:
            for member, stream in members:
                destination = destinations[member.name]
                with destination.open("xb") as output:
                    created.append(destination)
                    while chunk := stream.read(ARCHIVE_CHUNK_BYTES):
                        if cancelled():
                            raise SafeArchiveError("archive_inspection_cancelled")
                        output.write(chunk)
        if len(created) != len(destinations):
            raise SafeArchiveError("archive_changed")
    except BaseException:
        for destination in created:
            destination.unlink(missing_ok=True)
        raise
    return destinations


def _read_config(archive: SafeArchiveIndex, name: str, cancelled: Callable[[], bool]) -> dict[str, Any]:
    if archive.members[name].size > _MAX_CONFIG_BYTES:
        raise DshPetImportError("dsh_pet_config_too_large")
    with open_archive_member(archive, name, cancelled=cancelled) as stream:
        payload = b"".join(iter(lambda: stream.read(ARCHIVE_CHUNK_BYTES), b""))
    try:
        config = json.loads(
            strip_jsonc_comments(payload.decode("utf-8-sig")),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise DshPetImportError("invalid_dsh_pet_config") from exc
    return _object(config, "config")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output = dict(pairs)
    if len(output) != len(pairs):
        raise DshPetImportError("duplicate_dsh_pet_field")
    for key in output:
        _text(key, "config key")
    return output


def _reject_constant(value: str) -> None:
    raise DshPetImportError(f"invalid_dsh_pet_number: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise DshPetImportError("invalid_dsh_pet_number")
    return number


def _object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DshPetImportError(f"invalid_dsh_pet_object: {field}")
    return value


def _array(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise DshPetImportError(f"invalid_dsh_pet_array: {field}")
    return value


def _text(value: Any, field: str, *, max_bytes: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 or char == "\x7f" for char in value):
        raise DshPetImportError(f"invalid_dsh_pet_text: {field}")
    try:
        if len(value.encode("utf-8")) <= max_bytes:
            return value
    except UnicodeEncodeError:
        pass
    raise DshPetImportError(f"invalid_dsh_pet_text: {field}")


def _display_label(value: Any, field: str) -> str:
    label = _text(value, field)
    if len(label) > MAX_STATE_CATALOG_LABEL_LENGTH:
        raise DshPetImportError(f"invalid_dsh_pet_text: {field}")
    return label


def _number(value: Any, field: str, *, maximum: float) -> float:
    if type(value) not in {int, float} or not 0 <= value <= maximum:
        raise DshPetImportError(f"invalid_dsh_pet_number: {field}")
    return float(value)


def _no_mirror(value: Any) -> bool:
    if type(value) is not bool:
        raise DshPetImportError("invalid_dsh_pet_boolean: noMirror")
    return value


def _first_size_hint(config: dict[str, Any], ignored: set[str]) -> float | None:
    pets = [_object(pet, "pets[]") for pet in _array(config.get("pets", []), "pets")]
    for pet in pets:
        ignored.update(f"pets[].{key}" for key in pet.keys() - {"size"})
    if len(pets) > 1:
        ignored.add("pets.multiplicity")
        if any("size" in pet for pet in pets[1:]):
            ignored.add("pets[1:].size")
    if pets and "size" in pets[0]:
        result = _number(pets[0]["size"], "pets[0].size", maximum=sys.float_info.max)
        if result == 0:
            raise DshPetImportError("invalid_dsh_pet_number: pets[0].size")
        return result
    return None


@dataclass(frozen=True)
class _Pool:
    prefix: str
    trigger: str
    category: str
    values: list[Any]
    weight: float
    no_mirror: bool
    source_category: str | None = None
    motion_defaults: Mapping[str, Any] | None = None


def _pools(config: dict[str, Any], ignored: set[str]) -> Iterator[_Pool]:
    animations = _object(config.get("animations"), "animations")
    ignored.update(
        f"animations.{key}" for key in animations.keys() - {"idle", "turn", "moves", "clicks", "drag", "categories"}
    )
    no_mirror = _no_mirror(config.get("noMirror", False))
    raw_weights = _object(config.get("animationWeights", {}), "animationWeights")
    weights = {
        name: _number(raw_weights.get(name, 1), f"animationWeights.{name}", maximum=MAX_BEHAVIOR_WEIGHT)
        for name in ("idle", "turn", "move")
    }
    ignored.update(f"animationWeights.{key}" for key in raw_weights.keys() - weights.keys())
    if not _array(animations.get("idle", []), "idle"):
        raise DshPetImportError("missing_dsh_pet_idle_pool")
    for name in ("idle", "turn"):
        yield _Pool(
            f"ambient.{name}",
            "ambient",
            "idle_variant",
            _array(animations.get(name, []), name),
            weights[name],
            no_mirror,
        )
    moves = _object(animations.get("moves", {}), "animations.moves")
    defaults = _object(moves.get("default", {}), "animations.moves.default")
    ignored.update(f"animations.moves.{key}" for key in moves.keys() - {"default", "actions"})
    ignored.update(f"animations.moves.default.{key}" for key in defaults.keys() - _MOTION_KEYS)
    for name in defaults.keys() & _MOTION_KEYS:
        _motion_ms(defaults[name], name)
    yield _Pool(
        "ambient.move",
        "ambient",
        "move",
        _array(moves.get("actions", []), "moves.actions"),
        weights["move"],
        no_mirror,
        motion_defaults=defaults,
    )
    for name, trigger in (("clicks", "click"), ("drag", "drag")):
        yield _Pool(f"reaction.{trigger}", trigger, "reaction", _array(animations.get(name, []), name), 1, no_mirror)
    seen_categories: set[str] = set()
    for raw_category in _array(animations.get("categories", []), "animations.categories"):
        category = _object(raw_category, "animations.categories[]")
        label = _display_label(category.get("id"), "category id")
        if label in seen_categories:
            raise DshPetImportError("duplicate_dsh_pet_category")
        seen_categories.add(label)
        ignored.update(
            f"animations.categories[].{key}" for key in category.keys() - {"id", "actions", "weight", "noMirror"}
        )
        weight = _number(category.get("weight", 1), "category weight", maximum=MAX_BEHAVIOR_WEIGHT)
        category_no_mirror = _no_mirror(category.get("noMirror", False))
        yield _Pool(
            f"ambient.category.{_slug_digest(label, label)}",
            "ambient",
            "idle_variant",
            _array(category.get("actions"), "category.actions"),
            weight,
            no_mirror or category_no_mirror,
            label,
        )


def _map_pool(
    pool: _Pool,
    archive: SafeArchiveIndex,
    config_path: PurePosixPath,
    ignored: set[str],
) -> Iterator[DshPetMapping]:
    occurrences: dict[tuple[str, str], int] = {}
    for index, raw in enumerate(pool.values):
        action = {"name": raw} if isinstance(raw, str) else _object(raw, "animation action")
        source_fields = action.keys() & _SOURCE_FIELDS
        if len(source_fields) > 1:
            raise DshPetImportError("ambiguous_dsh_pet_media")
        source_field = next(iter(source_fields), "name")
        reference = _text(action.get(source_field), "media reference", max_bytes=4096)
        member = _resolve_media(archive, config_path, reference)
        default_label = action.get("name", PurePosixPath(member).stem)
        if isinstance(raw, str) and ("/" in raw or PurePosixPath(raw).suffix.lower() in _VIDEO_SUFFIXES):
            default_label = PurePosixPath(member).stem
        label = _display_label(action.get("label", default_label), "animation label")
        identity = (label, reference)
        occurrence = occurrences.get(identity, 0)
        occurrences[identity] = occurrence + 1
        slug = _slug_digest(label, reference, occurrence)
        native_state = "idle" if pool.prefix == "ambient.idle" and index == 0 else f"{pool.prefix}.{slug}"
        action_no_mirror = _no_mirror(action.get("noMirror", False))
        supported_fields = {"name", "label", "noMirror"} | _SOURCE_FIELDS
        lead_ms = tail_ms = None
        if pool.motion_defaults is not None:
            supported_fields.add("params")
            params = _object(action.get("params", {}), "moves.actions[].params")
            ignored.update(f"animations.moves.actions[].params.{key}" for key in params.keys() - _MOTION_KEYS)
            lead_ms, tail_ms = (
                _motion_ms(params.get(key, pool.motion_defaults.get(key, 0)), key) for key in ("leadSec", "tailSec")
            )
        ignored.update(f"{pool.prefix}[].{key}" for key in action.keys() - supported_fields)
        yield DshPetMapping(
            native_state=native_state,
            label=label,
            member_name=member,
            trigger=pool.trigger,
            category=pool.category,
            weight=pool.weight / len(pool.values),
            mirror_policy="prohibited" if pool.no_mirror or action_no_mirror else "allowed",
            pool_weight=pool.weight,
            pool_size=len(pool.values),
            source_category=pool.source_category,
            motion_lead_ms=lead_ms,
            motion_tail_ms=tail_ms,
        )


def _motion_ms(value: Any, field: str) -> float:
    return _number(value, field, maximum=sys.float_info.max / 1000) * 1000


def _slug_digest(label: str, reference: str, occurrence: int = 0) -> str:
    ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", errors="ignore").decode("ascii")
    slug = _NON_SLUG.sub("-", ascii_label.lower()).strip("-")[:22].rstrip("-") or "clip"
    digest = hashlib.sha256(f"{label}\0{reference}\0{occurrence}".encode()).hexdigest()[:10]
    state_suffix = f"{slug}-{digest}"
    return f"clip-{digest}" if custom_visual_state_id_error(f"ambient.{state_suffix}") else state_suffix


def _resolve_media(archive: SafeArchiveIndex, config_path: PurePosixPath, reference: str) -> str:
    if reference != reference.strip() or reference.startswith("//") or _URI_SCHEME.match(reference):
        raise DshPetImportError("non_local_dsh_pet_media")
    try:
        name = PurePosixPath(normalize_member_name(reference))
    except ValueError as exc:
        raise DshPetImportError("non_local_dsh_pet_media") from exc
    if name.suffix.lower() not in _VIDEO_SUFFIXES:
        name = name.with_name(f"{name.name}.webm")
    root = PurePosixPath("package") if config_path.parts[0] == "package" else PurePosixPath()
    candidates = {config_path.parent / name, root / name}
    if len(name.parts) == 1:
        candidates.update(
            {
                config_path.parent / "webm" / name,
                root / "assets/webm" / name,
                root / "webm" / name,
                root / "main-animation/webm" / name,
                root / "assets" / name,
            }
        )
    matches = [candidate.as_posix() for candidate in candidates if candidate.as_posix() in archive.members]
    if not matches:
        raise DshPetImportError("missing_dsh_pet_media")
    if len(matches) > 1:
        raise DshPetImportError("ambiguous_dsh_pet_media")
    return matches[0]
