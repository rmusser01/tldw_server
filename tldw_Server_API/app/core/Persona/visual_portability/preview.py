"""Persona visual pack import preview validator."""

from __future__ import annotations

import json
import re
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from tldw_Server_API.app.core.Persona.companion_behavior import (
    CompanionBehaviorValidationError,
    normalize_companion_behavior,
)
from tldw_Server_API.app.core.Persona.visual_artwork import artwork_manifest_for_import
from tldw_Server_API.app.core.Persona.visual_import_preview_validators import (
    preview_renderer_import,
)
from tldw_Server_API.app.core.Persona.visual_manifest_assets import (
    collect_visual_manifest_asset_ids,
    video_manifest_asset_ids,
)
from tldw_Server_API.app.core.Persona.visual_media import VisualMediaError, validate_persona_video_output
from tldw_Server_API.app.core.Persona.visual_service import (
    MAX_VISUAL_UPLOAD_BYTES,
    PersonaVisualService,
    PersonaVisualServiceError,
)
from tldw_Server_API.app.core.Persona.visual_starter_recipe_taxonomy import (
    BUDDY_VISUAL_EXPECTED_ASSET_GROUP_IDS,
)
from tldw_Server_API.app.core.Persona.visual_video import (
    MAX_VISUAL_VIDEO_PACK_BYTES,
    MAX_VISUAL_VIDEO_PACK_CLIPS,
    VISUAL_VIDEO_MIME,
)
from tldw_Server_API.app.core.Persona.visuals import (
    PersonaVisualManifestError,
    resolved_visual_state_ids,
    validate_sprite_static_coverage,
    validate_visual_manifest,
)

from .archive import (
    DEFAULT_MAX_MEMBER_SIZE_BYTES,
    index_archive_members,
    normalize_member_name,
    open_visual_archive,
    staged_video_member,
)
from .codex_pet import (
    CODEX_PET_SCHEMA_VERSION,
    is_codex_pet_archive,
    load_codex_pet_archive,
)
from .constants import (
    ASSET_BYTES_STATUS_MISSING,
    ASSET_BYTES_STATUS_PRESENT,
    CHECKSUMS_PATH,
    MANIFEST_PATH,
    PERSONA_VISUAL_PACK_SCHEMA_VERSION,
    TRUST_MODE_TRUSTED_RESTORE,
    TRUST_MODE_UNTRUSTED_IMPORT,
)
from .fingerprints import canonical_payload_fingerprint, sha256_file, sha256_stream

_INTEGER_TEXT_RE = re.compile(r"^[+-]?[0-9]+$")


class NativeVisualContents(NamedTuple):
    """Metadata and lookup for a native archive whose ZIP members were checked."""

    manifest: Mapping[str, Any]
    pack: dict[str, Any]
    assets: list[dict[str, Any]]
    members: dict[str, zipfile.ZipInfo]
    asset_summary: dict[str, int]


def read_native_visual_contents(
    archive: zipfile.ZipFile,
    *,
    progress: Callable[[str, dict[str, Any]], None] | None = None,
    max_asset_items: int | None = None,
    max_asset_bytes: int | None = None,
) -> NativeVisualContents:
    """Read the native metadata and verify the declared archive and asset checksums."""
    members = _archive_members_by_normalized_name(archive)
    manifest = _require_mapping(_read_required_json(archive, members, MANIFEST_PATH), MANIFEST_PATH)
    if manifest.get("schema_version") != PERSONA_VISUAL_PACK_SCHEMA_VERSION:
        raise ValueError("unsupported_persona_visual_pack_schema")
    checksums = _require_mapping(_read_required_json(archive, members, CHECKSUMS_PATH), CHECKSUMS_PATH)
    if progress is not None:
        progress("validating_checksums", {"member_count": len(members)})
    digests = _validate_checksums(archive, members, checksums)
    pack = _section_record(
        _read_required_json(archive, members, "metadata/pack.json"), key="pack", path="metadata/pack.json"
    )
    assets = _section_list(
        _read_required_json(archive, members, "metadata/assets.json"), key="assets", path="metadata/assets.json"
    )
    if max_asset_items is not None and len(assets) > max_asset_items:
        raise ValueError("too_many_archive_assets")
    if progress is not None:
        progress("validating_assets", {"asset_count": len(assets)})
    asset_summary = _validate_assets(
        archive, members, assets=assets, digests=digests, max_present_bytes=max_asset_bytes
    )
    return NativeVisualContents(manifest, pack, assets, members, asset_summary)


class PersonaVisualPackImportPreviewer:
    """Validate a persona visual pack archive and produce a review plan."""

    def create_preview(
        self,
        *,
        archive_path: Path,
        owner_user_id: str,
        target_persona_id: str | None = None,
        target_packs: Iterable[Mapping[str, Any]] | None = None,
        progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        archive_path = Path(archive_path)
        self._progress(progress, "validating_archive", {"archive_path": str(archive_path)})
        if is_codex_pet_archive(archive_path):
            return self._create_codex_pet_preview(
                archive_path=archive_path,
                target_persona_id=target_persona_id,
                target_packs=target_packs,
                progress=progress,
            )
        archive_sha256 = sha256_file(archive_path)

        with open_visual_archive(archive_path) as archive:
            manifest, pack, assets, members, asset_summary = read_native_visual_contents(archive, progress=progress)
            visual_manifest = artwork_manifest_for_import(pack)
            native_video = visual_manifest.get("renderer_type") == "video_clips"
            if native_video != (pack.get("renderer_type") == "video_clips") or (
                not native_video and any(_declares_video_asset(asset) for asset in assets)
            ):
                raise ValueError("invalid_archive_video_inventory")
            if not native_video and any(member.file_size > DEFAULT_MAX_MEMBER_SIZE_BYTES for member in members.values()):
                raise ValueError("archive_member_too_large")
            renderer_import_preview: dict[str, Any] | None = None
            resolved_required_states: Mapping[str, str] = {}
            behavior_state_ids: set[str] = set()
            if not native_video and _uses_renderer_import_preview(visual_manifest):
                renderer_import_preview = preview_renderer_import(
                    manifest=visual_manifest,
                    assets=assets,
                ).to_dict()
            else:
                available_asset_ids = {
                    str(asset["source_asset_id"]) for asset in assets if asset.get("source_asset_id") not in (None, "")
                }
                available_dimensions = {
                    str(asset["source_asset_id"]): (int(asset["width"]), int(asset["height"]))
                    for asset in assets
                    if asset.get("source_asset_id") not in (None, "")
                    and asset.get("width") is not None
                    and asset.get("height") is not None
                }
                try:
                    manifest_validation = validate_visual_manifest(
                        visual_manifest,
                        available_asset_ids=available_asset_ids,
                        available_asset_dimensions=available_dimensions,
                        require_activatable=False,
                    )
                except PersonaVisualManifestError as exc:
                    raise ValueError("malformed_visual_manifest") from exc
                if native_video:
                    if asset_summary["present_asset_bytes"] > MAX_VISUAL_VIDEO_PACK_BYTES:
                        raise ValueError("archive_assets_too_large")
                    self._progress(progress, "validating_video_clips", {})
                    _validate_native_video_assets(archive, members, assets, manifest_validation.manifest)
                resolved_required_states = manifest_validation.resolved_required_states
                behavior_state_ids = resolved_visual_state_ids(manifest_validation.manifest)
            try:
                pack["companion_behavior"] = normalize_companion_behavior(
                    pack.get("companion_behavior"),
                    resolvable_state_ids=behavior_state_ids,
                )
            except CompanionBehaviorValidationError as exc:
                raise ValueError("malformed_companion_behavior") from exc

        validation_warnings = _validation_warnings(assets)
        source_persona_id = str(pack.get("source_persona_id") or "")
        conflicts = _target_pack_conflicts(pack=pack, target_packs=target_packs)
        replaceable_pack_ids = _replaceable_pack_ids(conflicts)
        target_modes = ["create_new"]
        if replaceable_pack_ids:
            target_modes.append("replace_draft")
        required_choices = _required_choices(
            source_persona_id=source_persona_id,
            target_persona_id=target_persona_id,
            conflicts=conflicts,
            replaceable_pack_ids=replaceable_pack_ids,
        )
        preview_fingerprint = _preview_fingerprint(
            manifest=manifest,
            pack=pack,
            assets=assets,
        )
        proposed_plan = {
            "target_mode": "create_new",
            "target_modes": target_modes,
            "trust_modes": [
                TRUST_MODE_TRUSTED_RESTORE,
                TRUST_MODE_UNTRUSTED_IMPORT,
            ],
            "default_trust_mode": TRUST_MODE_UNTRUSTED_IMPORT,
            "default_target_mode": "create_new",
            "review_before_commit": True,
            "default_target_persona_id": target_persona_id or source_persona_id or None,
            "missing_asset_policy": "skip_unreferenced_block_referenced",
            "replaceable_pack_ids": replaceable_pack_ids,
            "update_identity_rules": {
                "assets": [
                    "source_asset_id",
                    "asset_role+checksum_sha256",
                ],
                "manifest": "state_and_animation_ids",
            },
        }
        preview_status = "completed"
        if renderer_import_preview is not None:
            proposed_plan["renderer_import_preview"] = renderer_import_preview
            proposed_plan["commit_eligible"] = bool(renderer_import_preview.get("can_commit"))
            proposed_plan["activation_eligible"] = bool(renderer_import_preview.get("activation_eligible"))
            proposed_plan["commit_blockers"] = list(renderer_import_preview.get("blockers") or [])
            if not proposed_plan["commit_eligible"]:
                preview_status = "blocked"
        quota_estimate = {
            "asset_bytes": asset_summary["present_asset_bytes"],
            "present_asset_items": asset_summary["present_asset_items"],
            "missing_asset_items": asset_summary["missing_asset_items"],
        }
        bundle_summary = _bundle_summary(
            manifest=manifest,
            pack=pack,
            assets=assets,
            asset_summary=asset_summary,
            resolved_required_states=resolved_required_states,
        )
        if renderer_import_preview is None and any(
            asset["manifest_referenced"] and asset["asset_bytes_status"] == ASSET_BYTES_STATUS_MISSING
            for asset in bundle_summary["assets"]
        ):
            preview_status = "blocked"
            proposed_plan.update(
                commit_eligible=False, activation_eligible=False, commit_blockers=["missing_referenced_asset_bytes"]
            )
        self._progress(progress, "completed", {"archive_sha256": archive_sha256})
        return {
            "status": preview_status,
            "archive_sha256": archive_sha256,
            "canonical_payload_fingerprint": preview_fingerprint,
            "schema_version": PERSONA_VISUAL_PACK_SCHEMA_VERSION,
            "bundle_summary": bundle_summary,
            "validation_warnings": validation_warnings,
            "conflicts": conflicts,
            "proposed_plan": proposed_plan,
            "quota_estimate": quota_estimate,
            "required_choices": required_choices,
            "target_warnings": _target_warnings(
                source_persona_id=source_persona_id,
                target_persona_id=target_persona_id,
            ),
        }

    def _create_codex_pet_preview(
        self,
        *,
        archive_path: Path,
        target_persona_id: str | None,
        target_packs: Iterable[Mapping[str, Any]] | None,
        progress: Callable[[str, dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        """Return an import preview for a Petdex/Codex pet archive."""
        self._progress(progress, "validating_codex_pet", {"archive_path": str(archive_path)})
        payload = load_codex_pet_archive(archive_path)
        archive_sha256 = sha256_file(archive_path)
        pack = payload.pack
        assets = payload.assets
        asset_summary = {
            "present_asset_items": len(assets),
            "missing_asset_items": 0,
            "present_asset_bytes": sum(
                len(payload.asset_files[str(asset["asset_path"])])
                for asset in assets
                if asset.get("asset_path") in payload.asset_files
            ),
        }
        conflicts = _target_pack_conflicts(pack=pack, target_packs=target_packs)
        replaceable_pack_ids = _replaceable_pack_ids(conflicts)
        target_modes = ["create_new"]
        if replaceable_pack_ids:
            target_modes.append("replace_draft")
        required_choices = _required_choices(
            source_persona_id=None,
            target_persona_id=target_persona_id,
            conflicts=conflicts,
            replaceable_pack_ids=replaceable_pack_ids,
        )
        proposed_plan = {
            "target_mode": "create_new",
            "target_modes": target_modes,
            "trust_modes": [
                TRUST_MODE_TRUSTED_RESTORE,
                TRUST_MODE_UNTRUSTED_IMPORT,
            ],
            "default_trust_mode": TRUST_MODE_UNTRUSTED_IMPORT,
            "default_target_mode": "create_new",
            "review_before_commit": True,
            "commit_eligible": True,
            "default_target_persona_id": target_persona_id,
            "missing_asset_policy": "import_all_codex_pet_atlas_bytes",
            "source_format": "codex_pet",
            "replaceable_pack_ids": replaceable_pack_ids,
            "update_identity_rules": {
                "assets": [
                    "source_asset_id",
                    "asset_role+checksum_sha256",
                ],
                "manifest": "state_and_animation_ids",
            },
        }
        bundle_summary = _bundle_summary(
            manifest=payload.manifest,
            pack=pack,
            assets=assets,
            asset_summary=asset_summary,
            resolved_required_states=payload.resolved_required_states,
        )
        self._progress(progress, "completed", {"archive_sha256": archive_sha256})
        return {
            "status": "completed",
            "archive_sha256": archive_sha256,
            "canonical_payload_fingerprint": _preview_fingerprint(
                manifest=payload.manifest,
                pack=pack,
                assets=assets,
            ),
            "schema_version": CODEX_PET_SCHEMA_VERSION,
            "bundle_summary": bundle_summary,
            "validation_warnings": [],
            "conflicts": conflicts,
            "proposed_plan": proposed_plan,
            "quota_estimate": {
                "asset_bytes": asset_summary["present_asset_bytes"],
                "present_asset_items": asset_summary["present_asset_items"],
                "missing_asset_items": asset_summary["missing_asset_items"],
            },
            "required_choices": required_choices,
            "target_warnings": [],
        }

    def _progress(
        self,
        progress: Callable[[str, dict[str, Any]], None] | None,
        stage: str,
        payload: dict[str, Any],
    ) -> None:
        if progress is not None:
            progress(stage, payload)


def _archive_members_by_normalized_name(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return index_archive_members(archive, native=True, allow_video_members=True)


def _read_required_json(
    archive: zipfile.ZipFile,
    members: Mapping[str, zipfile.ZipInfo],
    path: str,
) -> Any:
    if path not in members:
        raise ValueError(f"missing_required_archive_member: {path}")
    return _read_json(archive, members[path], path=path)


def _read_json(archive: zipfile.ZipFile, info: zipfile.ZipInfo, *, path: str) -> Any:
    try:
        return json.loads(archive.read(info).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed_metadata: {path}") from exc


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"malformed_metadata: {path}")
    return value


def _section_record(value: Any, *, key: str, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not isinstance(value.get(key), Mapping):
        raise ValueError(f"malformed_metadata: {path}")
    return dict(value[key])


def _section_list(value: Any, *, key: str, path: str) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping) or not isinstance(value.get(key), list):
        raise ValueError(f"malformed_metadata: {path}")
    records: list[dict[str, Any]] = []
    for item in value[key]:
        if not isinstance(item, Mapping):
            raise ValueError(f"malformed_metadata: {path}")
        records.append(dict(item))
    return records


def _uses_renderer_import_preview(visual_manifest: Mapping[str, Any]) -> bool:
    """Return whether archive preview should use renderer capability diagnostics."""

    manifest_version = _coerce_manifest_version(visual_manifest.get("manifest_version"))
    return manifest_version is not None and manifest_version != 1


def _coerce_manifest_version(value: Any) -> int | None:
    """Normalize JSON manifest version values used for preview-path routing."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        return int(stripped) if _INTEGER_TEXT_RE.fullmatch(stripped) else None
    return None


def _validate_checksums(
    archive: zipfile.ZipFile,
    members: Mapping[str, zipfile.ZipInfo],
    checksums: Mapping[str, Any],
) -> dict[str, str]:
    """Return verified digests for this archive read only, keyed by normalized member."""
    digests: dict[str, str] = {}
    seen_paths: set[str] = set()
    for path, expected in sorted(checksums.items()):
        normalized_path = normalize_member_name(str(path))
        if normalized_path in seen_paths:
            raise ValueError("duplicate_checksum_path")
        seen_paths.add(normalized_path)
        if normalized_path == CHECKSUMS_PATH:
            continue
        if normalized_path not in members:
            raise ValueError(f"checksum_member_missing: {normalized_path}")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"checksum_malformed: {normalized_path}")
        with archive.open(members[normalized_path]) as stream:
            actual = sha256_stream(stream)
        if actual != expected:
            raise ValueError(f"checksum_mismatch: {normalized_path}")
        digests[normalized_path] = actual
    return digests


def _validate_assets(
    archive: zipfile.ZipFile,
    members: Mapping[str, zipfile.ZipInfo],
    *,
    assets: list[dict[str, Any]],
    digests: dict[str, str],
    max_present_bytes: int | None = None,
) -> dict[str, int]:
    present_asset_items = 0
    missing_asset_items = 0
    present_asset_bytes = 0

    for asset in assets:
        if not asset.get("source_asset_id"):
            raise ValueError("malformed_metadata: metadata/assets.json")
        status = str(asset.get("asset_bytes_status") or "").strip()
        asset_path = asset.get("asset_path")
        if status == ASSET_BYTES_STATUS_PRESENT:
            if not asset_path:
                raise ValueError("missing_asset_file")
            normalized_path = normalize_member_name(str(asset_path))
            if normalized_path not in members:
                raise ValueError(f"missing_asset_file: {normalized_path}")
            asset_info = members[normalized_path]
            present_asset_bytes += asset_info.file_size
            if max_present_bytes is not None and present_asset_bytes > max_present_bytes:
                raise ValueError("archive_assets_too_large")
            asset_sha256 = asset.get("asset_sha256")
            if asset_sha256:
                if normalized_path not in digests:
                    with archive.open(asset_info) as stream:
                        digests[normalized_path] = sha256_stream(stream)
                if digests[normalized_path] != str(asset_sha256):
                    raise ValueError(f"asset_checksum_mismatch: {normalized_path}")
            present_asset_items += 1
        else:
            asset["asset_bytes_status"] = ASSET_BYTES_STATUS_MISSING
            asset.pop("asset_path", None)
            missing_asset_items += 1

    return {
        "present_asset_items": present_asset_items,
        "missing_asset_items": missing_asset_items,
        "present_asset_bytes": present_asset_bytes,
    }


def _declares_video_asset(asset: Mapping[str, Any]) -> bool:
    return asset.get("asset_role") == "video_clip" or asset.get("mime_type") == VISUAL_VIDEO_MIME


def _validate_native_video_assets(
    archive: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    assets: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    clips, raster = video_manifest_asset_ids(manifest)
    assets_by_id = {str(asset["source_asset_id"]): asset for asset in assets}
    if (
        clips & raster
        or len(clips) > MAX_VISUAL_VIDEO_PACK_CLIPS
        or len(assets_by_id) != len(assets)
        or {asset_id for asset_id, asset in assets_by_id.items() if _declares_video_asset(asset)} != clips
    ):
        raise ValueError("invalid_archive_video_inventory")

    verified_raster = []
    for asset_id, asset in assets_by_id.items():
        if asset.get("asset_bytes_status") != ASSET_BYTES_STATUS_PRESENT:
            raise ValueError("incomplete_archive_video_inventory")
        path = normalize_member_name(str(asset["asset_path"]))
        member = members[path]
        if asset_id in clips:
            if asset.get("mime_type") != VISUAL_VIDEO_MIME or asset.get("asset_role") != "video_clip":
                raise ValueError("invalid_archive_video_inventory")
            try:
                with staged_video_member(archive, member) as clip:
                    info = validate_persona_video_output(clip)
            except VisualMediaError as exc:
                raise ValueError("invalid_archive_video_clip") from exc
            if (asset.get("width"), asset.get("height"), asset.get("duration_ms")) != (
                info.width, info.height, info.duration_ms,
            ):
                raise ValueError("invalid_archive_video_metadata")
        else:
            if member.file_size > MAX_VISUAL_UPLOAD_BYTES:
                raise ValueError("invalid_archive_raster_asset")
            try:
                width, height, mime, frames = PersonaVisualService._probe_image_bytes(archive.read(member))
            except PersonaVisualServiceError as exc:
                raise ValueError("invalid_archive_raster_asset") from exc
            if (asset.get("width"), asset.get("height"), asset.get("mime_type")) != (width, height, mime):
                raise ValueError("invalid_archive_raster_asset")
            verified_raster.append({"id": asset_id, "detected_mime_type": mime, "decoded_frame_count": frames})
    if not validate_sprite_static_coverage(manifest["fallback_manifest"], verified_raster).is_valid:
        raise ValueError("invalid_archive_video_fallback")


def _bundle_summary(
    *,
    manifest: Mapping[str, Any],
    pack: Mapping[str, Any],
    assets: list[dict[str, Any]],
    asset_summary: Mapping[str, int],
    resolved_required_states: Mapping[str, str],
) -> dict[str, Any]:
    visual_manifest = pack.get("visual_manifest")
    if not isinstance(visual_manifest, Mapping):
        visual_manifest = {}
    manifest_asset_references = collect_visual_manifest_asset_ids(dict(visual_manifest))
    states = visual_manifest.get("states")
    animations = visual_manifest.get("animations")
    return {
        "pack_title": pack.get("title") or manifest.get("pack_title"),
        "renderer_type": pack.get("renderer_type") or manifest.get("renderer_type"),
        "source_format": pack.get("source_format"),
        "source_persona_id": pack.get("source_persona_id"),
        "asset_count": len(assets),
        "assets_with_bytes": asset_summary["present_asset_items"],
        "missing_asset_items": asset_summary["missing_asset_items"],
        "state_count": len(states) if isinstance(states, Mapping) else 0,
        "animation_count": len(animations) if isinstance(animations, Mapping) else 0,
        "resolved_required_states": dict(resolved_required_states),
        "manifest_asset_references": sorted(manifest_asset_references),
        "assets": [
            _bundle_asset_summary(
                asset,
                manifest_asset_references=manifest_asset_references,
            )
            for asset in assets
        ],
    }


def _bundle_asset_summary(
    asset: Mapping[str, Any],
    *,
    manifest_asset_references: set[str],
) -> dict[str, Any]:
    """Return review-safe asset diagnostics for an import-preview bundle."""

    source_asset_id = str(asset.get("source_asset_id") or "").strip()
    return {
        "source_asset_id": asset.get("source_asset_id"),
        "asset_role": asset.get("asset_role"),
        "asset_group": _known_asset_group(asset.get("asset_group")),
        "asset_bytes_status": asset.get("asset_bytes_status"),
        "mime_type": asset.get("mime_type"),
        "width": asset.get("width"),
        "height": asset.get("height"),
        "manifest_referenced": bool(source_asset_id and source_asset_id in manifest_asset_references),
    }


def _known_asset_group(value: Any) -> str | None:
    """Return a recognized Buddy pipeline asset group, if the archive declared one."""

    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if normalized in BUDDY_VISUAL_EXPECTED_ASSET_GROUP_IDS:
        return normalized
    return None


def _validation_warnings(assets: list[Mapping[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for asset in assets:
        if asset.get("asset_bytes_status") == ASSET_BYTES_STATUS_MISSING:
            warnings.append("missing_asset_bytes:" f"{asset.get('asset_role')}:{asset.get('source_asset_id')}")
    return warnings


_REPLACEABLE_TARGET_PACK_STATUSES = frozenset({"draft", "review", "failed"})


def iter_target_packs(db: Any, *, persona_id: str, user_id: str) -> Iterator[Mapping[str, Any]]:
    """Scan the scoped inventory with keyset pagination for preview and commit."""
    page_size = 100
    store = getattr(db, "persona_state_store", None)
    keyset_lister = getattr(store, "list_persona_visual_pack_summaries_keyset", None)
    if callable(keyset_lister):
        after_id: str | None = None
        while True:
            page = keyset_lister(persona_id=persona_id, user_id=user_id, after_id=after_id, limit=page_size)
            if not page:
                return
            yield from page
            if len(page) < page_size:
                return
            next_after = str(page[-1].get("id") or "")
            if not next_after or next_after == after_id:
                return
            after_id = next_after

    offset = 0
    seen_ids: set[str] = set()
    lister = getattr(store, "list_persona_visual_packs", None) if store is not None else None
    if not callable(lister):
        lister = db.list_persona_visual_packs
    while True:
        page = lister(persona_id=persona_id, user_id=user_id, limit=page_size, offset=offset)
        for row in page:
            pack_id = str(row.get("id") or "")
            if pack_id:
                if pack_id in seen_ids:
                    continue
                seen_ids.add(pack_id)
            yield row
        if len(page) < page_size:
            return
        offset += len(page)


def _target_pack_conflicts(
    *,
    pack: Mapping[str, Any],
    target_packs: Iterable[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Return title-match conflicts against the current target persona packs."""
    incoming_title = str(pack.get("title") or "").strip()
    if not incoming_title:
        return []

    conflicts: list[dict[str, Any]] = []
    for target_pack in target_packs or []:
        target_title = str(target_pack.get("title") or "").strip()
        if target_title.casefold() != incoming_title.casefold():
            continue
        pack_id = str(target_pack.get("id") or "").strip()
        if not pack_id:
            continue
        pack_status = str(target_pack.get("status") or "").strip() or "unknown"
        allowed_choices = ["create_new"]
        if pack_status in _REPLACEABLE_TARGET_PACK_STATUSES:
            allowed_choices.append("replace_draft")
        conflicts.append(
            {
                "conflict_id": f"target_pack_title_match:{pack_id}",
                "type": "target_pack_title_match",
                "severity": "warning",
                "message": (f"Target persona already has a {pack_status} visual pack " f"named {incoming_title}."),
                "pack_id": pack_id,
                "pack_title": target_title,
                "pack_status": pack_status,
                "allowed_choices": allowed_choices,
            }
        )

    return sorted(conflicts, key=lambda conflict: str(conflict["conflict_id"]))


def _replaceable_pack_ids(conflicts: Sequence[Mapping[str, Any]]) -> list[str]:
    """List conflict pack ids that can be selected for replace-draft import."""
    replaceable: list[str] = []
    for conflict in conflicts:
        allowed = conflict.get("allowed_choices")
        if not isinstance(allowed, (list, tuple, set)) or "replace_draft" not in allowed:
            continue
        pack_id = str(conflict.get("pack_id") or "").strip()
        if pack_id:
            replaceable.append(pack_id)
    return replaceable


def _required_choices(
    *,
    source_persona_id: str | None,
    target_persona_id: str | None,
    conflicts: Sequence[Mapping[str, Any]],
    replaceable_pack_ids: Sequence[str],
) -> list[dict[str, Any]]:
    choices: list[dict[str, Any]] = []
    if target_persona_id:
        if conflicts:
            choices.append(
                {
                    "choice_id": "import_target_mode",
                    "reason": "target_pack_conflicts",
                    "default_target_mode": "create_new",
                    "allowed_target_modes": (
                        ["create_new", "replace_draft"] if replaceable_pack_ids else ["create_new"]
                    ),
                    "replaceable_pack_ids": list(replaceable_pack_ids),
                }
            )
        return choices
    source_persona_id_value = str(source_persona_id or "").strip()
    allowed_actions = ["select_existing_persona"]
    default_action = "select_existing_persona"
    if source_persona_id_value:
        allowed_actions.insert(0, "import_to_source_persona")
        default_action = "import_to_source_persona"
    choices.append(
        {
            "choice_id": "target_persona",
            "resource": "persona",
            "source_persona_id": source_persona_id_value or None,
            "allowed_actions": allowed_actions,
            "default_action": default_action,
            "required": True,
        }
    )
    return choices


def _target_warnings(
    *,
    source_persona_id: str,
    target_persona_id: str | None,
) -> list[str]:
    if target_persona_id and source_persona_id and target_persona_id != source_persona_id:
        return ["target_persona_differs_from_source"]
    return []


def _preview_fingerprint(
    *,
    manifest: Mapping[str, Any],
    pack: Mapping[str, Any],
    assets: list[dict[str, Any]],
) -> str:
    manifest_fingerprint = manifest.get("canonical_payload_fingerprint")
    if isinstance(manifest_fingerprint, str) and len(manifest_fingerprint) == 64:
        return manifest_fingerprint
    return canonical_payload_fingerprint({"pack": pack, "assets": assets})
