"""Persona visual pack archive assembler."""

from __future__ import annotations

import hashlib
import uuid
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from PIL import Image

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona.visual_artwork import ARTWORK_MANIFEST_KEY, encode_native_artwork
from tldw_Server_API.app.core.Persona.visual_asset_constraints import (
    MAX_VISUAL_IMAGE_DIMENSION,
    VISUAL_MIME_EXTENSIONS,
)
from tldw_Server_API.app.core.Persona.visual_manifest_assets import collect_visual_manifest_asset_ids
from tldw_Server_API.app.core.Persona.visual_service import (
    MAX_VISUAL_UPLOAD_BYTES,
    VISUAL_STORAGE_PREFIX,
    PersonaVisualService,
    PersonaVisualServiceError,
)
from tldw_Server_API.app.core.Persona.visual_video import MAX_VISUAL_VIDEO_BYTES, VISUAL_VIDEO_MIME
from tldw_Server_API.app.core.Persona.visuals import validate_sprite_static_coverage
from tldw_Server_API.app.core.Utils.path_utils import staged_output_path

from .archive import (
    DEFAULT_MAX_ARCHIVE_SIZE_BYTES,
    DEFAULT_MAX_MEMBER_SIZE_BYTES,
    validate_archive_members,
)
from .chatbook_exporter import project_chatbook_fallback_pack, validate_chatbook_metadata_size
from .constants import (
    ASSET_BYTES_STATUS_MISSING,
    ASSET_BYTES_STATUS_PRESENT,
    CHECKSUMS_PATH,
    MANIFEST_PATH,
    PERSONA_VISUAL_PACK_EXTENSION,
    PERSONA_VISUAL_PACK_SCHEMA_VERSION,
)
from .fingerprints import (
    canonical_json_bytes,
    canonical_payload_fingerprint,
    sha256_bytes,
    sha256_file,
)
from .models import PersonaVisualPackExportOptions, PersonaVisualPackExportResult
from .preview import PersonaVisualPackImportPreviewer

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class PersonaVisualPackExportError(ValueError):
    """Raised when Persona visual pack export cannot produce a valid archive."""


class PersonaVisualPackExporter:
    """Assemble a persona visual pack into a portable backup archive."""

    def __init__(
        self,
        *,
        db: CharactersRAGDB,
        user_id: str,
        staging_root: Path,
    ) -> None:
        self.db = db
        self.user_id = str(user_id)
        self.staging_root = Path(staging_root)

    def export_pack(
        self,
        *,
        persona_id: str,
        pack_id: str,
        options: PersonaVisualPackExportOptions,
        progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> PersonaVisualPackExportResult:
        pack = self.db.get_persona_visual_pack(
            pack_id=pack_id,
            persona_id=persona_id,
            user_id=self.user_id,
        )
        if not pack:
            raise ValueError("pack_not_found")

        self._progress(progress, "collecting_metadata", {"pack_id": pack_id})
        assets = self.db.persona_state_store.read_persona_visual_assets(
            pack_id=pack_id,
            persona_id=persona_id,
            user_id=self.user_id,
            asset_ids=collect_visual_manifest_asset_ids(pack["manifest"]) if options.chatbook_fallback else None,
        )
        projection = project_chatbook_fallback_pack(pack, assets) if options.chatbook_fallback else None
        source_pack_fingerprint = None
        if projection:
            assets = projection.assets
            pack = {**pack, "title": projection.title, "renderer_type": "sprite_frames"}
            pack_payload = {
                "source_pack_id": pack["id"],
                "source_persona_id": projection.persona_id,
                "title": projection.title,
                "renderer_type": "sprite_frames",
                "manifest_version": 1,
                "visual_manifest": projection.manifest,
            }
            source_pack_fingerprint = projection.native_pack_fingerprint
        else:
            pack_payload = self._export_pack_row(pack)
        warnings: list[str] = []
        archive_path = self._archive_path(pack)
        payload_fingerprint = ""
        compression = zipfile.ZIP_STORED if projection else zipfile.ZIP_DEFLATED
        with staged_output_path(archive_path):
            with zipfile.ZipFile(archive_path, "w", compression=compression) as archive:
                exported_assets, asset_checksums, asset_fingerprints = self._export_assets(
                    assets,
                    options=options,
                    warnings=warnings,
                    archive=archive,
                )
                sections: dict[str, Any] = {
                    "metadata/pack.json": {"pack": pack_payload},
                    "metadata/assets.json": {"assets": exported_assets},
                }
                fingerprint_payload = {
                    "pack": _canonical_pack_for_fingerprint(sections["metadata/pack.json"]["pack"]),
                    "assets": asset_fingerprints,
                }
                payload_fingerprint = canonical_payload_fingerprint(fingerprint_payload)
                metadata_payloads = {path: canonical_json_bytes(payload) for path, payload in sorted(sections.items())}
                if projection:
                    validate_chatbook_metadata_size(metadata_payloads)
                checksums = {path: sha256_bytes(content) for path, content in metadata_payloads.items()}
                checksums.update(asset_checksums)
                manifest = self._archive_manifest(
                    pack=pack,
                    assets=exported_assets,
                    options=options,
                    warnings=warnings,
                    checksums=checksums,
                    canonical_fingerprint=payload_fingerprint,
                    source_pack_fingerprint=source_pack_fingerprint,
                )
                manifest_payload = canonical_json_bytes(manifest)
                checksums[MANIFEST_PATH] = sha256_bytes(manifest_payload)
                checksums_payload = canonical_json_bytes(dict(sorted(checksums.items())))

                self._progress(progress, "writing_archive", {"asset_count": len(asset_checksums)})
                archive_payloads = {
                    MANIFEST_PATH: manifest_payload,
                    **metadata_payloads,
                    CHECKSUMS_PATH: checksums_payload,
                }
                if not projection:
                    archive_payloads["README.md"] = self._readme_payload(pack)
                    archive_payloads["signatures/README.md"] = (
                        b"Signatures are reserved for future persona visual pack versions.\n"
                    )
                _write_payloads_to_archive(archive, archive_payloads)
            if projection:
                self._validate_chatbook_archive(archive_path, projection.manifest, exported_assets)
            else:
                validate_archive_members(archive_path, allow_video_members=pack["renderer_type"] == "video_clips")
            archive_hash = sha256_file(archive_path)
            file_size_bytes = archive_path.stat().st_size
            self._progress(
                progress,
                "completed",
                {"archive_sha256": archive_hash, "file_size_bytes": file_size_bytes},
            )
            return PersonaVisualPackExportResult(
                archive_path=archive_path,
                archive_sha256=archive_hash,
                canonical_payload_fingerprint=payload_fingerprint,
                file_size_bytes=file_size_bytes,
                warnings=warnings,
                source_pack_fingerprint=source_pack_fingerprint,
                omitted_states=projection.omitted_states if projection else (),
                omitted_actions=projection.omitted_actions if projection else (),
            )

    def _export_assets(
        self,
        assets: list[dict[str, Any]],
        *,
        options: PersonaVisualPackExportOptions,
        warnings: list[str],
        archive: zipfile.ZipFile,
    ) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
        exported_assets: list[dict[str, Any]] = []
        asset_checksums: dict[str, str] = {}
        asset_fingerprints: list[dict[str, Any]] = []
        total_asset_bytes = 0

        for index, asset in enumerate(assets):
            asset_id = str(asset["id"])
            if options.chatbook_fallback:
                exported = {
                    "source_asset_id": asset_id,
                    **{key: asset[key] for key in ("asset_role", "mime_type", "width", "height")},
                }
                extension = VISUAL_MIME_EXTENSIONS[asset["mime_type"]]
                archive_path = f"assets/persona_visuals/{index:03d}{extension}"
            else:
                exported = self._export_asset_row(asset)
                archive_path = self._asset_archive_path(asset)
            asset_path = self._asset_storage_path(asset)
            if asset_path.is_file():
                asset_size_bytes = asset_path.stat().st_size
                if options.chatbook_fallback and (
                    asset_size_bytes != asset["byte_size"] or asset_size_bytes > MAX_VISUAL_UPLOAD_BYTES
                ):
                    raise PersonaVisualPackExportError("invalid_chatbook_raster_asset")
                member_limit = (
                    MAX_VISUAL_VIDEO_BYTES if asset["mime_type"] == VISUAL_VIDEO_MIME else DEFAULT_MAX_MEMBER_SIZE_BYTES
                )
                if asset_size_bytes > member_limit:
                    raise PersonaVisualPackExportError(f"asset_too_large:asset:{asset_id}")
                total_asset_bytes += asset_size_bytes
                if total_asset_bytes > DEFAULT_MAX_ARCHIVE_SIZE_BYTES:
                    raise PersonaVisualPackExportError("archive_too_large")
                expected_sha256 = str(asset.get("checksum_sha256") or "")
                asset_sha256 = _write_file_to_archive_with_sha256(
                    archive,
                    archive_path=archive_path,
                    source_path=asset_path,
                )
                if expected_sha256 and asset_sha256 != expected_sha256:
                    raise ValueError(f"asset_checksum_mismatch:asset:{asset_id}")
                exported["asset_bytes_status"] = ASSET_BYTES_STATUS_PRESENT
                exported["asset_path"] = archive_path
                exported["asset_sha256"] = asset_sha256
                exported["asset_size_bytes"] = asset_size_bytes
                asset_checksums[archive_path] = asset_sha256
                asset_fingerprints.append(
                    {
                        "source_asset_id": asset_id,
                        "asset_role": asset.get("asset_role"),
                        "checksum": asset_sha256,
                    }
                )
            else:
                exported["asset_bytes_status"] = ASSET_BYTES_STATUS_MISSING
                warnings.append(f"missing_asset_bytes:asset:{asset_id}")
                if options.strict or options.chatbook_fallback:
                    raise ValueError(f"missing_asset_bytes:asset:{asset_id}")
                asset_fingerprints.append(
                    {
                        "source_asset_id": asset_id,
                        "asset_role": asset.get("asset_role"),
                        "checksum": asset.get("checksum_sha256"),
                        "missing": True,
                    }
                )
            exported_assets.append(exported)

        return exported_assets, asset_checksums, asset_fingerprints

    def _validate_chatbook_archive(
        self,
        archive_path: Path,
        manifest: dict[str, Any],
        assets: list[dict[str, Any]],
    ) -> None:
        """Verify serialized inventory and the actual raster/static fallback bytes."""
        preview = PersonaVisualPackImportPreviewer().create_preview(
            archive_path=archive_path, owner_user_id=self.user_id,
        )
        if preview["status"] != "completed":
            raise PersonaVisualPackExportError("invalid_chatbook_fallback_archive")
        probed_assets = []
        with zipfile.ZipFile(archive_path) as archive:
            for asset in assets:
                member = archive.getinfo(asset["asset_path"])
                if member.file_size != asset["asset_size_bytes"]:
                    raise PersonaVisualPackExportError("invalid_chatbook_raster_asset")
                try:
                    width, height, mime, frames = PersonaVisualService._probe_image_bytes(archive.read(member))
                except (PersonaVisualServiceError, Image.DecompressionBombError) as exc:
                    raise PersonaVisualPackExportError("invalid_chatbook_raster_asset") from exc
                if (
                    (width, height, mime) != (asset["width"], asset["height"], asset["mime_type"])
                    or width * height * frames > 4 * MAX_VISUAL_IMAGE_DIMENSION**2
                ):
                    raise PersonaVisualPackExportError("invalid_chatbook_raster_asset")
                probed_assets.append({
                    "id": asset["source_asset_id"],
                    "detected_mime_type": mime,
                    "decoded_frame_count": frames,
                })
        if not validate_sprite_static_coverage(manifest, probed_assets).is_valid:
            raise PersonaVisualPackExportError("invalid_chatbook_static_coverage")

    def _archive_manifest(
        self,
        *,
        pack: Mapping[str, Any],
        assets: list[dict[str, Any]],
        options: PersonaVisualPackExportOptions,
        warnings: list[str],
        checksums: dict[str, str],
        canonical_fingerprint: str,
        source_pack_fingerprint: str | None,
    ) -> dict[str, Any]:
        sections = [
            {"path": path, "sha256": checksum}
            for path, checksum in sorted(checksums.items())
            if path.startswith("metadata/") or path.startswith("assets/")
        ]
        assets_with_bytes = sum(1 for asset in assets if asset.get("asset_bytes_status") == ASSET_BYTES_STATUS_PRESENT)
        return {
            "schema_version": PERSONA_VISUAL_PACK_SCHEMA_VERSION,
            "exported_by": {"app": "tldw_server"},
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "archive_profile": "chatbook_fallback" if options.chatbook_fallback else "backup",
            "pack_title": pack["title"],
            "renderer_type": pack["renderer_type"],
            "source_pack_fingerprint": (
                source_pack_fingerprint or canonical_payload_fingerprint(
                    {"pack": _canonical_pack_for_fingerprint(self._export_pack_row(pack))}
                )
            ),
            "canonical_payload_fingerprint": canonical_fingerprint,
            "counts": {
                "assets": len(assets),
                "assets_with_bytes": assets_with_bytes,
                "missing_assets": len(assets) - assets_with_bytes,
            },
            "include_images": True,
            "provenance_mode": (
                "full" if options.include_full_provenance and not options.chatbook_fallback else "redacted"
            ),
            "trust_hints": {
                "source_owner_user_id": self.user_id,
                "source_persona_id": pack["persona_id"],
                "source_pack_id": pack["id"],
            },
            "encryption": {"encrypted": False, "scheme": None},
            "sections": sections,
            "warnings": list(warnings),
        }

    def _asset_storage_path(self, asset: Mapping[str, Any]) -> Path:
        storage_key = str(asset.get("storage_key") or "")
        prefix = f"{VISUAL_STORAGE_PREFIX}/"
        relative_key = storage_key[len(prefix) :] if storage_key.startswith(prefix) else storage_key
        relative_path = _safe_relative_storage_path(relative_key)
        base = DatabasePaths.get_user_persona_visuals_dir(self.user_id).resolve(strict=False)
        target_path = (base / Path(*relative_path.parts)).resolve(strict=False)
        if not target_path.is_relative_to(base):
            raise ValueError("invalid_storage_path")
        return target_path

    def _asset_archive_path(self, asset: Mapping[str, Any]) -> str:
        source_asset_id = _safe_archive_component(str(asset.get("id") or "asset"))
        extension = _asset_extension(asset)
        return f"assets/persona_visuals/{source_asset_id}{extension}"

    def _archive_path(self, pack: Mapping[str, Any]) -> Path:
        self.staging_root.mkdir(parents=True, exist_ok=True)
        safe_title = "".join(char.lower() if char.isalnum() else "-" for char in str(pack["title"]).strip()).strip("-")
        safe_title = safe_title[:64] or "persona-visual-pack"
        return self.staging_root / (f"{safe_title}-{uuid.uuid4().hex[:12]}{PERSONA_VISUAL_PACK_EXTENSION}")

    def _export_pack_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        result = {
            "source_pack_id": row["id"],
            "source_persona_id": row["persona_id"],
            "title": row["title"],
            "renderer_type": row["renderer_type"],
            "status": row["status"],
            "manifest_version": row["manifest_version"],
            "visual_manifest": dict(row["manifest"]) if isinstance(row.get("manifest"), dict) else {},
            "companion_behavior": row.get("companion_behavior"),
            "parent_pack_id": row.get("parent_pack_id"),
            "revision_number": row.get("revision_number"),
            "provenance": row.get("provenance"),
            "active_at": _export_timestamp(row.get("active_at")),
            "created_at": _export_timestamp(row.get("created_at")),
            "last_modified": _export_timestamp(row.get("last_modified")),
            "version": row.get("version"),
        }
        if ARTWORK_MANIFEST_KEY in result["visual_manifest"]:
            result["source_context"] = {
                "artwork": encode_native_artwork(result["visual_manifest"].pop(ARTWORK_MANIFEST_KEY)),
            }
        return result

    def _export_asset_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "source_asset_id": row["id"],
            "source_pack_id": row["pack_id"],
            "source_persona_id": row["persona_id"],
            "asset_role": row["asset_role"],
            "storage_key": row.get("storage_key"),
            "original_filename": row.get("original_filename"),
            "mime_type": row.get("mime_type"),
            "byte_size": row.get("byte_size"),
            "checksum_sha256": row.get("checksum_sha256"),
            "width": row.get("width"),
            "height": row.get("height"),
            "duration_ms": row.get("duration_ms"),
            "provenance": row.get("provenance"),
            "created_at": _export_timestamp(row.get("created_at")),
            "last_modified": _export_timestamp(row.get("last_modified")),
            "version": row.get("version"),
        }

    def _readme_payload(self, pack: Mapping[str, Any]) -> bytes:
        title = str(pack.get("title") or "Persona Visual Pack")
        return (f"# {title}\n\n" "This archive contains a tldw persona visual pack export.\n").encode()

    def _progress(
        self,
        progress: Callable[[str, dict[str, Any]], None] | None,
        stage: str,
        payload: dict[str, Any],
    ) -> None:
        if progress is not None:
            progress(stage, payload)


def _write_payloads_to_archive(
    archive: zipfile.ZipFile,
    payloads: Mapping[str, bytes],
) -> None:
    for path, payload in sorted(payloads.items()):
        archive.writestr(path, payload)


def _write_file_to_archive_with_sha256(
    archive: zipfile.ZipFile,
    *,
    archive_path: str,
    source_path: Path,
) -> str:
    digest = hashlib.sha256()
    with source_path.open("rb") as source, archive.open(archive_path, "w") as target:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            target.write(chunk)
    return digest.hexdigest()


def _safe_relative_storage_path(relative_key: str) -> PurePosixPath:
    if not relative_key or "\\" in relative_key:
        raise ValueError("invalid_storage_path")
    if relative_key.startswith("/"):
        raise ValueError("invalid_storage_path")
    path = PurePosixPath(relative_key)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("invalid_storage_path")
    return path


def _safe_archive_component(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value)
    return safe.strip("-_") or "asset"


def _asset_extension(asset: Mapping[str, Any]) -> str:
    mime_type = str(asset.get("mime_type") or "").lower()
    if mime_type == VISUAL_VIDEO_MIME:
        return ".webm"
    filename = str(asset.get("original_filename") or asset.get("storage_key") or "")
    suffix = Path(filename).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return ".jpg" if suffix == ".jpeg" else suffix
    return VISUAL_MIME_EXTENSIONS.get(mime_type, ".bin")


def _export_timestamp(value: Any) -> Any:
    """Keep SQLite text stable and make PostgreSQL timestamps JSON-compatible."""
    return value.isoformat() if isinstance(value, datetime) else value


def _canonical_pack_for_fingerprint(row: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "title": row.get("title"),
        "renderer_type": row.get("renderer_type"),
        "manifest_version": row.get("manifest_version"),
        "visual_manifest": row.get("visual_manifest"),
        "companion_behavior": row.get("companion_behavior"),
        "revision_number": row.get("revision_number"),
        "provenance": row.get("provenance"),
    }
    context = row.get("source_context")
    if isinstance(context, dict) and "artwork" in context:
        result["artwork"] = context["artwork"]
    return result
