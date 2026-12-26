"""Utilities for Chatbook manifest v1.1 inventory, preview, and import checks."""

from __future__ import annotations

import hashlib
import json
import mimetypes
from pathlib import Path, PurePosixPath
from typing import Any


MARKDOWN_MEDIA_TYPE = "text/markdown"

FEATURE_REGISTRY: set[str] = {
    "content_envelopes",
    "file_inventory",
    "integrity_metadata",
    "typed_source_refs",
    "representations",
    "lossiness_metadata",
    "schema_refs",
    "redaction_profiles",
    "external_rehydration",
}


def sha256_file(path: Path) -> str:
    """Return a sha256 integrity string for a bundled archive file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def ensure_known_features(features: list[str]) -> dict[str, list[str]]:
    """Split feature tokens into reader-supported and unsupported sets."""
    supported: list[str] = []
    unsupported: list[str] = []

    for feature in features:
        if feature in FEATURE_REGISTRY:
            supported.append(feature)
        else:
            unsupported.append(feature)

    return {
        "supported": supported,
        "unsupported": unsupported,
    }


def build_preview_report(manifest: Any, extract_dir: Path) -> dict[str, Any]:
    """Include v1.1 import blockers without imposing new requirements on older bundles."""
    is_v11 = _version_value(getattr(manifest, "version", None)) == "1.1.0"
    return _validation_report(manifest, extract_dir, check_import=is_v11)


def validate_v1_1_before_import(manifest: Any, extract_dir: Path) -> tuple[bool, list[str], list[str]]:
    """Use the same read-only report before any import writes."""
    report = _validation_report(manifest, extract_dir, check_import=True)
    return not report["errors"], report["warnings"], report["errors"]


def _validation_report(manifest: Any, extract_dir: Path, *, check_import: bool) -> dict[str, Any]:
    """Compute inventory and compatibility results once for this operation."""
    manifest_version = _version_value(getattr(manifest, "version", None))
    features = ensure_known_features(_normalize_feature_tokens(getattr(manifest, "features_used", [])))
    failed_files: list[dict[str, Any]] = []
    verified: set[Path] = set()
    expected_by_file: dict[Path, str] = {}
    conflicts: set[Path] = set()
    invalid_resolved: set[Path] = set()
    root = extract_dir.resolve()

    inventory = getattr(manifest, "file_inventory", []) or []
    if not isinstance(inventory, list):
        failed_files.append({"path": None, "reason": "invalid_inventory"})
        inventory = []

    for entry in inventory:
        if not isinstance(entry, dict):
            failed_files.append({"path": None, "reason": "invalid_entry"})
            continue

        relative_path = entry.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            failed_files.append({"path": None, "reason": "invalid_path"})
            continue
        safe_rel = _normalize_archive_relative_path(relative_path)
        if safe_rel is None:
            failed_files.append({"path": relative_path, "reason": "unsafe_path"})
            continue
        target_path = extract_dir / safe_rel
        try:
            resolved = target_path.resolve()
            resolved.relative_to(root)
            is_file = target_path.is_file()
        except (OSError, RuntimeError, ValueError):
            failed_files.append({"path": relative_path, "reason": "unsafe_path"})
            continue
        if not is_file:
            invalid_resolved.add(resolved)
            verified.discard(resolved)
            failed_files.append({"path": safe_rel, "reason": "missing_file"})
            continue

        expected_hash = _inventory_hash_value(entry)
        if not expected_hash or not _is_sha256_integrity(expected_hash):
            invalid_resolved.add(resolved)
            verified.discard(resolved)
            failed_files.append({"path": safe_rel, "reason": "invalid_integrity"})
            continue

        # Aliases in the inventory describe the same extracted file. Never
        # accept a conflicting declaration just because its first row matched.
        if resolved in expected_by_file:
            if expected_by_file[resolved] != expected_hash and resolved not in conflicts:
                failed_files.append({"path": safe_rel, "reason": "conflicting_digests"})
                conflicts.add(resolved)
                invalid_resolved.add(resolved)
                verified.discard(resolved)
            continue
        expected_by_file[resolved] = expected_hash
        try:
            actual_hash = sha256_file(target_path)
        except (OSError, RuntimeError, ValueError):
            invalid_resolved.add(resolved)
            verified.discard(resolved)
            failed_files.append({"path": safe_rel, "reason": "unreadable_file"})
            continue
        if actual_hash != expected_hash:
            invalid_resolved.add(resolved)
            verified.discard(resolved)
            failed_files.append({"path": safe_rel, "reason": "hash_mismatch"})
            continue
        if resolved not in invalid_resolved:
            verified.add(resolved)

    lossiness: dict[str, int] = {}
    source_refs: dict[str, int] = {}
    for content_item in getattr(manifest, "content_items", []) or []:
        envelope = _content_item_envelope(content_item)
        if not envelope:
            continue

        mode = _lossiness_mode(envelope)
        lossiness[mode] = lossiness.get(mode, 0) + 1

        refs = envelope.get("source_refs", []) if isinstance(envelope, dict) else []
        if not isinstance(refs, list):
            continue
        for source_ref in refs:
            status = "unknown"
            if isinstance(source_ref, dict):
                status_value = source_ref.get("resolution_status")
                if isinstance(status_value, str) and status_value:
                    status = status_value
            source_refs[status] = source_refs.get(status, 0) + 1

    warnings: list[str] = []
    errors: list[str] = []
    unsupported_behavior = _unsupported_feature_behavior(getattr(manifest, "compatibility", {}))
    if features["unsupported"]:
        warnings.append("Unsupported chatbook features detected")
    if check_import:
        extra_warnings, errors = _import_diagnostics(
            manifest,
            extract_dir,
            features["unsupported"],
            failed_files,
            failed_resolved_paths=invalid_resolved,
        )
        warnings.extend(extra_warnings)
    if failed_files:
        errors.append("File inventory integrity failures detected")

    if not features["unsupported"]:
        compat_status = "compatible"
    elif unsupported_behavior == "reject_import":
        compat_status = "incompatible"
    else:
        compat_status = "partial"

    return {
        "compatibility": {
            "status": compat_status,
            "reader_version": "1.1.0",
            "manifest_version": manifest_version,
        },
        "features": features,
        "integrity": {
            "verified_files": len(verified),
            "failed_files": failed_files,
        },
        "lossiness": lossiness,
        "source_refs": source_refs,
        "warnings": warnings,
        "errors": errors,
    }


def _import_diagnostics(
    manifest: Any,
    extract_dir: Path,
    unsupported_features: list[str],
    failed_files: list[dict[str, Any]],
    *,
    failed_resolved_paths: set[Path] | None = None,
) -> tuple[list[str], list[str]]:
    """Apply feature policy and check all required payload and attachment references."""
    warnings: list[str] = []
    errors: list[str] = []
    unsupported_behavior = _unsupported_feature_behavior(getattr(manifest, "compatibility", {}))

    if unsupported_features:
        feature_list = ", ".join(unsupported_features)
        if unsupported_behavior == "reject_import":
            errors.append(f"Unsupported chatbook features rejected before import: {feature_list}")
        else:
            warnings.append(
                f"Unsupported chatbook features detected before import ({unsupported_behavior}): {feature_list}",
            )

    for failed_file in failed_files:
        errors.append(_inventory_failure_error(failed_file))

    inventory_paths = _inventory_paths(getattr(manifest, "file_inventory", []))
    failed_inventory_paths = _failed_inventory_paths(failed_files)
    failed_resolved = failed_resolved_paths or set()
    for payload_path in _required_import_payload_paths(getattr(manifest, "content_items", [])):
        normalized_payload = _normalize_archive_relative_path(payload_path)
        if normalized_payload is None:
            errors.append(f"File inventory validation failed for {payload_path}: unsafe path")
        elif normalized_payload not in inventory_paths:
            errors.append(f"File inventory validation failed for {payload_path}: missing inventory entry")
    for attachment_path, reason in _conversation_attachment_inventory_requirements(
        getattr(manifest, "content_items", []),
        extract_dir,
        inventory_paths,
        failed_inventory_paths,
        failed_resolved_paths=failed_resolved,
    ):
        if reason == "unsafe_attachment_path":
            errors.append(f"File inventory validation failed for {attachment_path}: unsafe attachment path")
        elif attachment_path not in inventory_paths:
            errors.append(f"File inventory validation failed for {attachment_path}: missing inventory entry")
    for artifact_path, reason in _media_artifact_inventory_requirements(
        getattr(manifest, "content_items", []),
        extract_dir,
        inventory_paths,
        failed_inventory_paths,
        failed_resolved_paths=failed_resolved,
    ):
        if reason == "unsafe_media_artifact_path":
            errors.append(f"File inventory validation failed for {artifact_path}: unsafe media artifact path")
        elif artifact_path not in inventory_paths:
            errors.append(
                f"File inventory validation failed for {artifact_path}: missing inventory entry"
            )

    return warnings, list(dict.fromkeys(errors))


def build_content_envelope(
    *,
    format_id: str,
    schema_version: int | str,
    media_type: str,
    structured_path: str,
    integrity_value: str | None,
    lossiness_mode: str = "lossless",
    rendered: list[dict[str, Any]] | None = None,
    source_refs: list[dict[str, Any]] | None = None,
    redaction_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a v1.1 content envelope for one restorable structured payload."""
    representations = [
        {
            "kind": "structured",
            "path": structured_path,
            "media_type": media_type,
            "primary": True,
            "role": "restore_payload",
        }
    ]
    representations.extend(rendered or [])

    return {
        "format": format_id,
        "schema_version": schema_version,
        "media_type": media_type,
        "representations": representations,
        "integrity": {
            "status": "verified" if integrity_value else "unsupported",
            "algorithm": "sha256" if integrity_value else None,
            "value": integrity_value,
            "scope": "primary_payload",
        },
        "lossiness": {"mode": lossiness_mode, "reasons": []},
        "provenance": {},
        "source_refs": source_refs or [],
        "attachments": [],
        "redaction_profile": redaction_profile,
    }


def build_file_inventory(work_dir: Path) -> list[dict[str, Any]]:
    """Build deterministic per-file inventory records for a prepared archive directory."""
    inventory: list[dict[str, Any]] = []

    for path in sorted(
        work_dir.rglob("*"),
        key=lambda item: item.relative_to(work_dir).as_posix(),
    ):
        if not path.is_file():
            continue

        relative_path = path.relative_to(work_dir).as_posix()
        if relative_path == "manifest.json" or path.name.endswith(".sha256"):
            continue

        media_type = _guess_media_type(relative_path)
        inventory.append(
            {
                "path": relative_path,
                "media_type": media_type,
                "size_bytes": path.stat().st_size,
                "integrity": {
                    "status": "verified",
                    "algorithm": "sha256",
                    "value": sha256_file(path),
                },
                "role": _role_for_path(relative_path),
                "content_item_ids": [],
            }
        )

    return inventory


def _guess_media_type(relative_path: str) -> str:
    media_type, _ = mimetypes.guess_type(relative_path)
    if media_type:
        return media_type
    if Path(relative_path).suffix.lower() in {".md", ".markdown"}:
        return MARKDOWN_MEDIA_TYPE
    return "application/octet-stream"


def _role_for_path(relative_path: str) -> str:
    if relative_path == "README.md":
        return "readme"
    if relative_path.startswith("rendered/"):
        return "rendered"
    if relative_path.startswith("schemas/"):
        return "schema"
    if relative_path.startswith("content/"):
        return "payload"
    return "payload"


def _version_value(version: Any) -> str | None:
    if version is None:
        return None
    value = getattr(version, "value", version)
    return str(value)


def _normalize_feature_tokens(features: Any) -> list[str]:
    if features is None:
        return []
    if not isinstance(features, list):
        return [_stringify_malformed_token(features)]
    return [
        feature if isinstance(feature, str) else _stringify_malformed_token(feature)
        for feature in features
    ]


def _stringify_malformed_token(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return f"<malformed:{type(value).__name__}>"


def _inventory_hash_value(entry: dict[str, Any]) -> str | None:
    integrity = entry.get("integrity")
    if isinstance(integrity, dict):
        value = integrity.get("value")
        return value if isinstance(value, str) else None
    return None


def _is_sha256_integrity(value: str) -> bool:
    prefix = "sha256:"
    if not value.startswith(prefix):
        return False
    digest = value[len(prefix):]
    return len(digest) == 64 and all(char in "0123456789abcdefABCDEF" for char in digest)


def _content_item_envelope(content_item: Any) -> dict[str, Any] | None:
    metadata = getattr(content_item, "metadata", None)
    if isinstance(metadata, dict):
        envelope = metadata.get("envelope")
        return envelope if isinstance(envelope, dict) else None
    if isinstance(content_item, dict):
        item_metadata = content_item.get("metadata")
        if isinstance(item_metadata, dict):
            envelope = item_metadata.get("envelope")
            return envelope if isinstance(envelope, dict) else None
    return None


def _lossiness_mode(envelope: dict[str, Any]) -> str:
    lossiness = envelope.get("lossiness")
    if isinstance(lossiness, dict):
        mode = lossiness.get("mode")
        if isinstance(mode, str) and mode:
            return mode
    return "unknown"


def _unsupported_feature_behavior(compatibility: Any) -> str:
    if isinstance(compatibility, dict):
        behavior = compatibility.get("unsupported_feature_behavior")
        if isinstance(behavior, str) and behavior in {"warn_and_skip", "warn_lossy_import", "reject_import"}:
            return behavior
    return "warn_and_skip"


def _inventory_paths(inventory: Any) -> set[str]:
    if not isinstance(inventory, list):
        return set()
    paths: set[str] = set()
    for entry in inventory:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        if isinstance(path, str) and path:
            normalized = _normalize_archive_relative_path(path)
            if normalized is not None:
                paths.add(normalized)
    return paths


def _failed_inventory_paths(failed_files: list[Any]) -> set[str]:
    paths: set[str] = set()
    for failed_file in failed_files:
        if not isinstance(failed_file, dict):
            continue
        path = failed_file.get("path")
        if isinstance(path, str) and path:
            paths.add(path)
            normalized = _normalize_archive_relative_path(path)
            if normalized is not None:
                paths.add(normalized)
    return paths


def _required_import_payload_paths(content_items: Any) -> list[str]:
    if not isinstance(content_items, list):
        return []

    fallback_templates = {
        "note": "content/notes/note_{id}.md",
        "conversation": "content/conversations/conversation_{id}.json",
        "character": "content/characters/character_{id}.json",
        "world_book": "content/world_books/world_book_{id}.json",
        "dictionary": "content/dictionaries/dictionary_{id}.json",
        "prompt": "content/prompts/prompt_{id}.json",
        "evaluation": "content/evaluations/evaluation_{id}.json",
        "media": "content/media/media_{id}.json",
        "embedding": "content/embeddings/embedding_{id}.json",
        "generated_document": "content/generated_documents/document_{id}.json",
    }

    paths: dict[str, None] = {}
    for item in content_items:
        item_id = _content_item_field(item, "id")
        if item_id is None or str(item_id) == "":
            continue

        item_type = _content_type_value(_content_item_field(item, "type"))
        path: str | None = None
        if item_type in fallback_templates:
            path = _content_item_file_path(item) or fallback_templates[item_type].format(id=str(item_id))

        if path:
            paths[path] = None
    return list(paths)


def _conversation_attachment_inventory_requirements(
    content_items: Any,
    extract_dir: Path,
    inventory_paths: set[str],
    failed_inventory_paths: set[str],
    *,
    failed_resolved_paths: set[Path] | None = None,
) -> list[tuple[str, str]]:
    if not isinstance(content_items, list):
        return []

    failed_resolved = failed_resolved_paths or set()
    requirements: dict[tuple[str, str], None] = {}
    inspected: set[str] = set()
    for item in content_items:
        item_id = _content_item_field(item, "id")
        if item_id is None or str(item_id) == "":
            continue
        item_type = _content_type_value(_content_item_field(item, "type"))
        if item_type != "conversation":
            continue

        raw_conversation_path = (
            _content_item_file_path(item)
            or f"content/conversations/conversation_{item_id}.json"
        )
        conversation_path = _normalize_archive_relative_path(raw_conversation_path)
        if (
            conversation_path is None
            or conversation_path in inspected
            or conversation_path not in inventory_paths
            or conversation_path in failed_inventory_paths
            or raw_conversation_path in failed_inventory_paths
        ):
            continue
        inspected.add(conversation_path)

        conversation_file = _safe_extract_file_path(extract_dir, conversation_path)
        if conversation_file is None:
            continue
        try:
            if conversation_file.resolve() in failed_resolved:
                continue
        except (OSError, RuntimeError):
            continue

        try:
            conversation_data = json.loads(conversation_file.read_text(encoding="utf-8"))
        except (OSError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(conversation_data, dict):
            continue

        messages = conversation_data.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            attachments = message.get("attachments") or []
            if not isinstance(attachments, list):
                continue
            for attachment in attachments:
                if not isinstance(attachment, dict):
                    continue
                if str(attachment.get("type", "")).lower() != "image":
                    continue
                raw_path = attachment.get("file_path")
                if not isinstance(raw_path, str) or not raw_path:
                    continue
                attachment_path = _normalize_archive_relative_path(raw_path)
                if attachment_path is None:
                    requirements[raw_path, "unsafe_attachment_path"] = None
                else:
                    requirements[attachment_path, "missing_inventory"] = None
    return list(requirements)


def _media_artifact_inventory_requirements(
    content_items: Any,
    extract_dir: Path,
    inventory_paths: set[str],
    failed_inventory_paths: set[str],
    *,
    failed_resolved_paths: set[Path] | None = None,
) -> list[tuple[str, str]]:
    if not isinstance(content_items, list):
        return []

    failed_resolved = failed_resolved_paths or set()
    requirements: dict[tuple[str, str], None] = {}
    inspected: set[str] = set()
    for item in content_items:
        item_id = _content_item_field(item, "id")
        if item_id is None or str(item_id) == "":
            continue
        item_type = _content_type_value(_content_item_field(item, "type"))
        if item_type != "media":
            continue

        raw_media_path = _content_item_file_path(item) or f"content/media/media_{item_id}.json"
        media_path = _normalize_archive_relative_path(raw_media_path)
        if (
            media_path is None
            or media_path in inspected
            or media_path not in inventory_paths
            or media_path in failed_inventory_paths
            or raw_media_path in failed_inventory_paths
        ):
            continue
        inspected.add(media_path)

        media_file = _safe_extract_file_path(extract_dir, media_path)
        if media_file is None:
            continue
        try:
            if media_file.resolve() in failed_resolved:
                continue
        except (OSError, RuntimeError):
            continue

        try:
            media_data = json.loads(media_file.read_text(encoding="utf-8"))
        except (OSError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(media_data, dict):
            continue

        artifacts = media_data.get("stored_artifacts")
        if not isinstance(artifacts, list):
            continue
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                continue
            if not artifact.get("bundled"):
                continue
            raw_path = artifact.get("archive_path")
            if not isinstance(raw_path, str) or not raw_path:
                continue
            artifact_path = _normalize_archive_relative_path(raw_path)
            if artifact_path is None:
                requirements[raw_path, "unsafe_media_artifact_path"] = None
            else:
                requirements[artifact_path, "missing_inventory"] = None
    return list(requirements)


def _safe_extract_file_path(extract_dir: Path, relative_path: str) -> Path | None:
    safe_path = _normalize_archive_relative_path(relative_path)
    if safe_path is None:
        return None
    target_path = extract_dir / safe_path
    try:
        target_path.resolve().relative_to(extract_dir.resolve())
        is_file = target_path.is_file()
    except (OSError, RuntimeError, ValueError):
        return None
    if not is_file:
        return None
    return target_path


def _normalize_archive_relative_path(path: str) -> str | None:
    normalized = path.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        return None
    raw_parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        return None
    pure_path = PurePosixPath(normalized)
    if pure_path.is_absolute():
        return None
    if any(part in {"", ".", ".."} for part in pure_path.parts):
        return None
    return pure_path.as_posix()


def _content_item_field(content_item: Any, field_name: str) -> Any:
    if isinstance(content_item, dict):
        return content_item.get(field_name)
    return getattr(content_item, field_name, None)


def _content_item_file_path(content_item: Any) -> str | None:
    path = _content_item_field(content_item, "file_path")
    return path if isinstance(path, str) and path else None


def _content_type_value(value: Any) -> str | None:
    if value is None:
        return None
    raw_value = getattr(value, "value", value)
    if not isinstance(raw_value, str):
        raw_value = str(raw_value)
    if raw_value.startswith("ContentType."):
        raw_value = raw_value.rsplit(".", 1)[-1].lower()
    return raw_value


def _inventory_failure_error(failed_file: Any) -> str:
    path = None
    reason = "invalid_entry"
    if isinstance(failed_file, dict):
        path = failed_file.get("path")
        raw_reason = failed_file.get("reason")
        if isinstance(raw_reason, str) and raw_reason:
            reason = raw_reason
    path_label = path if isinstance(path, str) and path else "<unknown>"
    reason_label = reason.replace("_", " ")
    if reason == "hash_mismatch":
        return f"Checksum validation failed for {path_label}: hash mismatch"
    return f"File inventory validation failed for {path_label}: {reason_label}"
