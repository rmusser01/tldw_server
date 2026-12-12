"""Read owner-local generated Studio outputs without following client URLs or file paths."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import anyio

from ..exceptions import StoragePathValidationError
from ..Slides.slides_db import SlidesDatabase, SlidesDatabaseError, decode_presentation_version_payload
from ..Sync_Contracts.research_studio_files import FILE_TYPES, MAX_FILE_BYTES, describe_file
from ..Utils.path_utils import safe_join
from ..Utils.Utils import sanitize_filename
from .backends.base import DatabaseError
from .db_path_utils import DatabasePaths


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("Unsupported Studio file reference")


def _read(owner: int, storage_path: str, size: int) -> bytes:
    _require(type(size) is int and 0 < size <= MAX_FILE_BYTES and isinstance(storage_path, str))
    base = DatabasePaths.get_user_outputs_dir(owner)
    path = safe_join(str(base), storage_path)
    _require(path and not base.is_symlink() and Path(path).is_file() and Path(path).stat().st_size == size)
    with Path(path).open("rb") as stream:
        data = stream.read(size + 1)
    _require(len(data) == size)
    return data


async def _storage_record(file_id: int) -> dict | None:
    from ...services.storage_quota_service import get_storage_service

    service = await get_storage_service()
    repo = await service.get_generated_files_repo()
    return await repo.get_file_by_id(file_id)


def _export(row: dict) -> dict:
    refs = row.get("export_refs")
    _require(isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], dict))
    ref = refs[0]
    _require(ref.get("status") == "ready" and type(ref.get("fileId")) is int and 0 < ref["fileId"] < 2**63)
    return ref


def _audio(owner: int, row: dict, client: dict) -> tuple[str, bytes, str, str | None]:
    ref = _export(row)
    fmt = client.get("audioFormat")
    _require(ref.get("sourceType") == "storage_file" and ref.get("format") == fmt)
    _require(fmt in ("mp3", "wav", "opus", "aac", "flac", "ogg"))
    try:
        # FastAPI workers must use the event loop which owns the Storage pool.
        saved = anyio.from_thread.run(_storage_record, ref["fileId"])
    except anyio.NoEventLoopError:
        saved = anyio.run(_storage_record, ref["fileId"])
    _require(
        saved
        and saved["id"] == ref["fileId"]
        and saved["user_id"] == owner
        and not saved["is_deleted"]
        and saved["file_category"] == "tts_audio"
        and saved["source_feature"] == "tts"
    )
    data = _read(owner, saved["storage_path"], saved["file_size_bytes"])
    return fmt, data, saved["mime_type"], saved.get("checksum")


def _output(owner: int, row: dict) -> tuple[str, bytes, str, None]:
    from .Collections_DB import CollectionsDatabase

    ref = _export(row)
    kind = row["artifact_type"]
    fmt = "png" if kind == "infographic" else "mp4"
    _require(ref["id"] == ref["fileId"] and ref["format"] == fmt)
    with CollectionsDatabase.for_user(str(owner)) as db:
        output = db.get_output_artifact(ref["fileId"])
        metadata = json.loads(output.metadata_json)
        _require(
            str(output.user_id) == str(owner)
            and output.type == f"research_workspace_{kind}"
            and output.format == fmt
            and metadata["origin"] == "research_workspace"
            and metadata["workspace_id"] == row["workspace_id"]
            and metadata["workspace_artifact_id"] == row["id"]
            and metadata["content_type"] == ref["content_type"] == row["content_type"]
            and metadata["byte_size"] == ref["bytes"]
        )
        path = db.resolve_output_storage_path(output.storage_path)
        data = _read(owner, path, metadata["byte_size"])
    return fmt, data, metadata["content_type"], None


def _snapshot(owner: int, client: dict) -> dict:
    key = client.get("presentationId")
    number = client.get("presentationVersion")
    _require(isinstance(key, str) and key and type(number) is int and 0 < number < 2**63)
    path = DatabasePaths.get_slides_db_path(owner)
    _require(path.is_file() and not path.is_symlink())
    db = SlidesDatabase(path, client_id=str(owner))
    try:
        _require(db.get_presentation_kind(key).content_kind == "structured_slides")
        version = db.get_presentation_version(presentation_id=key, version=number)
        snapshot = decode_presentation_version_payload(version.payload_json)
    finally:
        db.close_connection()
    _require(
        snapshot["id"] == key
        and snapshot["version"] == number
        and not snapshot["deleted"]
        and snapshot.get("content_kind", "structured_slides") == "structured_slides"
    )
    return snapshot


def presentation_media(owner: int, client: dict) -> int | None:
    """Resolve original media provenance, which older Studio cards store only on the saved deck."""
    try:
        snapshot = _snapshot(owner, client)
        if snapshot["source_type"] == "manual":
            return None
        _require(snapshot["source_type"] == "media")
        media = int(snapshot["source_ref"])
        _require(str(media) == snapshot["source_ref"] and media > 0)
        return media
    except (KeyError, OSError, sqlite3.Error, SlidesDatabaseError) as exc:
        raise ValueError("Unavailable Studio presentation source") from exc


def _slides(owner: int, client: dict) -> tuple[str, bytes, str, None]:
    from ..Slides.slides_export import export_presentation_json
    from ..Slides.visual_style_generation import slide_body_with_visuals, visual_blocks

    snapshot = _snapshot(owner, client)
    slides = json.loads(snapshot["slides"])
    _require(isinstance(slides, list) and slides)
    deck = {key: snapshot[key] for key in ("title", "description", "theme")}
    deck["slides"] = []
    for slide in slides:
        _require(isinstance(slide, dict))
        metadata = slide.get("metadata", {})
        # A linked asset cannot be represented by a standalone deck snapshot.
        _require(isinstance(metadata, dict) and not metadata.get("images"))
        studio = metadata.get("studio", {})
        _require(isinstance(studio, dict) and not studio.get("audio"))
        item = {key: slide[key] for key in ("order", "layout", "title", "content", "speaker_notes")}
        _require(type(item["order"]) is int and isinstance(item["content"], str) and isinstance(item["layout"], str))
        _require(all(v is None or isinstance(v, str) for v in (item["title"], item["speaker_notes"])))
        item["content"] = slide_body_with_visuals(item["content"], visual_blocks(metadata))
        deck["slides"].append(item)
    return "json", export_presentation_json(deck).encode("utf-8"), "application/json", None


def native_file(db: Any, row: dict) -> tuple[dict, bytes] | None:
    """Read a completed native original. Missing, unrelated and unrepresentable files hold their item."""
    try:
        owner = int(db.owner_user_id)
        kind = row["artifact_type"]
        version = row.get("version_metadata", {})
        _require(
            kind in FILE_TYPES
            and row.get("status") in ("completed", "complete")
            and row.get("owner_scope", "user") == "user"
            and row.get("owner_id") in (None, str(owner))
            and isinstance(version, dict)
            and "studioFile" not in version
        )
        client = version.get("workspaceClient", {})
        _require(isinstance(client, dict) and not client.get("removedFromStudio"))
        if kind == "slides":
            fmt, data, mime, checksum = _slides(owner, client)
        elif kind == "audio_overview":
            fmt, data, mime, checksum = _audio(owner, row, client)
        else:
            fmt, data, mime, checksum = _output(owner, row)
        name = sanitize_filename(row["title"], max_total_length=60).lstrip(". ") or kind
        descriptor = describe_file(kind, f"{name}.{fmt}", data)
        _require(mime == descriptor["mime_type"] and (checksum is None or checksum == descriptor["sha256"]))
        return descriptor, data
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        SlidesDatabaseError,
        DatabaseError,
        StoragePathValidationError,
    ):
        return None
