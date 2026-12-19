"""Read owner-local generated Studio outputs without following client URLs or file paths."""

from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from typing import Any

import anyio

from ..exceptions import StoragePathValidationError
from ..Slides.slides_db import SlidesDatabase, SlidesDatabaseError, decode_presentation_version_payload
from ..Sync_Contracts.research_studio_deck import (
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    MAX_IMAGES_PER_SLIDE,
    DeckAssets,
    canonical_mime,
    media_mime,
)
from ..Sync_Contracts.research_studio_files import FILE_TYPES, MAX_FILE_BYTES, describe_file
from ..Utils.path_utils import safe_join
from ..Utils.Utils import sanitize_filename
from .backends.base import DatabaseError
from .db_path_utils import DatabasePaths


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("Unsupported Studio file reference")


def _read_bounded(owner: int, storage_path: str, limit: int, *, expected_size: int | None = None) -> bytes:
    _require(isinstance(storage_path, str))
    base = DatabasePaths.get_user_outputs_dir(owner)
    path = safe_join(str(base), storage_path)
    if not (path and not base.is_symlink() and Path(path).is_file()):
        raise ValueError("Unsupported Studio file reference")
    size = Path(path).stat().st_size
    _require(0 < size <= limit and (expected_size is None or size == expected_size))
    with Path(path).open("rb") as stream:
        data = stream.read(size + 1)
    _require(len(data) == size)
    return data


def _read(owner: int, storage_path: str, size: int) -> bytes:
    _require(type(size) is int and 0 < size <= MAX_FILE_BYTES)
    return _read_bounded(owner, storage_path, MAX_FILE_BYTES, expected_size=size)


async def _storage_record(file_id: int) -> dict | None:
    from ...services.storage_quota_service import get_storage_service

    service = await get_storage_service()
    repo = await service.get_generated_files_repo()
    return await repo.get_file_by_id(file_id)


def _export(row: dict) -> dict:
    refs = row.get("export_refs")
    if not (isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], dict)):
        raise ValueError("Unsupported Studio file reference")
    ref = refs[0]
    _require(ref.get("status") == "ready" and type(ref.get("fileId")) is int and 0 < ref["fileId"] < 2**63)
    return ref


def _audio(owner: int, row: dict, client: dict) -> tuple[str, bytes, str, str | None]:
    ref = _export(row)
    fmt = client.get("audioFormat")
    _require(ref.get("sourceType") == "storage_file" and ref.get("format") == fmt)
    if fmt not in ("mp3", "wav", "opus", "aac", "flac", "ogg"):
        raise ValueError("Unsupported Studio file reference")
    try:
        # FastAPI workers must use the event loop which owns the Storage pool.
        saved = anyio.from_thread.run(_storage_record, ref["fileId"])
    except anyio.NoEventLoopError:
        saved = anyio.run(_storage_record, ref["fileId"])
    if not (
        saved
        and saved["id"] == ref["fileId"]
        and saved["user_id"] == owner
        and not saved["is_deleted"]
        and saved["file_category"] == "tts_audio"
        and saved["source_feature"] == "tts"
    ):
        raise ValueError("Unsupported Studio file reference")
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
        if output.metadata_json is None:
            raise ValueError("Unsupported Studio file reference")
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
    if not (isinstance(key, str) and key and type(number) is int and 0 < number < 2**63):
        raise ValueError("Unsupported Studio file reference")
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


_SLIDE_OUTPUTS = {
    "image": {"image", "slide_image", "generated_image", "research_workspace_infographic"},
    "audio": {"audio", "slide_audio", "tts_audio", "research_workspace_video_overview_narration"},
}


def _studio_link(value: Any) -> dict | None:
    """Skip the editor's empty slots. Never skip a broken link or an unfinished generation."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Unsupported Studio file reference")
    if (
        value.keys() <= {"status", "asset_ref", "duration_ms"}
        and value.get("status", "missing") == "missing"
        and value.get("asset_ref") is None
        and value.get("duration_ms") is None
    ):
        return None
    return value


def _check_mime(metadata: dict, mime: str) -> None:
    for key in ("mime", "mime_type", "content_type"):
        if metadata.get(key) is not None:
            _require(canonical_mime(metadata[key]) == mime)


def _place_studio_image(placed: list[dict], extra: dict) -> None:
    """Merge complementary details with a matching placement, preserving repeated images in the list."""
    matches = [item for item in placed if item["asset_ref"] == extra["asset_ref"]]
    if not matches:
        placed.append(extra)
        return
    details = {key: value for key, value in extra.items() if value is not None}
    for item in matches:
        if all(item.get(k) is None or (type(item[k]) is type(v) and item[k] == v) for k, v in details.items()):
            item.update(details)
            return
    raise ValueError("Inconsistent Studio image details")


class _SlideMedia:
    """Resolve output IDs at most once, in one owner's store and only for this snapshot."""

    def __init__(self, owner: int, stack: ExitStack) -> None:
        self.owner = owner
        self.stack = stack
        self.assets = DeckAssets()
        self.outputs: dict[int, tuple[str, str]] = {}

    @cached_property
    def db(self) -> Any:
        from .Collections_DB import CollectionsDatabase

        return self.stack.enter_context(CollectionsDatabase.for_user(str(self.owner)))

    def _load(self, output_id: int, kind: str) -> tuple[str, str]:
        saved = self.db.get_output_artifact(output_id)
        _require(
            saved.id == output_id
            and str(saved.user_id) == str(self.owner)
            and saved.type in _SLIDE_OUTPUTS[kind]
            and isinstance(saved.format, str)
            and saved.format.isalnum()
        )
        mime = media_mime(f"slide.{saved.format}")
        _require(mime.startswith(kind + "/"))
        metadata = json.loads(saved.metadata_json) if saved.metadata_json else {}
        _require(isinstance(metadata, dict))
        _check_mime(metadata, mime)
        path = self.db.resolve_output_storage_path(saved.storage_path)
        data = _read_bounded(self.owner, path, MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES)
        for key in ("byte_size", "size_bytes"):
            if key in metadata:
                _require(type(metadata[key]) is int and metadata[key] == len(data))
        ref = self.assets.add(mime, data)
        if "sha256" in metadata:
            _require(metadata["sha256"] == ref.removeprefix("sha256:"))
        return mime, ref

    def _link(self, entry: dict, kind: str) -> dict:
        _require(isinstance(entry, dict) and entry.get("status", "ready") == "ready")
        source = entry.get("asset_ref")
        encoded = entry.get("data_b64")
        if source is not None:
            from ..Slides.slides_assets import parse_slide_asset_ref

            _require(encoded is None)
            _, output_id = parse_slide_asset_ref(source)
            _require(0 < output_id < 2**63 and source == f"output:{output_id}")
            if output_id not in self.outputs:
                self.outputs[output_id] = self._load(output_id, kind)
            mime, ref = self.outputs[output_id]
            _require(mime.startswith(kind + "/"))
        else:
            if not (
                kind == "image" and isinstance(encoded, str) and 0 < len(encoded) <= 4 * ((MAX_IMAGE_BYTES + 2) // 3)
            ):
                raise ValueError("Unsupported Studio file reference")
            mime = canonical_mime(entry["mime"])
            _require(mime.startswith("image/"))
            ref = self.assets.add(mime, base64.b64decode(encoded, validate=True))
        _check_mime(entry, mime)
        keys = ("alt", "width", "height") if kind == "image" else ("duration_ms",)
        return {"asset_ref": ref, **{k: entry[k] for k in keys if k in entry}}

    def metadata(self, raw: dict) -> dict:
        """Preserve ordered placements. Studio may also point at an image in that list."""
        images = raw.get("images")
        if images is None:
            images = []
        _require(isinstance(images, list) and len(images) <= MAX_IMAGES_PER_SLIDE)
        placed = [self._link(item, "image") for item in images]
        studio = raw.get("studio", {})
        _require(isinstance(studio, dict))
        image = _studio_link(studio.get("image"))
        if image:
            _place_studio_image(placed, self._link(image, "image"))
        output: dict[str, Any] = {"images": placed} if placed else {}
        playback = {k: studio[k] for k in ("transition", "timing_mode", "manual_duration_ms") if k in studio}
        audio = _studio_link(studio.get("audio"))
        if audio:
            playback["audio"] = self._link(audio, "audio")
        if playback:
            output["studio"] = playback
        return output


def _slides(owner: int, client: dict) -> tuple[str, bytes, str, None]:
    from ..Slides.slides_export import export_presentation_json
    from ..Slides.visual_style_generation import slide_body_with_visuals, visual_blocks

    snapshot = _snapshot(owner, client)
    slides = json.loads(snapshot["slides"])
    _require(isinstance(slides, list) and slides)
    deck = {key: snapshot[key] for key in ("title", "description", "theme")}
    deck["slides"] = []
    with ExitStack() as stack:
        media = _SlideMedia(owner, stack)
        for slide in slides:
            _require(isinstance(slide, dict))
            metadata = slide.get("metadata", {})
            _require(isinstance(metadata, dict))
            item = {key: slide[key] for key in ("order", "layout", "title", "content", "speaker_notes")}
            _require(
                type(item["order"]) is int and isinstance(item["content"], str) and isinstance(item["layout"], str)
            )
            _require(all(v is None or isinstance(v, str) for v in (item["title"], item["speaker_notes"])))
            item["content"] = slide_body_with_visuals(item["content"], visual_blocks(metadata))
            if portable := media.metadata(metadata):
                item["metadata"] = portable
            deck["slides"].append(item)
    if media.assets:
        return "json", media.assets.encode(deck), "application/json", None
    for slide in deck["slides"]:
        slide.pop("metadata", None)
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
