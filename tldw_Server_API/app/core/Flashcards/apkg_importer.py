"""Utilities for importing Anki APKG files into flashcard rows."""

from __future__ import annotations

import contextlib
import io
import json
import lzma
import mimetypes
import os
import re
import sqlite3
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, BinaryIO

from tldw_Server_API.app.core.Flashcards.asset_refs import build_flashcard_asset_markdown
from tldw_Server_API.app.core.Utils.image_validation import validate_uploaded_image_bytes


class APKGImportError(ValueError):
    """Raised when APKG content cannot be parsed into importable rows."""


DEFAULT_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_MEMBERS = 100_000
DEFAULT_MAX_COLLECTION_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_MEDIA_MAPPING_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_TOTAL_MEDIA_BYTES = 256 * 1024 * 1024

_IMG_TAG_RE = re.compile(
    r"<img\b(?P<attrs>[^>]*?)\bsrc\s*=\s*(['\"])(?P<src>.+?)\2(?P<tail>[^>]*)>",
    re.IGNORECASE,
)
_ALT_ATTR_RE = re.compile(r"\balt\s*=\s*(['\"])(?P<alt>.*?)\1", re.IGNORECASE)


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_iso_utc(seconds: int) -> str:
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _day_index_to_epoch_seconds(day_value: int, col_crt_days: int) -> int | None:
    if col_crt_days <= 0 and day_value <= 0:
        return None
    # In Anki exports, review due may be absolute day index or days offset.
    if col_crt_days > 0 and day_value < col_crt_days:
        return (col_crt_days + day_value) * 86400
    return day_value * 86400


def _normalize_col_crt_days(raw_crt_value: int) -> int:
    if raw_crt_value <= 0:
        return 0
    # Some collections store crt as day index, others as epoch seconds.
    if raw_crt_value > 1_000_000_000:
        return raw_crt_value // 86400
    return raw_crt_value


def _derive_due_at(
    *,
    card_type: int,
    queue: int,
    due: int,
    col_crt_days: int,
) -> str | None:
    # A new card's due is its queue position. Review and day-learning cards
    # use collection-relative days, including today (zero) and overdue days.
    if queue == 0 or (queue < 0 and card_type == 0):
        return None
    if (queue in (1, 3) or card_type in (1, 3)) and due > 1_000_000_000:
        return _to_iso_utc(due)
    if queue == 1 and due <= 0:
        return None
    if queue in (2, 3) or card_type in (1, 2, 3):
        seconds = _day_index_to_epoch_seconds(due, col_crt_days)
        return _to_iso_utc(seconds) if seconds is not None else None
    return None


def _queue_state(card_type: int, queue: int) -> str:
    if queue == -1:
        return "suspended"
    if queue in (1, 3):
        return "relearning" if card_type == 3 else "learning"
    if queue == 0:
        return "new"
    if queue == 2:
        return "review"
    # Buried cards retain their underlying schedule once their temporary burial expires.
    return {0: "new", 1: "learning", 2: "review", 3: "relearning"}.get(card_type, "new")


def _parse_note_tags(tags_raw: Any) -> list[str]:
    if not isinstance(tags_raw, str):
        return []
    return [tag.strip() for tag in tags_raw.split(" ") if tag and tag.strip()]


def _validate_field_lengths(
    *,
    index: int,
    deck_name: str,
    front: str,
    back: str,
    notes: str | None,
    extra: str | None,
    tags: list[str],
    max_field_length: int,
    errors: list[dict[str, Any]],
) -> bool:
    fields = {
        "Deck": deck_name,
        "Front": front,
        "Back": back,
        "Extra": extra or "",
        "Notes": notes or "",
        "Tags": " ".join(tags),
    }
    for field_name, value in fields.items():
        if len((value or "").encode("utf-8")) > max_field_length:
            errors.append(
                {
                    "index": index,
                    "error": f"Field too long: {field_name} (> {max_field_length} bytes)",
                }
            )
            return False
    return True


def _guess_media_mime(filename: str, content: bytes) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    if guessed:
        return guessed
    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if content[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


_APKG_ZIP_OPEN_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    lzma.LZMAError,
    EOFError,
    NotImplementedError,
)
_APKG_ZIP_MEMBER_READ_ERRORS = (*_APKG_ZIP_OPEN_ERRORS, RuntimeError, OSError)


def _read_zip_info_with_limit(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    """Read one zip member after verifying its declared uncompressed size is bounded."""
    if info.file_size > max_bytes:
        raise APKGImportError(f"APKG {label} exceeds max size of {max_bytes} bytes")
    try:
        with zf.open(info) as member:
            return member.read(info.file_size)
    except _APKG_ZIP_MEMBER_READ_ERRORS as exc:
        raise APKGImportError("Invalid APKG archive") from exc


def _extract_zip_member_to_path(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    dest_path: str,
) -> None:
    """Stream one zip member to disk while mapping ZIP decompression/encryption faults to APKGImportError."""
    try:
        member = zf.open(info)
    except _APKG_ZIP_MEMBER_READ_ERRORS as exc:
        raise APKGImportError("Invalid APKG archive") from exc
    with member, open(dest_path, "wb") as dest:
        while True:
            try:
                chunk = member.read(64 * 1024)
            except _APKG_ZIP_MEMBER_READ_ERRORS as exc:
                raise APKGImportError("Invalid APKG archive") from exc
            if not chunk:
                break
            dest.write(chunk)


def _rewrite_media_html_to_markdown(
    value: str | None,
    resolve_asset: Callable[[str], str | None],
) -> str | None:
    if not value:
        return value

    def repl(match: re.Match[str]) -> str:
        src = match.group("src").strip()
        asset_uuid = resolve_asset(src)
        if asset_uuid is None:
            return match.group(0)

        alt_match = _ALT_ATTR_RE.search(match.group(0))
        alt_text = alt_match.group("alt") if alt_match else os.path.splitext(src)[0]
        return build_flashcard_asset_markdown(asset_uuid, alt_text)

    return _IMG_TAG_RE.sub(repl, value)


_MEDIA_FIELDS = ("front", "back", "extra", "notes")


@dataclass(frozen=True)
class _StagedImage:
    offset: int
    size: int
    mime_type: str
    width: int | None
    height: int | None


class APKGMediaPlan:
    """Validate each referenced file once before starting the import transaction."""

    def __init__(self, spool: BinaryIO, *, max_total_media_bytes: int) -> None:
        self._spool = spool
        self._images: dict[str, _StagedImage] = {}
        self._limit = max_total_media_bytes
        self._stored_bytes = 0

    def stage(self, content: bytes, mime_type: str, original_filename: str) -> None:
        """Budget one stored copy per accepted card, spooling only unique files."""
        self._stored_bytes += len(content)
        if self._stored_bytes > self._limit:
            raise APKGImportError(f"APKG media exceeds max total size of {self._limit} bytes")
        if original_filename in self._images:
            return
        valid, message, width, height = validate_uploaded_image_bytes(content, mime_type)
        if not valid:
            raise APKGImportError(message or "Invalid APKG image media")
        offset = self._spool.tell()
        self._spool.write(content)
        self._images[original_filename] = _StagedImage(offset, len(content), mime_type, width, height)

    def materialize(self, row: dict[str, Any], save_asset: Callable[..., str]) -> None:
        """Create assets inside the caller's transaction, sharing IDs only within this card."""
        if not self._images:
            return
        asset_ids: dict[str, str] = {}

        def resolve(name: str) -> str | None:
            image = self._images.get(name)
            if image is None:
                return None
            if name not in asset_ids:
                self._spool.seek(image.offset)
                content = self._spool.read(image.size)
                if len(content) != image.size:
                    raise OSError("Incomplete staged APKG image")
                asset_ids[name] = save_asset(
                    image_bytes=content,
                    mime_type=image.mime_type,
                    original_filename=name,
                    width=image.width,
                    height=image.height,
                )
            return asset_ids[name]

        for field in _MEDIA_FIELDS:
            row[field] = _rewrite_media_html_to_markdown(row[field], resolve)


def _read_note_batch(
    conn: sqlite3.Connection, batch_ids: list[Any],
) -> Iterator[tuple[sqlite3.Row, sqlite3.Row | None, bool]]:
    """Read fields only for selected IDs; keep one primary card and reverse flag per note."""
    if not batch_ids:
        return
    if any(nid is None for nid in batch_ids) or len(set(batch_ids)) != len(batch_ids):
        raise APKGImportError("Invalid APKG collection schema")

    # Parameterized IN-clause placeholders only; all note IDs are bound separately.
    placeholders = ",".join("?" for _ in batch_ids)
    notes_sql = f"SELECT id, mid, tags, flds FROM notes WHERE id IN ({placeholders}) ORDER BY id LIMIT ?"  # nosec B608
    notes_rows = conn.execute(notes_sql, (*batch_ids, len(batch_ids) + 1)).fetchall()
    if len(notes_rows) != len(batch_ids):
        raise APKGImportError("Invalid APKG collection schema")

    primary_cards: dict[int, sqlite3.Row] = {}
    reverse_ids = set()
    cards_sql = (
        "SELECT nid, did, ord, type, queue, due, ivl, factor, reps, lapses "
        f"FROM cards WHERE nid IN ({placeholders}) "  # nosec B608
        "ORDER BY nid, (ord = 0) DESC, ord, id"
    )
    for card in conn.execute(cards_sql, batch_ids):
        primary_cards.setdefault(card["nid"], card)
        if card["ord"] == 1:
            reverse_ids.add(card["nid"])
    for note in notes_rows:
        yield note, primary_cards.get(note["id"]), note["id"] in reverse_ids


def import_rows_from_apkg_bytes(
    apkg_bytes: bytes,
    *,
    max_notes: int,
    max_field_length: int,
    max_total_media_bytes: int | None = DEFAULT_MAX_TOTAL_MEDIA_BYTES,
    asset_importer=None,
    max_collection_bytes: int = DEFAULT_MAX_COLLECTION_BYTES,
    max_archive_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_media_mapping_bytes: int = DEFAULT_MAX_MEDIA_MAPPING_BYTES,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_media_file_bytes: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse an in-memory APKG using the same limits as a spooled upload."""
    return import_rows_from_apkg_file(
        io.BytesIO(apkg_bytes), max_notes=max_notes, max_field_length=max_field_length,
        asset_importer=asset_importer, max_total_media_bytes=max_total_media_bytes,
        max_collection_bytes=max_collection_bytes, max_archive_members=max_archive_members,
        max_media_mapping_bytes=max_media_mapping_bytes, max_archive_bytes=max_archive_bytes,
        max_media_file_bytes=max_media_file_bytes,
    )


@contextlib.contextmanager
def _open_apkg_archive(source: BinaryIO) -> Iterator[zipfile.ZipFile]:
    """Member checksum and compression errors can surface after opening the ZIP."""
    try:
        with zipfile.ZipFile(source) as archive:
            yield archive
    except _APKG_ZIP_OPEN_ERRORS as exc:
        raise APKGImportError("Invalid APKG archive") from exc


def import_rows_from_apkg_file(
    source: BinaryIO,
    *,
    max_notes: int,
    max_field_length: int,
    max_total_media_bytes: int | None = DEFAULT_MAX_TOTAL_MEDIA_BYTES,
    asset_importer=None,
    max_collection_bytes: int = DEFAULT_MAX_COLLECTION_BYTES,
    max_archive_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_media_mapping_bytes: int = DEFAULT_MAX_MEDIA_MAPPING_BYTES,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_media_file_bytes: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read a seekable package into ordered, validated flashcard rows and indexed errors."""
    size = source.seek(0, os.SEEK_END)
    if not size:
        raise APKGImportError("Empty APKG upload")
    if size > max_archive_bytes:
        raise APKGImportError(f"APKG archive exceeds max size of {max_archive_bytes} bytes")
    source.seek(0)
    with _open_apkg_archive(source) as zf, tempfile.TemporaryDirectory() as tmp_dir:
        archive_members = zf.infolist()
        if len(archive_members) > max_archive_members:
            raise APKGImportError(f"APKG archive exceeds max entry count of {max_archive_members}")

        collection_info = next(
            (
                info
                for info in archive_members
                if os.path.basename(info.filename) in {"collection.anki2", "collection.anki21"}
            ),
            None,
        )
        if not collection_info:
            raise APKGImportError("APKG is missing collection database")
        if collection_info.file_size > max_collection_bytes:
            raise APKGImportError(f"APKG collection database exceeds max size of {max_collection_bytes} bytes")
        media_files: dict[str, zipfile.ZipInfo] = {}
        media_infos = {info.filename: info for info in archive_members}
        with contextlib.suppress(KeyError, json.JSONDecodeError):
            media_index_info = media_infos["media"]
            raw_media_index = _read_zip_info_with_limit(
                zf,
                media_index_info,
                max_bytes=max_media_mapping_bytes,
                label="media mapping",
            )
            try:
                media_index_text = raw_media_index.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise APKGImportError("Invalid APKG media manifest encoding") from exc
            media_mapping = json.loads(media_index_text)
            if isinstance(media_mapping, dict):
                total_mapped_media_bytes = 0
                for archive_name, original_name in media_mapping.items():
                    media_info = media_infos.get(str(archive_name))
                    if media_info is None:
                        continue
                    total_mapped_media_bytes += int(media_info.file_size)
                    if max_total_media_bytes is not None and total_mapped_media_bytes > max_total_media_bytes:
                        raise APKGImportError(
                            f"APKG media exceeds max total size of {max_total_media_bytes} bytes"
                        )
                    media_files[str(original_name)] = media_info

        collection_path = os.path.join(tmp_dir, "collection.anki2")
        _extract_zip_member_to_path(zf, collection_info, collection_path)

        try:
            with contextlib.closing(sqlite3.connect(collection_path)) as conn:
                conn.row_factory = sqlite3.Row
                rows, errors = _read_collection_rows(conn, max_notes, max_field_length)
        except sqlite3.Error as exc:
            raise APKGImportError("Invalid APKG collection schema") from exc

        if media_files and asset_importer is not None:
            _import_referenced_media(rows, zf, media_files, asset_importer, max_media_file_bytes)
        return rows, errors


def _import_referenced_media(
    rows: list[dict[str, Any]],
    zf: zipfile.ZipFile,
    media: dict[str, zipfile.ZipInfo],
    asset_importer: Callable[[bytes, str, str], str | None],
    max_file_bytes: int | None,
) -> None:
    """Inflate a referenced image once and register one asset per accepting card."""
    referenced_by: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        # Preserve reference order and collapse duplicates within the same note.
        names = dict.fromkeys(
            match.group("src").strip() for field in _MEDIA_FIELDS for match in _IMG_TAG_RE.finditer(row[field] or "")
        )
        for name in names:
            if name in media:
                referenced_by.setdefault(name, []).append(index)

    if max_file_bytes is not None:
        for name in referenced_by:
            if media[name].file_size > max_file_bytes:
                raise APKGImportError(f"Image exceeds max size of {max_file_bytes} bytes")

    asset_ids_by_note: dict[int, dict[str, str]] = {}
    for name, indices in referenced_by.items():
        info = media[name]
        content = _read_zip_info_with_limit(
            zf,
            info,
            max_bytes=max_file_bytes if max_file_bytes is not None else info.file_size,
            label="media file",
        )
        mime_type = _guess_media_mime(name, content)
        for index in indices:
            asset_id = asset_importer(content, mime_type, name)
            # A staging callback defers HTML rewriting until the card is stored.
            if asset_id is not None:
                asset_ids_by_note.setdefault(index, {})[name] = str(asset_id)
        del content

    for index, asset_ids in asset_ids_by_note.items():
        for field in _MEDIA_FIELDS:
            rows[index][field] = _rewrite_media_html_to_markdown(rows[index][field], asset_ids.get)


def _read_collection_rows(
    conn: sqlite3.Connection, max_notes: int, max_field_length: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply model and schedule metadata to the candidate notes in archive order."""
    col_row = conn.execute("SELECT crt, models, decks FROM col LIMIT 1").fetchone()
    if not col_row:
        raise APKGImportError("APKG collection metadata is missing")

    col_crt_days = _normalize_col_crt_days(_to_int(col_row["crt"], 0))
    try:
        models = json.loads(col_row["models"] or "{}")
    except json.JSONDecodeError:
        models = {}
    try:
        decks = json.loads(col_row["decks"] or "{}")
    except json.JSONDecodeError:
        decks = {}

    mid_to_model = {
        _to_int(mid): model
        for mid, model in (models.items() if isinstance(models, dict) else [])
        if isinstance(model, dict)
    }
    did_to_name = {
        _to_int(did): str(deck.get("name") or "Default")
        for did, deck in (decks.items() if isinstance(decks, dict) else [])
        if isinstance(deck, dict)
    }

    safe_max_notes = max(0, int(max_notes))
    # Preserve the historical candidate allowance for skips. The extra ID
    # reports truncation without ever selecting its note fields or cards.
    candidate_limit = safe_max_notes + 1
    note_ids = conn.execute("SELECT id FROM notes ORDER BY id LIMIT ?", (candidate_limit + 1,))
    parsed_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    note_index = 0
    while len(parsed_rows) < safe_max_notes and note_index < candidate_limit:
        batch_size = min(64, safe_max_notes - len(parsed_rows), candidate_limit - note_index)
        ids = note_ids.fetchmany(batch_size)
        if not ids:
            break
        batch_ids = [row[0] for row in ids]
        for note_row, primary_card, reverse in _read_note_batch(conn, batch_ids):
            note_index += 1
            mid = _to_int(note_row["mid"], 0)
            tags = _parse_note_tags(note_row["tags"])
            raw_fields = str(note_row["flds"] or "")
            fields = raw_fields.split("\x1f")

            if primary_card is None:
                errors.append({"index": note_index, "error": "Skipped note without cards"})
                continue
            deck_name = did_to_name.get(_to_int(primary_card["did"], 0), "Default")

            model = mid_to_model.get(mid, {})
            model_name = str(model.get("name") or "").lower()
            model_is_cloze = bool(_to_int(model.get("type"), 0) == 1 or "cloze" in model_name)

            if model_is_cloze:
                front = fields[0] if len(fields) > 0 else ""
                back = ""
                extra = fields[1] if len(fields) > 1 else None
                notes = fields[2] if len(fields) > 2 else None
                model_type = "cloze"
                reverse = False
            else:
                front = fields[0] if len(fields) > 0 else ""
                back = fields[1] if len(fields) > 1 else ""
                extra = fields[2] if len(fields) > 2 else None
                notes = fields[3] if len(fields) > 3 else None
                model_type = "basic_reverse" if reverse else "basic"

            front = str(front or "").strip()
            back = str(back or "").strip()
            extra = str(extra or "").strip() or None
            notes = str(notes or "").strip() or None
            if not front:
                errors.append({"index": note_index, "error": "Missing required field: Front"})
                continue

            if not _validate_field_lengths(
                index=note_index,
                deck_name=deck_name,
                front=front,
                back=back,
                notes=notes,
                extra=extra,
                tags=tags,
                max_field_length=max_field_length,
                errors=errors,
            ):
                continue

            card_type = _to_int(primary_card["type"], 0)
            queue = _to_int(primary_card["queue"], 0)
            due = _to_int(primary_card["due"], 0)
            interval_days = max(0, _to_int(primary_card["ivl"], 0))
            repetitions = max(0, _to_int(primary_card["reps"], 0))
            lapses = max(0, _to_int(primary_card["lapses"], 0))
            factor = _to_int(primary_card["factor"], 0)
            ef = _to_float(factor / 1000.0, 2.5) if factor > 0 else 2.5
            due_at = _derive_due_at(
                card_type=card_type,
                queue=queue,
                due=due,
                col_crt_days=col_crt_days,
            )

            parsed_rows.append(
                {
                    "deck_name": deck_name,
                    "front": front,
                    "back": back,
                    "notes": notes,
                    "extra": extra,
                    "tags": tags,
                    "model_type": model_type,
                    "reverse": reverse,
                    "is_cloze": model_type == "cloze",
                    "ef": ef,
                    "interval_days": interval_days,
                    "repetitions": repetitions,
                    "lapses": lapses,
                    "due_at": due_at,
                    "queue_state": _queue_state(card_type, queue),
                }
            )
    if note_ids.fetchone() is not None:
        errors.append({
            "index": note_index + 1,
            "error": f"Maximum import item limit reached ({max_notes})",
        })

    return parsed_rows, errors
