import contextlib
import io
import json
import zipfile
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.Flashcards.apkg_exporter import export_apkg_from_rows
from tldw_Server_API.app.core.Flashcards.apkg_importer import (
    APKGImportError,
    import_rows_from_apkg_bytes,
)


def test_import_rows_from_apkg_bytes_round_trip_models_and_scheduling():
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    rows = [
        {
            "deck_name": "RoundTripDeck",
            "model_type": "basic",
            "front": "Q1",
            "back": "A1",
            "extra": "E1",
            "ef": 2.5,
            "interval_days": 0,
            "repetitions": 0,
            "lapses": 0,
            "due_at": None,
            "tags_json": json.dumps(["tag-basic"]),
        },
        {
            "deck_name": "RoundTripDeck",
            "model_type": "basic_reverse",
            "front": "Q2",
            "back": "A2",
            "extra": "E2",
            "ef": 2.2,
            "interval_days": 12,
            "repetitions": 4,
            "lapses": 1,
            "due_at": None,
            "tags_json": json.dumps(["tag-reverse"]),
            "reverse": True,
        },
        {
            "deck_name": "RoundTripDeck",
            "model_type": "cloze",
            "front": "Cloze {{c1::test}} prompt",
            "back": "",
            "extra": "cloze extra",
            "ef": 2.4,
            "interval_days": 0,
            "repetitions": 1,
            "lapses": 0,
            "due_at": now_iso,
            "tags_json": json.dumps(["tag-cloze"]),
        },
    ]
    apkg = export_apkg_from_rows(rows, include_reverse=False)
    parsed, errors = import_rows_from_apkg_bytes(
        apkg,
        max_notes=100,
        max_field_length=8192,
    )

    assert errors == []
    assert len(parsed) == 3

    by_front = {row["front"]: row for row in parsed}
    basic = by_front["Q1"]
    assert basic["model_type"] == "basic"
    assert basic["tags"] == ["tag-basic"]
    assert basic["repetitions"] == 0
    assert basic["due_at"] is None

    reverse = by_front["Q2"]
    assert reverse["model_type"] == "basic_reverse"
    assert reverse["reverse"] is True
    assert reverse["interval_days"] == 12
    assert reverse["repetitions"] == 4
    assert pytest.approx(reverse["ef"], rel=1e-3) == 2.2
    assert reverse["tags"] == ["tag-reverse"]
    assert reverse["due_at"] is not None

    cloze = by_front["Cloze {{c1::test}} prompt"]
    assert cloze["model_type"] == "cloze"
    assert cloze["is_cloze"] is True
    assert cloze["extra"] == "cloze extra"
    assert cloze["repetitions"] == 1
    assert cloze["tags"] == ["tag-cloze"]
    assert cloze["due_at"] is not None


def test_import_rows_from_apkg_bytes_invalid_archive_raises():
    with pytest.raises(APKGImportError, match="Invalid APKG archive"):
        import_rows_from_apkg_bytes(
            b"not-a-zip",
            max_notes=10,
            max_field_length=8192,
        )


def test_import_rows_from_apkg_bytes_respects_max_notes_limit():
    rows = [
        {"deck_name": "L", "model_type": "basic", "front": "F1", "back": "B1"},
        {"deck_name": "L", "model_type": "basic", "front": "F2", "back": "B2"},
        {"deck_name": "L", "model_type": "basic", "front": "F3", "back": "B3"},
    ]
    apkg = export_apkg_from_rows(rows)
    parsed, errors = import_rows_from_apkg_bytes(
        apkg,
        max_notes=2,
        max_field_length=8192,
    )
    assert len(parsed) == 2
    assert any("Maximum import item limit reached (2)" in err.get("error", "") for err in errors)


def test_import_rows_from_apkg_bytes_rewrites_packaged_media_to_managed_refs_and_notes():
    rows = [
        {
            "deck_name": "ManagedRoundTrip",
            "model_type": "basic",
            "front": "Front ![Slide](flashcard-asset://asset-front)",
            "back": "Answer",
            "extra": "",
            "notes": "Notes ![Notes](flashcard-asset://asset-notes)",
        }
    ]

    def asset_loader(asset_uuid: str):
        return {
            "content": b"\x89PNG\r\n\x1a\npayload-" + asset_uuid.encode("utf-8"),
            "mime_type": "image/png",
            "original_filename": f"{asset_uuid}.png",
        }

    imported_assets: list[tuple[bytes, str, str]] = []

    def asset_importer(content: bytes, mime_type: str, original_filename: str) -> str:
        imported_assets.append((content, mime_type, original_filename))
        return f"imported-{len(imported_assets)}"

    apkg = export_apkg_from_rows(rows, asset_loader=asset_loader)
    parsed, errors = import_rows_from_apkg_bytes(
        apkg,
        max_notes=100,
        max_field_length=8192,
        asset_importer=asset_importer,
    )

    assert errors == []
    assert len(parsed) == 1
    assert len(imported_assets) == 2
    assert parsed[0]["front"] == "Front ![Slide](flashcard-asset://imported-1)"
    assert parsed[0]["notes"] == "Notes ![Notes](flashcard-asset://imported-2)"


def test_import_rows_from_apkg_bytes_rejects_oversized_total_media():
    rows = [
        {
            "deck_name": "ManagedRoundTrip",
            "model_type": "basic",
            "front": "![Slide](flashcard-asset://asset-front)",
            "back": "Answer",
        }
    ]

    def asset_loader(asset_uuid: str):
        return {
            "content": b"0123456789",
            "mime_type": "image/png",
            "original_filename": f"{asset_uuid}.png",
        }

    apkg = export_apkg_from_rows(rows, asset_loader=asset_loader)

    def asset_importer(content: bytes, mime_type: str, original_filename: str) -> str:
        return "imported-1"

    with pytest.raises(APKGImportError, match="APKG media exceeds max total size"):
        import_rows_from_apkg_bytes(
            apkg,
            max_notes=100,
            max_field_length=8192,
            max_total_media_bytes=4,
            asset_importer=asset_importer,
        )


@pytest.mark.unit
def test_import_rows_from_apkg_bytes_rejects_unreferenced_oversized_media_before_rows() -> None:
    rows = [{"deck_name": "ArchiveLimit", "model_type": "basic", "front": "Q", "back": "A"}]
    apkg = export_apkg_from_rows(rows)

    src = zipfile.ZipFile(io.BytesIO(apkg))
    hardened = io.BytesIO()
    with src, zipfile.ZipFile(hardened, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            if info.filename == "media":
                continue
            dst.writestr(info, src.read(info.filename))
        dst.writestr("media", json.dumps({"999": "unused.png"}))
        dst.writestr("999", b"0123456789")

    with pytest.raises(APKGImportError, match="APKG media exceeds max total size"):
        import_rows_from_apkg_bytes(
            hardened.getvalue(),
            max_notes=100,
            max_field_length=8192,
            max_total_media_bytes=4,
            asset_importer=lambda _content, _mime_type, _original_filename: "unused",
        )


@pytest.mark.unit
def test_import_rows_from_apkg_bytes_does_not_import_media_for_skipped_row() -> None:
    rows = [
        {
            "deck_name": "SkippedMedia",
            "model_type": "basic",
            "front": "Front ![Slide](flashcard-asset://asset-front)",
            "back": "This answer is intentionally too long",
        }
    ]

    def asset_loader(asset_uuid: str) -> dict[str, bytes | str]:
        return {
            "content": b"\x89PNG\r\n\x1a\npayload-" + asset_uuid.encode("utf-8"),
            "mime_type": "image/png",
            "original_filename": f"{asset_uuid}.png",
        }

    imported_assets: list[tuple[bytes, str, str]] = []

    def asset_importer(content: bytes, mime_type: str, original_filename: str) -> str:
        imported_assets.append((content, mime_type, original_filename))
        return "imported-1"

    apkg = export_apkg_from_rows(rows, asset_loader=asset_loader)
    parsed, errors = import_rows_from_apkg_bytes(
        apkg,
        max_notes=100,
        max_field_length=12,
        asset_importer=asset_importer,
    )

    assert parsed == []
    assert any("Field too long:" in err.get("error", "") for err in errors)
    assert imported_assets == []


@pytest.mark.parametrize("limit", [1, 64])
def test_apkg_materializes_only_selected_fields_and_media(monkeypatch, limit):
    import sqlite3

    rows = [
        {"front": f'F{i} <img src="{i}.png">', "back": f'<img src="{i}.png">', "deck_name": "Batch"}
        for i in range(70)
    ]
    source = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(export_apkg_from_rows(rows))) as original, zipfile.ZipFile(source, "w") as pkg:
        pkg.writestr("collection.anki2", original.read("collection.anki2"))
        pkg.writestr("media", json.dumps({str(i): f"{i}.png" for i in range(len(rows))}))
        for i in range(len(rows)):
            pkg.writestr(str(i), b"image")

    member_reads = []
    real_read = zipfile.ZipExtFile.read

    def record_read(member, size=-1):
        member_reads.append((member.name, size))
        return real_read(member, size)

    note_fields = []
    card_queries = []
    row_factory = sqlite3.Row
    connect = sqlite3.connect

    def observe_row(cursor, values):
        row = row_factory(cursor, values)
        if any(column[0] == "flds" for column in cursor.description):
            note_fields.append(row["flds"].split(" ", 1)[0])
        return row

    def observe_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: card_queries.append(sql) if "from cards" in sql.lower() else None)
        return conn

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    monkeypatch.setattr(sqlite3, "Row", observe_row)
    monkeypatch.setattr(sqlite3, "connect", observe_connect)
    registered = []

    def import_asset(content, mime_type, name):
        registered.append(name)
        return f"uuid-{name}"

    parsed, errors = import_rows_from_apkg_bytes(
        source.getvalue(), max_notes=limit, max_field_length=8192, asset_importer=import_asset,
    )
    assert [item["front"].split(" ", 1)[0] for item in parsed] == [f"F{i}" for i in range(limit)]  # nosec B101
    assert errors == [{"index": limit + 1, "error": f"Maximum import item limit reached ({limit})"}]  # nosec B101
    assert note_fields == [f"F{i}" for i in range(limit)]  # nosec B101
    assert [member for member, _ in member_reads if member.isdecimal()] == [str(i) for i in range(limit)]  # nosec B101
    assert registered == [f"{i}.png" for i in range(limit)]  # nosec B101
    assert all(0 < size <= 1024 * 1024 for member, size in member_reads if member == "collection.anki2")  # nosec B101
    assert 1 <= len(card_queries) <= 2  # nosec B101


@pytest.mark.parametrize("fronts, accepted", [
    (["", "First valid", "Later"], ["First valid"]),
    (["", "", "Later"], []),
])
def test_apkg_reports_unread_notes_after_skipped_candidates(fronts, accepted):
    archive = export_apkg_from_rows([{"deck_name": "Skipped", "front": front, "back": "answer"} for front in fronts])
    rows, errors = import_rows_from_apkg_bytes(archive, max_notes=1, max_field_length=8192)
    assert [row["front"] for row in rows] == accepted  # nosec B101
    assert errors == [  # nosec B101
        *({"index": idx, "error": "Missing required field: Front"} for idx, front in enumerate(fronts[:2], 1) if not front),
        {"index": 3, "error": "Maximum import item limit reached (1)"},
    ]


@pytest.mark.parametrize(("limits", "message", "unread"), [
    ({"max_archive_members": 1}, "entry count", {"collection.anki2", "media", "0"}),
    ({"max_archive_bytes": 5}, "archive exceeds max size", {"collection.anki2", "media", "0"}),
    ({"max_collection_bytes": 5}, "collection database exceeds", {"collection.anki2", "0"}),
    ({"max_media_mapping_bytes": 1}, "media mapping exceeds", {"media", "0"}),
    ({"max_total_media_bytes": 4}, "media exceeds max total", {"collection.anki2", "0"}),
    ({"max_media_file_bytes": 4}, "Image exceeds max size", {"0"}),
])
def test_apkg_enforces_size_limits_before_reading_members(monkeypatch, limits, message, unread):
    rows = [{"deck_name": "Limits", "front": '<img src="a.png">', "back": "A"}]
    archive = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(export_apkg_from_rows(rows))) as base, zipfile.ZipFile(archive, "w") as result:
        result.writestr("collection.anki2", base.read("collection.anki2"))
        result.writestr("media", json.dumps({"0": "a.png"}))
        result.writestr("0", b"image")
    reads = set()
    original_read = zipfile.ZipExtFile.read

    def record_read(member, size=-1):
        reads.add(member.name)
        return original_read(member, size)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    with pytest.raises(APKGImportError, match=message):
        import_rows_from_apkg_bytes(
            archive.getvalue(), max_notes=1, max_field_length=8192,
            asset_importer=lambda *_: "asset", **limits,
        )
    assert reads.isdisjoint(unread)  # nosec B101


def _build_unconstrained_notes_apkg(tmp_path, note_rows: list[tuple[int | None, str]]) -> bytes:
    import sqlite3

    db_path = tmp_path / "collection.anki2"
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE col (crt INTEGER, models TEXT, decks TEXT);
            CREATE TABLE notes (id INTEGER, mid INTEGER, tags TEXT, flds TEXT);
            CREATE TABLE cards (
                id INTEGER, nid INTEGER, did INTEGER, ord INTEGER,
                type INTEGER, queue INTEGER, due INTEGER, ivl INTEGER,
                factor INTEGER, reps INTEGER, lapses INTEGER
            );
            """
        )
        conn.execute(
            "INSERT INTO col (crt, models, decks) VALUES (?, ?, ?)",
            (
                1_700_000_000,
                json.dumps({"1": {"name": "Basic", "type": 0}}),
                json.dumps({"1": {"name": "Default"}}),
            ),
        )
        for card_id, (nid, front) in enumerate(note_rows, start=1):
            conn.execute(
                "INSERT INTO notes (id, mid, tags, flds) VALUES (?, ?, ?, ?)",
                (nid, 1, "", f"{front}\x1fBack {card_id}"),
            )
            conn.execute(
                """INSERT INTO cards (id, nid, did, ord, type, queue, due, ivl, factor, reps, lapses)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (card_id, nid, 1, 0, 0, 0, card_id, 0, 2500, 0, 0),
            )
        conn.commit()

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as pkg:
        pkg.write(db_path, arcname="collection.anki2")
    return archive.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize("max_notes", [1, 5])
def test_apkg_rejects_duplicate_note_ids(tmp_path, max_notes: int) -> None:
    apkg = _build_unconstrained_notes_apkg(tmp_path, [(10, "First"), (10, "Duplicate")])
    with pytest.raises(APKGImportError, match="Invalid APKG collection schema"):
        import_rows_from_apkg_bytes(apkg, max_notes=max_notes, max_field_length=8192)


@pytest.mark.unit
def test_apkg_invalid_batch_releases_read_lock_before_temp_cleanup(tmp_path, monkeypatch):
    import sqlite3
    import tempfile
    from pathlib import Path

    apkg = _build_unconstrained_notes_apkg(tmp_path, [(10, "First"), (10, "Duplicate")])
    temporary_directory = tempfile.TemporaryDirectory
    note_count = None

    @contextlib.contextmanager
    def check_cleanup():
        nonlocal note_count
        with temporary_directory() as folder:
            try:
                yield folder
            finally:
                # A failed batch can keep a partially read cursor alive in the traceback.
                with contextlib.closing(sqlite3.connect(Path(folder) / "collection.anki2", timeout=0)) as probe:
                    probe.execute("BEGIN EXCLUSIVE")
                    note_count = probe.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
                    probe.rollback()

    monkeypatch.setattr(tempfile, "TemporaryDirectory", check_cleanup)
    with pytest.raises(APKGImportError, match="Invalid APKG collection schema"):
        import_rows_from_apkg_bytes(apkg, max_notes=1, max_field_length=8192)
    assert note_count == 2  # nosec B101 -- pytest exclusive read of both duplicate rows.


@pytest.mark.unit
def test_apkg_rejects_null_note_id(tmp_path) -> None:
    apkg = _build_unconstrained_notes_apkg(tmp_path, [(None, "NullId"), (20, "Valid")])
    with pytest.raises(APKGImportError, match="Invalid APKG collection schema"):
        import_rows_from_apkg_bytes(apkg, max_notes=5, max_field_length=8192)


@pytest.mark.unit
def test_apkg_prevalidates_all_media_file_sizes_before_importing_any_asset(monkeypatch) -> None:
    rows = [
        {"deck_name": "Limits", "front": '<img src="first.png">', "back": "A1"},
        {"deck_name": "Limits", "front": '<img src="second.png">', "back": "A2"},
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(export_apkg_from_rows(rows))) as base, zipfile.ZipFile(archive, "w") as result:
        result.writestr("collection.anki2", base.read("collection.anki2"))
        result.writestr("media", json.dumps({"0": "first.png", "1": "second.png"}))
        result.writestr("0", b"ok")
        result.writestr("1", b"oversized-image")

    media_reads: list[str] = []
    original_read = zipfile.ZipExtFile.read

    def record_read(member, size=-1):
        if member.name.isdecimal():
            media_reads.append(member.name)
        return original_read(member, size)

    imported_assets: list[str] = []

    def asset_importer(_content: bytes, _mime_type: str, name: str) -> str:
        imported_assets.append(name)
        return f"asset-{name}"

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    with pytest.raises(APKGImportError) as exc_info:
        import_rows_from_apkg_bytes(
            archive.getvalue(),
            max_notes=10,
            max_field_length=8192,
            max_media_file_bytes=4,
            asset_importer=asset_importer,
        )

    assert "Image exceeds max size of 4 bytes" in str(exc_info.value)  # nosec B101
    assert media_reads == []  # nosec B101
    assert imported_assets == []  # nosec B101
