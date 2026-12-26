"""Regression tests for Personalization, Guardian, Flashcards, Audio Studio, and Media retro fixes (TASK-17909)."""

from __future__ import annotations

import io
import json
import lzma
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints import personalization as pers_ep
from tldw_Server_API.app.api.v1.endpoints.media import listing as media_listing
from tldw_Server_API.app.api.v1.schemas.media_request_models import SearchRequest
from tldw_Server_API.app.api.v1.schemas.personalization import PreferencesUpdate
from tldw_Server_API.app.core.Audio_Studio import ready_export
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_query_ops import (
    _media_search_order,
    _media_search_predicates,
)
from tldw_Server_API.app.core.DB_Management.Personalization_DB import (
    _COMPANION_ACTIVITY_BY_IDS,
    _COMPANION_CARDS_BY_IDS,
    _COMPANION_GOALS_BY_IDS,
    PersonalizationDB,
)
from tldw_Server_API.app.core.Flashcards.apkg_importer import (
    APKGImportError,
    _extract_zip_member_to_path,
    _import_referenced_media,
    import_rows_from_apkg_bytes,
)

pytestmark = pytest.mark.unit


# --- #5360: Personalization_DB uses CROSS JOIN json_each(?) for O(K log N) PK lookup ---


def test_personalization_evidence_by_ids_drives_from_json_each_with_pk_lookup(tmp_path: Path) -> None:
    db = PersonalizationDB(str(tmp_path / "pers.db"))
    e1 = db.insert_companion_activity_event(
        user_id="u1",
        event_type="note_saved",
        source_type="notes",
        source_id="n1",
        surface="notes",
        dedupe_key="dk1",
    )
    e2 = db.insert_companion_activity_event(
        user_id="u1",
        event_type="note_saved",
        source_type="notes",
        source_id="n2",
        surface="notes",
        dedupe_key="dk2",
    )
    _other = db.insert_companion_activity_event(
        user_id="u2",
        event_type="note_saved",
        source_type="notes",
        source_id="n3",
        surface="notes",
        dedupe_key="dk3",
    )

    rows = db.get_companion_activity_events_by_ids("u1", [e2, _other, e1])
    assert [r["id"] for r in rows] == [e2, e1]

    conn = db._connect()
    try:
        for sql in (_COMPANION_ACTIVITY_BY_IDS, _COMPANION_CARDS_BY_IDS, _COMPANION_GOALS_BY_IDS):
            plan = [
                row["detail"]
                for row in conn.execute(
                    f"EXPLAIN QUERY PLAN {sql}",
                    (json.dumps([e1, e2]), "u1"),
                ).fetchall()
            ]
            assert len(plan) >= 2
            assert "scan ids virtual table" in plan[0].lower()
            assert "search t using index" in plan[1].lower()
            assert "(id=?)" in plan[1].lower()
    finally:
        conn.close()


# --- #5219: quiet_hours rejects invalid format, strips blanks, and supports explicit clearing ---


def test_personalization_quiet_hours_validation_blank_filtering_and_clearing(tmp_path: Path) -> None:
    db = PersonalizationDB(str(tmp_path / "pers_qh.db"))
    db.get_or_create_profile("u1")
    db.update_profile("u1", quiet_hours_start="   ", quiet_hours_end="")
    prof = pers_ep._profile_from_dict(db.get_or_create_profile("u1"), db, "u1")
    assert prof.quiet_hours is None

    # Invalid HH:MM or unknown keys are rejected by PreferencesUpdate.
    with pytest.raises(ValidationError):
        PreferencesUpdate(quiet_hours={"start": "25:99"})
    with pytest.raises(ValidationError):
        PreferencesUpdate(quiet_hours={"bogus": "10:00"})

    # Valid HH:MM is normalized and stored.
    valid = PreferencesUpdate(quiet_hours={"start": " 22:30 ", "end": "07:00"})
    assert valid.quiet_hours == {"start": "22:30", "end": "07:00"}

    # Explicit null / blank strings normalize to None so preferences endpoint can clear quiet_hours.
    cleared_blank = PreferencesUpdate(quiet_hours={"start": "  ", "end": None})
    assert cleared_blank.quiet_hours == {"start": None, "end": None}

    log = SimpleNamespace(user_id="u1", log_event=lambda *_a, **_kw: None)
    saved = pers_ep.personalization_preferences(valid, db=db, log=cast(Any, log))
    assert saved.quiet_hours == {"start": "22:30", "end": "07:00"}

    cleared = pers_ep.personalization_preferences(PreferencesUpdate(quiet_hours=None), db=db, log=cast(Any, log))
    assert cleared.quiet_hours is None

    # Re-save and verify clearing via blank strings and empty dict end-to-end.
    assert pers_ep.personalization_preferences(valid, db=db, log=cast(Any, log)).quiet_hours == {
        "start": "22:30",
        "end": "07:00",
    }
    assert pers_ep.personalization_preferences(cleared_blank, db=db, log=cast(Any, log)).quiet_hours is None
    assert pers_ep.personalization_preferences(valid, db=db, log=cast(Any, log)).quiet_hours == {
        "start": "22:30",
        "end": "07:00",
    }
    assert (
        pers_ep.personalization_preferences(PreferencesUpdate(quiet_hours={}), db=db, log=cast(Any, log)).quiet_hours
        is None
    )


# --- #5172: Guardian_DB distinguishes UNIQUE conflicts (ValueError) from FK/CHECK IntegrityErrors ---


def test_guardian_db_only_maps_unique_integrity_errors_to_value_error(tmp_path: Path) -> None:
    db = GuardianDB(str(tmp_path / "guardian.db"))
    rel = db.create_relationship(guardian_user_id="g1", dependent_user_id="d1")
    assert rel.guardian_user_id == "g1"

    # Duplicate active relationship -> UNIQUE violation -> ValueError (mapped to 409).
    with pytest.raises(ValueError, match="Relationship already exists"):
        db.create_relationship(guardian_user_id="g1", dependent_user_id="d1")

    # Non-UNIQUE IntegrityError (e.g. CHECK/trigger abort) must NOT become ValueError 409.
    with db._wizard_connection() as conn:
        conn.execute(
            "CREATE TRIGGER trg_fail_guardian_rel BEFORE INSERT ON guardian_relationships "
            "WHEN NEW.guardian_user_id = 'trigger_fail' "
            "BEGIN SELECT RAISE(ABORT, 'custom constraint failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        db.create_relationship(
            guardian_user_id="trigger_fail",
            dependent_user_id="d2",
        )

    # Same for create_relationship_draft: FK failure on missing household_draft_id stays sqlite3.IntegrityError.
    with pytest.raises(sqlite3.IntegrityError):
        db.create_relationship_draft(
            household_draft_id="nonexistent-household-draft",
            guardian_member_draft_id="m1",
            dependent_member_draft_id="m2",
        )


# --- #5165: apkg_importer maps encrypted, unsupported-compression, LZMAError, EOF, non-UTF8 to APKGImportError ---


def test_apkg_importer_maps_archive_and_encoding_faults_to_apkg_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Non-UTF8 media manifest raises APKGImportError (400) instead of UnicodeDecodeError (500).
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("collection.anki2", b"not-a-real-sqlite")
        zf.writestr("media", b"\xff\xfe\xfa")
    with pytest.raises(APKGImportError, match="media manifest"):
        import_rows_from_apkg_bytes(buf.getvalue(), max_notes=10, max_field_length=1000)

    # 2. Encrypted / unsupported compression / LZMAError / EOFError during member read -> APKGImportError.
    good_buf = io.BytesIO()
    with zipfile.ZipFile(good_buf, "w") as zf:
        zf.writestr("collection.anki2", b"payload")
    raw_zip = good_buf.getvalue()

    for fault in (
        RuntimeError("File 'collection.anki2' is encrypted, password required"),
        NotImplementedError("compression type 99 (unsupported)"),
        lzma.LZMAError("corrupt lzma stream"),
        EOFError("unexpected EOF"),
        OSError("invalid bzip2 data stream"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(zipfile.ZipFile, "open", lambda _self, _info, _err=fault: (_ for _ in ()).throw(_err))
            with pytest.raises(APKGImportError, match="Invalid APKG archive"):
                import_rows_from_apkg_bytes(raw_zip, max_notes=10, max_field_length=1000)

    # 3. Referenced media member read errors map to APKGImportError, while local disk-write OSError propagates.
    media_buf = io.BytesIO()
    with zipfile.ZipFile(media_buf, "w") as zf:
        zf.writestr("0", b"fake-png-bytes")
    with zipfile.ZipFile(io.BytesIO(media_buf.getvalue()), "r") as zf:
        info = zf.getinfo("0")
        monkeypatch.setattr(
            zf,
            "open",
            lambda _info: (_ for _ in ()).throw(RuntimeError("File '0' is encrypted, password required")),
        )
        with pytest.raises(APKGImportError, match="Invalid APKG archive"):
            _import_referenced_media(
                [{"front": '<img src="pic.png">', "back": "", "notes": "", "extra": ""}],
                zf,
                {"pic.png": info},
                lambda *_a: "asset-1",
                1024,
            )

    with zipfile.ZipFile(io.BytesIO(media_buf.getvalue()), "r") as zf:
        info = zf.getinfo("0")
        with pytest.raises(OSError):
            _extract_zip_member_to_path(zf, info, "/nonexistent-dir-task-17909/out.bin")


# --- #5100: Audio Studio ready_export hashes normalized _settings instead of raw storage envelope ---


def test_audio_studio_ready_export_hashes_normalized_settings_and_detects_project_and_section_edits() -> None:
    def _make_snapshot(
        *,
        project_title: str = "Book",
        project_settings: dict[str, Any],
        sections_spec: list[tuple[str, str, dict[str, Any]]],
    ) -> tuple[Any, list[Any]]:
        project = SimpleNamespace(
            project_id="proj-1",
            workflow="audiobook",
            title=project_title,
            current_revision_id="rev-1",
            settings_json=json.dumps(project_settings),
        )
        rows = []
        for sid, body, sec_settings in sections_spec:
            rows.append(
                SimpleNamespace(
                    section=SimpleNamespace(
                        section_id=sid,
                        title=sid,
                        body_text=body,
                        speaker_id=None,
                        settings_json=json.dumps(sec_settings),
                    ),
                    head=SimpleNamespace(
                        audio_state_version=1,
                        edit_revision_id=f"edit-{sid}",
                        ready_artifact_id=f"art-{sid}",
                    ),
                    ready=SimpleNamespace(
                        artifact_type="generated_audio",
                        content_hash="a" * 64,
                        source_revision_id=f"edit-{sid}",
                        metadata_json="{}",
                    ),
                )
            )
        return project, rows

    def _review(snapshot: tuple[Any, list[Any]], omitted: list[str] | None = None) -> Any:
        fake_db = SimpleNamespace(get_audio_studio_ready_snapshot=lambda *_a, **_kw: snapshot)
        return ready_export.build_ready_export_review(cast(Any, fake_db), 1, omitted or [])

    # Envelope metadata differences (e.g. migration wrapper vs plain settings) produce identical review_id.
    snap_plain = _make_snapshot(
        project_settings={"speech": {"voice": "nova"}},
        sections_spec=[("s1", "hello", {"voice": "alloy"}), ("s2", "omitted", {"voice": "echo"})],
    )
    snap_migrated = _make_snapshot(
        project_settings={"schema_version": 2, "migrated_from": "legacy", "settings": {"speech": {"voice": "nova"}}},
        sections_spec=[
            ("s1", "hello", {"metadata": {"revision": 9}, "settings": {"voice": "alloy"}}),
            ("s2", "omitted", {"voice": "echo"}),
        ],
    )
    r_plain = _review(snap_plain, omitted=["s2"])
    r_migrated = _review(snap_migrated, omitted=["s2"])
    assert r_plain.review_id == r_migrated.review_id

    # Project-level edit (title or normalized speech setting) changes review_id.
    snap_edited_title = _make_snapshot(
        project_title="Book v2",
        project_settings={"speech": {"voice": "nova"}},
        sections_spec=[("s1", "hello", {"voice": "alloy"}), ("s2", "omitted", {"voice": "echo"})],
    )
    assert _review(snap_edited_title, omitted=["s2"]).review_id != r_plain.review_id

    # Adding a new included section changes review_id.
    snap_extra_sec = _make_snapshot(
        project_settings={"speech": {"voice": "nova"}},
        sections_spec=[
            ("s1", "hello", {"voice": "alloy"}),
            ("s2", "omitted", {"voice": "echo"}),
            ("s3", "new section", {"voice": "alloy"}),
        ],
    )
    assert _review(snap_extra_sec, omitted=["s2"]).review_id != r_plain.review_id


# --- #4976: auto_email legacy fallback & email_query_ops date_range/sort_by hardening ---


def test_media_email_delegation_and_query_ops_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(media_listing.settings, "EMAIL_MEDIA_SEARCH_DELEGATION_MODE", "auto_email")

    # Reversed default fields ["content", "title"] are accepted in operator mode.
    req_reversed = SearchRequest(media_types=["email"], fields=["content", "title"])
    assert media_listing._should_delegate_media_search_to_email(
        search_params=req_reversed, email_operator_enabled=True
    ) is True
    assert media_listing._email_media_filters(req_reversed) == {}

    # Implicit auto_email falls back to legacy instead of raising 422 when custom fields or boost_fields are used.
    req_boost = SearchRequest(media_types=["email"], boost_fields={"title": 2.0})
    assert media_listing._should_delegate_media_search_to_email(
        search_params=req_boost, email_operator_enabled=True
    ) is False

    req_custom_fields = SearchRequest(media_types=["email"], fields=["title"])
    assert media_listing._should_delegate_media_search_to_email(
        search_params=req_custom_fields, email_operator_enabled=True
    ) is False

    # email_query_ops._media_search_predicates handles None bounds, ISO-8601 strings, and rejects invalid inputs.
    fake_db = SimpleNamespace(backend_type=BackendType.SQLITE)
    clauses, params = _media_search_predicates(
        fake_db,
        "t1",
        False,
        {"start_date": None, "end_date": datetime(2026, 1, 2, tzinfo=timezone.utc)},
        None,
        None,
    )
    assert "m.ingestion_date <= ?" in clauses
    assert "m.ingestion_date >= ?" not in clauses
    assert "2026-01-02T00:00:00+00:00" in params

    iso_clauses, iso_params = _media_search_predicates(
        fake_db,
        "t1",
        False,
        {"start_date": "2026-01-01T00:00:00Z"},
        None,
        None,
    )
    assert "m.ingestion_date >= ?" in iso_clauses
    assert "2026-01-01T00:00:00Z" in iso_params

    with pytest.raises(ValueError, match="Unsupported date_range keys"):
        _media_search_predicates(fake_db, "t1", False, {"unknown": datetime.now(timezone.utc)}, None, None)

    with pytest.raises(ValueError, match="datetime or ISO-8601"):
        _media_search_predicates(fake_db, "t1", False, cast(Any, {"start_date": 12345}), None, None)

    with pytest.raises(ValueError, match="datetime or ISO-8601"):
        _media_search_predicates(fake_db, "t1", False, {"start_date": "not-a-date"}, None, None)

    # _media_search_order rejects unknown sort_by values instead of silently ignoring them.
    with pytest.raises(ValueError, match="Unsupported sort_by"):
        _media_search_order("bogus_sort", None, BackendType.SQLITE)
