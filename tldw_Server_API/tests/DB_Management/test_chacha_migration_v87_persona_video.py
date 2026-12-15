"""Verify a populated SQLite Persona catalog upgrades without losing lineage."""

import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


def test_v87_preserves_raster_lineage_and_admits_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The new renderer and role coexist with an active pre-upgrade raster revision."""
    path = tmp_path / "persona-video.sqlite"
    with monkeypatch.context() as old_version:
        old_version.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 86)
        db = CharactersRAGDB(path, "video-test")
        persona_id = db.create_persona_profile({"user_id": "owner", "name": "Video Persona"})
        raster = db.create_persona_visual_pack(persona_id=persona_id, user_id="owner", title="Raster")
        conn = db.get_connection()
        conn.execute("UPDATE persona_visual_packs SET status = 'active' WHERE id = ?", (raster["id"],))
        conn.execute(
            "INSERT INTO persona_visual_pack_reviews "
            "(id, pack_id, user_id, reviewer_user_id, fingerprint, pack_version, reviewed_at, created_at) "
            "VALUES ('review', ?, 'owner', 'owner', ?, 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
            (raster["id"], "a" * 64),
        )
        conn.commit()
        db.close_connection()
    db = CharactersRAGDB(path, "video-test")
    try:
        conn = db.get_connection()
        assert db._get_db_version(conn) >= 87
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            conn.execute("SELECT status FROM persona_visual_packs WHERE id = ?", (raster["id"],)).fetchone()[0]
            == "active"
        )
        assert (
            conn.execute("SELECT pack_id FROM persona_visual_pack_reviews WHERE id = 'review'").fetchone()[0]
            == raster["id"]
        )
        pack = db.create_persona_visual_pack(
            persona_id=persona_id,
            user_id="owner",
            title="Video",
            renderer_type="video_clips",
        )
        asset = db.create_persona_visual_asset(
            asset_id="clip",
            persona_id=persona_id,
            user_id="owner",
            pack_id=pack["id"],
            asset_role="video_clip",
            storage_key="clip.webm",
            mime_type="video/webm",
            original_filename=None,
            byte_size=10,
            checksum_sha256="b" * 64,
            width=64,
            height=64,
            duration_ms=500,
        )
        assert asset["asset_role"] == "video_clip"
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE persona_visual_assets SET asset_role = 'unknown' WHERE id = 'clip'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE persona_visual_packs SET status = 'active' WHERE id = ?", (pack["id"],))
    finally:
        db.close_connection()
