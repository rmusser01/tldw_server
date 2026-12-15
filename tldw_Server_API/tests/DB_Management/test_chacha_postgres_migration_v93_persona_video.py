"""Verify the real PostgreSQL Persona catalog upgrade preserves raster lineage."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore


@pytest.mark.integration
def test_v93_preserves_raster_rows_and_admits_video(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise both new CHECK constraints on an upgraded live PostgreSQL database."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    with monkeypatch.context() as old_version:
        old_version.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 92)
        db = CharactersRAGDB(":memory:", "video-postgres-test", backend=backend)
        persona_id = db.create_persona_profile({"user_id": "owner", "name": "Video Persona"})
        old_pack = db.create_persona_visual_pack(persona_id=persona_id, user_id="owner", title="Old")
    try:
        db._initialize_schema_postgres()
        with backend.transaction() as connection:
            assert db._get_schema_version_postgres(connection) >= 93
        raster = db.get_persona_visual_pack(pack_id=old_pack["id"], persona_id=persona_id, user_id="owner")
        assert raster is not None and raster["renderer_type"] == "sprite_frames"
        pack = db.create_persona_visual_pack(
            persona_id=persona_id,
            user_id="owner",
            title="Video",
            renderer_type="video_clips",
        )
        asset = db.create_persona_visual_asset(
            asset_id="video",
            persona_id=persona_id,
            user_id="owner",
            pack_id=pack["id"],
            asset_role="video_clip",
            storage_key="video.webm",
            mime_type="video/webm",
            original_filename=None,
            byte_size=10,
            checksum_sha256="b" * 64,
            width=64,
            height=64,
            duration_ms=500,
        )
        assert asset["asset_role"] == "video_clip"
    finally:
        db.close_connection()


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.owner_isolation
def test_v94_scopes_video_sources_and_replay_receipts_to_owner(pg_restricted_backend: DatabaseBackend) -> None:
    """Use the same scoped ChaCha identity as the video worker under forced RLS."""
    owner = CharactersRAGDB(":memory:", client_id="940001", owner_user_id="940001", backend=pg_restricted_backend)
    other = CharactersRAGDB(":memory:", client_id="940002", owner_user_id="940002", backend=pg_restricted_backend)
    try:
        persona = owner.create_persona_profile({"user_id": "940001", "name": "Video Persona"})
        store = PersonaVideoStore(owner)
        source = store.register_source(
            source_id="a" * 32,
            persona_id=persona,
            user_id="940001",
            checksum="b" * 64,
            byte_size=12,
            kind="video",
        )
        assert store.publish_once(
            source=source,
            intent="c" * 64,
            authority_uuid=source["id"],
            generation=1,
            retain_source=True,
            publish=lambda: {"pack_id": "reviewed-pack"},
        ) == {"pack_id": "reviewed-pack"}
        with owner.transaction() as conn:
            assert conn.execute("SELECT count(*) AS n FROM persona_visual_conversion_sources").fetchone()["n"] == 1
            assert conn.execute("SELECT count(*) AS n FROM persona_visual_conversion_publications").fetchone()["n"] == 1
        with other.transaction() as conn:
            assert conn.execute("SELECT count(*) AS n FROM persona_visual_conversion_sources").fetchone()["n"] == 0
            assert conn.execute("SELECT count(*) AS n FROM persona_visual_conversion_publications").fetchone()["n"] == 0
    finally:
        owner.close_connection()
        other.close_connection()
