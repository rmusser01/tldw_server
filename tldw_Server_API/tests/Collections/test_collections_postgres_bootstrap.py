"""Real PostgreSQL regressions for idempotent Collections schema setup."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Utils.app_services import AppServices


@pytest.fixture
def collections_backend(pg_database_config):
    """Use the repository's isolated PostgreSQL database, without schema seeds."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        yield backend
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


def test_reading_import_receipt_commits_with_tags_on_one_postgres_connection(collections_backend):
    """A rolled-back import leaves no rows; a committed reply can be replayed without replacing later tags."""
    from tldw_Server_API.app.core.Collections.reading_importers import parse_instapaper_export
    from tldw_Server_API.app.core.Collections.reading_service import ReadingImportService

    db = CollectionsDatabase.from_backend("1", collections_backend)
    importer = ReadingImportService(collections=db, normalize_url=lambda url, source: url)
    items = parse_instapaper_export(b"URL,Title,Tags\nhttps://example.com/a,Book,red\n")

    def apply(connection):
        result = importer.import_items(items=items, merge_tags=False, connection=connection)
        return {"imported": result.imported, "updated": result.updated}

    def interrupt(connection):
        apply(connection)
        raise OSError("simulated storage interruption")

    with pytest.raises(OSError, match="simulated storage"):
        db.apply_reading_import_once("job-a", interrupt)
    assert db.get_content_item_by_url(items[0].url) is None  # nosec B101
    assert db.apply_reading_import_once("job-a", apply) == {"imported": 1, "updated": 0}  # nosec B101
    row = db.get_content_item_by_url(items[0].url)
    assert row.tags == ["red"]  # nosec B101
    db.update_content_item(row.id, tags=["edited"])
    assert db.apply_reading_import_once("job-a", apply) == {"imported": 1, "updated": 0}  # nosec B101
    assert db.get_content_item(row.id).tags == ["edited"]  # nosec B101


def test_fresh_and_repeated_postgres_collections_schema_preserve_content(collections_backend):
    """Fresh and explicit repeated bootstrap must keep usable canonical tables."""
    db = CollectionsDatabase.from_backend("1", collections_backend)
    template = db.create_output_template(
        name="PostgreSQL bootstrap control",
        type_="summary",
        format_="markdown",
        body="Retain this template across schema initialization.",
        description="Fresh PostgreSQL fixture",
        is_default=False,
    )
    db.ensure_schema()
    rows, total = db.list_output_templates(
        q="PostgreSQL bootstrap control",
        limit=10,
        offset=0,
    )
    assert total == 1
    assert [(row.id, row.body) for row in rows] == [(template.id, template.body)]


def test_postgres_collections_backfills_a_missing_legacy_column(collections_backend):
    """Introspection must still repair an actually missing legacy column."""
    db = CollectionsDatabase.from_backend("1", collections_backend)
    collections_backend.execute("ALTER TABLE output_templates DROP COLUMN metadata_json")
    db.ensure_schema()
    assert "metadata_json" in db._table_columns("output_templates")


def test_postgres_collections_does_not_hide_column_inspection_failure(
    collections_backend,
    monkeypatch,
):
    """An unreadable schema is an error, not an empty column inventory."""
    db = CollectionsDatabase.from_backend("1", collections_backend)
    original = collections_backend.get_table_info

    def fail_output_inspection(table):
        if table == "outputs":
            raise DatabaseError("Cannot inspect output columns")
        return original(table)

    monkeypatch.setattr(collections_backend, "get_table_info", fail_output_inspection)
    with pytest.raises(DatabaseError, match="Cannot inspect output columns"):
        db.ensure_schema()


@pytest.fixture
def migrated_collections_serving(collections_backend, pg_restricted_backend, pg_database_config, monkeypatch):
    """A real owner deployment plus a distinct DML-only serving role."""
    from psycopg import sql

    monkeypatch.setattr(CollectionsDatabase, "_bootstrapped_backend_targets", set())
    role = sql.Identifier(pg_restricted_backend.config.pg_user)
    with collections_backend.transaction() as conn:
        conn.execute(sql.SQL("ALTER SCHEMA public OWNER TO {}").format(sql.Identifier(pg_database_config.pg_user)))
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM {}").format(role))
        conn.execute(
            sql.SQL("REVOKE CREATE ON DATABASE {} FROM {}").format(sql.Identifier(pg_database_config.pg_database), role)
        )
    owner = CollectionsDatabase.from_backend("1", collections_backend)
    retained = owner.create_output_template(
        name="X01 retained Collections schema control",
        type_="summary",
        format_="markdown",
        body="Retain this real owner-provisioned content.",
        description="Historical serving boundary",
        is_default=False,
    )
    with collections_backend.transaction() as conn:
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        conn.execute(sql.SQL("GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA public TO {}").format(role))
        conn.execute(sql.SQL("GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(role))
    flags = pg_restricted_backend.execute(
        "SELECT rolsuper,rolbypassrls,rolcreatedb,rolcreaterole, "
        "has_schema_privilege(current_user,'public','CREATE') AS can_create, "
        "EXISTS(SELECT 1 FROM pg_class WHERE relnamespace='public'::regnamespace "
        "AND pg_has_role(current_user,relowner,'USAGE')) AS owns_table "
        "FROM pg_roles WHERE rolname=current_user"
    ).first
    assert flags and not any(flags.values())  # nosec B101 -- actual ordinary nonowner, never the migration role.
    return collections_backend, pg_restricted_backend, retained


def test_nonowner_collections_preserves_migrated_content_and_user_boundaries(migrated_collections_serving):
    """An already migrated serving role must read/write without replaying owner DDL."""
    collections_backend, pg_restricted_backend, retained = migrated_collections_serving
    queries = (
        "SELECT table_name,column_name,data_type,column_default FROM information_schema.columns "
        "WHERE table_schema='public' ORDER BY table_name,ordinal_position",
        "SELECT tablename,indexname,indexdef FROM pg_indexes WHERE schemaname='public' ORDER BY tablename,indexname",
    )
    before = [collections_backend.execute(query).rows for query in queries]
    # A fresh serving process has no owner's in-memory bootstrap receipt.
    CollectionsDatabase._bootstrapped_backend_targets.clear()
    try:
        serving = CollectionsDatabase.from_backend("1", pg_restricted_backend)
    except DatabaseError as error:
        raise AssertionError(
            {
                "phase": "ordinary-constructor",
                "error": type(error).__name__,
                "cause": type(error.__cause__).__name__,
            }
        ) from None
    rows, count = serving.list_output_templates(q="X01 retained Collections schema control", limit=10, offset=0)
    assert count == 1 and [(row.id, row.body) for row in rows] == [(retained.id, retained.body)]  # nosec B101 -- retain real owner data.
    new = serving.create_output_template(
        name="X01 new Collections schema control",
        type_="summary",
        format_="markdown",
        body="New content through the ordinary serving role.",
        description=None,
        is_default=False,
    )
    other = CollectionsDatabase.from_backend("2", pg_restricted_backend)
    foreign, count = other.list_output_templates(q="X01 retained Collections schema control", limit=10, offset=0)
    assert count == 0 and foreign == []  # nosec B101 -- actual foreign-user filtering after migration.
    rows, count = serving.list_output_templates(q="X01 new Collections schema control", limit=10, offset=0)
    assert count == 1 and rows[0].id == new.id  # nosec B101 -- ordinary write/read remains usable.
    assert [collections_backend.execute(query).rows for query in queries] == before  # nosec B101 -- serving path never changes owner schema.


def _collections_schema_metadata(backend):
    """Keep fixed public schema metadata in memory while exercising refusal."""
    queries = (
        "SELECT table_name,column_name,data_type,is_nullable,column_default FROM information_schema.columns "
        "WHERE table_schema='public' ORDER BY table_name,ordinal_position",
        "SELECT tablename,indexname,indexdef FROM pg_indexes WHERE schemaname='public' ORDER BY tablename,indexname",
        "SELECT conrelid,conname,pg_get_constraintdef(oid) AS definition FROM pg_constraint "
        "WHERE connamespace='public'::regnamespace ORDER BY conrelid,conname",
    )
    return [backend.execute(query).rows for query in queries]


def test_nonowner_collections_explicit_ensure_never_replays_ddl(migrated_collections_serving):
    """Explicit schema callers retain the same ordinary-role boundary as constructors."""
    owner, serving_backend, _retained = migrated_collections_serving
    before = _collections_schema_metadata(owner)
    db = CollectionsDatabase.from_backend("1", serving_backend)
    db.ensure_schema()
    assert _collections_schema_metadata(owner) == before  # nosec B101 -- direct runtime ensure leaves owner schema intact.


def test_section_audio_head_migration_applies_with_pilot_disabled(
    migrated_collections_serving, monkeypatch,
):
    """Upgrade an existing catalog before reopening it with a DML-only role."""
    from psycopg import errors, sql

    owner, serving, _ = migrated_collections_serving
    monkeypatch.delenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED", raising=False)
    owner.execute("DROP TABLE IF EXISTS audio_studio_section_audio")
    CollectionsDatabase._bootstrapped_backend_targets.clear()
    db = CollectionsDatabase.from_backend("1", owner)
    project = db.create_audio_studio_project(
        project_id="existing_project", title="Existing project", workflow="narration",
        revision_id="r1", mutation_kind="project.create", resource_kind="project",
        resource_id="existing_project", content_hash="project_hash", payload_json="{}",
    )
    db.upsert_audio_studio_section(
        project_row_id=project.id, section_id="chapter", base_revision_id="r1", revision_id="r2",
        workflow="narration", title="Chapter", body_text="Text", speaker_id=None, order_index=0,
        settings_json="{}", content_hash="chapter_hash", payload_json="{}",
    )
    with owner.transaction() as conn:
        conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON audio_studio_section_audio TO {}")
                     .format(sql.Identifier(serving.config.pg_user)))
    with scoped_context(user_id=1):
        live = CollectionsDatabase.from_backend("1", serving)
        snapshot = live.get_audio_studio_section_audio_snapshot(project.id, "chapter")
        assert snapshot.project.current_revision_id == "r2"  # nosec B101
        assert snapshot.head.audio_state_version == 0  # nosec B101
        with serving.transaction() as conn:
            conn.execute(
                "INSERT INTO audio_studio_section_audio (project_row_id, section_id, user_id) "
                "VALUES (%s, %s, %s)", (project.id, "chapter", "1"),
            )
        with pytest.raises(errors.InsufficientPrivilege), serving.transaction() as conn:
            conn.execute(
                "INSERT INTO audio_studio_section_audio (project_row_id, section_id, user_id) "
                "VALUES (%s, %s, %s)", (project.id, "chapter", "2"),
            )
    with scoped_context(user_id=2), serving.transaction() as conn:
        assert conn.execute("SELECT * FROM audio_studio_section_audio").fetchall() == []  # nosec B101


def test_ready_export_publication_replays_under_restricted_postgres_role(
    migrated_collections_serving, tmp_path, monkeypatch,
):
    """Check the review snapshot and output receipt under the shared Collections owner policies."""
    from datetime import UTC, datetime, timedelta
    from hashlib import sha256
    from uuid import uuid4

    from tldw_Server_API.app.core.Audio_Studio.ready_export import build_ready_export_review
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    _, serving, _ = migrated_collections_serving
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED", raising=False)
    with scoped_context(user_id=1):
        db = CollectionsDatabase.from_backend(1, serving)
        project = db.create_audio_studio_project(
            project_id="ready-project", title="Ready project", workflow="narration",
            revision_id="initial", mutation_kind="project.create", resource_kind="project",
            resource_id="ready-project", content_hash="initial_hash", payload_json="{}",
        )
        section = db.upsert_audio_studio_section(
            project_row_id=project.id, section_id="chapter", base_revision_id="initial", revision_id="script",
            workflow="narration", title="Chapter", body_text="Text", speaker_id=None, order_index=0,
            settings_json="{}", content_hash="chapter_hash", payload_json="{}",
        )
        generated_hash = sha256(b"generated WAV").hexdigest()
        db.create_audio_studio_artifact(
            project_row_id=project.id, artifact_id="generated-take", artifact_type="generated_audio",
            provider="tts", output_id=None, storage_path="generated.wav", mime_type="audio/wav",
            size_bytes=192, source_resource_kind="section", source_resource_id=section.section_id,
            source_revision_id="script", content_hash=generated_hash, metadata_json="{}",
        )
        db.change_audio_studio_section_ready(
            project_row_id=project.id, section_id=section.section_id, artifact_id="generated-take",
            expected_version=0, request_key="ready-key", request_hash="ready-fingerprint", allow_new_project=True,
        )
        review = build_ready_export_review(db, project.id, [])
        assert review.can_queue and review.sections[0].content_hash == generated_hash  # nosec B101

        now = datetime.now(UTC)
        attempt = db.begin_audio_studio_ready_export_attempt(
            project_row_id=project.id, attempt_id=uuid4().hex, user_uuid=str(uuid4()), job_uuid=str(uuid4()),
            expires_at=(now + timedelta(hours=1)).isoformat(),
        )
        audio = b"assembled WAV"
        storage = DatabasePaths.resolve_audio_studio_section_audio_dir(1)
        storage.mkdir(parents=True)
        (storage / f"{attempt.attempt_id}.wav").write_bytes(audio)
        artifact = db.publish_audio_studio_ready_export(
            attempt=attempt, target_revision_id=review.project_revision_id, review_id=review.review_id,
            size_bytes=len(audio), content_hash=sha256(audio).hexdigest(), metadata_json="{}",
        )
        assert db.get_audio_studio_ready_export_result(  # nosec B101
            project_row_id=project.id, job_uuid=attempt.job_uuid, review_id=review.review_id,
        ) == artifact
        [published] = db.list_expired_audio_studio_ready_export_attempts(now.isoformat())
        assert published.state == "published"  # nosec B101
        db.settle_audio_studio_ready_export_attempt(published)
        assert db.list_expired_audio_studio_ready_export_attempts(now.isoformat()) == []  # nosec B101

    with scoped_context(user_id=2), serving.transaction() as conn:
        assert conn.execute("SELECT job_uuid FROM audio_studio_ready_export_attempts").fetchall() == []  # nosec B101


def test_postgres_section_save_and_archive_serialize_with_receipt_replay(
    migrated_collections_serving, tmp_path, monkeypatch,
):
    """Check competing HTTP-domain writes through a real shared Collections catalog."""
    import hashlib
    import json
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime, timedelta
    from threading import Barrier
    from uuid import uuid4

    from tldw_Server_API.app.api.v1.schemas.audio_studio_schemas import (
        AudioStudioArtifactResponse,
        PublishSectionMix,
        SaveSectionEdit,
    )
    from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import SectionAudioScope
    from tldw_Server_API.app.core.Audio_Studio.section_edit_service import publish_section_mix, save_section_edit
    from tldw_Server_API.app.core.Audio_Studio.section_wav import inspect_section_wav
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    _, serving, _ = migrated_collections_serving
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    with scoped_context(user_id=1):
        db = CollectionsDatabase.from_backend("1", serving)
        project = db.create_audio_studio_project(
            project_id="racing-project", title="Racing project", workflow="narration",
            revision_id="original-project", mutation_kind="project.create", resource_kind="project",
            resource_id="racing-project", content_hash="project_hash", payload_json="{}",
        )
        section = db.upsert_audio_studio_section(
            project_row_id=project.id, section_id="chapter", base_revision_id="original-project", revision_id="script-revision",
            workflow="narration", title="Chapter", body_text="Text", speaker_id=None, order_index=0,
            settings_json="{}", content_hash="chapter_hash", payload_json="{}",
        )
        scope = SectionAudioScope(db, project.id, section.section_id)
        root = DatabasePaths.resolve_audio_studio_section_audio_dir(1)
        root.mkdir(parents=True)

        def stage_wav(channels: int) -> str:
            from wave import open as open_wave

            stage_id = uuid4().hex
            path = root / f"{stage_id}.wav"
            with open_wave(str(path), "wb") as writer:
                writer.setparams((channels, 2, 48_000, 48, "NONE", "not compressed"))
                writer.writeframes(b"\x01\x00" * 48 * channels)
            info = inspect_section_wav(path)
            now = datetime.now(UTC)
            stage = db.begin_audio_studio_section_stage(
                project_row_id=project.id, section_id=section.section_id, stage_id=stage_id,
                user_uuid=str(uuid4()), request_key=f"stage-{stage_id}", byte_length=info.byte_length,
                sha256=info.sha256, derived_from_json=None, expires_at=(now + timedelta(days=1)).isoformat(),
                now=now.isoformat(), owner_budget=256 * 1024 * 1024,
            )
            stage = db.advance_audio_studio_section_stage(stage, "reserved")
            db.advance_audio_studio_section_stage(stage, "uploaded", wav_info_json=info.model_dump_json())
            return stage_id

        source_id = stage_wav(1)
        mix_id = stage_wav(2)
        save = SaveSectionEdit.model_validate({
            "request_key": "same-key-section-save", "expected_audio_state_version": 0,
            "manifest": {"tracks": [{"track_id": "voice", "label": "Voice"}], "clips": [{
                "clip_id": "body", "track_id": "voice", "source": {"stage_id": source_id},
                "source_in_frame": 0, "source_out_frame": 48, "start_frame": 0,
            }]},
        })

        def wav_info(artifact):
            return inspect_section_wav(root / artifact.storage_path)

        def artifact_reply(artifact):
            return AudioStudioArtifactResponse(
                artifact_id=artifact.artifact_id, artifact_type=artifact.artifact_type,
                source_revision_id=artifact.source_revision_id, size_bytes=artifact.size_bytes,
                created_at=artifact.created_at, metadata=json.loads(artifact.metadata_json),
            )

        def race(left, right):
            barrier = Barrier(2, timeout=10)

            def run(call):
                with scoped_context(user_id=1):
                    barrier.wait()
                    return call()

            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(run, left)
                second = pool.submit(run, right)
                return first.result(timeout=20), second.result(timeout=20)

        first, second = race(lambda: save_section_edit(scope, save, wav_info), lambda: save_section_edit(scope, save, wav_info))
        assert first == second and first.audio_state_version == 1  # nosec B101
        assert db.get_audio_studio_project(project.id).current_revision_id == section.current_revision_id  # nosec B101
        mix = PublishSectionMix(edit_id=first.edit_id, stage_id=mix_id, request_key="archived-mix-publish")

        def publish():
            try:
                return publish_section_mix(scope, mix, artifact_reply)
            except KeyError:
                return None

        def archive():
            return db.archive_audio_studio_project(
                project_row_id=project.id, base_revision_id=section.current_revision_id,
                revision_id="archive-revision", content_hash=hashlib.sha256(b"{}").hexdigest(), payload_json="{}",
            )

        published, archived = race(publish, archive)
        assert archived.archived_at is not None  # nosec B101
        assert save_section_edit(scope, save, wav_info) == first  # nosec B101
        assert publish() == published  # nosec B101
        artifacts = db.list_audio_studio_artifacts(project_row_id=project.id)
        assert sum(row.artifact_type == "section_audio_mix" for row in artifacts) == int(published is not None)  # nosec B101
        assert db.get_audio_studio_section_audio_snapshot(project.id, section.section_id).head.audio_state_version == 1  # nosec B101


def test_postgres_archive_ticket_resolves_generated_pin_without_request_auth(
    migrated_collections_serving, tmp_path, monkeypatch,
):
    """A redeemed token supplies the RLS owner of a saved generated take."""
    from datetime import timedelta
    from hashlib import sha256
    from wave import open as open_wave

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.audio import audio_studio
    from tldw_Server_API.app.api.v1.schemas.audio_studio_schemas import SaveSectionEdit
    from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import SectionAudioScope
    from tldw_Server_API.app.core.Audio_Studio.section_edit_service import save_section_edit
    from tldw_Server_API.app.core.Audio_Studio.section_wav import inspect_section_wav
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    _, serving, _ = migrated_collections_serving
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    owner = CollectionsDatabase.from_backend("1", serving)
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: owner))
    path = DatabasePaths.get_user_outputs_dir(1) / "take.wav"
    with open_wave(str(path), "wb") as writer:
        writer.setparams((1, 2, 48_000, 48, "NONE", "not compressed"))
        writer.writeframes(b"\x01\x00" * 48)
    wav_info = inspect_section_wav(path)

    with scoped_context(user_id=1):
        project = owner.create_audio_studio_project(
            project_id="archive-ticket", title="Archive ticket", workflow="narration",
            revision_id="ticket-project", mutation_kind="project.create", resource_kind="project",
            resource_id="archive-ticket", content_hash="ticket_hash", payload_json="{}",
        )
        section = owner.upsert_audio_studio_section(
            project_row_id=project.id, section_id="chapter", base_revision_id="ticket-project", revision_id="ticket-script",
            workflow="narration", title="Chapter", body_text="Text", speaker_id=None, order_index=0,
            settings_json="{}", content_hash="script_hash", payload_json="{}",
        )
        artifact = owner.create_audio_studio_artifact(
            project_row_id=project.id, artifact_id="take", artifact_type="generated_audio", provider="tts", output_id=None,
            storage_path=str(path), mime_type="audio/wav", size_bytes=wav_info.byte_length,
            source_resource_kind="section", source_resource_id=section.section_id,
            source_revision_id=section.current_revision_id, content_hash=wav_info.sha256, metadata_json="{}",
        )
        save_section_edit(SectionAudioScope(owner, project.id, section.section_id), SaveSectionEdit.model_validate({
            "request_key": "persist-generated-take", "expected_audio_state_version": 0,
            "manifest": {"tracks": [{"track_id": "voice", "label": "Voice"}], "clips": [{
                "clip_id": "body", "track_id": "voice", "source": {"artifact_id": artifact.artifact_id},
                "source_in_frame": 0, "source_out_frame": 48, "start_frame": 0,
            }]},
        }), lambda _artifact: wav_info)
        owner.archive_audio_studio_project(
            project_row_id=project.id, base_revision_id=section.current_revision_id, revision_id="ticket-archived",
            content_hash=sha256(b"{}").hexdigest(), payload_json="{}",
        )

    ticket_store = audio_studio.get_audio_studio_media_ticket_store()
    app = FastAPI()
    app.include_router(audio_studio.router, prefix="/api/v1")
    app.dependency_overrides[audio_studio.get_audio_studio_media_ticket_store] = lambda: ticket_store
    token, _ = ticket_store.create_ticket(
        user_id=1, project_id=project.project_id, artifact_id=artifact.artifact_id, purpose="playback",
        expires_at=audio_studio.utc_now() + timedelta(minutes=1), created_by_auth_mode="single_user",
    )
    with scoped_context(user_id=None), TestClient(app) as client:
        response = client.get(f"/api/v1/audio-studio/media-tickets/{token}")
    assert response.status_code == 200 and response.content == path.read_bytes()  # nosec B101

def test_nonowner_removes_render_atomically_after_owner_migration(migrated_collections_serving):
    """Ordinary DML roles record only the deleting owner's immutable publication and filename token."""
    owner, serving_backend, _ = migrated_collections_serving
    db = CollectionsDatabase.from_backend("1", serving_backend)
    other = CollectionsDatabase.from_backend("2", serving_backend)
    key = "presentation-render:job-uuid:deck-uuid:1:webm"
    token = "a" * 32
    artifact = db.create_output_artifact(
        type_="presentation_render", title="Private title", format_="webm", job_id=7,
        storage_path=f"deck-uuid-v1-{token}.webm", idempotency_key=key, metadata_json='{"caption":"private"}',
    )
    from psycopg import errors

    with scoped_context(user_id=1):
        assert db.delete_output_artifact(artifact.id, hard=True)
        assert db.get_removed_presentation_render_token(key) == token
        assert serving_backend.execute("SELECT user_id FROM removed_presentation_renders").rows == [{"user_id": "1"}]
    with scoped_context(user_id=2):
        assert other.get_removed_presentation_render_token(key) is None
        assert not serving_backend.execute("SELECT * FROM removed_presentation_renders").rows
        with pytest.raises(errors.InsufficientPrivilege), serving_backend.transaction() as conn:
            conn.execute("INSERT INTO removed_presentation_renders VALUES ('1', 'different', '')")
    with scoped_context(user_id=None):
        assert not serving_backend.execute("SELECT * FROM removed_presentation_renders").rows
    assert owner.execute("SELECT * FROM removed_presentation_renders").rows == [
        {"user_id": "1", "render_key": key, "file_token": token}
    ]


@pytest.mark.parametrize(
    "drift",
    [
        ("DROP TABLE public.audio_studio_idempotency_keys",),
        ("ALTER TABLE public.outputs DISABLE TRIGGER record_removed_presentation_render",),
        ("ALTER TABLE public.removed_presentation_renders NO FORCE ROW LEVEL SECURITY",),
        ("CREATE POLICY unexpected ON public.removed_presentation_renders USING (true)",),
        ("ALTER TABLE public.user_notifications DROP COLUMN delivery_status",),
        ("ALTER TABLE public.audiobook_projects DROP COLUMN project_id",),
        ("ALTER TABLE public.audiobook_projects DROP COLUMN project_id_checked_at",),
        ("DROP INDEX public.ux_collection_tags_user_name_identity",),
        ("DROP INDEX public.ux_outputs_user_idempotency_active",),
        (
            "DROP INDEX public.ux_outputs_user_idempotency_active",
            "CREATE UNIQUE INDEX ux_outputs_user_idempotency_active ON public.outputs(user_id,idempotency_key) "
            "WHERE idempotency_key IS NOT NULL",
        ),
        (
            "DROP INDEX public.ux_outputs_user_idempotency_active",
            "CREATE UNIQUE INDEX ux_outputs_user_idempotency_active ON public.outputs(user_id,idempotency_key) "
            "WHERE (idempotency_key IS NOT NULL AND deleted) = FALSE",
        ),
        (
            "DROP INDEX public.ux_output_templates_user_name",
            "ALTER TABLE public.output_templates ADD CONSTRAINT ux_output_templates_user_name "
            "UNIQUE(user_id,name) DEFERRABLE INITIALLY IMMEDIATE",
        ),
        (
            "ALTER TABLE public.audio_studio_idempotency_keys DROP CONSTRAINT audio_studio_idempotency_keys_pkey",
            "ALTER TABLE public.audio_studio_idempotency_keys ADD PRIMARY KEY(namespace,key)",
        ),
        ("CREATE UNIQUE INDEX ux_outputs_user_idempotency ON public.outputs(user_id,idempotency_key)",),
    ],
    ids=[
        "late-table",
        "disabled-render-removal-trigger",
        "unforced-render-removals",
        "unexpected-render-policy",
        "backfill-column",
        "project-column",
        "project-repair-revision",
        "tag-identity-index",
        "unique-index",
        "predicate",
        "predicate-grouping",
        "deferrable",
        "composite-key",
        "obsolete-index",
    ],
)
def test_nonowner_collections_refuses_schema_drift_despite_owner_cache(migrated_collections_serving, drift):
    """An owner receipt cannot admit another role to an incomplete runtime schema."""
    owner, serving_backend, _retained = migrated_collections_serving
    for statement in drift:
        owner.execute(statement)
    before = _collections_schema_metadata(owner)
    with pytest.raises(DatabaseError):
        CollectionsDatabase.from_backend("1", serving_backend)
    assert _collections_schema_metadata(owner) == before  # nosec B101 -- readiness refusal performs no owner repair.


def test_collections_same_database_role_refresh_checks_runtime_schema(migrated_collections_serving, monkeypatch):
    """A changed serving role on one DB must pass readiness before any public operation."""
    owner, serving_backend, _retained = migrated_collections_serving
    adapter = CollectionsDatabase.from_backend("1", owner)
    owner.execute("ALTER TABLE public.user_notifications DROP COLUMN delivery_status")
    before = _collections_schema_metadata(owner)
    adapter._uses_shared_content_backend = True
    monkeypatch.setattr(adapter, "_resolve_backend", lambda: (serving_backend, True))
    with pytest.raises(DatabaseError):
        adapter.list_output_templates(q="X01", limit=10, offset=0)
    assert _collections_schema_metadata(owner) == before  # nosec B101 -- role refresh cannot bypass or repair schema admission.


def test_nonowner_collections_reconciles_templates_and_projects_per_user(migrated_collections_serving, monkeypatch):
    """Schema caching must not skip existing tenant-specific DML for the next user."""
    import json
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management import Collections_DB as module
    from tldw_Server_API.app.core.Watchlists import template_store

    owner, serving_backend, _retained = migrated_collections_serving
    first = CollectionsDatabase.from_backend("1", owner)
    second = CollectionsDatabase.from_backend("2", owner)
    old = []
    for user, db in (("1", first), ("2", second)):
        old.append(
            db.create_audiobook_project(
                project_id=None,
                title="Retained audiobook " + user,
                source_ref=None,
                status="draft",
                settings_json=json.dumps({"project_id": "x01-project-" + user}),
            )
        )
    record = SimpleNamespace(
        name="X01 catalog seed",
        format="markdown",
        content="Per-user template.",
        description="Actual tenant reconciliation",
        updated_at=1700000000.0,
    )
    monkeypatch.setitem(module.settings, "WATCHLISTS_SEED_OUTPUT_TEMPLATES", True)
    monkeypatch.setattr(template_store, "list_templates", lambda: [record])
    monkeypatch.setattr(template_store, "load_template", lambda name: record)
    foreign_settings = first.get_audiobook_project(old[0].id).settings_json
    parsed_foreign = []
    original_loads = module.json.loads

    def observe_json(value, *args, **kwargs):
        if value == foreign_settings:
            parsed_foreign.append(True)
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(module.json, "loads", observe_json)
    bob = CollectionsDatabase.from_backend("2", serving_backend)
    assert not parsed_foreign  # nosec B101 -- tenant reconciliation must not inspect a foreign user's settings.
    rows, count = bob.list_output_templates(q=record.name, limit=10, offset=0)
    assert count == 1 and rows[0].body == record.content  # nosec B101 -- normal seed DML must run for each actual user.
    assert bob.get_audiobook_project(old[1].id).project_id == "x01-project-2"  # nosec B101 -- retained user2 project backfill.
    assert first.get_audiobook_project(old[0].id).project_id is None  # nosec B101 -- another user's pending reconciliation stays untouched.
    alice = CollectionsDatabase.from_backend("1", serving_backend)
    rows, count = alice.list_output_templates(q=record.name, limit=10, offset=0)
    assert count == 1 and rows[0].user_id == "1"  # nosec B101 -- second tenant also receives its own template.
    assert alice.get_audiobook_project(old[0].id).project_id == "x01-project-1"  # nosec B101 -- per-user backfill survives schema separation.
    assert bob.get_audiobook_project(old[1].id).project_id == "x01-project-2"  # nosec B101 -- later reconciliation preserves the other user.


def test_pre_plan_postgres_migrates_before_serving_role_reuses_bindings(migrated_collections_serving):
    from psycopg import sql

    owner_backend, server_backend, retained = migrated_collections_serving
    owner = CollectionsDatabase.from_backend("1", owner_backend)
    old = owner.create_media_collection(name="Original", kind="conference")
    for statement in ("DROP TABLE quick_ingest_plan_attempts", "DROP TABLE quick_ingest_plan_sources",
                      "DROP TABLE quick_ingest_plans"):
        owner_backend.execute(statement)
    CollectionsDatabase._bootstrapped_backend_targets.clear()
    with pytest.raises(DatabaseError):
        CollectionsDatabase.from_backend("1", server_backend)
    owner.ensure_schema()
    with owner_backend.transaction() as conn:
        conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}").format(
            sql.Identifier(server_backend.config.pg_user)))
    serving = CollectionsDatabase.from_backend("1", server_backend)
    assert serving.get_media_collection(old.id).name == "Original"
    args = ("draft", {"name": "Original", "kind": "conference"}, [("one", {"source_url": "url"})])
    with scoped_context(user_id=1):
        collection, rows = serving.put_quick_ingest_plan(*args)
        assert collection != old.id and serving.put_quick_ingest_plan(*args)[1]["one"].id == rows["one"].id
        assert serving.claim_quick_ingest_source("draft", "one")[0]
    assert serving.list_output_templates(q=retained.name, limit=1, offset=0)[1] == 1


@pytest.mark.parametrize("table", ["quick_ingest_plans", "quick_ingest_plan_sources", "quick_ingest_plan_attempts"])
def test_plan_ledger_isolates_serving_role_reads_and_writes(migrated_collections_serving, table):
    """Even an unfiltered statement sees only the authenticated owner's ledger rows."""
    from psycopg import errors, sql

    _, backend, _ = migrated_collections_serving
    select_owners = sql.SQL("SELECT user_id FROM {}").format(sql.Identifier(table))
    change_owner = sql.SQL("UPDATE {} SET user_id=%s WHERE user_id=%s").format(sql.Identifier(table))
    for user_id in (1, 2):
        with scoped_context(user_id=user_id):
            db = CollectionsDatabase.from_backend(user_id, backend)
            db.put_quick_ingest_plan("shared-key", {"name": "Shared", "kind": "conference"}, [("source", {"source_url": "url"})])
    for user_id in (1, 2):
        with scoped_context(user_id=user_id):
            with backend.transaction() as conn:
                assert [row["user_id"] for row in conn.execute(select_owners)] == [str(user_id)]
            with pytest.raises(errors.InsufficientPrivilege), backend.transaction() as conn:
                conn.execute(change_owner, ("99", str(user_id)))
    with scoped_context(user_id=None), backend.transaction() as conn:
        assert conn.execute(select_owners).fetchall() == []


def test_watchlist_versions_follow_the_authenticated_serving_owner(migrated_collections_serving):
    from psycopg import errors

    _, backend, _ = migrated_collections_serving
    for owner in (1, 2):
        with scoped_context(user_id=owner):
            db = CollectionsDatabase.from_backend(owner, backend)
            assert db.allocate_watchlist_output_version(9) == 1
            assert backend.execute("SELECT user_id FROM watchlist_output_versions").rows == [{"user_id": str(owner)}]
    with scoped_context(user_id=1), pytest.raises(errors.InsufficientPrivilege), backend.transaction() as conn:
        conn.execute("INSERT INTO watchlist_output_versions VALUES ('2', 99, 1)")


@pytest.mark.parametrize("drift", ["grant", "trigger", "policy"])
def test_watchlist_allocator_requires_migrated_serving_catalog(migrated_collections_serving, drift):
    from psycopg import sql

    owner, serving, _ = migrated_collections_serving
    with owner.transaction() as conn:
        if drift == "grant":
            conn.execute(sql.SQL("REVOKE UPDATE ON public.watchlist_output_versions FROM {}").format(sql.Identifier(serving.config.pg_user)))
        elif drift == "trigger":
            conn.execute("ALTER TABLE public.outputs DISABLE TRIGGER record_watchlist_output_version")
        else:
            conn.execute("ALTER TABLE public.watchlist_output_versions NO FORCE ROW LEVEL SECURITY")
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, serving)


def test_plan_policy_upgrade_preserves_preexisting_bindings(migrated_collections_serving):
    """Migrate populated ledgers in place and refuse a DML-only startup before that migration."""
    from psycopg import sql

    owner, backend, _ = migrated_collections_serving
    args = ("draft", {"name": "Original", "kind": "conference"}, [("source", {"source_url": "url"})])
    with scoped_context(user_id=1):
        serving = CollectionsDatabase.from_backend(1, backend)
        collection, rows = serving.put_quick_ingest_plan(*args)
    with owner.transaction() as conn:
        for table in ("quick_ingest_plans", "quick_ingest_plan_sources", "quick_ingest_plan_attempts"):
            conn.execute(sql.SQL("ALTER TABLE {} DISABLE ROW LEVEL SECURITY").format(sql.Identifier(table)))
            conn.execute(sql.SQL("DROP POLICY IF EXISTS quick_ingest_owner ON {}").format(sql.Identifier(table)))
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, backend)
    CollectionsDatabase.from_backend(1, owner).ensure_schema()
    with scoped_context(user_id=1):
        serving = CollectionsDatabase.from_backend(1, backend)
        recovered, same = serving.put_quick_ingest_plan(*args)
        assert (recovered, same["source"].id, same["source"].idempotency_key) == (
            collection, rows["source"].id, rows["source"].idempotency_key,
        )


@pytest.mark.parametrize("ddl", [
    "ALTER TABLE quick_ingest_plan_sources NO FORCE ROW LEVEL SECURITY",
    "ALTER POLICY quick_ingest_owner ON quick_ingest_plan_attempts WITH CHECK (true)",
    "ALTER POLICY quick_ingest_owner ON quick_ingest_plan_sources USING (true)",
    "CREATE POLICY unscoped_read ON quick_ingest_plans FOR SELECT USING (true)",
])
def test_serving_role_requires_enforced_owner_plan_policies(migrated_collections_serving, ddl):
    owner, backend, _ = migrated_collections_serving
    owner.execute(ddl)
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, backend)


def test_owner_migration_refuses_an_unexpected_permissive_plan_policy(pg_restricted_backend):
    """A single migration-and-serving role needs the same check as a split-role deployment."""
    owner = CollectionsDatabase.from_backend(1, pg_restricted_backend)
    with scoped_context(user_id=1):
        owner.put_quick_ingest_plan("draft", {"name": "Owned", "kind": "conference"}, [("source", {"source_url": "url"})])
    with scoped_context(user_id=2):
        assert pg_restricted_backend.execute("SELECT user_id FROM quick_ingest_plans").rows == []
    pg_restricted_backend.execute("CREATE POLICY custom_read ON quick_ingest_plans FOR SELECT USING (true)")
    with pytest.raises(DatabaseError, match="owner migration"):
        owner.ensure_schema()


def _reserve_file_export(backend, user_id):
    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs

    with scoped_context(user_id=user_id):
        db = CollectionsDatabase.from_backend(user_id, backend)
        return FileExportHandoffs(db).reserve(
            {"file_type": "markdown_table", "title": "Owner export", "structured_json": "{}", "validation_json": "{}"},
            request_key="same-request", request_digest="digest", settings={"format": "md"},
        )


def test_file_export_ledger_owner_scopes_and_discovery_grant(migrated_collections_serving):
    """Only the explicitly granted service gets the pending-owner projection; DML stays tenant scoped."""
    from psycopg import errors, sql

    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs

    migration, serving, _ = migrated_collections_serving
    intents = [_reserve_file_export(serving, user) for user in (1, 2)]
    owners = "SELECT user_id FROM public.file_export_handoffs ORDER BY user_id"
    for user in (1, 2):
        with scoped_context(user_id=user), serving.transaction() as conn:
            assert [r["user_id"] for r in conn.execute(owners)] == [str(user)]  # nosec B101
        with scoped_context(user_id=user), pytest.raises(errors.InsufficientPrivilege), serving.transaction() as conn:
            conn.execute("UPDATE public.file_export_handoffs SET user_id='3' WHERE user_id=%s", (str(user),))
    with scoped_context(user_id=None), serving.transaction() as conn:
        assert conn.execute(owners).fetchall() == []  # nosec B101
    with pytest.raises(DatabaseError):
        FileExportHandoffs.pending_shared_owners(serving)
    with migration.transaction() as conn:
        conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION public.file_export_pending_owners() TO {}").format(
            sql.Identifier(serving.config.pg_user)))
    # Repeated deploys preserve the explicit worker grant.
    CollectionsDatabase.from_backend(1, migration).ensure_schema()
    assert sorted(FileExportHandoffs.pending_shared_owners(serving)) == ["1", "2"]  # nosec B101
    with scoped_context(user_id=None), serving.transaction() as conn:
        assert conn.execute("SELECT settings_json FROM public.file_export_handoffs").fetchall() == []  # nosec B101
    with scoped_context(user_id=1):
        db = CollectionsDatabase.from_backend(1, serving)
        assert db.delete_file_artifact(intents[0].file_id, hard=True)  # nosec B101
    assert sorted(FileExportHandoffs.pending_shared_owners(serving)) == ["1", "2"]  # nosec B101


def test_file_export_table_owner_is_scoped_and_can_discover(pg_restricted_backend):
    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs

    ids = [_reserve_file_export(pg_restricted_backend, user).generation for user in (1, 2)]
    with scoped_context(user_id=1):
        assert [row["generation"] for row in pg_restricted_backend.execute(
            "SELECT generation FROM public.file_export_handoffs").rows] == ids[:1]  # nosec B101
    with scoped_context(user_id=None):
        assert sorted(FileExportHandoffs.pending_shared_owners(pg_restricted_backend)) == ["1", "2"]  # nosec B101
        assert pg_restricted_backend.execute("SELECT settings_json FROM public.file_export_handoffs").rows == []  # nosec B101


def test_existing_file_export_ledger_requires_policy_upgrade(migrated_collections_serving):
    owner, serving, _ = migrated_collections_serving
    intent = _reserve_file_export(serving, 1)
    # Recreate the published pre-policy schema with live data and a replay identity.
    with owner.transaction() as conn:
        conn.execute("DROP POLICY file_export_owner ON public.file_export_handoffs")
        conn.execute("DROP POLICY file_export_discovery ON public.file_export_handoffs")
        conn.execute("ALTER TABLE public.file_export_handoffs DISABLE ROW LEVEL SECURITY")
        conn.execute("DROP FUNCTION public.file_export_pending_owners()")
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, serving)
    CollectionsDatabase.from_backend(1, owner).ensure_schema()
    with scoped_context(user_id=1):
        assert _reserve_file_export(serving, 1).generation == intent.generation  # nosec B101


def test_file_export_runtime_requires_full_dml_grants(migrated_collections_serving):
    from psycopg import sql

    owner, serving, _ = migrated_collections_serving
    with owner.transaction() as conn:
        conn.execute(sql.SQL("REVOKE DELETE ON public.file_export_handoffs FROM {}").format(sql.Identifier(serving.config.pg_user)))
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, serving)


def test_nonbypass_owner_projects_only_pending_ids_to_separate_worker(
    pg_restricted_backend, pg_database_config, collections_backend,
):
    """A separately granted service can discover work even when the function owner is subject to FORCE RLS."""
    from contextlib import contextmanager

    from psycopg import sql

    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs
    from tldw_Server_API.tests._plugins.postgres import pg_restricted_backend as provision_role

    owner = pg_restricted_backend
    with contextmanager(provision_role.__wrapped__)(pg_database_config) as worker:
        worker_role = sql.Identifier(worker.config.pg_user)
        with collections_backend.transaction() as conn:
            conn.execute(sql.SQL("ALTER SCHEMA public OWNER TO {}").format(sql.Identifier(owner.config.pg_user)))
            conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM {}").format(worker_role))
            conn.execute(sql.SQL("REVOKE CREATE ON DATABASE {} FROM {}").format(
                sql.Identifier(pg_database_config.pg_database), worker_role))
        db = CollectionsDatabase.from_backend(1, owner)
        with owner.transaction() as conn:
            conn.execute(sql.SQL("GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA public TO {}").format(worker_role))
            conn.execute(sql.SQL("GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(worker_role))
            conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION public.file_export_pending_owners() TO {}").format(worker_role))
        first = _reserve_file_export(worker, 1)
        _reserve_file_export(worker, 2)
        with scoped_context(user_id=1):
            assert FileExportHandoffs(db).publish(  # nosec B101
                first, install=lambda: None, storage_path="1.md", byte_count=5, content_type="text/markdown",
                expires_at="2030-12-01T00:00:00+00:00", updated_at="2026-12-01T00:00:00+00:00",
            )
        with scoped_context(user_id=1), worker.transaction() as conn:
            conn.execute("CREATE TEMP TABLE file_export_handoffs(user_id text, settings_json text)")
            conn.execute("SET LOCAL search_path = pg_temp, public, pg_catalog")
            conn.execute("SET LOCAL application_name = 'ordinary_files_worker'")
            assert list(conn.execute("SELECT * FROM public.file_export_pending_owners()")) == [  # nosec B101
                {"file_export_pending_owners": "2"}
            ]
            assert conn.execute("SHOW application_name").fetchone()["application_name"] == "ordinary_files_worker"  # nosec B101
            # Ordinary DML rights cannot opt into the definer's additional read policy.
            conn.execute("SET LOCAL application_name = 'tldw_file_export_discovery'")
            assert [r["user_id"] for r in conn.execute("SELECT user_id FROM public.file_export_handoffs")] == ["1"]  # nosec B101


@pytest.mark.parametrize("drift", [
    "ALTER TABLE public.file_export_handoffs NO FORCE ROW LEVEL SECURITY",
    "ALTER POLICY file_export_owner ON public.file_export_handoffs WITH CHECK (true)",
    "CREATE POLICY unexpected_policy ON public.file_export_handoffs FOR SELECT USING (true)",
    "GRANT EXECUTE ON FUNCTION public.file_export_pending_owners() TO PUBLIC",
    "ALTER FUNCTION public.file_export_pending_owners() SET search_path = public",
])
def test_file_export_readiness_refuses_drift(migrated_collections_serving, drift):
    owner, serving, _ = migrated_collections_serving
    owner.execute(drift)
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, serving)


COLLECTIONS_OWNER_LEDGERS = ["file_artifact_export_cleanup", "reading_import_receipts", "removed_presentation_renders"]


def _create_ledger_row(db: CollectionsDatabase, table: str, user_id: int) -> None:
    """Create one row in the named ledger through the public path, under the caller's scope."""
    if table == "file_artifact_export_cleanup":
        from tldw_Server_API.app.core.DB_Management.Collections_DB import FileExportRef

        with db.transaction() as conn:
            db._queue_export_file(conn, FileExportRef(1, f"export-{user_id}.bin", "gen-1"), "2030-01-01T00:00:00+00:00")
    elif table == "reading_import_receipts":
        db.apply_reading_import_once("shared-job", lambda _conn: {"imported": 0})
    else:
        artifact = db.create_output_artifact(
            type_="presentation_render", title="t", format_="webm", job_id=7,
            storage_path=f"deck-v1-{'b' * 32}.webm", idempotency_key="presentation-render:j:d:1:webm",
        )
        assert db.delete_output_artifact(artifact.id, hard=True)  # nosec B101 -- fires the removal trigger.


@pytest.mark.parametrize("table", COLLECTIONS_OWNER_LEDGERS)
def test_cleanup_ledgers_isolate_serving_role_reads_and_writes(migrated_collections_serving, table):
    """Even an unfiltered statement sees only the authenticated owner's ledger rows."""
    from psycopg import errors, sql

    _, backend, _ = migrated_collections_serving
    select_owners = sql.SQL("SELECT user_id FROM {}").format(sql.Identifier(table))
    insert_foreign = sql.SQL("INSERT INTO {} (user_id) VALUES (%s)").format(sql.Identifier(table))
    for user_id in (1, 2):
        with scoped_context(user_id=user_id):
            _create_ledger_row(CollectionsDatabase.from_backend(user_id, backend), table, user_id)
    for user_id in (1, 2):
        with scoped_context(user_id=user_id), backend.transaction() as conn:
            assert [row["user_id"] for row in conn.execute(select_owners)] == [str(user_id)]  # nosec B101
    with scoped_context(user_id=1):
        with pytest.raises(errors.InsufficientPrivilege), backend.transaction() as conn:
            conn.execute(insert_foreign, ("2",))
    with scoped_context(user_id=None), backend.transaction() as conn:
        assert conn.execute(select_owners).fetchall() == []  # nosec B101


@pytest.mark.parametrize("ddl", [
    "ALTER TABLE reading_import_receipts NO FORCE ROW LEVEL SECURITY",
    "ALTER POLICY collections_owner ON file_artifact_export_cleanup WITH CHECK (true)",
    "ALTER POLICY collections_owner ON removed_presentation_renders USING (true)",
    "CREATE POLICY unscoped_read ON file_artifact_export_cleanup FOR SELECT USING (true)",
])
def test_cleanup_ledger_policy_drift_refuses_startup(migrated_collections_serving, ddl):
    owner, backend, _ = migrated_collections_serving
    owner.execute(ddl)
    with pytest.raises(DatabaseError, match="owner migration"):
        CollectionsDatabase.from_backend(1, backend)


@pytest.fixture
def owner_background_env(migrated_collections_serving, monkeypatch, tmp_path):
    """Route every background path's database handle to the serving role, with no outer scope.

    Closing a ``from_backend`` instance never closes the shared backend (it owns nothing),
    so the plain factory is safe to hand out.
    """
    owner, serving, _ = migrated_collections_serving
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: cls.from_backend(user_id, serving))
    )
    return owner, serving


def _owner_rows(table: str, user_id: int, backend) -> list:
    """Read a ledger table as its owner through the serving role."""
    with scoped_context(user_id=user_id):
        return backend.execute(f"SELECT * FROM {table}").rows  # nosec B608 -- fixed test table names.


@pytest.mark.asyncio
async def test_export_gc_purges_an_owners_expired_export_under_rls(owner_background_env):
    """The GC sweep runs as the row's owner, so it can queue and clear the cleanup row."""
    from datetime import datetime, timedelta, timezone

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.services.file_artifacts_export_gc_service import _purge_expired_exports_for_user

    _, serving = owner_background_env
    outputs = DatabasePaths.get_user_temp_outputs_dir(2)
    path = outputs / "file_1.csv"
    path.write_text("old", encoding="utf-8")
    past = (datetime.now(timezone.utc) - timedelta(days=1)).replace(microsecond=0).isoformat()
    with scoped_context(user_id=2):
        row = CollectionsDatabase.from_backend(2, serving).create_file_artifact(
            file_type="data_table", title="Roster", structured_json="{}", validation_json="{}",
            export_status="ready", export_format="csv", export_storage_path="file_1.csv",
            export_content_type="text/csv", export_bytes=3, export_expires_at=past, retention_until=past,
        )
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    assert await _purge_expired_exports_for_user(2, now_iso) == (1, 1)  # nosec B101
    assert not path.exists()  # nosec B101
    assert _owner_rows("file_artifact_export_cleanup", 2, serving) == []  # nosec B101
    with scoped_context(user_id=2):
        assert CollectionsDatabase.from_backend(2, serving).get_file_artifact(row.id).export_storage_path is None  # nosec B101


@pytest.mark.asyncio
async def test_outputs_purge_records_render_removal_under_rls(owner_background_env):
    """The retention purge deletes a render as its owner, so the removal trigger's receipt lands."""
    from datetime import datetime, timedelta, timezone

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.services.outputs_purge_scheduler import _purge_for_user

    owner, serving = owner_background_env
    key, token = "presentation-render:job-uuid:deck-uuid:1:webm", "c" * 32
    outputs = DatabasePaths.get_user_outputs_dir(2)
    (outputs / f"deck-uuid-v1-{token}.webm").write_bytes(b"video")
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    with scoped_context(user_id=2):
        artifact = CollectionsDatabase.from_backend(2, serving).create_output_artifact(
            type_="presentation_render", title="Render", format_="webm", job_id=7,
            storage_path=f"deck-uuid-v1-{token}.webm", idempotency_key=key, retention_until=past,
        )
    removed, _ = await _purge_for_user(2, True, 30)
    assert removed == 1  # nosec B101
    with scoped_context(user_id=2):
        assert [r["render_key"] for r in serving.execute("SELECT render_key FROM removed_presentation_renders").rows] == [key]  # nosec B101
        assert serving.execute("SELECT id FROM outputs WHERE id = ?", (artifact.id,)).rows == []  # nosec B101


def test_render_worker_finds_removal_receipt_under_rls(owner_background_env):
    """After the owner deletes a render, the worker sees the receipt and registers nothing."""
    from tldw_Server_API.app.services.presentation_render_jobs_worker import (
        PresentationRenderJobError,
        _resolve_render_output,
    )

    owner, serving = owner_background_env
    key, token = "presentation-render:job-uuid:deck-uuid:1:webm", "d" * 32
    with scoped_context(user_id=2):
        db = CollectionsDatabase.from_backend(2, serving)
        artifact = db.create_output_artifact(
            type_="presentation_render", title="Render", format_="webm", job_id=7,
            storage_path=f"deck-uuid-v1-{token}.webm", idempotency_key=key,
        )
        assert db.delete_output_artifact(artifact.id, hard=True)  # nosec B101
    registered: list = []
    with pytest.raises(PresentationRenderJobError, match="presentation_render_output_removed"):
        _resolve_render_output(
            2, 7, "job-uuid", key, "deck-uuid", 1, "webm", check_legacy=False,
            register=lambda db: registered.append(db),
        )
    assert registered == []  # nosec B101
    assert owner.execute("SELECT count(*) AS n FROM outputs WHERE user_id = '2'").first["n"] == 0  # nosec B101


@pytest.mark.asyncio
async def test_reading_import_job_records_and_replays_its_receipt_under_rls(owner_background_env):
    """The import job writes its receipt as the owner and replays it instead of importing twice."""
    import json
    from uuid import uuid4

    from tldw_Server_API.app.core.Collections.reading_import_jobs import (
        handle_reading_import_job,
        stage_reading_import_file,
    )

    owner, serving = owner_background_env
    job_uuid = uuid4()
    export = {"list": {"1": {"resolved_url": "https://example.com/a", "resolved_title": "A", "status": "0"}}}
    stage_reading_import_file(user_id=2, filename=None, raw_bytes=json.dumps(export).encode(), job_uuid=job_uuid)
    job = {
        "uuid": str(job_uuid), "owner_user_id": "2",
        "payload": {"user_id": 2, "file_token": f"reading_job_{job_uuid.hex}", "source": "pocket"},
    }
    first = await handle_reading_import_job(job)
    assert first["imported"] == 1  # nosec B101
    count = "SELECT count(*) AS n FROM content_items WHERE user_id = '2'"
    assert owner.execute(count).first["n"] == 1  # nosec B101
    with scoped_context(user_id=2):
        assert len(serving.execute("SELECT job_uuid FROM reading_import_receipts").rows) == 1  # nosec B101
    with scoped_context(user_id=1):
        assert serving.execute("SELECT job_uuid FROM reading_import_receipts").rows == []  # nosec B101
    assert await handle_reading_import_job(job) == first  # nosec B101
    assert owner.execute(count).first["n"] == 1  # nosec B101


@pytest.fixture
async def export_owner_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_services: AppServices,
) -> AsyncIterator[int]:
    """Provide the export worker with a real AuthNZ owner and isolated quota storage."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.services.storage_quota_service import reset_storage_service
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'export-auth.db'}")
    reset_settings()
    await reset_storage_service()
    try:
        pool = await get_db_pool()
        # Keep the export owner distinct from the first AuthNZ user.
        await ensure_test_user(pool, "collections-other-owner")
        yield await ensure_test_user(pool, "collections-export-owner")
    finally:
        await reset_storage_service()


@pytest.mark.asyncio
async def test_export_job_failure_cleans_its_temp_file_under_rls(owner_background_env, export_owner_id, monkeypatch):
    """A lost export race removes the temp file and leaves no cleanup row behind."""
    from tldw_Server_API.app.core.DB_Management.Collections_DB import FileExportChanged
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.File_Artifacts.jobs_worker import _handle_export_job

    _, serving = owner_background_env
    with scoped_context(user_id=export_owner_id):
        row = CollectionsDatabase.from_backend(export_owner_id, serving).create_file_artifact(
            file_type="data_table", title="Roster", validation_json="{}", export_status="pending",
            structured_json='{"columns": ["Name"], "rows": [["Ada"]]}',
        )

    outputs = DatabasePaths.get_user_temp_outputs_dir(export_owner_id)
    staged_exports = []

    def lose_race(self, file_id, *, export_storage_path, **kwargs):
        staged_exports.append((file_id, (outputs / export_storage_path).read_text(encoding="utf-8").splitlines()))
        raise FileExportChanged("lost")

    monkeypatch.setattr(CollectionsDatabase, "update_file_artifact_export", lose_race)
    job = {
        "job_type": "file_artifact_export",
        "owner_user_id": str(export_owner_id),
        "payload": {"file_id": row.id, "user_id": str(export_owner_id), "export_format": "csv"},
    }
    result = await _handle_export_job(job)
    assert staged_exports == [(row.id, ["Name", "Ada"])]  # nosec B101
    assert result["skipped"] is True  # nosec B101
    assert list(outputs.glob("file_*")) == []  # nosec B101
    assert _owner_rows("file_artifact_export_cleanup", export_owner_id, serving) == []  # nosec B101


def test_postgres_multi_user_templates_exclude_old_directory_imports(collections_backend, monkeypatch):
    """Filtering must precede paging and default selection on the native backend."""
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    db = CollectionsDatabase.from_backend("1", collections_backend)
    owned = db.create_output_template("owned", "summary", "md", "owner", None, True)
    old = db.create_output_template(
        "legacy", "summary", "md", "legacy", None, True,
        metadata_json='{"seeded_from": "watchlists_templates"}',
    )
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    assert db.get_default_output_template_by_type("summary") == owned
    assert db.list_output_templates(q="legacy", limit=1, offset=0) == ([], 0)
    with pytest.raises(KeyError):
        db.update_output_template(old.id, {"body": "changed"})
    assert not db.delete_output_template(old.id)
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    assert db.get_output_template(old.id) == old
