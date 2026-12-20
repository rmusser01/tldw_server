"""Exercise archive reclamation with real Audio Studio rows, WAVs and quotas."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core.Audio_Studio import section_audio_storage as storage
from tldw_Server_API.app.core.Audio_Studio.artifact_read_guard import audio_studio_artifact_read_lock
from tldw_Server_API.app.core.Audio_Studio.jobs_worker import AudioStudioJobError, build_audio_studio_job_handler
from tldw_Server_API.app.core.AuthNZ.exceptions import StorageError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaConflictError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.storage_quota_service import get_storage_service
from tldw_Server_API.tests.Audio_Studio.integration.test_ready_export_api import _mix, _queue_ready, _ready_body, _take
from tldw_Server_API.tests.Audio_Studio.integration.test_section_audio_editor_api import (
    _checked,
    _create_section,
    _editor,
    _manifest,
    _save_request,
    _save_source,
    _stage_request,
    _upload,
    _wav,
    client,
    postgres_client,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
__all__ = ["client", "postgres_client"]


async def _archive(client, project):
    revision = _checked(await client.get(project))["current_revision_id"]
    _checked(await client.request("DELETE", project, json={"base_revision_id": revision}))


async def _save_ready_mix(client, project):
    editor = _editor(project)
    edit = await _save_source(client, editor)
    mix = await _mix(client, editor, edit["edit_id"], "purge-test-mix")
    _checked(await client.put(editor + "/ready", json=_ready_body(mix["artifact_id"], edit["audio_state_version"])))
    return edit, mix


async def _render_and_queue_again(client, project):
    manager = JobManager()
    admitted, request = await _queue_ready(client, project)
    acquired = manager.acquire_next_job(domain="audio_studio", queue="default", worker_id="purge-test", lease_seconds=60)
    assert acquired["uuid"] == admitted["job_id"]  # nosec B101
    result = await build_audio_studio_job_handler()(acquired)
    assert manager.complete_job(acquired["id"], result=result, enforce=False)  # nosec B101
    queued, _ = await _queue_ready(client, project)
    return acquired, result["artifact_id"], request, queued["job_id"]


async def test_archive_purge_removes_only_the_projects_pilot_allocations(client: httpx.AsyncClient):
    await _check_purge_scope(client)


async def test_archive_purge_removes_only_pilot_allocations_on_postgres(
    postgres_client: httpx.AsyncClient, pg_database_config, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgres")
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_database_config.postgres_connection_string())
    await _check_purge_scope(postgres_client)


async def _check_purge_scope(session):
    project, _ = await _create_section(session)
    untouched, _ = await _create_section(session)
    project_id = project.rsplit("/", 1)[-1]
    editor = _editor(project)
    legacy = _take(project)
    legacy_data = Path(legacy.storage_path).read_bytes()
    _checked(await session.put(editor + "/ready", json=_ready_body(legacy.artifact_id, 0)))
    legacy_export = Path(legacy.storage_path).with_name("legacy.wav")
    legacy_export.write_bytes(legacy_data)
    with CollectionsDatabase.for_user(1) as db:
        owned = db.get_audio_studio_project_by_project_id(project_id)
        db.create_audio_studio_artifact(
            project_row_id=owned.id, artifact_id="legacy-export", artifact_type="export_audio",
            provider=None, output_id=None, storage_path=str(legacy_export), mime_type="audio/wav",
            size_bytes=len(legacy_data), content_hash=legacy.content_hash, metadata_json="{}",
            source_resource_kind="export", source_resource_id="legacy", source_revision_id=owned.current_revision_id,
        )

    edit_stage = await _upload(session, editor, _wav(), "source-for-purge-test")
    edit_body = _save_request("arrangement-for-purge", _manifest({"stage_id": edit_stage}), expected=1)
    edit = _checked(await session.put(editor + "/edit", json=edit_body))
    mix = await _mix(session, editor, edit["edit_id"], "published-archive-mix")
    _checked(await session.put(editor + "/ready", json=_ready_body(mix["artifact_id"], edit["audio_state_version"])))
    await _upload(session, editor, _wav(), "unused-stage-for-purge")
    await _upload(session, _editor(untouched), _wav(), "other-project-upload")
    completed_job, exported, ready_body, queued_id = await _render_and_queue_again(session, project)
    await _archive(session, project)
    with pytest.raises(KeyError, match="audio_studio_project_not_found"):
        await storage.purge_archived_section_audio(2, project_id)

    media = f"{project}/artifacts/{mix['artifact_id']}"
    assert (await session.get(media + "/media")).content == _wav(channels=2)  # nosec B101
    ticket = _checked(await session.post(media + "/tickets", json={"purpose": "playback"}))["ticket_path"]
    assert (await session.get(ticket, headers={"Range": "bytes=0-3"})).content == b"RIFF"  # nosec B101
    quota = await get_storage_service()
    initial = (await quota.native_usage(1))["bytes"]
    report = await storage.inspect_archived_section_audio(1, project_id)
    assert report.artifacts == 3  # nosec B101
    assert report.reserved_bytes == initial - len(_wav())  # nosec B101
    assert (await session.get(f"{project}/artifacts/{exported}/media")).is_success  # nosec B101
    assert (await quota.native_usage(1))["bytes"] == initial  # nosec B101

    outcome = await storage.purge_archived_section_audio(1, project_id)
    assert outcome.pending_allocations == 0  # nosec B101
    assert (await quota.native_usage(1))["bytes"] == len(_wav())  # nosec B101
    assert (await storage.purge_archived_section_audio(1, project_id)).reserved_bytes == 0  # nosec B101
    assert _checked(await session.get(project + "/artifacts"))["artifacts"] == []  # nosec B101
    assert (await session.get(ticket)).status_code == 404  # nosec B101
    assert (await session.get(media + "/media")).status_code == 404  # nosec B101
    assert (await session.put(editor + "/edit", json=edit_body)).status_code == 410  # nosec B101
    assert (await session.get(editor, params={"receipt_operation": "save_edit", "request_key": edit_body["request_key"]})).status_code == 410  # nosec B101
    retired_export = _checked(await session.post(project + "/ready-export", json=ready_body))
    assert retired_export["result"] == {"status": "purged", "reason": "artifact_unavailable"}  # nosec B101

    with CollectionsDatabase.for_user(1) as db:
        rows = db.list_audio_studio_artifacts(project_row_id=owned.id)
        assert {row.artifact_id for row in rows} == {legacy.artifact_id, "legacy-export"}  # nosec B101
        assert not db.is_audio_studio_section_source_pinned(owned.id, legacy.artifact_id)  # nosec B101
        assert db.get_audio_studio_revision(owned.current_revision_id) is not None  # nosec B101
        with pytest.raises(KeyError):
            db.get_audio_studio_revision(edit["edit_id"])
    assert Path(legacy.storage_path).read_bytes() == legacy_export.read_bytes() == legacy_data  # nosec B101
    with pytest.raises(AudioStudioJobError, match="artifact_unavailable"):
        await build_audio_studio_job_handler()(completed_job)
    queued = JobManager().get_job_by_uuid(queued_id)
    with pytest.raises(AudioStudioJobError, match="project_unavailable"):
        await build_audio_studio_job_handler()(queued)


async def test_purge_refuses_live_projects_and_foreign_owners(client):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    await _save_source(client, _editor(project))
    quota = await get_storage_service()
    with pytest.raises(ValueError, match="audio_studio_project_not_archived"):
        await storage.purge_archived_section_audio(1, project_id)
    await _archive(client, project)
    with pytest.raises(KeyError, match="audio_studio_project_not_found"):
        await storage.inspect_archived_section_audio(2, project_id)
    with pytest.raises(KeyError, match="audio_studio_project_not_found"):
        await storage.purge_archived_section_audio(2, project_id)
    assert (await quota.native_usage(1))["bytes"] == len(_wav())  # nosec B101


async def _run_operator_command(*args, env=None):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "Helper_Scripts.purge_audio_studio_section_audio", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), 30)
    return process.returncode, stdout, stderr


async def test_operator_preview_of_missing_catalog_does_not_create_storage(tmp_path):
    env = {
        **os.environ,
        "USER_DB_BASE_DIR": str(tmp_path / "owners"),
        "DATABASE_URL": f"sqlite:///{tmp_path / 'auth' / 'users.db'}",
        "TLDW_CONTENT_DB_BACKEND": "sqlite",
        "CIRCUIT_BREAKER_REGISTRY_MODE": "persistent",
        "CIRCUIT_BREAKER_REGISTRY_DB_PATH": str(tmp_path / "runtime" / "circuit.db"),
    }
    code, _, stderr = await _run_operator_command("--user-id", "1", "--project-id", "missing", env=env)
    assert b"No project with that ID belongs to the selected owner." in stderr
    assert code == 1  # nosec B101
    assert list(tmp_path.iterdir()) == []  # nosec B101


async def test_operator_dry_run_is_read_only_then_apply_releases_scope(client, tmp_path):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    await _save_source(client, _editor(project))
    await _archive(client, project)
    untouched, _ = await _create_section(client)
    await _save_source(client, _editor(untouched))
    paths = [DatabasePaths.get_media_db_path(1), tmp_path / "users.db"]
    paths += [path.with_name(path.name + "-wal") for path in paths]
    # SQLite's read-only WAL connection may open an empty -wal sidecar.
    before = {path: path.read_bytes() if path.is_file() else b"" for path in paths}

    args = ("--user-id", "1", "--project-id", project_id)
    code, stdout, stderr = await _run_operator_command(*args)
    assert code == 0, stderr.decode()[-2000:]  # nosec B101
    assert json.loads(stdout) == {  # nosec B101
        "mode": "inspect", "project_id": project_id, "user_id": 1, "artifacts": 1,
        "pending_allocations": 1, "reserved_bytes": len(_wav()),
    }
    assert {path: path.read_bytes() if path.is_file() else b"" for path in paths} == before  # nosec B101
    code, stdout, stderr = await _run_operator_command(*args, "--apply")
    assert code == 0, stderr.decode()[-2000:]  # nosec B101
    assert json.loads(stdout)["pending_allocations"] == 0  # nosec B101
    assert (await (await get_storage_service()).native_usage(1))["bytes"] == len(_wav())  # nosec B101


async def test_a_reader_defers_file_and_quota_removal_until_the_next_sweep(client):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    _, mix = await _save_ready_mix(client, project)
    await _archive(client, project)
    quota = await get_storage_service()
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(1)
    allocation = mix["artifact_id"].removeprefix("art_")
    retained = root / f"{allocation}.wav"
    with audio_studio_artifact_read_lock(root, allocation):
        outcome = await storage.purge_archived_section_audio(1, project_id)
        assert outcome.pending_allocations == 1 and outcome.reserved_bytes == len(_wav(channels=2))  # nosec B101
        assert retained.read_bytes() == _wav(channels=2)  # nosec B101
        assert (await client.get(f"{project}/artifacts/{mix['artifact_id']}/media")).status_code == 404  # nosec B101

    with CollectionsDatabase.for_user(1) as db:
        await storage.sweep_expired_section_audio(db, datetime.now(UTC), quota)
    assert not retained.exists()  # nosec B101
    assert (await quota.native_usage(1))["bytes"] == 0  # nosec B101


async def test_retired_published_audio_does_not_consume_the_staging_budget(client, monkeypatch):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    edit = await _save_source(client, _editor(project))
    await _archive(client, project)
    other_project, _ = await _create_section(client)
    wav = _wav()
    monkeypatch.setattr(storage, "_SECTION_AUDIO_STAGE_BUDGET", len(wav))
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(1)
    allocation = edit["manifest"]["clips"][0]["source"]["artifact_id"].removeprefix("art_")

    with audio_studio_artifact_read_lock(root, allocation):
        retired = await storage.purge_archived_section_audio(1, project_id)
        assert retired.reserved_bytes == len(wav)  # nosec B101
        response = await client.post(_editor(other_project) + "/stages", json=_stage_request("other-project-key", wav))
        assert _checked(response)["status"] == "reserved"  # nosec B101


async def test_purge_tombstones_before_an_active_uploader_can_commit(client, monkeypatch):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    editor = _editor(project)
    wav = _wav()
    stage = _checked(await client.post(editor + "/stages", json=_stage_request("outstanding-upload-key", wav)))
    stage_id = stage["stage_id"]
    opened = asyncio.Event()
    finish = asyncio.Event()
    write_body = storage._write_body

    async def pause_write(*args):
        await write_body(*args)
        opened.set()
        await finish.wait()

    monkeypatch.setattr(storage, "_write_body", pause_write)
    upload = asyncio.create_task(client.put(
        f"{editor}/stages/{stage_id}/content", content=wav, headers={"Content-Type": "audio/wav"},
    ))
    try:
        await asyncio.wait_for(opened.wait(), 5)
        await _archive(client, project)
        report = await storage.purge_archived_section_audio(1, project_id)
        assert report.pending_allocations == 1 and report.reserved_bytes == len(wav)  # nosec B101
    finally:
        finish.set()
        response = await upload
    assert response.status_code == 410  # nosec B101
    assert (await storage.purge_archived_section_audio(1, project_id)).pending_allocations == 0  # nosec B101
    assert (await (await get_storage_service()).native_usage(1))["bytes"] == 0  # nosec B101


async def test_partial_unlink_keeps_its_allocation_for_operator_retry(client, monkeypatch):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    _, mix = await _save_ready_mix(client, project)
    await _archive(client, project)
    quota = await get_storage_service()
    unlink = Path.unlink
    filename = mix["artifact_id"].removeprefix("art_") + ".wav"

    def fail_one(path, *args, **kwargs):
        if path.name == filename:
            raise PermissionError("fixture removal failed")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_one)
        outcome = await storage.purge_archived_section_audio(1, project_id)
        assert outcome.pending_allocations == 1  # nosec B101
        assert (await quota.native_usage(1))["bytes"] == len(_wav(channels=2))  # nosec B101
    assert (await storage.purge_archived_section_audio(1, project_id)).pending_allocations == 0  # nosec B101
    assert (await quota.native_usage(1))["bytes"] == 0  # nosec B101


async def test_apply_checks_the_original_quota_owner_before_retiring_audio(client, tmp_path):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    _, mix = await _save_ready_mix(client, project)
    await _archive(client, project)
    # Simulate a different AuthNZ installation with a reused numeric account ID.
    with closing(sqlite3.connect(tmp_path / "users.db")) as connection, connection:
        connection.execute("UPDATE users SET uuid = ? WHERE id = ?", ("replacement-user", 1))

    with pytest.raises(NativeQuotaConflictError, match="native_quota_user_unavailable"):
        await storage.purge_archived_section_audio(1, project_id)
    with CollectionsDatabase.for_user(1) as db:
        owned = db.get_audio_studio_project_by_project_id(project_id, include_archived=True)
        assert not db.is_audio_studio_section_audio_purged(owned.id)  # nosec B101
        assert db.list_audio_studio_artifacts(project_row_id=owned.id, artifact_id=mix["artifact_id"])  # nosec B101


async def test_apply_requires_the_original_artifact_directory(client):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    await _save_source(client, _editor(project))
    await _archive(client, project)
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(1)
    parked = root.with_name("offline-artifact-volume")
    root.rename(parked)

    try:
        with pytest.raises(StorageError, match="section_audio_storage_unavailable"):
            await storage.purge_archived_section_audio(1, project_id)
        assert not root.exists()  # nosec B101
        assert (await storage.inspect_archived_section_audio(1, project_id)).reserved_bytes == len(_wav())  # nosec B101
    finally:
        if not root.exists():
            parked.rename(root)


async def test_purge_fences_ready_export_while_worker_settles_scratch(client, monkeypatch):
    project, _ = await _create_section(client)
    project_id = project.rsplit("/", 1)[-1]
    await _save_ready_mix(client, project)
    await _queue_ready(client, project)
    manager = JobManager()
    acquired = manager.acquire_next_job(domain="audio_studio", queue="default", worker_id="purge-test", lease_seconds=60)
    pause = asyncio.Event()
    resume = asyncio.Event()
    release_native_bytes = (await get_storage_service()).release_native_bytes

    async def pause_scratch_release(owner, key):
        if key.startswith("audio-studio-ready:") and key.endswith(":input"):
            pause.set()
            await resume.wait()
        return await release_native_bytes(owner, key)

    quota = await get_storage_service()
    monkeypatch.setattr(quota, "release_native_bytes", pause_scratch_release)
    run = asyncio.create_task(build_audio_studio_job_handler()(acquired))
    try:
        await asyncio.wait_for(pause.wait(), 5)
        await _archive(client, project)
        pending = await storage.purge_archived_section_audio(1, project_id)
        assert pending.pending_allocations == 1  # nosec B101
        assert pending.reserved_bytes == len(_wav(channels=2)) * 2  # nosec B101
    finally:
        resume.set()
        result = await run

    assert manager.complete_job(acquired["id"], result=result, enforce=False)  # nosec B101
    status = _checked(await client.get(f"{project}/ready-export/jobs/{acquired['uuid']}"))
    assert status["result"] == {"status": "purged", "reason": "artifact_unavailable"}  # nosec B101
    assert (await storage.purge_archived_section_audio(1, project_id)).pending_allocations == 0  # nosec B101
    assert (await quota.native_usage(1))["bytes"] == 0  # nosec B101
