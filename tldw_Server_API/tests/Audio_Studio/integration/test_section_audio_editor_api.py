"""Exercise the saved section editor through Audio Studio's real HTTP and storage boundaries."""

from __future__ import annotations

import asyncio
import hashlib
import io
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.audio.audio_studio import router
from tldw_Server_API.app.core.Audio_Studio.jobs_worker import build_audio_studio_job_handler
from tldw_Server_API.app.core.Audio_Studio.models import AudioGenerationRequest, AudioGenerationResult
from tldw_Server_API.app.core.Audio_Studio.providers.registry import AudioStudioProviderRegistry
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.db_config import AuthDatabaseConfig
from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
from tldw_Server_API.app.core.AuthNZ.jwt_service import create_access_token
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.storage_quota_service import get_storage_service, reset_storage_service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PROJECTS = "/api/v1/audio-studio/projects"
SECTION_ID = "chapter-1"
FRAMES = 48


@pytest.fixture
async def client(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[httpx.AsyncClient]:
    """Mount the real router with isolated SQLite Collections and AuthNZ databases."""
    mode = getattr(request, "param", "single_user")
    api_key = uuid4().hex
    monkeypatch.setenv("AUTH_MODE", mode)
    monkeypatch.setenv("SINGLE_USER_API_KEY", api_key)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setenv("USER_DATA_BASE_PATH", str(tmp_path / "owners"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("CHROMADB_BASE_PATH", "")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED", "1")
    reset_settings()
    AuthDatabaseConfig().reset()
    await reset_storage_service()
    await reset_users_db()
    await reset_db_pool()
    try:
        assert await setup_database()  # nosec B101
        if mode == "single_user":
            assert await bootstrap_single_user_profile()  # nosec B101
            headers = {"X-API-KEY": api_key}
        else:
            headers = await _jwt_headers("editor-owner")
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://fixture",
            headers=headers,
        ) as session:
            yield session
    finally:
        await reset_storage_service()
        await reset_users_db()
        await reset_db_pool()
        AuthDatabaseConfig().reset()
        reset_settings()


@pytest.fixture
async def postgres_client(client: httpx.AsyncClient, pg_database_config, monkeypatch: pytest.MonkeyPatch):
    """Exercise the same HTTP router and AuthNZ authority with shared PostgreSQL Collections."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    CollectionsDatabase.from_backend("1", backend)
    monkeypatch.setattr(
        CollectionsDatabase,
        "for_user",
        classmethod(lambda cls, user_id: cls.from_backend(user_id, backend)),
    )
    try:
        yield client
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


async def _jwt_headers(username: str) -> dict[str, str]:
    """Create an AuthNZ member and sign a token to use the real request auth."""
    users = AuthnzUsersRepo(await get_db_pool())
    user_id = await users.create_user(
        username=username,
        email=f"{username}@example.invalid",
        password_hash=uuid4().hex,
        is_verified=True,
    )
    return {"Authorization": f"Bearer {create_access_token(user_id, username, 'user')}"}


def _checked(response: httpx.Response) -> dict:
    assert response.is_success, response.text  # nosec B101
    return response.json()


async def _create_section(client: httpx.AsyncClient) -> tuple[str, str]:
    project = _checked(await client.post(PROJECTS, json={"title": "Narration", "workflow": "narration"}))
    path = f"{PROJECTS}/{project['project_id']}"
    section = _checked(
        await client.put(
            f"{path}/sections/{SECTION_ID}",
            json={
                "title": "Opening",
                "body_text": "Read this aloud.",
                "base_revision_id": project["current_revision_id"],
            },
        )
    )
    return path, section["current_revision_id"]


def _editor(project: str) -> str:
    return f"{project}/sections/{SECTION_ID}/editor"


def _wav(*, channels: int = 1, frames: int = FRAMES) -> bytes:
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as writer:
            writer.setparams((channels, 2, 48_000, frames, "NONE", "not compressed"))
            writer.writeframes(b"\x34\x12" * frames * channels)
        return buffer.getvalue()


def _stage_request(key: str, wav: bytes) -> dict:
    return {"request_key": key, "byte_length": len(wav), "sha256": hashlib.sha256(wav).hexdigest()}


async def _upload(
    client: httpx.AsyncClient,
    editor: str,
    wav: bytes,
    key: str,
    *,
    derived_from: dict | None = None,
) -> str:
    request = _stage_request(key, wav)
    if derived_from is not None:
        request["derived_from"] = derived_from
    stage = _checked(await client.post(editor + "/stages", json=request))
    stage_id = stage["stage_id"]
    uploaded = _checked(
        await client.put(
            f"{editor}/stages/{stage_id}/content",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        )
    )
    assert uploaded["status"] == "uploaded"  # nosec B101
    return stage_id


def _manifest(source: dict, *, start: int = 0) -> dict:
    return {
        "schema_version": 1,
        "sample_rate_hz": 48_000,
        "master_gain": 1.0,
        "tracks": [{"track_id": "voice", "label": "Voice", "gain": 1.0, "pan": 0.0, "muted": False, "solo": False}],
        "clips": [
            {
                "clip_id": "spoken",
                "track_id": "voice",
                "source": source,
                "source_in_frame": 0,
                "source_out_frame": FRAMES,
                "start_frame": start,
                "gain": 1.0,
                "muted": False,
                "fade_in_frames": 0,
                "fade_out_frames": 0,
            }
        ],
        "crossfades": [],
        "markers": [],
    }


def _save_request(key: str, manifest: dict, *, expected: int = 0) -> dict:
    return {"request_key": key, "expected_audio_state_version": expected, "manifest": manifest}


async def _save_source(
    client: httpx.AsyncClient,
    editor: str,
    *,
    wav: bytes | None = None,
    stage_id: str | None = None,
) -> dict:
    if stage_id is None:
        stage_id = await _upload(client, editor, wav if wav is not None else _wav(), "original-wav-reservation")
    request = _save_request("original-section-save", _manifest({"stage_id": stage_id}))
    return _checked(await client.put(editor + "/edit", json=request))


async def test_postgres_content_round_trip_retains_original_quota_allocation(postgres_client: httpx.AsyncClient):
    """Stage and commit audio through HTTP on the PostgreSQL content backend."""
    project, project_revision = await _create_section(postgres_client)
    editor = _editor(project)
    wav = _wav()
    stage_id = await _upload(postgres_client, editor, wav, "pg-source-reservation")
    save = _save_request("pg-section-save-key", _manifest({"stage_id": stage_id}))
    saved = _checked(await postgres_client.put(editor + "/edit", json=save))
    assert _checked(await postgres_client.put(editor + "/edit", json=save)) == saved  # nosec B101
    assert _checked(await postgres_client.get(editor))["manifest"] == saved["manifest"]  # nosec B101
    assert _checked(await postgres_client.get(project))["current_revision_id"] == project_revision  # nosec B101
    assert (await (await get_storage_service()).native_usage(get_settings().SINGLE_USER_FIXED_ID))["bytes"] == len(
        wav
    )  # nosec B101


@pytest.mark.parametrize("client", ["single_user", "multi_user"], indirect=True)
async def test_save_reopens_with_pinned_audio_and_an_independent_revision(client: httpx.AsyncClient):
    project, project_revision = await _create_section(client)
    editor = _editor(project)
    before = _checked(await client.get(editor))
    assert before["audio_state_version"] == 0  # nosec B101
    assert before["edit_id"] is None  # nosec B101
    initial_project = _checked(await client.get(project))
    assert initial_project["section_editing_enabled"] is True  # nosec B101
    assert initial_project["has_section_audio"] is False  # nosec B101

    wav = _wav()
    saved = await _save_source(client, editor, wav=wav)
    assert saved["audio_state_version"] == 1  # nosec B101
    source = saved["manifest"]["clips"][0]["source"]
    assert source == {"artifact_id": source["artifact_id"]}  # nosec B101

    reopened = _checked(await client.get(editor))
    assert reopened["edit_id"] == saved["edit_id"]  # nosec B101
    assert reopened["manifest"] == _manifest(source)  # nosec B101
    assert reopened["sources"] == {  # nosec B101
        source["artifact_id"]: {
            "frames": FRAMES,
            "sample_rate_hz": 48_000,
            "channels": 1,
            "sample_width_bytes": 2,
            "byte_length": 140,
            "sha256": hashlib.sha256(wav).hexdigest(),
        }
    }
    detail = _checked(await client.get(project))
    assert detail["current_revision_id"] == project_revision  # nosec B101
    assert detail["has_section_audio"] is True  # nosec B101
    response = await client.get(f"{project}/artifacts/{source['artifact_id']}/media")
    assert response.status_code == 200 and response.content == wav  # nosec B101


async def test_retry_returns_original_save_even_after_another_edit(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    stage_id = await _upload(client, editor, wav, "original-wav-reservation")
    original = _save_request("original-section-save", _manifest({"stage_id": stage_id}))
    saved = _checked(await client.put(editor + "/edit", json=original))
    source = saved["manifest"]["clips"][0]["source"]
    stale = _save_request("stale-section-save", _manifest(source, start=4))
    assert (await client.put(editor + "/edit", json=stale)).status_code == 409  # nosec B101

    second = _save_request("second-section-save", _manifest(source, start=4), expected=1)
    latest = _checked(await client.put(editor + "/edit", json=second))
    assert latest["audio_state_version"] == 2  # nosec B101
    assert latest["manifest"] == _manifest(source, start=4)  # nosec B101
    assert _checked(await client.put(editor + "/edit", json=original)) == saved  # nosec B101
    changed = {**original, "manifest": _manifest({"stage_id": stage_id}, start=8)}
    assert (await client.put(editor + "/edit", json=changed)).status_code == 409  # nosec B101
    reopened = _checked(
        await client.get(
            editor,
            params={"receipt_operation": "save_edit", "request_key": original["request_key"]},
        )
    )
    assert reopened["edit_id"] == latest["edit_id"]  # nosec B101
    assert reopened["receipt"] == {  # nosec B101
        "operation": "save_edit",
        "request_key": original["request_key"],
        "result": saved,
    }

    assert len(_checked(await client.get(project + "/artifacts"))["artifacts"]) == 1  # nosec B101


async def test_editor_recovers_older_receipt_when_current_source_file_is_missing(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    original = _save_request("original-empty-edit", {})
    first = _checked(await client.put(editor + "/edit", json=original))
    wav = _wav()
    stage_id = await _upload(client, editor, wav, "current-wav-reservation")
    request = _save_request("edit-with-current-audio", _manifest({"stage_id": stage_id}), expected=1)
    latest = _checked(await client.put(editor + "/edit", json=request))
    artifact_id = latest["manifest"]["clips"][0]["source"]["artifact_id"]
    media_url = f"{project}/artifacts/{artifact_id}/media"
    before = _checked(await client.get(editor))
    assert (await client.get(media_url)).content == wav  # nosec B101

    storage = DatabasePaths.resolve_audio_studio_section_audio_dir(get_settings().SINGLE_USER_FIXED_ID)
    (storage / f"{stage_id}.wav").unlink()

    reopened = _checked(
        await client.get(editor, params={"receipt_operation": "save_edit", "request_key": original["request_key"]})
    )
    assert reopened["edit_id"] == latest["edit_id"]  # nosec B101
    assert reopened["manifest"] == latest["manifest"]  # nosec B101
    assert reopened["sources"] == before["sources"]  # nosec B101
    assert reopened["receipt"] == {  # nosec B101
        "operation": "save_edit",
        "request_key": original["request_key"],
        "result": first,
    }
    assert (await client.get(media_url)).status_code == 404  # nosec B101


async def test_authenticated_media_rejects_a_modified_wav_of_the_same_length(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    stage_id = await _upload(client, editor, wav, "original-wav-reservation")
    saved = await _save_source(client, editor, stage_id=stage_id)
    artifact_id = saved["manifest"]["clips"][0]["source"]["artifact_id"]
    media_url = f"{project}/artifacts/{artifact_id}/media"
    assert (await client.get(media_url)).content == wav  # nosec B101

    storage = DatabasePaths.resolve_audio_studio_section_audio_dir(get_settings().SINGLE_USER_FIXED_ID)
    (storage / f"{stage_id}.wav").write_bytes(wav[:-1] + b"\x00")

    for headers in ({}, {"Range": "bytes=0-31"}):
        response = await client.get(media_url, headers=headers)
        assert response.status_code == 409  # nosec B101
        assert response.json()["detail"] == "audio_studio_artifact_hash_mismatch"  # nosec B101


async def test_publish_binds_mix_to_exact_edit_and_preserves_audio_version(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    saved = await _save_source(client, editor)
    source = saved["manifest"]["clips"][0]["source"]
    updated = _checked(
        await client.put(
            editor + "/edit",
            json=_save_request("second-section-save", _manifest(source, start=4), expected=1),
        )
    )
    short_mix_id = await _upload(client, editor, _wav(channels=2), "short-mix-reservation")
    stale = {"edit_id": saved["edit_id"], "stage_id": short_mix_id, "request_key": "stale-section-mix"}
    assert (await client.post(editor + "/mixes", json=stale)).status_code == 409  # nosec B101
    wrong_length = {**stale, "edit_id": updated["edit_id"], "request_key": "short-section-mix"}
    assert (await client.post(editor + "/mixes", json=wrong_length)).status_code == 422  # nosec B101

    wav = _wav(channels=2, frames=52)
    stage_id = await _upload(client, editor, wav, "valid-mix-reservation")
    request = {"edit_id": updated["edit_id"], "stage_id": stage_id, "request_key": "publish-section-mix"}
    published = _checked(await client.post(editor + "/mixes", json=request))
    assert published["artifact_type"] == "section_audio_mix"  # nosec B101
    assert published["source_revision_id"] == updated["edit_id"]  # nosec B101
    reopened = _checked(
        await client.get(
            editor,
            params={"receipt_operation": "publish_mix", "request_key": request["request_key"]},
        )
    )
    assert reopened["receipt"]["result"] == published  # nosec B101
    assert reopened["audio_state_version"] == 2 and reopened["ready_artifact_id"] is None  # nosec B101
    assert _checked(await client.post(editor + "/mixes", json=request)) == published  # nosec B101
    response = await client.get(f"{project}/artifacts/{published['artifact_id']}/media")
    assert response.status_code == 200 and response.content == wav  # nosec B101


@pytest.mark.parametrize("client", ["multi_user"], indirect=True)
async def test_archive_keeps_audio_available_to_owner_and_existing_tickets(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
):
    project, project_revision = await _create_section(client)
    editor = _editor(project)
    source_wav = _wav()
    saved = await _save_source(client, editor, wav=source_wav)
    source_id = saved["manifest"]["clips"][0]["source"]["artifact_id"]
    wav = _wav(channels=2)
    mix_stage = await _upload(client, editor, wav, "archived-mix-reservation")
    mix = _checked(
        await client.post(
            editor + "/mixes",
            json={
                "edit_id": saved["edit_id"],
                "stage_id": mix_stage,
                "request_key": "archive-published-mix",
            },
        )
    )
    artifact_id = mix["artifact_id"]
    media = f"{project}/artifacts/{artifact_id}/media"
    tickets = f"{project}/artifacts/{artifact_id}/tickets"
    playback = _checked(await client.post(tickets, json={"purpose": "playback"}))["ticket_path"]
    _checked(await client.request("DELETE", project, json={"base_revision_id": project_revision}))
    monkeypatch.delenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED")

    listing = _checked(await client.get(project + "/artifacts"))
    assert {item["artifact_id"]: item["artifact_type"] for item in listing["artifacts"]} == {  # nosec B101
        source_id: "section_audio_source",
        artifact_id: "section_audio_mix",
    }
    source_media = await client.get(f"{project}/artifacts/{source_id}/media")
    assert source_media.status_code == 200 and source_media.content == source_wav  # nosec B101
    ranged = await client.get(media, headers={"Range": "bytes=44-47"})
    assert ranged.status_code == 206 and ranged.content == wav[44:48]  # nosec B101
    download = _checked(await client.post(tickets, json={"purpose": "download"}))["ticket_path"]
    client.headers.pop("Authorization")
    redeemed = await client.get(download)
    assert redeemed.status_code == 200 and redeemed.content == wav  # nosec B101
    replay = await client.get(playback, headers={"Range": "bytes=44-47"})
    assert replay.status_code == 206 and replay.content == wav[44:48]  # nosec B101

    foreign_headers = await _jwt_headers("another-owner")
    assert (await client.get(project + "/artifacts", headers=foreign_headers)).status_code == 404  # nosec B101
    assert (await client.get(media, headers=foreign_headers)).status_code == 404  # nosec B101
    assert (
        await client.post(tickets, json={"purpose": "download"}, headers=foreign_headers)
    ).status_code == 404  # nosec B101
    assert (await client.get(editor, headers=foreign_headers)).status_code == 404  # nosec B101


async def test_flag_off_rejects_new_editor_writes_and_keeps_existing_reads(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    saved = await _save_source(client, editor, wav=wav)
    pending = _checked(await client.post(editor + "/stages", json=_stage_request("pending-reservation", wav)))
    monkeypatch.delenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED")

    detail = _checked(await client.get(project))
    assert detail["section_editing_enabled"] is False and detail["has_section_audio"] is True  # nosec B101
    assert _checked(await client.get(editor))["edit_id"] == saved["edit_id"]  # nosec B101
    assert (
        await client.post(editor + "/stages", json=_stage_request("new-reservation-off", wav))
    ).status_code == 404  # nosec B101
    assert (  # nosec B101
        await client.put(  # nosec B101
            f"{editor}/stages/{pending['stage_id']}/content",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        )
    ).status_code == 404
    request = _save_request("new-section-save-off", saved["manifest"], expected=1)
    assert (await client.put(editor + "/edit", json=request)).status_code == 404  # nosec B101


async def test_promotes_the_derived_source_and_its_original_without_double_counting(
    client: httpx.AsyncClient,
):
    project, _ = await _create_section(client)
    editor = _editor(project)
    original = _wav()
    original_id = await _upload(client, editor, original, "original-wav-reservation")
    derived = _wav(frames=50)
    derived_id = await _upload(
        client,
        editor,
        derived,
        "derived-wav-reservation",
        derived_from={"stage_id": original_id},
    )
    saved = await _save_source(client, editor, stage_id=derived_id)
    artifact_id = saved["manifest"]["clips"][0]["source"]["artifact_id"]
    rows = _checked(await client.get(project + "/artifacts"))["artifacts"]
    assert len(rows) == 2  # nosec B101
    artifacts = {row["artifact_id"]: row for row in rows}
    parent_id = artifacts[artifact_id]["metadata"]["derived_from_artifact_id"]
    assert parent_id != artifact_id and parent_id in artifacts  # nosec B101
    for key, data in [(artifact_id, derived), (parent_id, original)]:
        response = await client.get(f"{project}/artifacts/{key}/media")
        assert response.status_code == 200 and response.content == data  # nosec B101

    owner_id = get_settings().SINGLE_USER_FIXED_ID
    service = await get_storage_service()
    usage = await service.calculate_user_storage(owner_id)
    expected_bytes = len(original) + len(derived)
    assert usage["native_bytes"] == expected_bytes  # nosec B101
    owner_path = Path(service.settings.USER_DATA_BASE_PATH) / str(owner_id)
    legacy_bytes = sum(
        entry.stat().st_size
        for entry in owner_path.rglob("*")
        if entry.is_file() and entry.relative_to(owner_path).parts[0] != "audio_studio_section_audio"
    )
    assert usage["legacy_bytes"] == legacy_bytes  # nosec B101
    assert usage["total_bytes"] == legacy_bytes + expected_bytes  # nosec B101
    breakdown = await service.get_storage_breakdown(owner_id)
    assert breakdown["native"]["bytes"] == expected_bytes  # nosec B101
    assert (  # nosec B101
        sum(breakdown[key]["bytes"] for key in ("media", "notes", "embeddings", "exports", "temp", "other"))
        == legacy_bytes
    )


async def test_archive_rejects_an_uploaded_mix_without_mutating_the_saved_edit(client: httpx.AsyncClient):
    project, project_revision = await _create_section(client)
    editor = _editor(project)
    saved = await _save_source(client, editor)
    mix_id = await _upload(client, editor, _wav(channels=2), "staged-mix-reservation")
    _checked(await client.request("DELETE", project, json={"base_revision_id": project_revision}))

    denied = await client.post(
        editor + "/mixes",
        json={
            "edit_id": saved["edit_id"],
            "stage_id": mix_id,
            "request_key": "late-mix-after-archive",
        },
    )
    assert denied.status_code == 404  # nosec B101
    reopened = _checked(await client.get(editor))
    assert reopened["edit_id"] == saved["edit_id"]  # nosec B101
    assert [
        item["artifact_type"] for item in _checked(await client.get(project + "/artifacts"))["artifacts"]
    ] == [  # nosec B101
        "section_audio_source",
    ]


def _retain_generated_take(project: str, revision: str, artifact_id: str, wav: bytes) -> str:
    user_id = get_settings().SINGLE_USER_FIXED_ID
    project_id = project.rsplit("/", 1)[1]
    artifact_path = DatabasePaths.get_user_outputs_dir(user_id) / f"{artifact_id}.wav"
    artifact_path.write_bytes(wav)
    with CollectionsDatabase.for_user(user_id) as db:
        row = db.get_audio_studio_project_by_project_id(project_id)
        db.create_audio_studio_artifact(
            project_row_id=row.id,
            artifact_id=artifact_id,
            artifact_type="generated_audio",
            provider="tts",
            output_id=None,
            storage_path=str(artifact_path),
            mime_type="audio/wav",
            size_bytes=len(wav),
            source_resource_kind="section",
            source_resource_id=SECTION_ID,
            source_revision_id=revision,
            content_hash=hashlib.sha256(wav).hexdigest(),
            metadata_json="{}",
        )
    return f"{project}/artifacts/{artifact_id}"


async def test_archived_legacy_artifacts_keep_the_existing_media_policy(client: httpx.AsyncClient):
    project, revision = await _create_section(client)
    artifact = _retain_generated_take(project, revision, "legacy-take", _wav())
    assert (await client.get(artifact + "/media")).status_code == 200  # nosec B101
    ticket = _checked(await client.post(artifact + "/tickets", json={"purpose": "playback"}))["ticket_path"]

    _checked(await client.request("DELETE", project, json={"base_revision_id": revision}))
    assert (await client.get(artifact + "/media")).status_code == 404  # nosec B101
    assert (await client.post(artifact + "/tickets", json={"purpose": "playback"})).status_code == 404  # nosec B101
    assert (await client.get(ticket)).status_code == 404  # nosec B101


async def test_archived_saved_edit_retains_its_generated_take_and_leaves_unused_take_private(
    client: httpx.AsyncClient,
):
    project, revision = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    selected = _retain_generated_take(project, revision, "saved-take", wav)
    unused = _retain_generated_take(project, revision, "unused-take", _wav(frames=50))
    manifest = _manifest({"artifact_id": "saved-take"})
    saved = _checked(await client.put(editor + "/edit", json=_save_request("archive-existing-take", manifest)))
    playback = _checked(await client.post(selected + "/tickets", json={"purpose": "playback"}))["ticket_path"]
    unused_ticket = _checked(await client.post(unused + "/tickets", json={"purpose": "playback"}))["ticket_path"]

    _checked(await client.request("DELETE", project, json={"base_revision_id": revision}))

    reopened = _checked(await client.get(editor))
    assert reopened["edit_id"] == saved["edit_id"] and reopened["manifest"] == manifest  # nosec B101
    response = await client.get(selected + "/media")
    assert response.status_code == 200 and response.content == wav  # nosec B101
    rows = _checked(await client.get(project + "/artifacts"))["artifacts"]
    assert [row["artifact_id"] for row in rows] == ["saved-take"]  # nosec B101
    assert (await client.get(unused + "/media")).status_code == 404  # nosec B101
    assert (await client.post(unused + "/tickets", json={"purpose": "download"})).status_code == 404  # nosec B101
    download = _checked(await client.post(selected + "/tickets", json={"purpose": "download"}))["ticket_path"]
    client.headers.pop("X-API-KEY")
    for ticket in (download, playback):
        redeemed = await client.get(ticket)
        assert redeemed.status_code == 200 and redeemed.content == wav  # nosec B101
    assert (await client.get(unused_ticket)).status_code == 404  # nosec B101


async def test_chunked_upload_checks_reserved_length_before_a_successful_retry(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    request = _stage_request("chunked-wav-reservation", wav)
    stage = _checked(await client.post(editor + "/stages", json=request))
    content = f"{editor}/stages/{stage['stage_id']}/content"

    async def stream() -> AsyncIterator[bytes]:
        yield wav[:70]
        yield wav[70:]
        yield b"\x00"

    response = await client.put(content, content=stream(), headers={"Content-Type": "audio/wav"})
    assert "content-length" not in response.request.headers  # nosec B101
    assert response.status_code == 413  # nosec B101
    remaining = _checked(await client.post(editor + "/stages", json=request))
    assert remaining["status"] == "reserved" and remaining["wav_info"] is None  # nosec B101
    uploaded = _checked(await client.put(content, content=wav, headers={"Content-Type": "audio/wav"}))
    assert _checked(await client.post(editor + "/stages", json=request)) == uploaded  # nosec B101


@pytest.mark.parametrize(
    ("problem", "expected"),
    [("truncated", 422), ("digest", 422), ("compressed-wav", 415), ("content-type", 415)],
)
async def test_stage_rejects_invalid_wav_before_exposing_it(
    client: httpx.AsyncClient,
    problem: str,
    expected: int,
):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    body = wav
    content_type = "audio/wav"
    if problem == "truncated":
        body = wav[:-1]
    elif problem == "digest":
        body = wav[:-1] + b"\x00"
    elif problem == "compressed-wav":
        wav = body = wav[:20] + b"\x06\x00" + wav[22:]
    else:
        content_type = "application/octet-stream"

    request = _stage_request("invalid-wav-reservation", wav)
    stage = _checked(await client.post(editor + "/stages", json=request))
    content = f"{editor}/stages/{stage['stage_id']}/content"
    rejected = await client.put(content, content=body, headers={"Content-Type": content_type})
    assert rejected.status_code == expected  # nosec B101
    replay = _checked(await client.post(editor + "/stages", json=request))
    assert replay["status"] == "reserved" and replay["wav_info"] is None  # nosec B101
    assert _checked(await client.get(project + "/artifacts"))["artifacts"] == []  # nosec B101


async def test_stage_serializes_writers_while_one_request_is_streaming(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    request = _stage_request("concurrent-wav-reservation", wav)
    stage = _checked(await client.post(editor + "/stages", json=request))
    content = f"{editor}/stages/{stage['stage_id']}/content"
    reading = asyncio.Event()
    resume = asyncio.Event()

    async def paused_stream() -> AsyncIterator[bytes]:
        reading.set()
        yield wav[:64]
        await resume.wait()
        yield wav[64:]

    first = asyncio.create_task(
        client.put(
            content,
            content=paused_stream(),
            headers={"Content-Type": "audio/wav"},
        )
    )
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
        competing = await asyncio.wait_for(
            client.put(content, content=wav, headers={"Content-Type": "audio/wav"}),
            timeout=5,
        )
        assert competing.status_code == 409  # nosec B101
    finally:
        resume.set()
        completed = _checked(await first)
    assert completed["status"] == "uploaded"  # nosec B101
    assert completed["wav_info"]["sha256"] == request["sha256"]  # nosec B101


async def test_stage_cannot_be_uploaded_or_promoted_from_another_project(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    other_project, _ = await _create_section(client)
    editor = _editor(project)
    other_editor = _editor(other_project)
    wav = _wav()
    request = _stage_request("original-wav-reservation", wav)
    stage = _checked(await client.post(editor + "/stages", json=request))
    stage_id = stage["stage_id"]
    upload = await client.put(
        f"{other_editor}/stages/{stage_id}/content",
        content=wav,
        headers={"Content-Type": "audio/wav"},
    )
    assert upload.status_code == 404  # nosec B101
    _checked(
        await client.put(
            f"{editor}/stages/{stage_id}/content",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        )
    )
    save = _save_request("foreign-stage-save", _manifest({"stage_id": stage_id}))
    assert (await client.put(other_editor + "/edit", json=save)).status_code == 404  # nosec B101
    assert _checked(await client.get(other_editor))["audio_state_version"] == 0  # nosec B101
    assert _checked(await client.post(editor + "/stages", json=request))["status"] == "uploaded"  # nosec B101


async def test_quota_denial_never_charges_wav_and_allows_replay_after_capacity_changes(client: httpx.AsyncClient):
    project, _ = await _create_section(client)
    editor = _editor(project)
    service = await get_storage_service()
    owner_id = get_settings().SINGLE_USER_FIXED_ID
    await service.set_user_quota(owner_id, 0)
    wav = _wav()
    request = _stage_request("quota-limited-reservation", wav)

    result = await client.post(editor + "/stages", json=request)
    assert result.status_code == 507  # nosec B101
    assert (await service.native_usage(owner_id))["bytes"] == 0  # nosec B101

    await service.set_user_quota(owner_id, 1)
    stage = _checked(await client.post(editor + "/stages", json=request))
    assert stage["status"] == "reserved"  # nosec B101
    assert (await service.native_usage(owner_id))["bytes"] == len(wav)  # nosec B101


async def test_generation_finishes_on_its_original_revision_and_the_editor_can_reuse_its_wav(client: httpx.AsyncClient):
    project, revision = await _create_section(client)
    editor = _editor(project)
    wav = _wav()
    job = _checked(
        await client.post(
            project + "/generations",
            json={
                "kind": "speech",
                "provider": "tts",
                "target_resource_kind": "section",
                "target_resource_id": SECTION_ID,
                "target_revision_id": revision,
                "idempotency_key": "generation-across-section-save",
                "options": {"format": "wav"},
            },
        )
    )

    generating = asyncio.Event()
    finish = asyncio.Event()

    class FixtureSpeechProvider:
        provider_id = "tts"
        supported_kinds = frozenset({"speech"})

        async def generate(self, request: AudioGenerationRequest, **kwargs: Any) -> AudioGenerationResult:
            generating.set()
            await finish.wait()
            return AudioGenerationResult("audio/wav", wav, "tts", {})

    manager = JobManager()
    handler = build_audio_studio_job_handler(
        provider_registry_factory=lambda: AudioStudioProviderRegistry([FixtureSpeechProvider()]),
    )
    row = manager.get_job_by_uuid(job["job_id"])
    running = asyncio.create_task(handler(row))
    try:
        await asyncio.wait_for(generating.wait(), timeout=5)
        _checked(await client.put(editor + "/edit", json=_save_request("parallel-section-save", {})))
    finally:
        finish.set()
        generated = await running

    assert generated["status"] == "completed"  # nosec B101
    artifact_id = generated["artifact_id"]
    manifest = _manifest({"artifact_id": artifact_id})
    request = _save_request("save-with-existing-take", manifest, expected=1)
    _checked(await client.put(editor + "/edit", json=request))
    reopened = _checked(await client.get(editor))
    assert reopened["manifest"] == manifest  # nosec B101
    assert reopened["sources"][artifact_id]["sha256"] == hashlib.sha256(wav).hexdigest()  # nosec B101
    assert _checked(await client.get(project))["current_revision_id"] == revision  # nosec B101
