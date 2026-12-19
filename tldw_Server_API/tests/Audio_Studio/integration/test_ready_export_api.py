"""Exercise Ready selection and admission against real Collections and Jobs backends."""

from __future__ import annotations

import asyncio
import hashlib
import json
import wave
from typing import Any
from uuid import uuid4

import httpx
import pytest

from tldw_Server_API.app.core.Audio_Studio.jobs import AUDIO_STUDIO_DOMAIN, JOB_TYPE_READY_EXPORT
from tldw_Server_API.app.core.Audio_Studio.jobs_worker import AudioStudioJobError, build_audio_studio_job_handler
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.tests.Audio_Studio.integration.test_section_audio_editor_api import (
    SECTION_ID,
    _checked,
    _create_section,
    _editor,
    _jwt_headers,
    _manifest,
    _save_request,
    _save_source,
    _upload,
    _wav,
)
from tldw_Server_API.tests.Audio_Studio.integration.test_section_audio_editor_api import client as client

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", "postgres"])
def jobs_backend(request, monkeypatch):
    """Use the repository's managed Postgres fixture for Jobs parity."""
    if request.param == "postgres":
        monkeypatch.setenv("JOBS_DB_BACKEND", "postgres")
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        monkeypatch.setenv("JOBS_DB_BACKEND", "sqlite")
        monkeypatch.delenv("JOBS_DB_URL", raising=False)


def _ready_body(artifact_id, version):
    return {"artifact_id": artifact_id, "expected_audio_state_version": version, "request_key": uuid4().hex}


async def _insert_section(client: httpx.AsyncClient, project: str, section: str, order: int, **fields: Any) -> dict:
    revision = _checked(await client.get(project))["current_revision_id"]
    return _checked(await client.put(f"{project}/sections/{section}", json={
        "base_revision_id": revision, "title": section, "body_text": "Read this aloud.", "order_index": order, **fields,
    }))


def _take(project_path: str, *, section=SECTION_ID, revision=None, metadata=None, owner=1, sample=0x1234, provider="tts"):
    db = CollectionsDatabase.for_user(user_id=owner)
    project = db.get_audio_studio_project_by_project_id(project_path.rsplit("/", 1)[-1])
    artifact_id = "take_" + uuid4().hex
    directory = DatabasePaths.get_user_outputs_dir(owner)
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / (artifact_id + ".wav")
    with wave.open(str(file), "wb") as audio:
        audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
        audio.writeframes(sample.to_bytes(2, byteorder="little", signed=True) * 47)
    data = file.read_bytes()
    return db.create_audio_studio_artifact(
        project_row_id=project.id, artifact_id=artifact_id, artifact_type="generated_audio",
        provider=provider, output_id=None, storage_path=str(file), mime_type="audio/wav",
        size_bytes=len(data), source_resource_kind="section", source_resource_id=section,
        source_revision_id=revision or project.current_revision_id,
        content_hash=hashlib.sha256(data).hexdigest(), metadata_json=json.dumps(metadata or {}),
    )


async def _mix(client, editor, edit_id, key):
    stage = await _upload(client, editor, _wav(channels=2), "reserve-" + key)
    return _checked(await client.post(editor + "/mixes", json={
        "edit_id": edit_id, "stage_id": stage, "request_key": "publish-" + key,
    }))


async def _review(client, project, omissions=()):
    return _checked(await client.post(project + "/ready-export/review", json={"omitted_section_ids": list(omissions)}))


async def test_ready_pointer_survives_new_edit_render_and_generated_take(client):
    project, _ = await _create_section(client)
    editor = _editor(project)
    edit = await _save_source(client, editor)
    original = await _mix(client, editor, edit["edit_id"], "original-audio")
    payload = _ready_body(original["artifact_id"], edit["audio_state_version"])
    chosen = _checked(await client.put(editor + "/ready", json=payload))
    source = edit["manifest"]["clips"][0]["source"]

    next_edit = _checked(await client.put(
        editor + "/edit", json=_save_request("second-saved-edit-key", _manifest(source), expected=chosen["audio_state_version"]),
    ))
    await _mix(client, editor, next_edit["edit_id"], "next-take")
    _take(project)
    assert _checked(await client.get(editor))["ready_artifact_id"] == original["artifact_id"]  # nosec B101
    assert _checked(await client.put(editor + "/ready", json=payload)) == chosen  # nosec B101
    review = await _review(client, project)
    assert review["sections"][0]["provenance"] == "earlier_mix"  # nosec B101
    cleared = _checked(await client.put(editor + "/ready", json=_ready_body(None, next_edit["audio_state_version"])))
    assert cleared["ready_artifact_id"] is None  # nosec B101


async def test_ready_requires_an_eligible_same_section_source_and_version(client):
    project, _ = await _create_section(client)
    foreign, _ = await _create_section(client)
    await _insert_section(client, project, "different", 1)
    editor = _editor(project)
    for unavailable in (_take(foreign), _take(project, section="different")):
        denied = await client.put(editor + "/ready", json=_ready_body(unavailable.artifact_id, 0))
        assert denied.status_code == 404  # nosec B101
    take = _take(project)
    decision = _ready_body(take.artifact_id, 0)
    first = _checked(await client.put(editor + "/ready", json=decision))
    conflict = await client.put(editor + "/ready", json=_ready_body(None, 0))
    assert conflict.json()["detail"] == "section_audio_stale_version"  # nosec B101
    receipt = _checked(await client.get(editor, params={
        "receipt_operation": "change_ready", "request_key": decision["request_key"],
    }))
    assert receipt["receipt"]["result"] == first  # nosec B101


@pytest.mark.parametrize(("provider", "metadata"), [
    ("ace_step", {}),
    ("another_provider", {"generation_kind": "music"}),
])
async def test_ready_rejects_known_music_but_accepts_legacy_speech(client, provider, metadata):
    project, _ = await _create_section(client)
    editor = _editor(project)
    music = _take(project, provider=provider, metadata=metadata)
    response = await client.put(editor + "/ready", json=_ready_body(music.artifact_id, 0))
    assert response.status_code == 404  # nosec B101 - A music cue owned by this section is not generated speech.
    speech = _take(project)
    ready = _checked(await client.put(editor + "/ready", json=_ready_body(speech.artifact_id, 0)))
    assert ready["ready_artifact_id"] == speech.artifact_id  # nosec B101


async def test_review_defaults_to_every_section_and_omission_does_not_change_selection(client):
    project, _ = await _create_section(client)
    await _insert_section(client, project, "Scratch", 1)
    take = _take(project)
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    assert not (await _review(client, project))["can_queue"]  # nosec B101
    included = await _review(client, project, ["Scratch"])
    assert included["can_queue"] and not included["sections"][1]["included"]  # nosec B101
    invalid = await client.post(project + "/ready-export/review", json={"omitted_section_ids": ["stranger"]})
    assert invalid.status_code == 422  # nosec B101
    empty = await _review(client, project, [SECTION_ID, "Scratch"])
    rejected = await client.post(project + "/ready-export", json={
        "review_id": empty["review_id"], "omitted_section_ids": [SECTION_ID, "Scratch"], "idempotency_key": uuid4().hex,
    })
    assert rejected.status_code == 422  # nosec B101
    assert (await _review(client, project))["sections"][1]["included"]  # nosec B101


@pytest.fixture
async def reviewed_project(client: httpx.AsyncClient) -> tuple[str, dict]:
    """Review two Ready sections with an unfinished section between them."""
    project, _ = await _create_section(client)
    await _insert_section(client, project, "scratch", 1)
    await _insert_section(client, project, "closing", 2)
    for section in (SECTION_ID, "closing"):
        take = _take(project, section=section)
        _checked(
            await client.put(
                f"{project}/sections/{section}/editor/ready",
                json=_ready_body(take.artifact_id, 0),
            )
        )
    review = await _review(client, project, ["scratch"])
    assert review["can_queue"]  # nosec B101
    return project, {
        "review_id": review["review_id"],
        "omitted_section_ids": ["scratch"],
        "idempotency_key": uuid4().hex,
    }


async def test_move_omitted_section_keeps_review_valid(
    client: httpx.AsyncClient, reviewed_project: tuple[str, dict]
) -> None:
    """Saving a new position for every section must preserve the relative order of included audio."""
    project, body = reviewed_project
    # The WebUI rewrites even the unchanged first section and renumbers closing.
    await _insert_section(client, project, SECTION_ID, 0, title="Opening")
    await _insert_section(client, project, "closing", 1)
    saved = await _insert_section(client, project, "scratch", 2)
    response = await client.post(project + "/ready-export", json=body)
    assert response.status_code == 202, response.text  # nosec B101
    job = JobManager().get_job_by_uuid(response.json()["job_id"])
    assert job["payload"]["review_id"] == body["review_id"]  # nosec B101
    assert job["payload"]["target_revision_id"] == saved["current_revision_id"]  # nosec B101
    assert [s["section_id"] for s in job["payload"]["sections"]] == [SECTION_ID, "closing"]  # nosec B101


@pytest.mark.parametrize("change", ["included_order", "text", "title", "speaker", "settings", "ready", "edit"])
async def test_included_change_invalidates_review_with_omission(
    client: httpx.AsyncClient,
    reviewed_project: tuple[str, dict],
    change: str,
) -> None:
    """An included change must require fresh approval even with an explicit omission."""
    project, body = reviewed_project
    if change == "ready":
        replacement = _take(project, section="closing", sample=42)
        _checked(
            await client.put(
                f"{project}/sections/closing/editor/ready",
                json=_ready_body(replacement.artifact_id, 1),
            )
        )
    elif change == "edit":
        editor = _editor(project)
        stage = await _upload(client, editor, _wav(), "replacement-source")
        _checked(
            await client.put(
                editor + "/edit",
                json=_save_request(
                    "new-included-arrangement",
                    _manifest({"stage_id": stage}),
                    expected=1,
                ),
            )
        )
    elif change == "included_order":
        await _insert_section(client, project, "closing", 0)
        await _insert_section(client, project, SECTION_ID, 2, title="Opening")
    else:
        changes = {
            "text": {"body_text": "Updated narration."},
            "title": {"title": "Renamed"},
            "speaker": {"speaker_id": "narrator"},
            "settings": {"settings": {"voice": "alternate"}},
        }
        await _insert_section(client, project, "closing", 2, **changes[change])
    response = await client.post(project + "/ready-export", json=body)
    assert response.status_code == 409  # nosec B101
    assert response.json()["detail"] == "ready_export_stale_review"  # nosec B101
    assert _checked(await client.get(project + "/jobs"))["jobs"] == []  # nosec B101


async def test_admission_replays_original_inputs_after_reorder_and_coexists_with_legacy_job(
    client, jobs_backend,
):
    project, _ = await _create_section(client)
    await _insert_section(client, project, "second", 2)
    take = _take(project)
    other = _take(project, section="second")
    for section, item in ((SECTION_ID, take), ("second", other)):
        _checked(await client.put(f"{project}/sections/{section}/editor/ready", json=_ready_body(item.artifact_id, 0)))

    project_id = project.rsplit("/", 1)[-1]
    revision = _checked(await client.get(project))["current_revision_id"]
    legacy = _checked(await client.post(project + "/generations", json={
        "kind": "speech", "provider": "tts", "target_resource_kind": "section", "target_resource_id": "second",
        "target_revision_id": revision, "idempotency_key": uuid4().hex, "options": {"format": "wav"},
    }))
    review = await _review(client, project)
    body = {"review_id": review["review_id"], "omitted_section_ids": [], "idempotency_key": uuid4().hex}
    replies = await asyncio.gather(*(client.post(project + "/ready-export", json=body) for _ in range(2)))
    admitted, parallel = map(_checked, replies)
    assert parallel["job_id"] == admitted["job_id"]  # nosec B101
    assert _checked(await client.post(project + "/ready-export", json={**body, "idempotency_key": uuid4().hex}))[
        "job_id"
    ] == admitted["job_id"]  # nosec B101
    row = JobManager().get_job_by_uuid(admitted["job_id"])
    assert [item["artifact_id"] for item in row["payload"]["sections"]] == [take.artifact_id, other.artifact_id]  # nosec B101
    assert row["payload"]["sections"][0]["content_hash"] == take.content_hash  # nosec B101
    assert row["payload"]["project_id"] == project_id  # nosec B101

    await _insert_section(client, project, SECTION_ID, 3)
    reordered = await _review(client, project)
    assert reordered["review_id"] != review["review_id"]  # nosec B101
    assert _checked(await client.post(project + "/ready-export", json=body))["job_id"] == admitted["job_id"]  # nosec B101
    stale = await client.post(project + "/ready-export", json={**body, "idempotency_key": uuid4().hex})
    assert stale.json()["detail"] == "ready_export_stale_review"  # nosec B101
    conflict = await client.post(project + "/ready-export", json={
        **body, "review_id": reordered["review_id"], "idempotency_key": uuid4().hex,
    })
    assert conflict.json()["detail"] == {  # nosec B101
        "code": "ready_export_active_conflict", "active_job_id": admitted["job_id"],
    }
    reuse = await client.post(project + "/ready-export", json={**body, "review_id": reordered["review_id"]})
    assert reuse.json()["detail"] == "ready_export_idempotency_conflict"  # nosec B101

    jobs = _checked(await client.get(project + "/jobs"))["jobs"]
    assert {admitted["job_id"], legacy["job_id"]} <= {job["job_id"] for job in jobs}  # nosec B101
    cancelled = _checked(await client.post(f"{project}/jobs/{admitted['job_id']}/cancel"))
    assert cancelled["status"] == "cancelled"  # nosec B101


async def test_generated_only_project_can_export_after_pilot_disabled(client, monkeypatch):
    project, _ = await _create_section(client)
    other, _ = await _create_section(client)
    take = _take(project)
    other_take = _take(other)
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    monkeypatch.setenv("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED", "0")
    assert _checked(await client.get(project))["ready_export_enabled"]  # nosec B101
    assert not _checked(await client.get(other))["ready_export_enabled"]  # nosec B101
    disabled = await client.put(_editor(other) + "/ready", json=_ready_body(other_take.artifact_id, 0))
    assert disabled.status_code == 404  # nosec B101
    review = await _review(client, project)
    result = _checked(await client.post(project + "/ready-export", json={
        "review_id": review["review_id"], "omitted_section_ids": [], "idempotency_key": uuid4().hex,
    }))
    assert result["status"] == "queued"  # nosec B101


@pytest.mark.parametrize("client", ["multi_user"], indirect=True)
async def test_ready_admission_and_job_lookup_are_owner_bound(client, jobs_backend):
    project, _ = await _create_section(client)
    db = await AuthnzUsersRepo.from_pool()
    owner = await db.get_user_by_username("editor-owner")
    take = _take(project, owner=owner["id"])
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    review = await _review(client, project)
    body = {"review_id": review["review_id"], "omitted_section_ids": [], "idempotency_key": uuid4().hex}
    admitted = _checked(await client.post(project + "/ready-export", json=body))
    job_path = f"{project}/ready-export/jobs/{admitted['job_id']}"
    assert _checked(await client.get(job_path))["job_id"] == admitted["job_id"]  # nosec B101

    foreign = await _jwt_headers("different-owner")
    assert (await client.post(project + "/ready-export", json=body, headers=foreign)).status_code == 404  # nosec B101
    assert (await client.get(job_path, headers=foreign)).status_code == 404  # nosec B101


@pytest.mark.parametrize("hygiene", ["truncate", "redact"])
async def test_rejected_job_payload_does_not_commit_a_ready_receipt(client, monkeypatch, hygiene):
    project, _ = await _create_section(client)
    take = _take(project)
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    review = await _review(client, project)
    body = {"review_id": review["review_id"], "omitted_section_ids": [], "idempotency_key": uuid4().hex}

    with monkeypatch.context() as settings:
        if hygiene == "truncate":
            settings.setenv("JOBS_MAX_JSON_BYTES", "128")
            settings.setenv("JOBS_JSON_TRUNCATE", "true")
        else:
            settings.setenv("JOBS_SECRET_PATTERNS", take.artifact_id)
            settings.setenv("JOBS_SECRET_REDACT", "true")
        response = await client.post(project + "/ready-export", json=body)
        assert response.status_code == 422  # nosec B101
        assert response.json()["detail"] == "ready_export_payload_rejected"  # nosec B101
        assert _checked(await client.get(project + "/jobs"))["jobs"] == []  # nosec B101

    admitted = _checked(await client.post(project + "/ready-export", json=body))
    row = JobManager().get_job_by_uuid(admitted["job_id"])
    assert row["payload"]["sections"][0]["artifact_id"] == take.artifact_id  # nosec B101


async def test_ready_admission_and_status_work_with_postgres_jobs_rls(client, pg_restricted_backend, monkeypatch):
    """Exercise the API through a real Jobs role subject to forced owner policies."""
    from urllib.parse import quote

    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

    cfg = pg_restricted_backend.config
    credentials = f"{quote(cfg.pg_user, safe='')}:{quote(cfg.pg_password, safe='')}"
    dsn = f"postgresql://{credentials}@{cfg.pg_host}:{cfg.pg_port}/{cfg.pg_database}"
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "true")
    monkeypatch.setenv("JOBS_DB_URL", dsn)
    ensure_jobs_tables_pg(dsn)
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")

    project, _ = await _create_section(client)
    take = _take(project)
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    admitted, request = await _queue_ready(client, project)
    job_path = f"{project}/ready-export/jobs/{admitted['job_id']}"
    assert _checked(await client.get(job_path))["job_id"] == admitted["job_id"]  # nosec B101
    assert _checked(await client.post(project + "/ready-export", json=request)) == admitted  # nosec B101
    assert _checked(await client.get(project + "/jobs"))["jobs"] == [admitted]  # nosec B101
    _checked(await client.post(f"{project}/jobs/{admitted['job_id']}/cancel"))
    assert _checked(await client.get(job_path))["status"] == "cancelled"  # nosec B101


async def _queue_ready(client, project):
    review = await _review(client, project)
    body = {"review_id": review["review_id"], "omitted_section_ids": [], "idempotency_key": uuid4().hex}
    return _checked(await client.post(project + "/ready-export", json=body)), body


async def test_completed_job_and_checksum_remain_recoverable_after_archive(client, jobs_backend):
    project, _ = await _create_section(client)
    editor = _editor(project)
    edit = await _save_source(client, editor)
    mix = await _mix(client, editor, edit["edit_id"], "stereo-source")
    _checked(await client.put(editor + "/ready", json=_ready_body(mix["artifact_id"], edit["audio_state_version"])))
    second = await _insert_section(client, project, "second", 2)
    take = _take(project, section="second", revision=second["current_revision_id"])
    _checked(await client.put(f"{project}/sections/second/editor/ready", json=_ready_body(take.artifact_id, 0)))

    reviewed = await _review(client, project)
    expected_pins = [{
        "section_id": row["section_id"], "title": row["title"],
        "artifact_id": row["ready_artifact_id"], "artifact_type": row["artifact_type"],
        "content_hash": row["content_hash"], "source_revision_id": row["source_revision_id"],
        "audio_state_version": row["audio_state_version"], "edit_id": row["edit_id"],
        "provenance": row["provenance"],
    } for row in reviewed["sections"]]
    admitted, request = await _queue_ready(client, project)
    manager = JobManager()
    acquired = manager.acquire_next_job(domain=AUDIO_STUDIO_DOMAIN, queue="default", worker_id="ready-test", lease_seconds=60)
    assert acquired and acquired["uuid"] == admitted["job_id"]  # nosec B101
    assert acquired["payload"]["sections"] == expected_pins  # nosec B101
    _checked(await client.put(editor + "/ready", json=_ready_body(None, expected_pins[0]["audio_state_version"])))
    await _insert_section(client, project, SECTION_ID, 3)
    handler = build_audio_studio_job_handler()
    result = await handler(acquired)
    # Simulate losing the Jobs completion after a successful Collections publication.
    assert await handler(acquired) == result  # nosec B101
    assert manager.complete_job(acquired["id"], result=result, enforce=False)  # nosec B101
    assert manager.prune_jobs(  # nosec B101
        statuses=["completed"], older_than_days=0, domain=AUDIO_STUDIO_DOMAIN, job_type=JOB_TYPE_READY_EXPORT,
    ) == 1

    revision = _checked(await client.get(project))["current_revision_id"]
    _checked(await client.request("DELETE", project, json={"base_revision_id": revision}))
    status_path = f"{project}/ready-export/jobs/{admitted['job_id']}"
    exact = _checked(await client.get(status_path))
    assert exact["result"]["artifact_id"] == result["artifact_id"]  # nosec B101
    assert _checked(await client.post(project + "/ready-export", json=request))["job_id"] == admitted["job_id"]  # nosec B101
    assert (await client.post(project + "/ready-export", json={**request, "idempotency_key": uuid4().hex})).status_code == 404  # nosec B101
    archived = _checked(await client.get(project + "/artifacts"))["artifacts"]
    output = next(item for item in archived if item["artifact_id"] == result["artifact_id"])
    assert output["metadata"]["sections"] == expected_pins  # nosec B101
    audio = await client.get(f"{project}/artifacts/{result['artifact_id']}/media")
    assert audio.status_code == 200  # nosec B101
    assert hashlib.sha256(audio.content).hexdigest() == result["content_hash"]  # nosec B101
    assert audio.content[44:44 + 48 * 4] == _wav(channels=2)[44:]  # nosec B101


async def test_ready_job_failure_exposes_only_a_captured_section_and_stable_reason(client):
    project, _ = await _create_section(client)
    take = _take(project)
    _checked(await client.put(_editor(project) + "/ready", json=_ready_body(take.artifact_id, 0)))
    admitted, _ = await _queue_ready(client, project)
    manager = JobManager()
    acquired = manager.acquire_next_job(domain=AUDIO_STUDIO_DOMAIN, queue="default", worker_id="ready-test", lease_seconds=60)
    file = DatabasePaths.get_user_outputs_dir(1) / (take.artifact_id + ".wav")
    file.unlink()
    with pytest.raises(AudioStudioJobError) as error:
        await build_audio_studio_job_handler()(acquired)
    assert manager.fail_job(  # nosec B101
        acquired["id"], error=str(error.value), error_code=error.value.failure_code, retryable=False, enforce=False,
    )
    job = _checked(await client.get(f"{project}/ready-export/jobs/{admitted['job_id']}"))
    assert job["result"] == {"status": "failed", "reason": "source_missing", "section_id": SECTION_ID}  # nosec B101
