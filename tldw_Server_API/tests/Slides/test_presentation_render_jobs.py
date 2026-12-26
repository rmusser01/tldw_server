import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Slides_DB_Deps import get_slides_db_for_user
from tldw_Server_API.app.api.v1.endpoints.slides import router as slides_router
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Slides.presentation_rendering import PresentationRenderResult
from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase
from tldw_Server_API.app.services import presentation_render_jobs_worker


def _user_overrides(app: FastAPI, tmp_path: Path) -> None:
    async def _override_user():
        return User(id=1, username="tester", email=None, is_active=True, is_admin=True)

    async def _override_principal(request=None):
        principal = AuthPrincipal(
            kind="user",
            user_id=1,
            api_key_id=None,
            subject="test-user",
            token_type="single_user",
            jti=None,
            roles=["admin"],
            permissions=["media.create", "media.read", "media.update", "media.delete"],
            is_admin=True,
            org_ids=[],
            team_ids=[],
        )
        if request is not None:
            request.state.auth = AuthContext(principal=principal, ip=None, user_agent=None, request_id=None)
        return principal

    async def _override_db():
        db = SlidesDatabase(db_path=tmp_path / "Slides.db", client_id="1")
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[get_request_user] = _override_user
    app.dependency_overrides[get_auth_principal] = _override_principal
    app.dependency_overrides[get_slides_db_for_user] = _override_db


class _FakeCollectionsDB:
    def __init__(self) -> None:
        self.rows = []
        self.list_calls: list[dict[str, object]] = []

    def list_output_artifacts(self, **kwargs):
        self.list_calls.append(dict(kwargs))
        return list(self.rows), len(self.rows)


@pytest.fixture()
def render_jobs_client(tmp_path, monkeypatch):
    user_db_base = tmp_path / "user_dbs"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_db_base))
    jobs_db_path = tmp_path / "jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(jobs_db_path))

    app = FastAPI()
    app.include_router(slides_router, prefix="/api/v1", tags=["slides"])
    _user_overrides(app, tmp_path)
    fake_collections = _FakeCollectionsDB()

    async def _override_collections_db():
        return fake_collections

    app.dependency_overrides[get_collections_db_for_user] = _override_collections_db

    with TestClient(app) as client:
        yield client, jobs_db_path, fake_collections

    app.dependency_overrides.clear()


def _create_presentation(client: TestClient) -> tuple[str, str]:
    response = client.post(
        "/api/v1/slides/presentations",
        json={
            "title": "Deck",
            "theme": "black",
            "slides": [
                {
                    "order": 0,
                    "layout": "title",
                    "title": "Deck",
                    "content": "",
                    "speaker_notes": "Intro narration",
                    "metadata": {},
                }
            ],
            "studio_data": {"origin": "blank"},
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["id"], response.headers["ETag"]


@pytest.mark.parametrize("field", ["manual_duration_ms", "audio_duration_ms"])
@pytest.mark.parametrize("value", ["NaN", "Infinity", -1, True, 300001, "invalid", 10**400])
def test_slide_writes_reject_invalid_render_timing(render_jobs_client, field, value):
    client, _, _ = render_jobs_client
    metadata = {"manual_duration_ms": value} if field == "manual_duration_ms" else {"audio": {"duration_ms": value}}
    payload = {"title": "Deck", "slides": [{"order": 0, "layout": "title", "metadata": {"studio": metadata}}]}
    response = client.post("/api/v1/slides/presentations", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"] in {
        "presentation_render_duration_invalid",
        "presentation_render_duration_too_long",
    }


@pytest.mark.parametrize("format_", ["json", "markdown"])
def test_historical_timing_survives_export_and_reorder(render_jobs_client, tmp_path, format_):
    client, _, _ = render_jobs_client
    presentation_id, _ = _create_presentation(client)
    db = SlidesDatabase(db_path=tmp_path / "Slides.db", client_id="1")
    try:
        row = db.get_presentation_by_id(presentation_id)
        slides = json.loads(row.slides)
        historical = {"timing_mode": "manual", "manual_duration_ms": 300001, "audio": {"duration_ms": "unknown"}}
        slides[0]["metadata"]["studio"] = historical
        db.update_presentation(
            presentation_id=presentation_id, update_fields={"slides": json.dumps(slides)}, expected_version=row.version,
        )
    finally:
        db.close_connection()
    url = f"/api/v1/slides/presentations/{presentation_id}"
    current = client.get(url)
    assert current.status_code == 200
    exported = client.get(url + "/export", params={"format": format_})
    assert exported.status_code == 200, exported.text
    if format_ == "json":
        exported_studio = exported.json()["slides"][0]["metadata"]["studio"]
        assert {key: exported_studio[key] for key in historical} == historical
    reordered = client.post(url + "/reorder", json={"order": [0]}, headers={"If-Match": current.headers["ETag"]})
    assert reordered.status_code == 200, reordered.text
    studio = reordered.json()["slides"][0]["metadata"]["studio"]
    assert {key: studio[key] for key in historical} == historical


@pytest.fixture(params=["sqlite", "postgres"])
def render_jobs_store(request, tmp_path, monkeypatch, render_jobs_client):
    """Use native output storage, mounted Jobs submissions and the real render worker."""
    from tldw_Server_API.app.api.v1.endpoints.outputs import router as outputs_router
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.Slides import presentation_rendering as renderer

    client, jobs_db_path, _ = render_jobs_client
    # pytest may reuse a temp directory name after deleting a passed case. Give
    # each parametrization its own database identity for long-lived pool workers.
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / request.node.name / "users"))
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(lambda: backend.get_pool().close_all())
        monkeypatch.setattr(
            CollectionsDatabase,
            "for_user",
            lambda user_id: CollectionsDatabase.from_backend(user_id, backend),
        )

    def outputs_db():
        return CollectionsDatabase.for_user("1")

    # These workers serve a provisioned content store. Cold owner-schema
    # creation across workers is covered separately by TASK-15721.1345.
    with outputs_db():
        pass

    async def get_outputs():
        with outputs_db() as db:
            yield db

    client.app.include_router(outputs_router, prefix="/api/v1")
    client.app.dependency_overrides[get_collections_db_for_user] = get_outputs
    presentation_id, etag = _create_presentation(client)
    monkeypatch.setattr(
        presentation_render_jobs_worker,
        "_create_slides_db",
        lambda user_id: SlidesDatabase(db_path=tmp_path / "Slides.db", client_id=str(user_id)),
    )
    monkeypatch.setattr(renderer, "_render_slide_frame", lambda *args, **kwargs: None)
    monkeypatch.setattr(renderer, "_resolve_ffmpeg_path", lambda: "ffmpeg")
    encodes = []

    def encode(command, *, output_path, timeout_seconds):
        if "concat" in command:
            encodes.append(output_path)
        output_path.write_bytes(f"render {len(encodes)}".encode())

    monkeypatch.setattr(renderer, "_run_ffmpeg_command", encode)

    def enqueue(*, legacy=False):
        response = client.post(
            f"/api/v1/slides/presentations/{presentation_id}/render-jobs",
            json={"format": "mp4"},
            headers={"If-Match": etag},
        )
        assert response.status_code == 202
        manager = JobManager(Path(jobs_db_path))
        job = manager.get_job(int(response.json()["job_id"]))
        if legacy:
            payload = dict(job["payload"])
            payload.pop("render_artifact_version", None)
            created = manager.create_job(
                domain="presentation_render",
                queue="default",
                job_type="presentation_render",
                payload=payload,
                owner_user_id="1",
            )
            return manager.get_job(int(created["id"]))
        return job

    async def process(job):
        return await presentation_render_jobs_worker.process_presentation_render_job(
            job,
            job_manager=JobManager(Path(jobs_db_path)),
        )

    return SimpleNamespace(
        client=client,
        db=outputs_db,
        enqueue=enqueue,
        process=process,
        encodes=encodes,
        out=DatabasePaths.get_user_outputs_dir(1),
        renderer=renderer,
        presentation_id=presentation_id,
    )


@pytest.mark.asyncio
async def test_registration_retry_reuses_completed_bytes_and_distinct_downloads(render_jobs_store, monkeypatch):
    case = render_jobs_store
    first, second = case.enqueue(), case.enqueue()
    first_receipt = await case.process(first)
    with monkeypatch.context() as failure:

        def unavailable(*args, **kwargs):
            raise RuntimeError("registration temporarily unavailable")

        failure.setattr(CollectionsDatabase, "create_output_artifact", unavailable)
        with pytest.raises(RuntimeError, match="registration temporarily unavailable"):
            await case.process(second)
    second_receipt = await case.process(second)
    assert await case.process(first) == first_receipt
    assert len(case.encodes) == 2
    assert second_receipt["output_id"] != first_receipt["output_id"]
    assert [case.client.get(r["download_url"]).content for r in (first_receipt, second_receipt)] == [
        b"render 1",
        b"render 2",
    ]
    with case.db() as db:
        rows, total = db.list_output_artifacts(type_="presentation_render")
        assert total == 2
        assert len({row.title for row in rows}) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", [None, "soft", "hard"])
async def test_completed_legacy_job_reuses_its_original_output(render_jobs_store, removed):
    case = render_jobs_store
    job = case.enqueue(legacy=True)
    (case.out / "legacy.mp4").write_bytes(b"older completed output")
    with case.db() as db:
        row = db.create_output_artifact(
            type_="presentation_render",
            title="Old",
            format_="mp4",
            storage_path="legacy.mp4",
            job_id=job["id"],
            metadata_json=json.dumps(
                {
                    "presentation_id": case.presentation_id,
                    "presentation_version": 1,
                }
            ),
        )
        if removed:
            db.delete_output_artifact(row.id, hard=removed == "hard")
    if removed:
        with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError, match="presentation_render_output_removed"):
            await case.process(job)
    else:
        receipt = await case.process(job)
        assert receipt["output_id"] == row.id
        assert case.client.get(receipt["download_url"]).content == b"older completed output"
    assert not case.encodes


@pytest.mark.asyncio
@pytest.mark.parametrize("version, removed", [(1.0, True), (1.5, False), ("1", False), (True, True)])
async def test_legacy_hard_delete_matches_the_same_typed_version_as_a_live_row(render_jobs_store, version, removed):
    case = render_jobs_store
    job = case.enqueue(legacy=True)
    with case.db() as db:
        for name, metadata in [
            ("malformed", "{"),
            ("wrong-deck", json.dumps({"presentation_id": "another-presentation", "presentation_version": 1})),
            ("typed", json.dumps({"presentation_id": case.presentation_id, "presentation_version": version})),
        ]:
            row = db.create_output_artifact(
                type_="presentation_render", title=name, format_="mp4", storage_path=name + ".mp4",
                job_id=job["id"], metadata_json=metadata,
            )
            assert db.delete_output_artifact(row.id, hard=True)
    if removed:
        with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError, match="presentation_render_output_removed"):
            await case.process(job)
        assert not case.encodes
    else:
        receipt = await case.process(job)
        assert case.client.get(receipt["download_url"]).status_code == 200


@pytest.mark.asyncio
async def test_committed_registration_with_lost_acknowledgement_recovers(render_jobs_store, monkeypatch):
    case = render_jobs_store
    job = case.enqueue()
    create_row = CollectionsDatabase.create_output_artifact
    with monkeypatch.context() as failure:

        def committed_then_raised(db, **kwargs):
            create_row(db, **kwargs)
            raise RuntimeError("acknowledgement lost")

        failure.setattr(CollectionsDatabase, "create_output_artifact", committed_then_raised)
        with pytest.raises(RuntimeError, match="acknowledgement lost"):
            await case.process(job)
    assert len(list(case.out.glob(".presentation-render/*.pending"))) == 1
    receipt = await case.process(job)
    assert not list(case.out.glob(".presentation-render/*.pending"))
    assert len(case.encodes) == 1
    with case.db() as db:
        assert db.get_output_artifact(receipt["output_id"]).job_id == job["id"]


@pytest.mark.parametrize("same_job", [False, True])
def test_concurrent_render_workers_publish_independent_or_idempotent_receipts(
    render_jobs_store,
    same_job,
    monkeypatch,
):
    from concurrent.futures import ThreadPoolExecutor

    case = render_jobs_store
    left = case.enqueue()
    right = left if same_job else case.enqueue()
    barrier = threading.Barrier(2)

    def concurrent_encode(command, *, output_path, timeout_seconds):
        if "concat" in command:
            barrier.wait(20)
        output_path.write_bytes(b"complete concurrent video")

    def process(job):
        return asyncio.run(case.process(job))

    monkeypatch.setattr(case.renderer, "_run_ffmpeg_command", concurrent_encode)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(process, [left, right]))
    assert (a["output_id"] == b["output_id"]) == same_job
    with case.db() as db:
        rows, total = db.list_output_artifacts(type_="presentation_render")
        assert total == (1 if same_job else 2)
        assert {p.name for p in case.out.glob("*.mp4")} == {row.storage_path for row in rows}
    assert not list(case.out.glob(".presentation-render/*.pending"))
    for receipt in (a, b):
        response = case.client.get(receipt["download_url"])
        assert response.status_code == 200
        assert response.content == b"complete concurrent video"


@pytest.mark.parametrize("already_encoding", [False, True])
@pytest.mark.parametrize("lost_acknowledgement", [False, True])
@pytest.mark.parametrize("deletion", ["soft", "hard_keep_file", "hard_remove_file"])
def test_redelivery_respects_a_deleted_render(
    render_jobs_store, monkeypatch, already_encoding, lost_acknowledgement, deletion,
):
    """Acknowledgement loss or an overlapping worker must not revive a deleted output."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.api.v1.endpoints import outputs

    case = render_jobs_store
    job = case.enqueue()
    case.client.app.dependency_overrides[outputs.get_media_db_for_user] = lambda: SimpleNamespace(
        mark_tts_history_artifacts_deleted_for_output=lambda **kwargs: None
    )
    first_registered = []
    create = CollectionsDatabase.create_output_artifact

    def lost_ack(db, **kwargs):
        first_registered.append(create(db, **kwargs))
        raise RuntimeError("acknowledgement lost")

    def run():
        return asyncio.run(case.process(job))

    encoded, release = threading.Event(), threading.Event()
    encode = case.renderer._run_ffmpeg_command

    def wait_for_delete(command, *, output_path, timeout_seconds):
        if "concat" in command:
            encoded.set()
            assert release.wait(15)
        return encode(command, output_path=output_path, timeout_seconds=timeout_seconds)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        if already_encoding:
            monkeypatch.setattr(case.renderer, "_run_ffmpeg_command", wait_for_delete)
            pending = pool.submit(run)
            assert encoded.wait(15)
            # The paused encoder keeps its callback. Let the first delivery finish.
            monkeypatch.setattr(case.renderer, "_run_ffmpeg_command", encode)
        try:
            if lost_acknowledgement:
                with monkeypatch.context() as failure:
                    failure.setattr(CollectionsDatabase, "create_output_artifact", lost_ack)
                    with pytest.raises(RuntimeError, match="acknowledgement lost"):
                        run()
                (row,) = first_registered
            else:
                receipt = run()
                with case.db() as db:
                    row = db.get_output_artifact(receipt["output_id"])
            url = f"/api/v1/outputs/{row.id}"
            params = {"hard": deletion != "soft", "delete_file": deletion == "hard_remove_file"}
            response = case.client.delete(url, params=params)
            assert response.status_code == 200
            assert response.json()["file_deleted"] is params["delete_file"]
            assert case.client.get(url + "/download").status_code == 404
        finally:
            release.set()
        with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError) as removed:
            if pending is None:
                run()
            else:
                pending.result(20)
    assert str(removed.value) == "presentation_render_output_removed"
    assert not removed.value.retryable
    assert len(case.encodes) == (2 if already_encoding else 1)
    with case.db() as db:
        rows, total = db.list_output_artifacts(job_id=job["id"], include_deleted=True)
        expected = [row.id] if deletion == "soft" else []
        assert total == len(expected)
        assert [r.id for r in rows] == expected
    assert {p.name for p in case.out.glob("*.mp4")} == (
        set() if deletion == "hard_remove_file" else {row.storage_path}
    )
    assert not list(case.out.glob(".presentation-render/*.pending"))


@pytest.mark.asyncio
async def test_owner_upgrade_preserves_legacy_deletion_and_rollback(render_jobs_store):
    """A real pre-upgrade row acquires deletion protection without changing its contents."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    case = render_jobs_store
    job = case.enqueue(legacy=True)
    with case.db() as db:
        postgres = db.backend_type == BackendType.POSTGRESQL
        with db.transaction() as conn:
            db.backend.execute(
                "DROP TRIGGER IF EXISTS record_removed_presentation_render ON outputs" if postgres
                else "DROP TRIGGER IF EXISTS record_removed_presentation_render", connection=conn,
            )
            db.backend.execute("DROP TABLE IF EXISTS removed_presentation_renders", connection=conn)
            if postgres:
                db.backend.execute("DROP FUNCTION IF EXISTS public.record_removed_presentation_render()", connection=conn)
        (case.out / "old.mp4").write_bytes(b"old render")
        artifact = db.create_output_artifact(
            type_="presentation_render", title="Draft", format_="mp4", storage_path="old.mp4", job_id=job["id"],
            metadata_json=json.dumps({"presentation_id": case.presentation_id, "presentation_version": 1,
                                      "private_caption": "owner-authored caption"}),
        )
    with case.db() as reopened:
        with pytest.raises(RuntimeError, match="rollback deletion"):
            with reopened.transaction() as conn:
                reopened.backend.execute("DELETE FROM outputs WHERE id=? AND user_id=?", (artifact.id, "1"), connection=conn)
                raise RuntimeError("rollback deletion")
        assert (await case.process(job))["output_id"] == artifact.id
        assert reopened.delete_output_artifact(artifact.id, hard=True)
    with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError, match="presentation_render_output_removed"):
        await case.process(job)
    assert not case.encodes
    assert (case.out / "old.mp4").read_bytes() == b"old render"


@pytest.mark.asyncio
async def test_reused_numeric_output_id_cannot_return_another_jobs_download(render_jobs_store, monkeypatch):
    """Hard deletion can occur between looking up the immutable publication and rechecking its numeric ID."""
    case = render_jobs_store
    job = case.enqueue()
    receipt = await case.process(job)
    (case.out / "independent.mp4").write_bytes(b"independent")
    get_output = CollectionsDatabase.get_output_artifact
    other = []

    def replace_at_readback(db, output_id, *args, **kwargs):
        if not other and output_id == receipt["output_id"]:
            assert db.delete_output_artifact(output_id, hard=True)
            other.append(db.create_output_artifact(
                type_="presentation_render", title="Independent", format_="mp4", storage_path="independent.mp4",
                job_id=job["id"] + 1,
            ))
        return get_output(db, output_id, *args, **kwargs)

    with monkeypatch.context() as switch:
        switch.setattr(CollectionsDatabase, "get_output_artifact", replace_at_readback)
        with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError, match="presentation_render_output_removed"):
            await case.process(job)
    assert case.client.get(f"/api/v1/outputs/{other[0].id}/download").content == b"independent"
    assert len(case.encodes) == 1


def test_submit_render_job_snapshots_current_presentation_version(render_jobs_client):
    client, jobs_db_path, _fake_collections = render_jobs_client
    presentation_id, etag = _create_presentation(client)

    response = client.post(
        f"/api/v1/slides/presentations/{presentation_id}/render-jobs",
        json={"format": "mp4"},
        headers={"If-Match": etag},
    )

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["job_type"] == "presentation_render"
    assert body["presentation_version"] == 1

    job = JobManager(Path(jobs_db_path)).get_job(int(body["job_id"]))
    assert job is not None
    assert job["payload"]["presentation_id"] == presentation_id
    assert job["payload"]["presentation_version"] == 1
    assert job["payload"]["format"] == "mp4"


def test_render_job_endpoints_offload_blocking_calls_and_use_configured_queue(render_jobs_client, monkeypatch):
    client, jobs_db_path, fake_collections = render_jobs_client
    presentation_id, etag = _create_presentation(client)
    monkeypatch.setenv("PRESENTATION_RENDER_JOBS_QUEUE", "presentation-low")
    offloaded_calls: list[str] = []

    async def _fake_to_thread(func, *args, **kwargs):
        offloaded_calls.append(getattr(func, "__name__", repr(func)))
        return func(*args, **kwargs)

    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.slides.asyncio.to_thread", _fake_to_thread)
    fake_collections.rows = [
        type(
            "OutputRow",
            (),
            {
                "id": 7,
                "format": "mp4",
                "type": "presentation_render",
                "title": "Deck Render",
                "metadata_json": json.dumps(
                    {
                        "origin": "presentation_studio",
                        "presentation_id": presentation_id,
                        "presentation_version": 1,
                    }
                ),
            },
        )()
    ]

    create_response = client.post(
        f"/api/v1/slides/presentations/{presentation_id}/render-jobs",
        json={"format": "mp4"},
        headers={"If-Match": etag},
    )

    assert create_response.status_code == 202, create_response.text
    job_id = int(create_response.json()["job_id"])
    job = JobManager(Path(jobs_db_path)).get_job(job_id)
    assert job is not None
    assert job["queue"] == "low"

    status_response = client.get(f"/api/v1/slides/render-jobs/{job_id}")
    assert status_response.status_code == 200, status_response.text

    artifacts_response = client.get(f"/api/v1/slides/presentations/{presentation_id}/render-artifacts")
    assert artifacts_response.status_code == 200, artifacts_response.text

    assert "create_job" in offloaded_calls
    assert "get_job" in offloaded_calls
    assert "list_output_artifacts" in offloaded_calls
    assert fake_collections.list_calls
    assert fake_collections.list_calls[-1]["metadata_presentation_id"] == presentation_id


def test_submit_render_job_rejects_when_rendering_disabled(render_jobs_client, monkeypatch):
    client, _jobs_db_path, _fake_collections = render_jobs_client
    presentation_id, etag = _create_presentation(client)
    monkeypatch.setenv("PRESENTATION_RENDER_ENABLED", "false")

    response = client.post(
        f"/api/v1/slides/presentations/{presentation_id}/render-jobs",
        json={"format": "mp4"},
        headers={"If-Match": etag},
    )

    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "presentation_render_unavailable"


def test_list_render_artifacts_returns_outputs_for_presentation(render_jobs_client):
    client, _jobs_db_path, fake_collections = render_jobs_client
    presentation_id, _etag = _create_presentation(client)
    row = type(
        "OutputRow",
        (),
        {
            "id": 7,
            "format": "mp4",
            "type": "presentation_render",
            "title": "Deck Render",
            "metadata_json": json.dumps(
                {
                    "origin": "presentation_studio",
                    "presentation_id": presentation_id,
                    "presentation_version": 1,
                }
            ),
        },
    )()
    fake_collections.rows = [row]

    response = client.get(f"/api/v1/slides/presentations/{presentation_id}/render-artifacts")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["presentation_id"] == presentation_id
    assert payload["artifacts"][0]["output_id"] == row.id
    assert payload["artifacts"][0]["format"] == "mp4"
    assert payload["artifacts"][0]["download_url"] == f"/api/v1/outputs/{row.id}/download"


def test_collections_output_listing_filters_by_presentation_id_metadata(tmp_path, monkeypatch):
    user_db_base = tmp_path / "user_dbs"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_db_base))
    with CollectionsDatabase.for_user(user_id="1") as collections_db:
        match = collections_db.create_output_artifact(
            job_id=1,
            type_="presentation_render",
            title="Deck A",
            format_="mp4",
            storage_path="deck-a.mp4",
            metadata_json=json.dumps(
                {
                    "origin": "presentation_studio",
                    "presentation_id": "deck-a",
                    "presentation_version": 1,
                }
            ),
        )
        collections_db.create_output_artifact(
            job_id=2,
            type_="presentation_render",
            title="Deck B",
            format_="mp4",
            storage_path="deck-b.mp4",
            metadata_json=json.dumps(
                {
                    "origin": "presentation_studio",
                    "presentation_id": "deck-b",
                    "presentation_version": 1,
                }
            ),
        )

        rows, total = collections_db.list_output_artifacts(
            limit=50,
            offset=0,
            type_="presentation_render",
            metadata_origin="presentation_studio",
            metadata_presentation_id="deck-a",
        )

    assert total == 1
    assert [row.id for row in rows] == [match.id]


def test_render_worker_helpers_have_docstrings():
    helpers = [
        presentation_render_jobs_worker._jobs_manager,
        presentation_render_jobs_worker._coerce_int,
        presentation_render_jobs_worker._build_worker_config,
        presentation_render_jobs_worker._resolve_queue_name,
        presentation_render_jobs_worker._normalize_payload,
        presentation_render_jobs_worker._resolve_user_id,
        presentation_render_jobs_worker._create_slides_db,
    ]

    for helper in helpers:
        assert helper.__doc__ is not None
        assert helper.__doc__.strip()


@pytest.mark.asyncio
async def test_render_worker_persists_output_artifact(monkeypatch, tmp_path):
    user_db_base = tmp_path / "user_dbs"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_db_base))
    jobs_db_path = tmp_path / "jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(jobs_db_path))

    slides_db_path = DatabasePaths.get_slides_db_path(1)
    slides_db = SlidesDatabase(db_path=str(slides_db_path), client_id="1")
    try:
        presentation = slides_db.create_presentation(
            presentation_id=None,
            title="Deck",
            description=None,
            theme="black",
            marp_theme=None,
            settings=None,
            studio_data=json.dumps({"origin": "blank"}),
            template_id=None,
            slides=json.dumps(
                [
                    {
                        "order": 0,
                        "layout": "title",
                        "title": "Deck",
                        "content": "",
                        "speaker_notes": "Intro",
                        "metadata": {},
                    }
                ]
            ),
            slides_text="Deck\nIntro",
            source_type="manual",
            source_ref=None,
            source_query=None,
            custom_css=None,
        )
    finally:
        slides_db.close_connection()

    jm = JobManager(Path(jobs_db_path))
    created = jm.create_job(
        domain="presentation_render",
        queue="default",
        job_type="presentation_render",
        payload={
            "user_id": 1,
            "presentation_id": presentation.id,
            "presentation_version": 1,
            "format": "mp4",
        },
        owner_user_id="1",
    )
    job = jm.get_job(int(created["id"]))
    assert job is not None

    output_file = tmp_path / "rendered.mp4"
    output_file.write_bytes(b"video-bytes")
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda user_id: tmp_path)
    render_kwargs: dict[str, object] = {}

    def _fake_render_presentation_video(**kwargs):
        render_kwargs.update(kwargs)
        return PresentationRenderResult(
            output_format="mp4",
            storage_path="rendered.mp4",
            output_path=output_file,
            byte_size=len(b"video-bytes"),
        )

    monkeypatch.setattr(
        presentation_render_jobs_worker,
        "render_presentation_video",
        _fake_render_presentation_video,
    )

    recorded: dict[str, object] = {}

    class _FakeCollections:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get_output_artifact_by_idempotency_key(self, key, *, include_deleted=False):
            raise KeyError(key)

        def get_output_artifact(self, output_id):
            return SimpleNamespace(
                id=output_id, job_id=job["id"],
                idempotency_key=recorded["idempotency_key"], storage_path=recorded["storage_path"],
            )

        def get_removed_presentation_render_token(self, key, legacy_key=None):
            return None

        def resolve_output_storage_path(self, path):
            return path

        def list_output_artifacts(self, **filters):
            return [], 0

        def create_output_artifact(self, **kwargs):
            recorded.update(kwargs)
            return self.get_output_artifact(99)

    monkeypatch.setattr(
        presentation_render_jobs_worker.CollectionsDatabase,
        "for_user",
        lambda user_id: _FakeCollections(),
    )

    result = await presentation_render_jobs_worker.process_presentation_render_job(
        job,
        job_manager=jm,
        worker_id="test-worker",
    )

    assert result["output_id"] == 99
    assert result["presentation_id"] == presentation.id
    assert result["presentation_version"] == 1
    assert recorded["type_"] == "presentation_render"
    metadata = json.loads(str(recorded["metadata_json"]))
    assert metadata["presentation_id"] == presentation.id
    assert metadata["presentation_version"] == 1
    assert render_kwargs["user_id"] == 1


@pytest.mark.asyncio
async def test_render_worker_rejects_forged_standalone_job_before_snapshot_or_render(
    monkeypatch,
):
    events: list[str] = []

    class _StandaloneSlidesDB:
        def get_presentation_kind(self, presentation_id: str):
            assert presentation_id == "html-deck"
            events.append("kind")
            return SimpleNamespace(content_kind="standalone_html")

        def close_connection(self):
            events.append("close")

    def _snapshot_must_not_load(*_args, **_kwargs):
        events.append("snapshot")
        raise AssertionError("standalone payload must not reach snapshot loading")

    def _render_must_not_start(*_args, **_kwargs):
        events.append("render")
        raise AssertionError("standalone payload must not reach Playwright or ffmpeg")

    monkeypatch.setattr(
        presentation_render_jobs_worker,
        "_create_slides_db",
        lambda _user_id: _StandaloneSlidesDB(),
    )
    monkeypatch.setattr(
        presentation_render_jobs_worker,
        "load_presentation_render_snapshot",
        _snapshot_must_not_load,
    )
    monkeypatch.setattr(
        presentation_render_jobs_worker,
        "render_presentation_video",
        _render_must_not_start,
    )
    job_manager = SimpleNamespace(update_job_progress=lambda *_args, **_kwargs: None)
    forged_job = {
        "id": 77,
        "job_type": "presentation_render",
        "owner_user_id": "1",
        "payload": {
            "user_id": 1,
            "presentation_id": "html-deck",
            "presentation_version": 9,
            "format": "mp4",
        },
    }

    with pytest.raises(
        presentation_render_jobs_worker.PresentationRenderJobError,
        match="operation_not_supported_for_content_kind",
    ):
        await presentation_render_jobs_worker.process_presentation_render_job(
            forged_job,
            job_manager=job_manager,
            worker_id="forged-job-test",
        )

    assert events == ["kind", "close"]


@pytest.mark.parametrize("owner,claimed", [(None, 1), ("2", 1), ("1", True), ("1", 1.5), ("0", 0)])
def test_render_worker_requires_trusted_job_owner(owner, claimed):
    """The payload cannot choose a different user's database or stand in for a job owner."""
    with pytest.raises(presentation_render_jobs_worker.PresentationRenderJobError):
        presentation_render_jobs_worker._resolve_user_id({"owner_user_id": owner}, {"user_id": claimed})


def test_render_worker_scopes_receipt_lookup(monkeypatch, tmp_path):
    """A worker reads the job owner's receipts and restores its previous context."""
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    scopes = []
    open_db = CollectionsDatabase.for_user

    def for_user(user_id):
        scopes.append(get_scope().user_id)
        return open_db(user_id)

    monkeypatch.setattr(CollectionsDatabase, "for_user", for_user)
    with scoped_context(user_id=2):
        presentation_render_jobs_worker._resolve_render_output(1, 1, "job", "key", "deck", 1, "mp4", check_legacy=False)
        assert get_scope().user_id == 2
    assert scopes == [1]
