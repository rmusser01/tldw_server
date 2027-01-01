"""Exercise audiobook ownership and publication with native Jobs and Collections."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError, TTSProviderUnavailableError
from tldw_Server_API.app.services import audiobook_jobs_worker as worker

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setenv("AUDIOBOOK_ARTIFACT_QUOTA_MB", "1")
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = CollectionsDatabase(1, backend=backend)
        jm = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
        db = CollectionsDatabase(1)
        assert db.backend_type.value == "sqlite"
        jm = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite")
    monkeypatch.setattr(worker, "CollectionsDatabase", lambda _owner: db)
    monkeypatch.setattr(worker, "JobManager", lambda: jm)
    monkeypatch.setattr(worker, "can_start_job", AsyncMock(return_value=(True, None)))
    monkeypatch.setattr(worker, "increment_jobs_started", AsyncMock())
    monkeypatch.setattr(worker, "finish_job", AsyncMock())
    yield jm, db
    db.close()
    if request.param == "postgres":
        backend.get_pool().close_all()


@pytest.fixture
def audiobooks(stores, monkeypatch):
    """Use the worker's job manager when checking API views of the same job."""
    from tldw_Server_API.app.api.v1.endpoints.audio import audiobooks as endpoint

    jm, _db = stores
    monkeypatch.setattr(endpoint, "_get_job_manager", lambda: jm)
    return endpoint


def submit(jm, text="Hello.", source=None, **options):
    return jm.create_job(
        domain=worker.DOMAIN, queue="default", job_type=worker.JOB_TYPE,
        owner_user_id="1", max_retries=3,
        payload={"project_id": "same-label", "metadata": {"tts_model": "kitten-tts"},
                 "source": source or {"input_type": "txt", "raw_text": text},
                 "output": {"formats": ["mp3"], "per_chapter": True}, **options},
    )["id"]


def acquire(jm, owner="one", seconds=60):
    return jm.acquire_next_job(domain=worker.DOMAIN, queue="default", worker_id=owner, lease_seconds=seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["   \n", "[[chapter:title=Empty]]"])
async def test_poll_continues_after_invalid_source(stores, monkeypatch, content):
    jm, db = stores
    upload = DatabasePaths.get_user_temp_outputs_dir(1) / "source.txt"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_text(content)
    bad = submit(jm, source={"input_type": "txt", "upload_id": str(upload)})
    good = submit(jm)
    stop = asyncio.Event()

    async def generate(**kwargs):
        stop.set()
        return b"audio", None, {}

    monkeypatch.setattr(worker, "_generate_tts_audio", generate)
    await asyncio.wait_for(worker.run_audiobook_jobs_worker(stop), timeout=15)
    assert [jm.get_job(i)["status"] for i in (bad, good)] == ["failed", "completed"]
    assert worker.finish_job.await_count == 2
    assert db.list_output_artifacts(job_id=bad)[1] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "state"), [("validation", "failed"), ("provider", "queued"), ("setup", "queued")])
async def test_job_failure_releases_one_slot(stores, audiobooks, monkeypatch, failure, state):
    jm, db = stores
    job_id = submit(jm)
    if failure == "setup":
        def fail_setup(_owner):
            raise OSError("temporary storage")
        monkeypatch.setattr(worker, "CollectionsDatabase", fail_setup)
    else:
        error = TTSInvalidInputError("invalid text") if failure == "validation" else TTSProviderUnavailableError("private-provider-diagnostic")
        monkeypatch.setattr(worker, "_generate_tts_audio", AsyncMock(side_effect=error))
    await worker.process_audiobook_job(acquire(jm), job_manager=jm, worker_id="one")
    row = jm.get_job(job_id)
    assert row["status"] == state
    if failure == "provider":
        assert "private-provider-diagnostic" not in str(row)
        assert "TTSProviderUnavailableError" in str(row.get("last_error"))
    worker.finish_job.assert_awaited_once_with(1)
    assert all(audiobooks._project_row_to_info(project).status == state for project in db.list_audiobook_projects())


@pytest.mark.asyncio
async def test_slow_tts_renews_the_live_lease(stores, monkeypatch):
    jm, _db = stores
    monkeypatch.setenv("JOBS_LEASE_SECONDS", "2")
    job_id = submit(jm)
    observed = []

    async def generate(**kwargs):
        await asyncio.sleep(2.2)
        observed.append(await asyncio.to_thread(acquire, jm, "two", 2))
        return b"audio", None, {}

    monkeypatch.setattr(worker, "_generate_tts_audio", generate)
    await worker.process_audiobook_job(acquire(jm, seconds=2), job_manager=jm, worker_id="one")
    assert observed == [None]
    assert jm.get_job(job_id)["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["release", "cancel", "before_ack"])
async def test_replay_preserves_chapter_audio_and_publication(stores, audiobooks, monkeypatch, interruption):
    jm, db = stores
    job_id = submit(jm, "[[chapter:id=one]]\nFirst.\n[[chapter:id=two]]\nSecond.")
    job = acquire(jm)
    calls = []

    async def generate(*, text, **kwargs):
        calls.append(text.strip())
        if len(calls) == 2 and interruption in {"release", "cancel"}:
            if interruption == "cancel":
                assert jm.cancel_job(job_id)
            else:
                assert jm.release_job(job_id, worker_id="one", lease_id=job["lease_id"], enforce=True)
            return b"stale", None, {}
        return text.strip().encode(), None, {}

    with monkeypatch.context() as m:
        if interruption == "before_ack":
            def lose_ack(*args, **kwargs):
                return jm.release_job(job_id, worker_id="one", lease_id=job["lease_id"], enforce=True)
            m.setattr(jm, "complete_job", lose_ack)
        m.setattr(worker, "_generate_tts_audio", generate)
        await worker.process_audiobook_job(job, job_manager=jm, worker_id="one")
    count = 2 if interruption == "before_ack" else 1
    assert db.list_output_artifacts(job_id=job_id)[1] == count
    if interruption == "cancel":
        assert jm.get_job(job_id)["status"] != "completed"
        assert audiobooks._project_row_to_info(db.list_audiobook_projects()[0]).status == "cancelled"
        return
    monkeypatch.setattr(worker, "_generate_tts_audio", generate)
    await worker.process_audiobook_job(acquire(jm, "two"), job_manager=jm, worker_id="two")
    assert calls.count("First.") == 1
    assert calls.count("Second.") == (2 if interruption == "release" else 1)
    assert jm.get_job(job_id)["status"] == "completed"
    [project] = db.list_audiobook_projects()
    assert len(db.list_audiobook_chapters(project_id=project.id)) == 2
    assert len(db.list_audiobook_artifacts(project_id=project.id)) == 2
    rows, total = db.list_output_artifacts(job_id=job_id)
    assert total == 2
    outputs = DatabasePaths.get_user_outputs_dir(1)
    assert {(outputs / row.storage_path).read_bytes() for row in rows} == {b"First.", b"Second."}
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 13


def test_live_quota_and_atomic_publication(stores, monkeypatch):
    _jm, db = stores
    project = db.create_audiobook_project(project_id="q", title="Q", source_ref=None, status="processing", settings_json=None)
    outputs = DatabasePaths.get_user_outputs_dir(1)
    outputs.mkdir(parents=True, exist_ok=True)

    def publish(name, quota, rendezvous=None):
        (outputs / name).write_bytes(b"audio")
        if rendezvous is not None:
            rendezvous.wait(timeout=10)
        return worker._create_output_and_link(
            db, output_type=worker.OUTPUT_TYPE_AUDIO, title=name, format_="mp3", storage_path=name,
            metadata_json=None, job_id=23, project_db_id=project.id, outputs_dir=outputs, quota_tracker=quota,
        )

    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish, name, worker.AudiobookArtifactQuota(7), barrier) for name in ("one", "two")]
        results = [f.exception() for f in futures]
    assert sum(isinstance(error, worker.AudiobookJobError) for error in results) == 1
    [winner] = db.list_audiobook_artifacts(project_id=project.id)
    winner_row = db.get_output_artifact(winner.output_id)
    assert publish(winner_row.storage_path, worker.AudiobookArtifactQuota(7)).id == winner.output_id
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 5
    assert db.list_output_artifacts(job_id=23)[1] == len(db.list_audiobook_artifacts(project_id=project.id)) == 1

    def fail_link(*args, **kwargs):
        raise OSError("link write failed")

    monkeypatch.setattr(db, "create_audiobook_artifact", fail_link)
    with pytest.raises(OSError, match="link write failed"):
        publish("link-failure", worker.AudiobookArtifactQuota(20))
    assert not (outputs / "link-failure").exists()
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 5
    assert db.list_output_artifacts(job_id=23)[1] == 1


class _ChapterSpeech:
    """Keep request construction and chapter spooling real, replacing only speech synthesis."""

    def __init__(self, *, failure: bool = False):
        self.failure = failure
        self.requests = []

    async def generate_speech(self, request, *, user_id, **kwargs):
        self.requests.append((request.input, user_id))
        if self.failure:
            raise TTSInvalidInputError("invalid")
        yield b"aud"
        yield b"io"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True], ids=["complete", "fail"])
async def test_cancel_at_ack_wins(stores, monkeypatch, failure):
    jm, db = stores
    job_id = submit(jm)
    name = "fail_job" if failure else "complete_job"
    original = getattr(jm, name)
    results = []

    def cancel_then_ack(*args, **kwargs):
        assert jm.cancel_job(job_id)
        result = original(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(jm, name, cancel_then_ack)
    speech = _ChapterSpeech(failure=failure)

    async def get_speech():
        return speech

    monkeypatch.setattr(worker, "get_tts_service_v2", get_speech)
    await worker.process_audiobook_job(acquire(jm), job_manager=jm, worker_id="one")
    assert speech.requests == [("Hello.", 1)]
    assert results == [False]
    assert jm.get_job(job_id)["status"] == "cancelled"
    assert db.list_audiobook_projects()[0].status != "completed"



@pytest.mark.parametrize("operation", ["complete", "fail"])
@pytest.mark.parametrize("strict", [False, True], ids=["existing-enforce", "live-lease"])
def test_terminal_ack_checks_expiry_only_when_requested(stores, operation, strict):
    jm, _db = stores
    job_id = submit(jm)
    job = acquire(jm)
    conn = jm._connect()
    try:
        with conn:
            if jm.backend == "postgres":
                with conn.cursor() as cur:
                    cur.execute("UPDATE jobs SET leased_until = CURRENT_TIMESTAMP - INTERVAL '1 second' WHERE id = %s", (job_id,))
            else:
                conn.execute("UPDATE jobs SET leased_until = datetime('now', '-1 second') WHERE id = ?", (job_id,))
    finally:
        conn.close()
    ack = {"worker_id": "one", "lease_id": job["lease_id"], "completion_token": job["lease_id"],
           "expected_uuid": job["uuid"], "enforce": True}
    if strict:
        ack["require_live_lease"] = True
    if operation == "complete":
        accepted = jm.complete_job(job_id, result={"ok": True}, **ack)
        terminal = "completed"
    else:
        accepted = jm.fail_job(job_id, error="invalid source", retryable=False, **ack)
        terminal = "failed"
    assert accepted is (not strict)
    assert jm.get_job(job_id)["status"] == ("processing" if strict else terminal)


@pytest.mark.asyncio
async def test_saved_source_plan_survives_upload_removal(stores, monkeypatch):
    jm, db = stores
    path = DatabasePaths.get_user_temp_outputs_dir(1) / "book.txt"
    path.write_text("[[chapter:id=one]]\nFirst.\n[[chapter:id=two]]\nSecond.", encoding="utf-8")
    job_id = submit(jm, source={"input_type": "txt", "upload_id": str(path)})
    lease = acquire(jm)
    calls = []

    async def pause_after_first(*, text, **kwargs):
        calls.append(text.strip())
        if len(calls) == 2:
            jm.release_job(job_id, worker_id="one", lease_id=lease["lease_id"], enforce=True)
            path.unlink()
        return text.strip().encode(), None, {}

    monkeypatch.setattr(worker, "_generate_tts_audio", pause_after_first)
    await worker.process_audiobook_job(lease, job_manager=jm, worker_id="one")
    await worker.process_audiobook_job(acquire(jm, "two"), job_manager=jm, worker_id="two")
    assert jm.get_job(job_id)["status"] == "completed"
    assert calls == ["First.", "Second.", "Second."]
    assert db.list_output_artifacts(job_id=job_id)[1] == 2


@pytest.mark.asyncio
async def test_provider_work_stops_when_renewal_loses_lease(stores, monkeypatch):
    jm, db = stores
    monkeypatch.setenv("JOBS_LEASE_SECONDS", "2")
    job_id = submit(jm)
    lease = acquire(jm, seconds=2)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(**kwargs):
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()

    monkeypatch.setattr(worker, "_generate_tts_audio", slow)
    task = asyncio.create_task(worker.process_audiobook_job(lease, job_manager=jm, worker_id="one"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert jm.release_job(job_id, worker_id="one", lease_id=lease["lease_id"], enforce=True)
        await asyncio.wait_for(asyncio.shield(task), timeout=3)
        assert cancelled.is_set()
        assert db.list_output_artifacts(job_id=job_id)[1] == 0
        worker.finish_job.assert_awaited_once_with(1)
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["soft", "hard"])
async def test_replay_honors_output_retirement(stores, monkeypatch, removal):
    jm, db = stores
    job_id = submit(jm, "[[chapter:id=one]]\nFirst.\n[[chapter:id=two]]\nSecond.")
    lease = acquire(jm)
    calls = 0

    async def pause(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            jm.release_job(job_id, worker_id="one", lease_id=lease["lease_id"], enforce=True)
        return b"audio", None, {}

    monkeypatch.setattr(worker, "_generate_tts_audio", pause)
    await worker.process_audiobook_job(lease, job_manager=jm, worker_id="one")
    [first], _ = db.list_output_artifacts(job_id=job_id)
    assert db.delete_output_artifact(first.id, hard=removal == "hard")
    await worker.process_audiobook_job(acquire(jm, "two"), job_manager=jm, worker_id="two")
    assert jm.get_job(job_id)["status"] == "failed"
    assert db.list_output_artifacts(job_id=job_id)[1] == 0
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 0


@pytest.mark.asyncio
async def test_old_api_project_with_only_a_chapter_is_reused(stores, audiobooks, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    jm, db = stores
    request = audiobooks.AudiobookJobRequest(project_title="Book",
        source={"input_type": "txt", "raw_text": "First chapter."},
        output={"formats": ["mp3"], "merge": False, "per_chapter": True}, chapters=[{"chapter_id": "ch_001", "include": True}], tts_model="kitten-tts",
    )
    recorded = await audiobooks.create_audiobook_job(request, User(id=1, username="reader"))
    project = db.create_audiobook_project(project_id=recorded.project_id, title="Book", source_ref=None,
                                          status="processing", settings_json="{}")
    chapter = db.create_audiobook_chapter(project_id=project.id, chapter_index=0, title="Chapter",
                                          start_offset=0, end_offset=14, voice_profile_id=None, speed=None, metadata_json="{}")
    monkeypatch.setattr(worker, "_generate_tts_audio", AsyncMock(return_value=(b"audio", None, {})))
    await worker.process_audiobook_job(acquire(jm), job_manager=jm, worker_id="one")
    assert jm.get_job(recorded.job_id)["status"] == "completed", jm.get_job(recorded.job_id).get("last_error") or jm.get_job(recorded.job_id).get("error_message")
    [reused] = db.list_audiobook_projects()
    assert reused.id == project.id
    assert [row.id for row in db.list_audiobook_chapters(project_id=project.id)] == [chapter.id]


@pytest.mark.asyncio
async def test_status_storage_failure_after_ack_cleans_stages(stores, audiobooks, monkeypatch):
    jm, db = stores
    job_id = submit(jm)
    lease = acquire(jm)
    update = db.update_audiobook_project_status

    def fail_completed(*args, **kwargs):
        if kwargs["status"] == "completed":
            raise OSError("late local write")
        return update(*args, **kwargs)

    def unexpected_failure(*args, **kwargs):
        pytest.fail("completed job must never be failed")

    speech = _ChapterSpeech()

    async def get_speech():
        return speech

    monkeypatch.setattr(db, "update_audiobook_project_status", fail_completed)
    monkeypatch.setattr(jm, "fail_job", unexpected_failure)
    monkeypatch.setattr(worker, "get_tts_service_v2", get_speech)
    await worker.process_audiobook_job(lease, job_manager=jm, worker_id="one")
    assert speech.requests == [("Hello.", 1)]
    assert jm.get_job(job_id)["status"] == "completed"
    [project] = db.list_audiobook_projects()
    assert audiobooks._project_row_to_info(project).status == "completed"
    assert not (DatabasePaths.get_user_temp_outputs_dir(1) / f".audiobook-{lease['uuid']}").exists()
    worker.finish_job.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_ambiguous_legacy_projects_remain_untouched(stores, monkeypatch):
    jm, db = stores
    job_id = submit(jm, project_id="abk_a12345678901")
    old = [db.create_audiobook_project(project_id="abk_a12345678901", title="old", source_ref=None,
                                       status="processing", settings_json="{}") for _ in range(2)]
    generate = AsyncMock(return_value=(b"audio", None, {}))
    monkeypatch.setattr(worker, "_generate_tts_audio", generate)
    await worker.process_audiobook_job(acquire(jm), job_manager=jm, worker_id="one")
    assert jm.get_job(job_id)["status"] == "failed"
    assert {row.id for row in db.list_audiobook_projects()} == {row.id for row in old}
    assert all(row.status == "processing" for row in db.list_audiobook_projects())
    generate.assert_not_awaited()


@pytest.mark.parametrize("phase", ["quota", "file", "commit", "lost_commit_ack"])
def test_publication_fault_boundaries(stores, monkeypatch, tmp_path, phase):
    from contextlib import contextmanager

    from tldw_Server_API.app.core.Audiobooks.publication import publish_audiobook_output

    _jm, db = stores
    project = db.create_audiobook_project(project_id="f", title="F", source_ref=None, status="processing", settings_json="{}")
    root = DatabasePaths.get_user_outputs_dir(1)
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "chapter").write_bytes(b"audio")

    def publish():
        return publish_audiobook_output(
            db, output_type="audiobook_audio", title="F", format_="mp3", storage_path="chapter",
            metadata_json="{}", job_id=42, project_db_id=project.id, outputs_dir=stage, publish_dir=root,
            quota_tracker=worker.AudiobookArtifactQuota(7),
        )

    def fail(*args, **kwargs):
        raise OSError("injected boundary")

    with monkeypatch.context() as m:
        if phase in {"commit", "lost_commit_ack"}:
            original = db.transaction
            armed = True

            @contextmanager
            def interrupted():
                nonlocal armed
                first, armed = armed, False
                with original() as conn:
                    yield conn
                    if first and phase == "commit":
                        fail()
                if first and phase == "lost_commit_ack":
                    fail()

            m.setattr(db, "transaction", interrupted)
        elif phase == "file":
            m.setattr("tldw_Server_API.app.core.Audiobooks.publication.os.link", fail)
        else:
            m.setattr(db, "update_audiobook_output_usage", fail)
        with pytest.raises(OSError, match="injected boundary"):
            publish()
    committed = phase == "lost_commit_ack"
    assert (root / "chapter").is_file() == committed
    assert db.list_output_artifacts(job_id=42)[1] == len(db.list_audiobook_artifacts(project_id=project.id)) == int(committed)
    assert (db.get_audiobook_output_usage() or 0) == db.recompute_audiobook_output_usage() == (5 if committed else 0)
    assert publish().id == publish().id
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 5


def test_lazy_expiry_preserves_other_audiobook_charges(stores):
    _jm, db = stores
    outputs = DatabasePaths.get_user_outputs_dir(1)
    for title, size, until in (("expired", 7, "2001-01-01"), ("retain", 6, None)):
        (outputs / title).write_bytes(b"x" * size)
        db.create_output_artifact(type_="audiobook_audio", title=title, format_="mp3", storage_path=title,
                                  metadata_json=None, retention_until=until)
    assert db.recompute_audiobook_output_usage() == 13
    assert db.purge_expired_outputs() == 1
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 6


@pytest.mark.asyncio
async def test_project_failure_write_cannot_break_polling(stores, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    jm, db = stores
    first = submit(jm, "bad source")
    next_job = submit(jm, "good source")
    stop = asyncio.Event()
    update = db.update_audiobook_project_status

    async def generate(*, text, **kwargs):
        if text.strip() == "bad source":
            raise TTSInvalidInputError("test invalid input")
        stop.set()
        return b"audio", None, {}

    def fail_failure_status(*args, **kwargs):
        if kwargs["status"] == "failed":
            raise DatabaseError("catalog unavailable")
        return update(*args, **kwargs)

    monkeypatch.setattr(db, "update_audiobook_project_status", fail_failure_status)
    monkeypatch.setattr(worker, "_generate_tts_audio", generate)
    await asyncio.wait_for(worker.run_audiobook_jobs_worker(stop), timeout=10)
    assert [jm.get_job(job_id)["status"] for job_id in (first, next_job)] == ["failed", "completed"]
    assert worker.finish_job.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("charged", [False, True])
async def test_orphaned_legacy_output_is_adopted_without_overwriting(stores, monkeypatch, charged):
    jm, db = stores
    ref = "abk_a12345678901"
    job_id = submit(jm, project_id=ref)
    lease = acquire(jm)
    project = db.create_audiobook_project(project_id=ref, title="old", source_ref=None,
                                          status="processing", settings_json="{}")
    name = f"abk_j{job_id}_p{project.id}_i0_c0_audio.mp3"
    path = DatabasePaths.get_user_outputs_dir(1) / name
    path.write_bytes(b"old bytes")
    row = db.create_output_artifact(type_="audiobook_audio", title="old chapter", format_="mp3",
                                    storage_path=name, job_id=job_id, metadata_json='{"chapter_index":0}')
    db.set_audiobook_output_usage(9 if charged else 0)
    monkeypatch.setattr(worker, "_generate_tts_audio", AsyncMock(return_value=(b"new", None, {})))
    await worker.process_audiobook_job(lease, job_manager=jm, worker_id="one")
    assert jm.get_job(job_id)["status"] == "completed"
    [published], _ = db.list_output_artifacts(job_id=job_id)
    assert published.id == row.id
    [link] = db.list_audiobook_artifacts(project_id=project.id)
    assert link.output_id == row.id
    assert path.read_bytes() == b"old bytes"
    assert db.get_audiobook_output_usage() == db.recompute_audiobook_output_usage() == 9


@pytest.mark.asyncio
async def test_lost_jobs_commit_reply_cleans_checkpoint_and_shows_terminal_status(stores, audiobooks, monkeypatch):
    jm, db = stores
    job_id = submit(jm)
    lease = acquire(jm)
    complete = jm.complete_job

    def lose_reply(*args, **kwargs):
        assert complete(*args, **kwargs)
        raise OSError("lost Jobs acknowledgement")

    monkeypatch.setattr(jm, "complete_job", lose_reply)
    monkeypatch.setattr(worker, "_generate_tts_audio", AsyncMock(return_value=(b"audio", None, {})))
    await worker.process_audiobook_job(lease, job_manager=jm, worker_id="one")
    [project] = db.list_audiobook_projects()
    assert audiobooks._project_row_to_info(project).status == jm.get_job(job_id)["status"] == "completed"
    assert not (DatabasePaths.get_user_temp_outputs_dir(1) / f".audiobook-{lease['uuid']}").exists()


@pytest.mark.asyncio
async def test_cancel_while_opening_storage_closes_acquired_handle(stores, monkeypatch):
    from threading import Event

    jm, db = stores
    submit(jm)
    lease = acquire(jm)
    started, finish = Event(), Event()
    closed = []

    def open_late(_owner):
        started.set()
        finish.wait(timeout=5)
        return db

    monkeypatch.setattr(worker, "CollectionsDatabase", open_late)
    monkeypatch.setattr(db, "close", lambda: closed.append(True))
    task = asyncio.create_task(worker.process_audiobook_job(lease, job_manager=jm, worker_id="one"))
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed == [True]
    worker.finish_job.assert_awaited_once_with(1)
