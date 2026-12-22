"""Native audio stage admission, lease fencing and interrupted handoff controls."""

from __future__ import annotations

import asyncio
import shutil
import subprocess  # nosec B404 - runs local ffmpeg with fixed arguments and a temporary output path.
import wave
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.audio import audio_jobs
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import audio_jobs_worker as worker
from tldw_Server_API.tests.AudioJobs.test_audio_worker_smoke import _AnalysisAdapter, _run_worker_until

pytestmark = pytest.mark.integration


@pytest.fixture(params=("sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)))
def ledger(request, monkeypatch, tmp_path):
    if request.param == "postgres":
        jm = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        jm = JobManager(backend="sqlite", db_path=tmp_path / "audio.db")
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
    return jm


def claim(jm, kind="audio_convert", queue="default", worker_id="audio-worker"):
    root = jm.create_job(
        domain="audio",
        queue=queue,
        job_type=kind,
        owner_user_id="17",
        batch_group="pipeline-17",
        payload={"fixture": "stage"},
    )
    job = jm.acquire_next_job(domain="audio", queue=queue, worker_id=worker_id, lease_seconds=60)
    assert job["uuid"] == root["uuid"]
    return job


def expire(jm, job):
    marker = "%s" if jm.backend == "postgres" else "?"
    with closing(jm._connect()) as conn, closing(conn.cursor()) as cur:
        cur.execute(f"UPDATE jobs SET leased_until='2000-01-01 00:00:00' WHERE id={marker}", (job["id"],))  # nosec B608
        conn.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,queue,next_type,identity",
    [
        ("audio_convert", "default", "audio_transcribe", "audio-worker"),
        ("audio_transcribe", "transcribe", "audio_store", "audio-gpu-worker"),
    ],
)
async def test_expired_attempt_cannot_publish_a_successor(ledger, kind, queue, next_type, identity):
    row = claim(ledger, kind, queue, identity)
    expire(ledger, row)
    await worker.hand_off(ledger, row, next_type, {"transcript": "original"}, worker_id=identity)
    assert ledger.list_jobs(domain="audio", owner_user_id="17", job_type=next_type) == []
    assert ledger.get_job(row["id"])["status"] == "processing"


@pytest_asyncio.fixture
async def audio_usage(tmp_path, monkeypatch):
    """Run the worker's admission and accounting against an isolated user profile."""
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Usage import audio_quota, quota_resolver
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'usage.db'}"})
    pool = DatabasePool(settings)

    async def usage_pool():
        return pool

    try:
        await pool.initialize()
        await create_authnz_test_user(pool, user_id=17, username="speaker", email="speaker@example.test")
        profiles = UserProfileOverridesRepo(pool)
        await profiles.ensure_tables()
        await profiles.upsert_override(user_id=17, key="limits.audio_concurrent_jobs", value=2, updated_by=17)
        monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "true")
        monkeypatch.setattr(quota_resolver, "_cache", {})
        monkeypatch.setattr(audio_quota, "get_db_pool", usage_pool)
        monkeypatch.setattr(audio_quota, "user_quota", partial(quota_resolver.user_quota, db_pool=pool))
        assert (await worker.get_limits_for_user(17))["concurrent_jobs"] == 2
        yield pool
    finally:
        await pool.close()


@pytest.fixture(params=[".flac", ".wav"])
def pipeline_source(request, ledger, monkeypatch):
    """Point independently constructed workers at the same isolated Jobs ledger as the route."""
    if ledger.backend == "postgres":
        monkeypatch.setenv("JOBS_DB_URL", ledger.db_url)
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_DB_PATH", str(ledger.db_path))
    extension = request.param
    monkeypatch.setenv("AUDIO_JOBS_GPU_TRANSCRIBE", "true" if extension == ".flac" else "false")
    # The production media allowlist includes the system temp root even with a custom pytest basetemp.
    media = TemporaryDirectory(prefix="audio-handoff-")
    request.addfinalizer(media.cleanup)
    path = Path(media.name).resolve() / ("speech" + extension)
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "The audio conversion integration requires ffmpeg"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.12",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(path),
        ],
        check=True,
    )  # nosec B603
    return path


@pytest.mark.asyncio
async def test_mounted_audio_pipeline_preserves_input_and_stores_real_analysis(
    ledger, pipeline_source, audio_usage, monkeypatch
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio
    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
    from tldw_Server_API.app.services import audio_transcribe_gpu_worker as gpu_worker

    path = pipeline_source
    gpu = path.suffix == ".flac"
    original = path.read_bytes()
    app = FastAPI()
    app.include_router(audio_jobs.router, prefix="/api/v1/audio")
    app.dependency_overrides[audio_jobs.get_request_user] = lambda: SimpleNamespace(id=17)
    app.dependency_overrides[audio_jobs.get_job_manager] = lambda: ledger
    adapter = _AnalysisAdapter()
    called = []

    def get_adapter(provider):
        called.append(provider)
        return adapter

    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=get_adapter))
    monkeypatch.setattr(summarization, "load_and_log_configs", lambda: {"openai_api": {"model": "analysis-fixture"}})

    stt_paths = []

    def stt(wav_path, model, language, **kwargs):
        assert model == "whisper-1"
        with wave.open(str(wav_path), "rb") as result:
            assert (result.getnchannels(), result.getframerate(), result.getsampwidth()) == (1, 16000, 2)
            assert result.getnframes() > 0
        stt_paths.append(Path(wav_path))
        return {"text": "A local audio fixture.", "segments": [{"Text": "A local audio fixture."}]}

    monkeypatch.setattr(audio, "run_stt_job_via_registry", stt)
    with TestClient(app) as client:
        submitted = client.post(
            "/api/v1/audio/jobs/submit",
            json={
                "local_path": str(path),
                "model": "whisper-1",
                "perform_chunking": True,
                "perform_analysis": True,
                "api_name": "openai",
            },
        )
    assert submitted.status_code == 200, submitted.text
    source_id = submitted.json()["id"]

    def settled():
        return ledger.get_job(source_id)["retry_count"] or any(
            j["job_type"] == "audio_store" and j["status"] == "completed"
            for j in ledger.list_jobs(domain="audio", owner_user_id="17")
        )

    stop_gpu = asyncio.Event()
    gpu_task = asyncio.create_task(gpu_worker.run_audio_transcribe_gpu_worker(stop_gpu)) if gpu else None
    try:
        await _run_worker_until(worker, settled, seconds=20)  # five stages; slow Windows disks
    finally:
        stop_gpu.set()
        if gpu_task is not None:
            await asyncio.wait_for(gpu_task, timeout=10)
    stages = ledger.list_jobs(domain="audio", owner_user_id="17")
    assert {(j["job_type"], j["status"], j["retry_count"]) for j in stages} == {
        (kind, "completed", 0)
        for kind in ("audio_convert", "audio_transcribe", "audio_chunk", "audio_analyze", "audio_store")
    }
    assert [j["queue"] for j in stages if j["job_type"] == "audio_transcribe"] == ["transcribe" if gpu else "default"]
    assert len(stages) == 5
    assert await audio_usage.fetchval("SELECT SUM(jobs_started) FROM audio_usage_daily WHERE user_id = 17") == 5
    assert stt_paths == [path.with_suffix(".wav")]
    assert path.read_bytes() == original
    stored = next(j for j in stages if j["job_type"] == "audio_store")["result"]["payload"]
    assert stored["analysis"] == "Model analysis." and stored["chunks"]
    assert called == ["openai"]
    assert [req["messages"][0]["content"] for req in adapter.requests] == ["A local audio fixture."]


def test_transaction_interruption_and_accepted_lease_replay(ledger, monkeypatch):
    """Raise after native child admission, then lose the response after a real commit."""
    from tldw_Server_API.app.core.Jobs.audio_stages import AudioStageSuccessor

    source = claim(ledger)
    payload = {"wav_path": "ordinary.wav", "model": "fixture"}
    original = AudioStageSuccessor.resolve

    class Interrupted(BaseException):
        pass

    def interrupt(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.row is not None:
            raise Interrupted()

    def advance(manager, job, queue="transcribe"):
        return manager.complete_audio_stage(
            job,
            worker_id="audio-worker",
            next_type="audio_transcribe",
            queue=queue,
            payload=payload,
            result={"quality": "fixture"},
        )

    monkeypatch.setattr(AudioStageSuccessor, "resolve", interrupt)
    with pytest.raises(Interrupted):
        advance(ledger, source)
    assert ledger.get_job(source["id"])["status"] == "processing"
    assert ledger.list_jobs(domain="audio", job_type="audio_transcribe") == []

    expire(ledger, source)
    assert ledger.recover_expired_lease(source["id"], str(source["lease_id"]))
    replacement = ledger.acquire_next_job(domain="audio", queue="default", worker_id="audio-worker", lease_seconds=60)
    assert replacement["uuid"] == source["uuid"] and replacement["lease_id"] != source["lease_id"]
    monkeypatch.setattr(AudioStageSuccessor, "resolve", original)
    assert advance(ledger, source) is None
    accepted = advance(ledger, replacement)
    assert accepted and accepted["queue"] == "transcribe"
    # A restarted worker has forgotten the first response and has a different routing preference.
    restarted = JobManager(backend=ledger.backend, db_url=ledger.db_url, db_path=ledger.db_path)
    with monkeypatch.context() as after_restart:
        after_restart.setenv("JOBS_MAX_JSON_BYTES", "1")
        assert advance(restarted, replacement, queue="default") == accepted
    assert advance(restarted, source) is None
    (child,) = restarted.list_jobs(domain="audio", job_type="audio_transcribe", owner_user_id="17")
    assert (child["id"], child["queue"], child["payload"], child["batch_group"]) == (
        accepted["id"],
        "transcribe",
        payload,
        "pipeline-17",
    )
    completed = restarted.get_job(source["id"])
    assert completed["status"] == "completed" and completed["result"] == {"quality": "fixture"}
    assert completed["completion_token"] == str(replacement["lease_id"])


def test_pre_upgrade_enqueued_stage_is_adopted_across_routing_change(ledger):
    root = claim(ledger)
    legacy = ledger.create_job(
        domain="audio",
        queue="transcribe",
        job_type="audio_transcribe",
        owner_user_id="17",
        batch_group="pipeline-17",
        payload={"wav_path": "prior.wav"},
        idempotency_key=f"audio-stage:{root['id']}:audio_transcribe",
    )
    row = ledger.complete_audio_stage(
        root, worker_id="audio-worker", next_type="audio_transcribe", queue="default", payload={"wav_path": "new.wav"}
    )
    assert row["uuid"] == legacy["uuid"]
    (accepted,) = ledger.list_jobs(domain="audio", job_type="audio_transcribe")
    assert accepted["payload"] == {"wav_path": "prior.wav"}
    assert ledger.get_job(root["id"])["status"] == "completed"


def test_handoff_rejects_unrelated_row_at_successor_identity(ledger):
    import uuid

    parent = claim(ledger)
    child_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"tldw:audio-stage:{parent['uuid']}")
    ledger.create_job(
        job_uuid=child_uuid,
        domain="audio",
        queue="default",
        job_type="audio_store",
        owner_user_id="17",
        batch_group="other pipeline",
        payload={},
    )
    with pytest.raises(ValueError, match="conflicting successor"):
        ledger.complete_audio_stage(
            parent, worker_id="audio-worker", next_type="audio_transcribe", queue="default", payload={}
        )
    assert ledger.get_job(parent["id"])["status"] == "processing"
    assert ledger.list_jobs(domain="audio", job_type="audio_transcribe") == []


def test_concurrent_handoff_replays_one_successor_for_the_correct_source(ledger):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    source = claim(ledger)

    def advance(job, worker_id="audio-worker"):
        return ledger.complete_audio_stage(
            job, worker_id=worker_id, next_type="audio_transcribe", queue="default", payload={"wav_path": "source.wav"}
        )

    assert advance(source, worker_id="other-worker") is None
    assert advance({**source, "uuid": "11111111-1111-4111-8111-111111111111"}) is None
    with pytest.raises(ValueError, match="owner"):
        advance({**source, "owner_user_id": "18"})
    assert ledger.get_job(source["id"])["status"] == "processing"
    barrier = Barrier(2, timeout=5)

    def race():
        barrier.wait()
        return advance(source)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(race) for _ in range(2)]
        first, second = [future.result(timeout=10) for future in futures]
    assert first == second
    (child,) = ledger.list_jobs(domain="audio", job_type="audio_transcribe")
    assert (first["uuid"], first["owner_user_id"]) == (child["uuid"], "17")


def test_accepted_handoff_retains_the_archived_child(ledger, monkeypatch):
    root = claim(ledger)

    def advance():
        return ledger.complete_audio_stage(
            root,
            worker_id="audio-worker",
            next_type="audio_transcribe",
            queue="default",
            payload={"wav_path": "retained.wav"},
        )

    accepted = advance()
    child = ledger.acquire_next_job(domain="audio", queue="default", worker_id="next", lease_seconds=60)
    assert child["uuid"] == accepted["uuid"]
    assert ledger.complete_job(
        child["id"], worker_id="next", lease_id=str(child["lease_id"]), completion_token=str(child["lease_id"])
    )
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    assert ledger.prune_jobs(older_than_days=0, domain="audio", job_type="audio_transcribe") == 1
    assert advance() == accepted
    assert ledger.list_jobs(domain="audio", job_type="audio_transcribe") == []


@pytest.mark.pg_jobs
def test_handoff_obeys_postgres_owner_context(pg_temp_db, monkeypatch):
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    dsn = pg_temp_db["dsn"]
    admin = JobManager(backend="postgres", db_url=dsn)
    source = claim(admin)
    monkeypatch.setenv("JOBS_DB_URL", dsn)
    _, restricted = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(dsn)
    manager = JobManager(backend="postgres", db_url=restricted)

    def advance():
        return manager.complete_audio_stage(
            source,
            worker_id="audio-worker",
            next_type="audio_transcribe",
            queue="default",
            payload={"wav_path": "scoped.wav"},
        )

    for owner in ("18", None):
        with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="audio", owner_user_id=owner):
            assert advance() is None
    with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="audio", owner_user_id="17"):
        child = advance()
        assert child["owner_user_id"] == "17"
        assert advance() == child
