"""Crash boundaries across the real acquisition worker, Jobs rows, and local model inventory."""

import asyncio
import errno
import hashlib
from configparser import ConfigParser

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service
from tldw_Server_API.app.core.Local_LLM import llamacpp_inventory_service as inventory
from tldw_Server_API.app.core.Local_LLM.llamacpp_acquisition_jobs import (
    LLAMACPP_ACQUISITION_DOMAIN,
    LLAMACPP_ACQUISITION_QUEUE,
    LLAMACPP_DOWNLOAD_JOB_TYPE,
)
from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

CONTENT = b"GGUF\x03\0\0\0" + b"temporary native model fixture"
OTHER = b"GGUF\x03\0\0\0" + b"another native model fixture"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def jobs(request, tmp_path):
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"], enforce_leases=True)
    return JobManager(db_path=tmp_path / "jobs.db", backend="sqlite", enforce_leases=True)


@pytest.fixture
def acquisition(monkeypatch, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    config = tmp_path / "config.txt"
    config.write_text(f"[LlamaCpp]\nmodels_dir = {models}\nallowed_paths = {models}\nregistered_model_paths = \n")

    def read_inventory():
        parser = ConfigParser()
        parser.read(config)
        return dict(parser["LlamaCpp"])

    monkeypatch.setattr(inventory.setup_manager, "get_config_file_path", lambda: config)
    monkeypatch.setattr(inventory, "_read_saved_config", read_inventory)
    monkeypatch.setattr(inventory, "refresh_config_cache", lambda: None)
    monkeypatch.setattr(service, "_read_saved_config", lambda: {"models_dir": str(models), "allowed_paths": []})
    monkeypatch.setattr(
        service.socket, "getaddrinfo", lambda *args, **kw: [(None, None, None, None, ("93.184.216.34", 0))]
    )
    monkeypatch.setenv("LLAMACPP_ACQUISITION_JOBS_RETRY_BACKOFF_SECONDS", "0")
    transfers = []

    class Stream:
        total_bytes = len(CONTENT)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def aiter_bytes(self):
            transfers.append(1)
            yield CONTENT

    async def open_local(*args, **kwargs):
        return Stream()

    monkeypatch.setattr(service, "_open_download_stream", open_local)
    return models / "model.gguf", transfers, read_inventory


def _enqueue(jobs, final, *, overwrite=False, sha256=None, url="https://example.com/model.gguf"):
    return jobs.create_job(
        domain=LLAMACPP_ACQUISITION_DOMAIN,
        queue=LLAMACPP_ACQUISITION_QUEUE,
        job_type=LLAMACPP_DOWNLOAD_JOB_TYPE,
        max_retries=4,
        owner_user_id="1",
        payload={
            "operation": "download",
            "source_url": url,
            "destination_path": str(final),
            "overwrite": overwrite,
            "register_asset": True,
            "source_label": "fixture",
            "expected_size_bytes": len(CONTENT),
            "expected_sha256": sha256,
        },
    )


async def _pass(jobs, monkeypatch):
    # Let the actual WorkerSDK acquire, finalize, and stop before its next claim.
    stop = asyncio.Event()
    acquire = jobs.acquire_next_job
    calls = 0

    def once(**kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            stop.set()
            return None
        job = acquire(**kwargs)
        if job is None:
            stop.set()
        return job

    with monkeypatch.context() as patches:
        patches.setattr(worker, "_jobs_manager", lambda: jobs)
        patches.setattr(jobs, "acquire_next_job", once)
        await asyncio.wait_for(worker.run_llamacpp_acquisition_jobs_worker(stop), 8)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["published", "register", "registered", "complete"])
@pytest.mark.parametrize("overwrite", [False, True])
async def test_replays_published_bytes_through_real_sdk(jobs, acquisition, monkeypatch, boundary, overwrite):
    final, transfers, read_inventory = acquisition
    if overwrite:
        final.write_bytes(OTHER)
    job = _enqueue(jobs, final, overwrite=overwrite, url="https://EXAMPLE.com:443/model.gguf")
    registered = []
    register = service.register_completed_download

    def real_registration(path):
        asset = register(path)
        registered.append(asset.asset_id)
        return asset

    monkeypatch.setattr(service, "register_completed_download", real_registration)
    with monkeypatch.context() as fault:
        if boundary == "published":
            promote = service.promote_partial_download

            def publish_then_fail(*args, **kwargs):
                promote(*args, **kwargs)
                raise OSError("interrupted immediately after publication")

            fault.setattr(service, "promote_partial_download", publish_then_fail)
        elif boundary == "register":

            def fail_register(path):
                raise service.ServerError("transient registry failure")

            fault.setattr(service, "register_completed_download", fail_register)
        elif boundary == "registered":

            def register_then_fail(path):
                real_registration(path)
                raise RuntimeError("registry wrote before job checkpoint confirmation")

            fault.setattr(service, "register_completed_download", register_then_fail)
        else:

            def fail_finalization(*args, **kwargs):
                raise RuntimeError("transient Jobs completion failure")

            fault.setattr(jobs, "complete_job", fail_finalization)
        await _pass(jobs, monkeypatch)
    assert final.read_bytes() == CONTENT  # nosec B101 - pytest assertion
    assert jobs.get_job(job["id"])["status"] == "queued"  # nosec B101 - pytest assertion

    def no_new_dns(*args, **kwargs):
        pytest.fail("local checkpoint replay attempted another DNS lookup")

    monkeypatch.setattr(service.socket, "getaddrinfo", no_new_dns)
    await _pass(jobs, monkeypatch)
    done = jobs.get_job(job["id"])
    assert done["status"] == "completed", done.get("last_error")  # nosec B101 - pytest assertion
    assert done["result"]["asset_id"] == inventory.asset_id_for_path(final, "gguf")  # nosec B101 - pytest assertion
    assert done["result"]["bytes"] == len(CONTENT)  # nosec B101 - pytest assertion
    assert transfers == [1]  # nosec B101 - pytest assertion
    assert registered == [done["result"]["asset_id"]] * (2 if boundary == "registered" else 1)  # nosec B101 - pytest assertion
    assert read_inventory()["registered_model_paths"].split(", ") == [str(final)]  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.partial"))  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.published"))  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["same_bytes_new_file", "changed_in_place", "missing"])
async def test_retry_refuses_an_unrelated_or_changed_publication(jobs, acquisition, monkeypatch, change):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final, overwrite=True)
    with monkeypatch.context() as fault:

        def fail_register(path):
            raise RuntimeError("interrupt before registry")

        fault.setattr(service, "register_completed_download", fail_register)
        await _pass(jobs, monkeypatch)
    if change == "missing":
        final.unlink()
    elif change == "changed_in_place":
        final.write_bytes(OTHER)
    else:
        other = final.with_suffix(".replacement")
        other.write_bytes(CONTENT)
        other.replace(final)
    await _pass(jobs, monkeypatch)
    row = jobs.get_job(job["id"])
    assert row["status"] == "failed"  # nosec B101 - pytest assertion
    assert transfers == [1]  # nosec B101 - pytest assertion
    assert (final.read_bytes() if final.exists() else None) == {  # nosec B101 - pytest assertion
        "missing": None,
        "changed_in_place": OTHER,
        "same_bytes_new_file": CONTENT,
    }[change]
    assert not read_inventory()["registered_model_paths"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_cancellation_after_publish_preserves_bytes_and_skips_registration(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    unrelated = final.with_suffix(".another.partial")
    unrelated.write_bytes(OTHER)
    promote = service.promote_partial_download

    def cancel_after_publish(*args, **kwargs):
        value = promote(*args, **kwargs)
        assert jobs.cancel_job(job["id"], expected_uuid=job["uuid"])  # nosec B101 - pytest assertion
        return value

    monkeypatch.setattr(service, "promote_partial_download", cancel_after_publish)
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(job["id"])["status"] == "cancelled"  # nosec B101 - pytest assertion
    assert final.read_bytes() == CONTENT and unrelated.read_bytes() == OTHER  # nosec B101 - pytest assertion
    assert transfers == [1] and not read_inventory()["registered_model_paths"]  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.published"))  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_stale_attempt_cannot_register_someone_elses_live_lease(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    with monkeypatch.context() as fault:

        def fail_register(path):
            raise RuntimeError("registry unavailable")

        fault.setattr(service, "register_completed_download", fail_register)
        await _pass(jobs, monkeypatch)
    current = jobs.acquire_next_job(
        domain=LLAMACPP_ACQUISITION_DOMAIN, queue=LLAMACPP_ACQUISITION_QUEUE, worker_id="new-owner", lease_seconds=60
    )
    assert current["uuid"] == job["uuid"]  # nosec B101 - pytest assertion
    stale = dict(current, lease_id="00000000-0000-4000-8000-000000000001", worker_id="previous-owner")
    with pytest.raises(RuntimeError):
        await worker.process_llamacpp_acquisition_job(stale, job_manager=jobs, worker_id="previous-owner")
    assert not read_inventory()["registered_model_paths"]  # nosec B101 - pytest assertion
    assert jobs.owns_live_lease(current["id"], current["lease_id"])  # nosec B101 - pytest assertion
    result = await worker.process_llamacpp_acquisition_job(current, job_manager=jobs, worker_id="new-owner")
    assert result["status"] == "ready" and transfers == [1]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_two_independent_jobs_contend_only_at_publication(jobs, acquisition, monkeypatch):
    final, _, read_inventory = acquisition
    jobs_created = [_enqueue(jobs, final), _enqueue(jobs, final)]
    claims = [
        jobs.acquire_next_job(
            domain=LLAMACPP_ACQUISITION_DOMAIN,
            queue=LLAMACPP_ACQUISITION_QUEUE,
            worker_id=f"worker-{index}",
            lease_seconds=60,
        )
        for index in range(2)
    ]
    started = {}
    ready = asyncio.Event()

    async def download(validated, partial, **kwargs):
        payload = CONTENT[:-1] + bytes([65 + len(started)])
        partial.write_bytes(payload)
        started[partial] = payload
        if len(started) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 3)
        return len(payload)

    monkeypatch.setattr(service, "download_to_partial", download)
    outcomes = await asyncio.gather(
        *(
            worker.process_llamacpp_acquisition_job(claim, job_manager=jobs, worker_id=claim["worker_id"])
            for claim in claims
        ),
        return_exceptions=True,
    )
    winners = [index for index, outcome in enumerate(outcomes) if isinstance(outcome, dict)]
    assert len(winners) == 1 and len(started) == 2  # nosec B101 - pytest assertion
    winning_stage = service.partial_download_path(final, worker.publication.attempt_token(claims[winners[0]]))
    assert final.read_bytes() == started[winning_stage]  # nosec B101 - pytest assertion
    loser = outcomes[1 - winners[0]]
    assert isinstance(loser, worker.LlamaCppAcquisitionJobError) and not loser.retryable  # nosec B101 - pytest assertion
    assert read_inventory()["registered_model_paths"] == str(final)  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.partial"))  # nosec B101 - pytest assertion
    assert {claim["uuid"] for claim in claims} == {job["uuid"] for job in jobs_created}  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_checksum_without_job_publication_does_not_adopt_an_existing_file(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final, sha256=hashlib.sha256(CONTENT).hexdigest())
    final.write_bytes(CONTENT)
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(job["id"])["status"] == "failed"  # nosec B101 - pytest assertion
    assert final.read_bytes() == CONTENT and not transfers and not read_inventory()["registered_model_paths"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("interrupted,attributes", [(False, False), (True, True), (True, False)])
async def test_filesystem_without_hardlinks(jobs, acquisition, monkeypatch, overwrite, interrupted, attributes):
    final, transfers, read_inventory = acquisition
    if overwrite:
        final.write_bytes(OTHER)

    def unsupported(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "fixture volume lacks support")

    monkeypatch.setattr(service.os, "link", unsupported)
    attrs = {}

    def set_attr(path, name, value):
        attrs[path.stat().st_ino, name] = value

    def get_attr(path, name):
        return attrs[path.stat().st_ino, name]

    monkeypatch.setattr(service.os, "setxattr", set_attr if attributes else unsupported, raising=False)
    monkeypatch.setattr(service.os, "getxattr", get_attr if attributes else unsupported, raising=False)
    job = _enqueue(jobs, final, overwrite=overwrite)
    if interrupted:
        with monkeypatch.context() as fault:
            promote = service.promote_partial_download

            def after_publish(*args, **kwargs):
                promote(*args, **kwargs)
                raise OSError("crash after native rename")

            fault.setattr(service, "promote_partial_download", after_publish)
            await _pass(jobs, monkeypatch)
        assert final.read_bytes() == CONTENT  # nosec B101 - pytest assertion
        assert jobs.get_job(job["id"])["status"] == "queued"  # nosec B101 - pytest assertion
    await _pass(jobs, monkeypatch)
    completed = not interrupted or attributes
    row = jobs.get_job(job["id"])
    assert row["status"] == ("completed" if completed else "failed"), row.get("last_error")  # nosec B101 - pytest assertion
    if not completed:
        assert "ownership" in row["last_error"].lower()  # nosec B101 - pytest assertion
    assert bool(read_inventory()["registered_model_paths"]) is completed  # nosec B101 - pytest assertion
    assert transfers == [1] and final.read_bytes() == CONTENT  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_rejected_final_ack_keeps_proof_for_the_next_lease(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    with monkeypatch.context() as fault:
        fault.setattr(jobs, "complete_job", lambda *args, **kwargs: False)
        await _pass(jobs, monkeypatch)
    pending = jobs.get_job(job["id"])
    assert pending["status"] == "processing"  # nosec B101 - pytest assertion
    assert jobs.release_job(job["id"], worker_id=pending["worker_id"], lease_id=pending["lease_id"])  # nosec B101 - pytest assertion
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(job["id"])["status"] == "completed"  # nosec B101 - pytest assertion
    assert transfers == [1] and read_inventory()["registered_model_paths"] == str(final)  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.published"))  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_copied_receipt_cannot_adopt_other_jobs_bytes(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    with monkeypatch.context() as fault:

        def fail_register(path):
            raise RuntimeError("registry temporarily unavailable")

        fault.setattr(service, "register_completed_download", fail_register)
        await _pass(jobs, monkeypatch)
    rightful = jobs.get_job(job["id"])
    foreign = _enqueue(jobs, final)
    assert jobs.replace_job_payload(foreign["id"], payload=rightful["payload"], expected_uuid=foreign["uuid"])  # nosec B101 - pytest assertion
    claim = jobs.acquire_next_job(
        domain=LLAMACPP_ACQUISITION_DOMAIN, queue=LLAMACPP_ACQUISITION_QUEUE, worker_id="rightful", lease_seconds=60
    )
    assert claim["uuid"] == rightful["uuid"]  # nosec B101 - pytest assertion
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(foreign["id"])["status"] == "failed"  # nosec B101 - pytest assertion
    assert not read_inventory()["registered_model_paths"] and final.read_bytes() == CONTENT  # nosec B101 - pytest assertion
    assert jobs.release_job(claim["id"], worker_id=claim["worker_id"], lease_id=claim["lease_id"])  # nosec B101 - pytest assertion
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(job["id"])["status"] == "completed" and transfers == [1]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_api_cancellation_between_attempts_retires_only_own_witness(jobs, acquisition, monkeypatch):
    from fastapi.testclient import TestClient

    from tldw_Server_API.tests.LLM_Local.test_llamacpp_acquisition_api import _make_app

    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    with monkeypatch.context() as fault:

        def fail_register(path):
            raise RuntimeError("registry temporarily unavailable")

        fault.setattr(service, "register_completed_download", fail_register)
        await _pass(jobs, monkeypatch)
    unrelated = final.with_suffix(".unrelated.published")
    unrelated.write_bytes(OTHER)
    with TestClient(_make_app(jobs)) as client:
        response = client.delete(f"/api/v1/llamacpp/assets/downloads/{job['id']}")
    assert response.status_code == 200 and response.json()["status"] == "cancelled"  # nosec B101 - pytest assertion
    assert set(final.parent.glob("*.published")) == {unrelated}  # nosec B101 - pytest assertion
    assert unrelated.read_bytes() == OTHER and final.read_bytes() == CONTENT  # nosec B101 - pytest assertion
    assert not read_inventory()["registered_model_paths"] and transfers == [1]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_registration_confirms_published_file_after_external_replacement(jobs, acquisition, monkeypatch):
    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    promote = service.promote_partial_download

    def replace_before_registration(*args, **kwargs):
        promote(*args, **kwargs)
        replacement = final.with_suffix(".replacement")
        replacement.write_bytes(CONTENT)
        replacement.replace(final)

    monkeypatch.setattr(service, "promote_partial_download", replace_before_registration)
    await _pass(jobs, monkeypatch)
    assert jobs.get_job(job["id"])["status"] == "failed"  # nosec B101 - pytest assertion
    assert final.read_bytes() == CONTENT and transfers == [1]  # nosec B101 - pytest assertion
    assert not read_inventory()["registered_model_paths"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_stale_lease_handover_during_off_lock_validation_recovers_on_retry(jobs, acquisition, monkeypatch):
    import threading

    final, transfers, read_inventory = acquisition
    job = _enqueue(jobs, final)
    first_claim = jobs.acquire_next_job(
        domain=LLAMACPP_ACQUISITION_DOMAIN, queue=LLAMACPP_ACQUISITION_QUEUE, worker_id="lease-1", lease_seconds=60
    )
    assert first_claim is not None and first_claim["uuid"] == job["uuid"]  # nosec B101 - pytest assertion

    receipt_saved = threading.Event()
    second_hashed = threading.Event()
    install_proof = worker.publication._install_proof
    download_sha256 = service.download_sha256
    real_process = worker.process_llamacpp_acquisition_job
    seen_errors: list[Exception] = []
    hash_calls = 0

    def stall_after_receipt(record):
        receipt_saved.set()
        assert second_hashed.wait(5), "replacement lease did not finish off-lock hashing"  # nosec B101 - pytest assertion
        return install_proof(record)

    def signal_after_second_hash(path):
        nonlocal hash_calls
        digest = download_sha256(path)
        hash_calls += 1
        if hash_calls == 2:
            second_hashed.set()
        return digest

    async def record_error(*args, **kwargs):
        try:
            return await real_process(*args, **kwargs)
        except Exception as exc:
            seen_errors.append(exc)
            raise

    with monkeypatch.context() as race:
        race.setattr(worker.publication, "_install_proof", stall_after_receipt)
        race.setattr(service, "download_sha256", signal_after_second_hash)
        race.setattr(worker, "process_llamacpp_acquisition_job", record_error)
        stale_task = asyncio.create_task(
            real_process(first_claim, job_manager=jobs, worker_id=first_claim["worker_id"])
        )
        try:
            assert await asyncio.to_thread(receipt_saved.wait, 5)  # nosec B101 - pytest assertion
            assert jobs.release_job(  # nosec B101 - pytest assertion
                first_claim["id"], worker_id=first_claim["worker_id"], lease_id=first_claim["lease_id"]
            )
            await _pass(jobs, monkeypatch)
        except BaseException:
            second_hashed.set()
            await asyncio.gather(stale_task, return_exceptions=True)
            raise
        second_hashed.set()
        with pytest.raises(RuntimeError):
            await stale_task

    assert len(seen_errors) == 1 and type(seen_errors[0]) is RuntimeError  # nosec B101 - pytest assertion
    assert "changed during validation" in str(seen_errors[0]).lower()  # nosec B101 - pytest assertion
    assert jobs.get_job(job["id"])["status"] == "queued"  # nosec B101 - pytest assertion

    await _pass(jobs, monkeypatch)
    done = jobs.get_job(job["id"])
    assert done["status"] == "completed", done.get("last_error")  # nosec B101 - pytest assertion
    assert final.read_bytes() == CONTENT and transfers == [1]  # nosec B101 - pytest assertion
    assert read_inventory()["registered_model_paths"] == str(final)  # nosec B101 - pytest assertion
    assert not list(final.parent.glob("*.partial")) and not list(final.parent.glob("*.published"))  # nosec B101 - pytest assertion
