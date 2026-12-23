"""VN generation contention and recoverable storage attachment."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.exceptions import VNAssetGenerationError
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerLeaseLost
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.core.VN_Assets.concurrency import BackendGenerationGate, BackendGenerationLease
from tldw_Server_API.app.core.VN_Assets.jobs import vn_asset_generation_jobs_queue
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetGenerationRequest, VNAssetPackCreate
from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker
from tldw_Server_API.tests.VN_Assets.test_cancelled_storage_handoff import ChargedStorage
from tldw_Server_API.tests.VN_Assets.test_cancelled_storage_handoff import handoff as handoff
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    BlockingFirstImageAdapter,
    FakeImageAdapter,
    FakeImageRegistry,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    USER_ID,
    VALID_PNG_BYTES,
    FakeStorageService,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    chacha_db as chacha_db,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    character_id as character_id,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    client as client,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    fake_generated_files_repo as fake_generated_files_repo,
)
from tldw_Server_API.tests.VN_Assets.test_storage_cleanup import (
    outputs_dir as outputs_dir,
)

pytestmark = pytest.mark.integration


def _worker(
    handoff: SimpleNamespace, storage: ChargedStorage, adapter: FakeImageAdapter, gate: BackendGenerationGate
) -> VNAssetGenerationWorker:
    return VNAssetGenerationWorker(
        repo=handoff.service.repo,
        jobs_manager=handoff.jobs,
        image_registry=FakeImageRegistry(adapter),
        backend_gate=gate,
        save_vn_asset_image=storage,
        generated_files_repo=storage,
        unregister_generated_file=storage.unregister,
    )


def _acquire(handoff: SimpleNamespace) -> dict[str, Any]:
    job = handoff.jobs.acquire_next_job(
        domain="vn_assets",
        queue=vn_asset_generation_jobs_queue(),
        worker_id="second",
        lease_seconds=120,
        job_type="vn_asset_generate_variant",
    )
    assert job is not None  # nosec B101
    return job


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_capacity_one_defers_last_delivery_until_available_or_cancelled(
    handoff: SimpleNamespace, cancel: bool
) -> None:
    """A second batch can finish without a Jobs retry, or be cancelled during the wait."""
    busy = asyncio.Event()

    class ObservedGate(BackendGenerationGate):
        def try_acquire(self, backend: str, *, model: str | None = None) -> BackendGenerationLease:
            lease = super().try_acquire(backend, model=model)
            if not lease.acquired:
                busy.set()
            return lease

    adapter = BlockingFirstImageAdapter()
    worker = _worker(handoff, ChargedStorage(handoff.outputs), adapter, ObservedGate(default_local_limit=1))
    service = handoff.service
    pack_id = handoff.payload["pack_id"]
    slot_id = service.repo.list_slots(pack_id)[1]["id"]
    batch = service.start_generation(pack_id, user_id=1, request=VNAssetGenerationRequest(slot_ids=[slot_id]))
    worker.handle_enqueue_batch({"pack_id": pack_id, "batch_id": batch.batch_id, "user_id": 1})
    job = _acquire(handoff)
    job["retry_count"] = job["max_retries"]
    first = asyncio.create_task(worker.handle_job_async(handoff.job))
    assert await asyncio.to_thread(adapter.started.wait, 3)  # nosec B101
    second = asyncio.create_task(worker.handle_job_async(job))
    try:
        await asyncio.wait_for(busy.wait(), 3)
        if cancel:
            service.repo.cancel_batch(batch.batch_id)
            with pytest.raises(WorkerLeaseLost):
                await asyncio.wait_for(second, 2)
            assert handoff.jobs.get_job(job["id"])["status"] == "cancelled"  # nosec B101
        adapter.release.set()
        await asyncio.wait_for(first, 3)
        if not cancel:
            await asyncio.wait_for(second, 3)
    finally:
        adapter.release.set()
        await asyncio.gather(first, second, return_exceptions=True)
    assert service.repo.get_batch(handoff.payload["batch_id"])["status"] == "completed"  # nosec B101
    current = service.repo.get_batch(batch.batch_id)
    assert (current["failed_count"], current["status"]) == (0, "cancelled" if cancel else "completed")  # nosec B101
    assert len(adapter.requests) == (1 if cancel else 2)  # nosec B101


def _fault(mode: str) -> None:
    if mode == "exception":
        raise RuntimeError("attachment interrupted")
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["exception", "zero"])
@pytest.mark.parametrize("last_attempt", [False, True])
async def test_generation_reconciles_registered_bytes(
    handoff: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    last_attempt: bool,
) -> None:
    """Retry attaches the reservation once. Terminal failure returns its charge."""
    adapter = FakeImageAdapter()
    storage = ChargedStorage(handoff.outputs)
    repo = handoff.service.repo
    payload = handoff.payload
    worker = _worker(handoff, storage, adapter, BackendGenerationGate())
    if last_attempt:
        handoff.job["retry_count"] = handoff.job["max_retries"]
    with monkeypatch.context() as patch:
        patch.setattr(repo, "update_item_storage", lambda *_args, **_kwargs: _fault(fault))
        with pytest.raises(VNAssetGenerationError, match="vn_asset_storage_handoff_retryable"):
            await worker.handle_generate_variant(payload, job=handoff.job)
    assert handoff.service.list_items(payload["pack_id"]) == []  # nosec B101
    batch = repo.get_batch(payload["batch_id"])
    assert (batch["completed_count"], batch["failed_count"]) == (0, int(last_attempt))  # nosec B101
    if last_attempt:
        assert not storage.records and storage.usage == 0  # nosec B101
        assert not list(handoff.outputs.glob("generated-*.png"))  # nosec B101
        return
    assert handoff.jobs.release_job(
        handoff.job["id"], worker_id="handoff", lease_id=handoff.job["lease_id"], enforce=True
    )  # nosec B101
    recovered = _worker(handoff, storage, adapter, BackendGenerationGate())
    result = await recovered.handle_generate_variant(payload, job=_acquire(handoff))
    assert (len(adapter.requests), len(storage.records), storage.usage) == (1, 1, len(adapter.content))  # nosec B101
    assert (
        handoff.service.list_items(payload["pack_id"])[0].generated_file_id == result["generated_file_id"]
    )  # nosec B101
    assert repo.get_batch(payload["batch_id"])["completed_count"] == 1  # nosec B101


@pytest.mark.parametrize("fault", ["exception", "zero"])
def test_authenticated_upload_recovers_same_registration(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Replaying a failed upload resumes one hidden reservation and one storage charge."""
    storage = FakeStorageService()

    async def get_storage() -> FakeStorageService:
        return storage

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", get_storage)
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    def upload(data: bytes = VALID_PNG_BYTES) -> Any:
        return client.post(
            f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
            data={"slot_id": str(slot.id), "idempotency_key": "upload-recovery"},
            files={"file": ("sprite.png", data, "image/png")},
        )

    with monkeypatch.context() as patch:
        patch.setattr(VNAssetPacksRepository, "update_item_storage", lambda *_args, **_kwargs: _fault(fault))
        failed = upload()
        assert failed.status_code == 503 and failed.json()["detail"]["retryable"]  # nosec B101
    assert not service.list_items(pack.id)  # nosec B101
    assert upload(VALID_PNG_BYTES + b"other").status_code == 409  # nosec B101
    recovered = upload()
    assert recovered.status_code == 201 and recovered.json()["review_status"] == "draft"  # nosec B101
    assert upload().json() == recovered.json()  # nosec B101
    assert len(storage.calls) == len(storage.records) == len(service.list_items(pack.id)) == 1  # nosec B101
    record = storage.records[f"vn_asset_item:{recovered.json()['id']}"]
    assert recovered.json()["generated_file_id"] == record["id"]  # nosec B101
    assert (outputs_dir / record["storage_path"]).read_bytes() == VALID_PNG_BYTES  # nosec B101


@pytest.mark.asyncio
async def test_last_delivery_provider_error_still_counts(handoff: SimpleNamespace) -> None:
    """Only capacity contention defers a delivery. A real failing call remains visible."""

    class Unavailable(FakeImageAdapter):
        def generate(self, request: Any) -> Any:
            raise RuntimeError("provider unavailable")

    handoff.job["retry_count"] = handoff.job["max_retries"]
    worker = _worker(handoff, ChargedStorage(handoff.outputs), Unavailable(), BackendGenerationGate())
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await worker.handle_job_async(handoff.job)
    batch = handoff.service.repo.get_batch(handoff.payload["batch_id"])
    assert (batch["status"], batch["failed_count"]) == ("failed", 1)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["exception", "zero", "lost_ack"])
async def test_direct_upload_retry_reuses_unpublished_source(
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """A fresh service instance can recover an unkeyed upload even at the item cap."""
    storage = FakeStorageService()

    async def get_storage() -> FakeStorageService:
        return storage

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", get_storage)
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    attach = service.repo.update_item_storage

    def fail_link(*args: Any, **kwargs: Any) -> None:
        if fault == "lost_ack":
            attach(*args, **kwargs)
            raise RuntimeError("update acknowledgement lost")
        return _fault(fault)

    with monkeypatch.context() as patch:
        patch.setattr(service.repo, "update_item_storage", fail_link)
        with pytest.raises(VNAssetGenerationError, match="vn_asset_storage_handoff_retryable"):
            await service.upload_item(pack.id, slot_id=slot.id, image_bytes=VALID_PNG_BYTES, mime_type="image/png")
    assert not service.list_items(pack.id)  # nosec B101
    assert not service.repo.list_items(pack.id)  # nosec B101
    restarted = VNAssetPackService(chacha_db, owner_user_id=USER_ID, item_limit=1)
    item = await restarted.upload_item(pack.id, slot_id=slot.id, image_bytes=VALID_PNG_BYTES, mime_type="image/png")
    assert len(storage.calls) == len(storage.records) == len(restarted.list_items(pack.id)) == 1  # nosec B101
    assert item.generated_file_id == storage.records[f"vn_asset_item:{item.id}"]["id"]  # nosec B101
    assert item.storage_ref and (outputs_dir / item.storage_ref).read_bytes() == VALID_PNG_BYTES  # nosec B101
