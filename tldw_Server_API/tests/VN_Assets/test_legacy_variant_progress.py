"""Progress and redelivery of persisted pre-ledger VN asset batches."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.exceptions import VNAssetGenerationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.VN_Assets.jobs import vn_asset_generation_jobs_queue, vn_asset_jobs_queue
from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker
from tldw_Server_API.tests.VN_Assets.test_cancelled_storage_handoff import ChargedStorage
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    BlockingFirstImageAdapter,
    EmptyGeneratedFiles,
    FakeGenerationGate,
    FakeImageAdapter,
    FakeImageRegistry,
    RecordingVNSaver,
    VNAssetGenerationRequest,
    start_legacy_authored_batch,
)
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    chacha_db as chacha_db,
)
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    character_id as character_id,
)
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    fake_jobs as fake_jobs,
)
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    pack_with_slots as pack_with_slots,
)
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    service as service,
)

pytestmark = pytest.mark.integration


async def leased_variants(service, pack_with_slots, tmp_path, adapter, saver, *, freeze_recipe=True):
    """Fan out two historical variants through separate native Jobs leases."""
    jobs = JobManager(db_path=tmp_path / "jobs.db")
    pack, slot = pack_with_slots.id, pack_with_slots.slots[0].id
    batch = start_legacy_authored_batch(
        service,
        pack,
        VNAssetGenerationRequest(slot_ids=[slot], variant_count=2),
        jobs_manager=jobs,
        freeze_recipe=freeze_recipe,
    )
    worker = VNAssetGenerationWorker(
        repo=service.repo,
        jobs_manager=jobs,
        image_registry=FakeImageRegistry(adapter),
        backend_gate=FakeGenerationGate(),
        save_vn_asset_image=saver,
        generated_files_repo=EmptyGeneratedFiles(),
    )
    parent = jobs.acquire_next_job(
        domain="vn_assets",
        queue=vn_asset_jobs_queue(),
        lease_seconds=120,
        worker_id="parent",
        job_type="vn_asset_enqueue_batch",
    )
    await worker.handle_job_async(parent)
    queue = {
        "domain": "vn_assets",
        "queue": vn_asset_generation_jobs_queue(),
        "lease_seconds": 120,
        "job_type": "vn_asset_generate_variant",
    }
    first = jobs.acquire_next_job(**queue, worker_id="worker-a")
    sibling = jobs.acquire_next_job(**queue, worker_id="worker-b")
    return batch, worker, first, sibling, queue


@pytest.mark.asyncio
async def test_released_job_replays_one_item_and_sibling_can_finish(service, pack_with_slots, tmp_path):
    adapter, saver = FakeImageAdapter(), RecordingVNSaver()
    batch, worker, first, sibling, queue = await leased_variants(service, pack_with_slots, tmp_path, adapter, saver)
    result = await worker.handle_job_async(first)
    jobs = worker.jobs_manager
    assert jobs.release_job(first["id"], worker_id="worker-a", lease_id=first["lease_id"], enforce=True)
    replay = jobs.acquire_next_job(**queue, worker_id="worker-c")
    assert replay["id"] == first["id"] and replay["lease_id"] != first["lease_id"]
    assert await worker.handle_job_async(replay) == result
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 1
    await worker.handle_job_async(sibling)
    assert await worker.handle_job_async(replay) == result
    stored = service.repo.get_batch(batch.batch_id)
    assert (stored["status"], stored["completed_count"], stored["failed_count"]) == ("completed", 2, 0)
    assert [row["variant_index"] for row in service.repo.list_items(pack_with_slots.id)] == [0, 1]
    assert len(adapter.requests) == len(saver.calls) == 2


@pytest.mark.asyncio
async def test_cancelled_inflight_generation_publishes_no_item_or_progress(service, pack_with_slots, tmp_path):
    adapter, saver = BlockingFirstImageAdapter(), RecordingVNSaver()
    batch, worker, first, _, _ = await leased_variants(service, pack_with_slots, tmp_path, adapter, saver)
    pending = asyncio.create_task(worker.handle_job_async(first))
    try:
        assert await asyncio.to_thread(adapter.started.wait, 5)
        assert service.cancel_generation(pack_with_slots.id).status == "cancelled"
    finally:
        adapter.release.set()
    with pytest.raises(VNAssetGenerationError, match="vn_asset_batch_terminal"):
        await pending
    stored = service.repo.get_batch(batch.batch_id)
    assert (stored["status"], stored["completed_count"], stored["failed_count"]) == ("cancelled", 0, 0)
    assert service.repo.list_items(pack_with_slots.id) == []
    assert not saver.calls


@pytest.mark.asyncio
async def test_cancel_during_registration_releases_bytes_and_retains_terminal_progress(
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    storage = ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))

    async def save_and_cancel(**kwargs):
        record = await storage(**kwargs)
        assert service.repo.list_items(pack_with_slots.id) == []
        service.cancel_generation(pack_with_slots.id)
        return record

    batch, worker, first, _, _ = await leased_variants(
        service, pack_with_slots, tmp_path, FakeImageAdapter(), save_and_cancel
    )
    worker.generated_files_repo = storage
    worker.unregister_generated_file = storage.unregister
    for _ in range(2):
        with pytest.raises(VNAssetGenerationError, match="vn_asset_batch_terminal"):
            await worker.handle_job_async(first)
    stored = service.repo.get_batch(batch.batch_id)
    assert (stored["status"], stored["completed_count"], stored["failed_count"]) == ("cancelled", 0, 0)
    assert storage.usage == 0 and len(storage.removed) == 1
    assert service.repo.list_items(pack_with_slots.id) == []


@pytest.mark.parametrize(
    ("same", "operations"),
    [
        (False, ("success", "success")),
        (False, ("success", "failure")),
        (True, ("success", "success")),
        (True, ("failure", "failure")),
        (True, ("success", "failure")),
    ],
)
def test_concurrent_terminal_contributions_from_separate_connections(
    same,
    operations,
    service,
    pack_with_slots,
    tmp_path,
):
    repo, pack, slot = service.repo, pack_with_slots.id, pack_with_slots.slots[0].id
    batch = repo.create_batch(pack_id=pack, requested_by_user_id=1, status="processing", total_variants=2)
    keys = [(batch["id"], slot, 0), (batch["id"], slot, 0 if same else 1)]
    items = [repo.reserve_legacy_variant_item(*key, item_fields={"pack_id": pack})["id"] for key in keys]
    barrier = Barrier(2)

    def finish(index):
        db = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id=f"finisher-{index}")
        try:
            writer = VNAssetPacksRepository.initialized(db)
            barrier.wait(timeout=10)
            key = keys[index]
            if operations[index] == "failure":
                writer.record_batch_variant_failure(
                    key[0], slot_id=key[1], variant_index=key[2], error="provider failed"
                )
            else:
                try:
                    writer.record_batch_variant_success(
                        *key,
                        items[index],
                        storage={
                            "generated_file_id": items[index],
                            "storage_ref": f"{items[index]}.png",
                            "mime_type": "image/png",
                            "width": 2,
                            "height": 2,
                            "bytes": 4,
                        },
                    )
                except VNAssetGenerationError as exc:
                    assert same and "failure" in operations and "vn_asset_batch_terminal" in str(exc)
        finally:
            db.close_connection()

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(finish, (0, 1)))
    result = repo.get_batch(batch["id"])
    successes, failures = result["completed_count"], result["failed_count"]
    assert successes + failures == len(set(keys))
    assert len(repo.list_items(pack)) == successes
    assert result["status"] == ("failed" if failures else "completed" if successes == 2 else "processing")
    assert (result["completed_at"] is not None) == (successes == 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(("wrong_job", "old_count"), [(False, 0), (False, 1), (True, 1), (None, 1)])
async def test_pre_upgrade_publication_requires_exact_identity_and_preserves_total(
    wrong_job,
    old_count,
    service,
    pack_with_slots,
    tmp_path,
):
    adapter, saver = FakeImageAdapter(), RecordingVNSaver()
    batch, worker, first, _, _ = await leased_variants(service, pack_with_slots, tmp_path, adapter, saver)
    identity = first["payload"]
    item = service.repo.create_item(
        pack_id=identity["pack_id"],
        slot_id=identity["slot_id"],
        variant_index=0,
        generated_file_id=23,
        storage_ref="historical.png",
        generation_job_id=None if wrong_job is None else str(first["id"] + int(wrong_job)),
        source_context_snapshot=identity,
    )
    service.repo.update_batch(batch.batch_id, {"completed_count": old_count})
    if wrong_job is None:
        with pytest.raises(VNAssetGenerationError, match="vn_asset_legacy_variant_ambiguous"):
            await worker.handle_generate_variant(identity)
    elif wrong_job:
        with pytest.raises(VNAssetGenerationError, match="vn_asset_legacy_variant_ambiguous"):
            await worker.handle_job_async(first)
    else:
        replay = await worker.handle_job_async(first)
        assert replay["item_id"] == item["id"] and replay["generated_file_id"] == 23
        assert await worker.handle_job_async(first) == replay
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 1
    assert not adapter.requests and not saver.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling_failed", [False, True])
async def test_reclaimed_job_publishes_already_registered_bytes_without_a_second_model_call(
    sibling_failed,
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    adapter, storage = FakeImageAdapter(), ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))

    async def register_then_interrupt(**kwargs):
        await storage(**kwargs)
        raise asyncio.CancelledError

    batch, worker, first, sibling, queue = await leased_variants(
        service, pack_with_slots, tmp_path, adapter, register_then_interrupt
    )
    worker.generated_files_repo = storage
    with pytest.raises(asyncio.CancelledError):
        await worker.handle_job_async(first)
    assert service.repo.list_items(pack_with_slots.id) == []
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 0
    jobs = worker.jobs_manager
    assert jobs.release_job(first["id"], worker_id="worker-a", lease_id=first["lease_id"], enforce=True)
    replay = jobs.acquire_next_job(**queue, worker_id="worker-c")
    if sibling_failed:
        sibling_payload = sibling["payload"]
        service.repo.record_batch_variant_failure(
            batch.batch_id,
            slot_id=sibling_payload["slot_id"],
            variant_index=sibling_payload["variant_index"],
            error="sibling failed",
        )
    result = await worker.handle_job_async(replay)
    assert (await worker.handle_job_async(replay)) == result
    assert len(adapter.requests) == len(storage.records) == 1
    assert (tmp_path / f"generated-{result['item_id']}.png").read_bytes() == b"fake-png"
    progress = service.repo.get_batch(batch.batch_id)
    assert progress["completed_count"] == 1 and progress["failed_count"] == int(sibling_failed)
    if sibling_failed:
        assert progress["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["registration", "publication"])
async def test_final_storage_error_releases_only_failed_variants_registration(
    interruption,
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    storage = ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))
    batch, worker, first, sibling, _ = await leased_variants(
        service, pack_with_slots, tmp_path, FakeImageAdapter(), storage
    )
    worker.generated_files_repo = storage
    worker.unregister_generated_file = storage.unregister
    kept = await worker.handle_job_async(sibling)
    kept_bytes = (tmp_path / f"generated-{kept['item_id']}.png").read_bytes()

    def fail(*args, **kwargs):
        raise VNAssetGenerationError("test_final_storage_error")

    async def register_then_fail(**kwargs):
        await storage(**kwargs)
        fail()

    if interruption == "publication":
        monkeypatch.setattr(service.repo, "record_batch_variant_success", fail)
    else:
        worker.save_vn_asset_image = register_then_fail
    with pytest.raises(VNAssetGenerationError, match="test_final_storage_error"):
        await worker.handle_job_async(first)
    assert (tmp_path / f"generated-{kept['item_id']}.png").read_bytes() == kept_bytes
    assert storage.usage == len(kept_bytes) and len(storage.removed) == 1
    assert len(service.repo.list_items(pack_with_slots.id)) == 1
    assert service.repo.get_batch(batch.batch_id)["failed_count"] == 1


@pytest.mark.asyncio
async def test_lost_lease_cannot_adopt_a_pre_upgrade_publication(service, pack_with_slots, tmp_path):
    adapter, saver = FakeImageAdapter(), RecordingVNSaver()
    batch, worker, first, _, queue = await leased_variants(service, pack_with_slots, tmp_path, adapter, saver)
    identity = first["payload"]
    item = service.repo.create_item(
        pack_id=identity["pack_id"],
        slot_id=identity["slot_id"],
        variant_index=0,
        generated_file_id=23,
        storage_ref="historical.png",
        generation_job_id=str(first["id"]),
        source_context_snapshot=identity,
    )
    jobs = worker.jobs_manager
    assert jobs.release_job(first["id"], worker_id="worker-a", lease_id=first["lease_id"], enforce=True)
    replacement = jobs.acquire_next_job(**queue, worker_id="replacement")
    with pytest.raises(VNAssetGenerationError, match="vn_asset_job_lease_lost"):
        await worker.handle_job_async(first)
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 0
    result = await worker.handle_job_async(replacement)
    assert result["item_id"] == item["id"] and await worker.handle_job_async(first) == result
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 1
    assert not adapter.requests and not saver.calls


@pytest.mark.asyncio
async def test_invalid_pending_file_records_final_failure_and_releases_quota(
    service, pack_with_slots, tmp_path, monkeypatch
):
    storage = ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))

    async def interrupt(**kwargs):
        await storage(**kwargs)
        raise asyncio.CancelledError

    batch, worker, first, _, _ = await leased_variants(
        service, pack_with_slots, tmp_path, FakeImageAdapter(), interrupt
    )
    worker.generated_files_repo = storage
    worker.unregister_generated_file = storage.unregister
    with pytest.raises(asyncio.CancelledError):
        await worker.handle_job_async(first)
    path = tmp_path / next(iter(storage.records.values()))["storage_path"]
    path.unlink()
    with pytest.raises(VNAssetGenerationError, match="vn_asset_item_storage_missing"):
        await worker.handle_job_async(first)
    assert storage.usage == 0 and len(storage.removed) == 1
    assert service.repo.get_batch(batch.batch_id)["failed_count"] == 1
    assert not service.repo.list_items(pack_with_slots.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("tagged", [True, False])
async def test_concurrent_render_metadata_follows_the_registered_file(
    tagged, service, pack_with_slots, tmp_path, monkeypatch
):
    import json

    storage = ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))
    first_waiting, second_registered, first_published = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def converge(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_waiting.set()
            await asyncio.wait_for(second_registered.wait(), 10)
            return next(iter(storage.records.values()))
        record = await storage(**kwargs)
        record["tags"] = kwargs.get("tags", []) if tagged else []
        second_registered.set()
        await asyncio.wait_for(first_published.wait(), 10)
        return record

    batch, worker, first, _, _ = await leased_variants(
        service, pack_with_slots, tmp_path, FakeImageAdapter(), converge, freeze_recipe=False
    )
    worker.generated_files_repo = storage
    # Historical batches without an authored recipe read each attempt's current slot.
    key = first["payload"]
    slot_id = key["slot_id"]
    service.repo.update_slot(slot_id, {"model_override": "first-model", "width": 64, "height": 96})
    losing = asyncio.create_task(worker.handle_generate_variant(key))
    await asyncio.wait_for(first_waiting.wait(), 10)
    service.repo.update_slot(slot_id, {"model_override": "registered-model", "width": 128, "height": 192})
    winning = asyncio.create_task(worker.handle_generate_variant(key))
    try:
        result = await losing
    finally:
        first_published.set()
    assert await winning == result
    item = service.repo.get_item(result["item_id"])
    metadata = json.loads(item["backend_metadata_json"])
    assert (item["width"], item["height"], metadata.get("model")) == (
        (128, 192, "registered-model") if tagged else (None, None, None)
    )
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inflight", "redelivery"])
async def test_inflated_pre_upgrade_completion_cleans_up_pending_sibling_without_leaking_quota(
    mode,
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    storage = ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))
    sibling_result: dict | None = None
    first_item_id: int | None = None
    worker_ref: dict[str, VNAssetGenerationWorker] = {}
    sibling_job: dict = {}

    async def save_with_competing_completion(**kwargs):
        nonlocal first_item_id, sibling_result
        record = await storage(**kwargs)
        if first_item_id is None:
            first_item_id = kwargs["item_id"]
            if mode == "inflight":
                sibling_result = await worker_ref["worker"].handle_job_async(sibling_job["job"])
            else:
                raise asyncio.CancelledError
        return record

    batch, worker, first, sibling, _ = await leased_variants(
        service, pack_with_slots, tmp_path, FakeImageAdapter(), save_with_competing_completion
    )
    worker_ref["worker"] = worker
    sibling_job["job"] = sibling
    worker.generated_files_repo = storage
    worker.unregister_generated_file = storage.unregister
    # Simulate an inflated pre-upgrade completed_count so the sibling finishes the batch at 2/2.
    service.repo.update_batch(batch.batch_id, {"completed_count": 1})

    if mode == "inflight":
        with pytest.raises(VNAssetGenerationError, match="vn_asset_batch_terminal"):
            await worker.handle_job_async(first)
    else:
        with pytest.raises(asyncio.CancelledError):
            await worker.handle_job_async(first)
        sibling_result = await worker.handle_job_async(sibling)
        assert service.repo.count_items_for_generation(pack_with_slots.id) == 1
        with pytest.raises(VNAssetGenerationError, match="vn_asset_batch_terminal"):
            await worker.handle_job_async(first)

    assert sibling_result is not None
    kept_bytes = (tmp_path / f"generated-{sibling_result['item_id']}.png").read_bytes()
    assert await worker.handle_job_async(sibling) == sibling_result
    stored = service.repo.get_batch(batch.batch_id)
    assert (stored["status"], stored["completed_count"], stored["failed_count"]) == ("completed", 2, 0)
    assert storage.usage == len(kept_bytes) and len(storage.removed) == 1
    assert len(service.repo.list_items(pack_with_slots.id)) == 1
    assert service.repo.count_items_for_generation(pack_with_slots.id) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [True, False])
async def test_legacy_non_vn_publication_error_cleans_up_only_when_cancelled(
    cancelled,
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    adapter, storage = FakeImageAdapter(), ChargedStorage(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _user_id: tmp_path))
    batch, worker, first, _, _ = await leased_variants(service, pack_with_slots, tmp_path, adapter, storage)
    worker.generated_files_repo = storage
    worker.unregister_generated_file = storage.unregister
    assert int(first.get("retry_count") or 0) < int(first.get("max_retries") or 0)
    original_publish = service.repo.record_batch_variant_success

    def fail_publish(*args, **kwargs):
        if cancelled:
            service.cancel_generation(pack_with_slots.id)
        raise RuntimeError("transient_publication_error")

    monkeypatch.setattr(service.repo, "record_batch_variant_success", fail_publish)
    with pytest.raises(RuntimeError, match="transient_publication_error"):
        await worker.handle_job_async(first)

    if cancelled:
        assert storage.usage == 0 and len(storage.removed) == 1
        assert service.repo.list_items(pack_with_slots.id) == []
        assert service.repo.get_batch(batch.batch_id)["status"] == "cancelled"
    else:
        assert storage.usage > 0 and storage.removed == []
        monkeypatch.setattr(service.repo, "record_batch_variant_success", original_publish)
        result = await worker.handle_job_async(first)
        assert len(adapter.requests) == 1
        assert len(service.repo.list_items(pack_with_slots.id)) == 1
        assert service.repo.get_item(result["item_id"])["generated_file_id"] == result["generated_file_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("expire_at", ["entry", "before_generate"])
async def test_superseded_legacy_leased_delivery_fails_fast_without_slot_mutation_or_generation(
    expire_at,
    service,
    pack_with_slots,
    tmp_path,
    monkeypatch,
):
    adapter, saver = FakeImageAdapter(), RecordingVNSaver()
    batch, worker, first, _, queue = await leased_variants(service, pack_with_slots, tmp_path, adapter, saver)
    jobs = worker.jobs_manager
    slot_id = first["payload"]["slot_id"]
    slot_before = service.repo.get_slot(slot_id)
    replacement_holder: dict[str, dict] = {}

    def hand_off_lease():
        assert jobs.release_job(first["id"], worker_id="worker-a", lease_id=first["lease_id"], enforce=True)
        replacement = jobs.acquire_next_job(**queue, worker_id="replacement")
        assert replacement["id"] == first["id"] and replacement["lease_id"] != first["lease_id"]
        replacement_holder["job"] = replacement

    if expire_at == "entry":
        hand_off_lease()
    else:
        original_get_adapter = worker.image_registry.get_adapter
        handed_off = False

        def expire_before_generate(backend: str | None):
            nonlocal handed_off
            if not handed_off:
                handed_off = True
                hand_off_lease()
            return original_get_adapter(backend)

        monkeypatch.setattr(worker.image_registry, "get_adapter", expire_before_generate)

    with pytest.raises(VNAssetGenerationError, match="vn_asset_job_lease_lost") as caught:
        await worker.handle_job_async(first)
    assert caught.value.retryable is True
    assert adapter.requests == [] and saver.calls == []
    if expire_at == "entry":
        assert service.repo.get_slot(slot_id) == slot_before
    assert service.repo.get_batch(batch.batch_id)["failed_count"] == 0
    assert service.repo.list_items(pack_with_slots.id) == []

    result = await worker.handle_job_async(replacement_holder["job"])
    assert len(adapter.requests) == 1 and len(saver.calls) == 1
    assert service.repo.get_batch(batch.batch_id)["completed_count"] == 1
    assert service.repo.get_item(result["item_id"])["generated_file_id"] == result["generated_file_id"]
