"""Admission and replay of bounded VN generation plans on native SQLite and Jobs."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetGenerationRequest, VNAssetSlotCreate
from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import RecordingVNSaver
from tldw_Server_API.tests.VN_Assets.test_idempotency_service import pack_id as pack_id
from tldw_Server_API.tests.VN_Assets.test_idempotency_service import service as service

pytestmark = pytest.mark.integration


def children(service: VNAssetPackService) -> list[tuple[int, int]]:
    rows = service.jobs_manager.list_jobs(domain="vn_assets", owner_user_id="42")
    return sorted(
        (r["payload"]["slot_id"], r["payload"]["variant_index"])
        for r in rows
        if r["job_type"] == "vn_asset_generate_variant"
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"options": {"variant_count": 2}},
        {"variant_count": 1, "options": {"variant_count": 2}},
        {"slot_ids": [1], "options": {"slot_ids": [2]}},
    ],
)
def test_reserved_options_are_rejected_before_admission(fields, service, pack_id):
    with pytest.raises(ValidationError, match="(slot_ids|variant_count)"):
        service.start_generation(pack_id, VNAssetGenerationRequest(**fields))
    assert not service.repo.list_batches(pack_id)
    assert not service.jobs_manager.list_jobs(domain="vn_assets", owner_user_id="42")


def test_current_plan_survives_slot_edits_and_keeps_ordinary_options(service, pack_id):
    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    batch = service.start_generation(pack_id, VNAssetGenerationRequest(options={"quality": "draft"}))
    service.repo.update_slot(slot_id, {"variant_count": 3})
    service.create_slot(pack_id, VNAssetSlotCreate(slot_key="another", asset_type="sprite"))
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    msg = {"pack_id": pack_id, "batch_id": batch.batch_id, "user_id": 42}
    for _ in range(2):
        assert worker.handle_enqueue_batch(msg)["planned_count"] == 1
    assert children(service) == [(slot_id, 0)]
    assert json.loads(service.repo.get_batch(batch.batch_id)["options_json"])["quality"] == "draft"


@pytest.mark.parametrize(
    ("options", "limit"),
    [
        ({"variant_count": 7}, 300),
        ({"variant_count": True}, 300),
        ({"slot_ids": [9173]}, 300),
        ({"slot_ids": "1"}, 300),
        ({"variant_count": 2}, 1),
    ],
)
def test_historical_controls_reject_invalid_or_over_budget_fanout(options, limit, service, pack_id):
    count = options.get("variant_count", 1)
    row = service.repo.create_batch(
        pack_id=pack_id,
        requested_by_user_id=42,
        status="queued",
        total_slots=1,
        total_variants=int(count),
        options=options,
    )
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    worker.item_limit = limit
    with pytest.raises(ValueError, match="vn_asset_"):
        worker.handle_enqueue_batch({"pack_id": pack_id, "batch_id": row["id"], "user_id": 42})
    assert children(service) == []


def test_recipe_free_historical_fanout_pins_ids_and_cost_before_first_enqueue(service, pack_id):
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_slots=1, total_variants=1
    )
    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    payload = {"pack_id": pack_id, "batch_id": row["id"], "user_id": 42}
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    assert worker.handle_enqueue_batch(payload)["planned_count"] == 1
    service.repo.update_slot(slot_id, {"variant_count": 3})
    service.create_slot(pack_id, VNAssetSlotCreate(slot_key="late", asset_type="sprite"))
    assert (
        VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager).handle_enqueue_batch(payload)[
            "planned_count"
        ]
        == 1
    )
    assert children(service) == [(slot_id, 0)]
    assert service.repo.get_batch(row["id"])["recipe_json"] is None


@pytest.mark.parametrize("action", ["generate", "upload"])
def test_unclaimed_pending_outputs_compete_with_generation_or_upload(action, service, pack_id, monkeypatch):
    service.item_limit = 1
    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    saver = RecordingVNSaver()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.VN_Assets.service.generated_file_helpers.save_and_register_vn_asset_image", saver
    )
    first = service.start_generation(pack_id)
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        if action == "generate":
            service.start_generation(pack_id)
        else:
            asyncio.run(service.upload_item(pack_id, slot_id=slot_id, image_bytes=png(), mime_type="image/png"))
    assert len(service.repo.list_batches(pack_id)) == 1 and not saver.calls
    service.repo.cancel_batch(first.batch_id)
    second = service.start_generation(pack_id)
    assert second.batch_id != first.batch_id


def png() -> bytes:
    from io import BytesIO

    from PIL import Image

    image = BytesIO()
    Image.new("RGB", (1, 1)).save(image, format="PNG")
    return image.getvalue()


@pytest.mark.parametrize("against_upload", [False, True])
def test_separate_connections_admit_only_one_last_slot(against_upload, service, pack_id, tmp_path, monkeypatch):
    barrier = Barrier(2)
    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    monkeypatch.setattr(
        "tldw_Server_API.app.core.VN_Assets.service.generated_file_helpers.save_and_register_vn_asset_image",
        RecordingVNSaver(),
    )

    def run(upload):
        db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id="capacity-racer")
        try:
            owner = VNAssetPackService(db, owner_user_id=42, jobs_manager=service.jobs_manager, item_limit=1)
            barrier.wait(timeout=8)
            if upload:
                asyncio.run(owner.upload_item(pack_id, slot_id=slot_id, image_bytes=png(), mime_type="image/png"))
            else:
                owner.start_generation(pack_id)
            return "accepted"
        except ValueError as exc:
            return str(exc)
        finally:
            db.close_connection()

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(run, (False, against_upload))) == ["accepted", "vn_asset_pack_item_limit_exceeded"]
    assert len(service.repo.list_batches(pack_id)) + len(service.repo.list_items(pack_id)) == 1


def test_v0_plan_detects_existing_child_outside_reconstructed_selection(service, pack_id):
    from tldw_Server_API.app.core.VN_Assets.jobs import create_generate_variant_job

    (slot,) = service.repo.list_slots(pack_id)
    other = service.create_slot(pack_id, VNAssetSlotCreate(slot_key="previous", asset_type="sprite"))
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=1, options={"slot_ids": [slot["id"]]}
    )
    create_generate_variant_job(
        service.jobs_manager, pack_id=pack_id, slot_id=other.id, user_id=42, batch_id=row["id"], variant_index=0
    )
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    with pytest.raises(ValueError, match="vn_asset_legacy_plan_mismatch"):
        worker.handle_enqueue_batch({"pack_id": pack_id, "batch_id": row["id"], "user_id": 42})
    assert children(service) == [(other.id, 0)]


@pytest.mark.parametrize("registered_file", [None, 99])
def test_parent_rechecks_existing_v0_hold_without_charging_staged_item_twice(registered_file, service, pack_id):
    (slot,) = service.repo.list_slots(pack_id)
    row = service.repo.create_batch(pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=1)
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    worker.item_limit = 1
    msg = {"pack_id": pack_id, "batch_id": row["id"], "user_id": 42}
    worker.handle_enqueue_batch(msg)
    service.repo.create_item(
        pack_id=pack_id,
        slot_id=slot["id"],
        variant_index=0,
        review_status="hidden",
        generated_file_id=registered_file,
        source_context_snapshot={**msg, "slot_id": slot["id"], "variant_index": 0},
    )
    assert worker.handle_enqueue_batch(msg)["planned_count"] == 1
    assert children(service) == [(slot["id"], 0)]


@pytest.mark.asyncio
async def test_existing_frozen_v0_plan_rejects_out_of_scope_child_before_render(service, pack_id):
    from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
        FakeGenerationGate,
        FakeImageAdapter,
        FakeImageRegistry,
    )

    (slot,) = service.repo.list_slots(pack_id)
    row = service.repo.create_batch(pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=1)
    adapter = FakeImageAdapter()
    worker = VNAssetGenerationWorker(
        repo=service.repo,
        jobs_manager=service.jobs_manager,
        backend_gate=FakeGenerationGate(),
        image_registry=FakeImageRegistry(adapter),
        save_vn_asset_image=RecordingVNSaver(),
    )
    msg = {"pack_id": pack_id, "batch_id": row["id"], "user_id": 42}
    worker.handle_enqueue_batch(msg)
    with pytest.raises(ValueError, match="vn_asset_legacy_plan_mismatch"):
        await worker.handle_generate_variant({**msg, "slot_id": slot["id"], "variant_index": 1})
    assert not adapter.requests and not service.repo.list_items(pack_id)
    assert service.repo.get_batch(row["id"])["failed_count"] == 0


def test_partial_completion_releases_only_unmaterialized_terminal_work(service, pack_id):
    (slot,) = service.repo.list_slots(pack_id)
    service.item_limit = 2
    batch = service.start_generation(pack_id, VNAssetGenerationRequest(variant_count=2))
    msg = {"pack_id": pack_id, "batch_id": batch.batch_id, "user_id": 42}
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    for _ in range(2):
        worker.handle_enqueue_batch(msg)
    key = {"batch_id": batch.batch_id, "slot_id": slot["id"], "variant_index": 0}
    item = service.repo.reserve_variant_item(**key, item_fields={"pack_id": pack_id, "generated_file_id": 99})
    service.repo.complete_variant(**key, item_id=item["id"])
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.start_generation(pack_id)
    service.repo.cancel_batch(batch.batch_id)
    service.repo.cancel_batch(batch.batch_id)
    assert service.start_generation(pack_id).planned_count == 1
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.start_generation(pack_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_released_v0_work_cannot_materialize_an_unowned_place(cancel, service, pack_id):
    from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
        BlockingFirstImageAdapter,
        FakeGenerationGate,
        FakeImageRegistry,
    )

    (slot,) = service.repo.list_slots(pack_id)
    service.item_limit = 2
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=2, options={"variant_count": 2}
    )
    adapter = BlockingFirstImageAdapter()
    worker = VNAssetGenerationWorker(
        repo=service.repo,
        jobs_manager=service.jobs_manager,
        item_limit=2,
        image_registry=FakeImageRegistry(adapter),
        backend_gate=FakeGenerationGate(),
        save_vn_asset_image=RecordingVNSaver(),
    )
    payload = {"pack_id": pack_id, "user_id": 42, "batch_id": row["id"]}
    worker.handle_enqueue_batch(payload)
    old = asyncio.create_task(worker.handle_generate_variant({**payload, "slot_id": slot["id"], "variant_index": 1}))
    try:
        assert await asyncio.to_thread(adapter.started.wait, 8)
        if cancel:
            service.cancel_generation(pack_id)
        else:
            worker._record_generation_failure(batch_id=row["id"], slot_id=slot["id"], variant_index=0, error="failed")
            replacement = service.start_generation(pack_id, VNAssetGenerationRequest(variant_count=2))
            assert replacement.planned_count == 2
    finally:
        adapter.release.set()
        await asyncio.gather(old, return_exceptions=True)
    with pytest.raises(ValueError, match="vn_asset_batch_terminal" if cancel else "vn_asset_pack_item_limit_exceeded"):
        await old
    assert not service.repo.list_items(pack_id)


def test_http_plan_validation_and_idempotent_replay_at_capacity(service, pack_id):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import vn_assets
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    service.item_limit = 1
    app = FastAPI()
    app.include_router(vn_assets.router, prefix="/api/v1/vn")
    app.dependency_overrides[get_request_user] = lambda: User(id=42, username="local-owner")
    app.dependency_overrides[vn_assets._service] = lambda: service
    app.dependency_overrides[vn_assets._job_manager] = lambda: service.jobs_manager
    url = f"/api/v1/vn/vn-assets/packs/{pack_id}/generate"
    with TestClient(app) as client:
        invalid = client.post(url, json={"options": {"slot_ids": [1]}, "idempotency_key": "conflicting"})
        assert invalid.status_code == 422 and not service.repo.list_batches(pack_id)
        accepted = client.post(url, json={"idempotency_key": "first"})
        assert accepted.status_code == 202
        replay = client.post(url, json={"idempotency_key": "first"})
        assert replay.status_code == 202 and replay.json() == accepted.json()
        rejected = client.post(url, json={"idempotency_key": "other"})
        assert rejected.status_code == 400 and "vn_asset_pack_item_limit_exceeded" in rejected.text
        assert len(service.repo.list_batches(pack_id)) == 1


@pytest.mark.asyncio
async def test_generation_observes_upload_in_progress_and_reuses_capacity_after_failure(service, pack_id, monkeypatch):
    service.item_limit = 1
    (slot,) = service.repo.list_slots(pack_id)
    reached, finish = asyncio.Event(), asyncio.Event()

    async def fail_save(**kwargs):
        reached.set()
        await asyncio.wait_for(finish.wait(), 8)
        raise RuntimeError("registration unavailable")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.VN_Assets.service.generated_file_helpers.save_and_register_vn_asset_image", fail_save
    )
    pending = asyncio.create_task(
        service.upload_item(pack_id, slot_id=slot["id"], image_bytes=png(), mime_type="image/png")
    )
    try:
        await asyncio.wait_for(reached.wait(), 8)
        with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
            service.start_generation(pack_id)
    finally:
        finish.set()
        await asyncio.gather(pending, return_exceptions=True)
    with pytest.raises(RuntimeError, match="registration unavailable"):
        await pending
    assert not service.repo.list_items(pack_id)
    assert service.start_generation(pack_id).planned_count == 1


def test_service_rejects_generation_for_different_owner_before_reserving(service, pack_id):
    with pytest.raises(ValueError, match="vn_asset_job_owner_mismatch"):
        service.start_generation(pack_id, user_id=43)
    assert not service.repo.list_batches(pack_id)
    assert not service.jobs_manager.list_jobs(domain="vn_assets")


def test_recipe_free_plan_rejects_recorded_slot_drift_even_if_total_is_unchanged(service, pack_id):
    (slot,) = service.repo.list_slots(pack_id)
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_slots=1, total_variants=1
    )
    service.repo.update_slot(slot["id"], {"variant_count": 0})
    service.create_slot(pack_id, VNAssetSlotCreate(slot_key="later", asset_type="sprite"))
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    with pytest.raises(ValueError, match="vn_asset_legacy_plan_mismatch"):
        worker.handle_enqueue_batch({"pack_id": pack_id, "batch_id": row["id"], "user_id": 42})
    assert not children(service)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "total", "index", "limit"),
    [
        ({"slot_ids": [901]}, 1, 0, 300),
        ({"variant_count": 1}, 1, 1, 300),
        ({}, 2, 0, 1),
        ({"variant_count": 7}, 7, 0, 300),
    ],
)
async def test_pre_upgrade_queued_child_validates_recorded_controls_without_parent_replay(
    options, total, index, limit, service, pack_id
):
    from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
        FakeGenerationGate,
        FakeImageAdapter,
        FakeImageRegistry,
    )

    (slot,) = service.repo.list_slots(pack_id)
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="enqueued", total_variants=total, options=options
    )
    adapter = FakeImageAdapter()
    worker = VNAssetGenerationWorker(
        repo=service.repo,
        jobs_manager=service.jobs_manager,
        item_limit=limit,
        image_registry=FakeImageRegistry(adapter),
        backend_gate=FakeGenerationGate(),
        save_vn_asset_image=RecordingVNSaver(),
    )
    with pytest.raises(ValueError, match="vn_asset_"):
        await worker.handle_generate_variant(
            {"pack_id": pack_id, "batch_id": row["id"], "user_id": 42, "slot_id": slot["id"], "variant_index": index}
        )
    assert not adapter.requests
    assert not service.repo.list_items(pack_id) and service.repo.get_batch(row["id"])["failed_count"] == 0


def test_zero_work_completes_when_existing_items_already_exceed_lowered_limit(service, pack_id):
    (slot,) = service.repo.list_slots(pack_id)
    for _ in range(2):
        service.repo.create_item(pack_id=pack_id, slot_id=slot["id"], source="uploaded")
    service.repo.update_slot(slot["id"], {"variant_count": 0})
    service.item_limit = 1
    batch = service.start_generation(pack_id)
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager, item_limit=1)
    result = worker.handle_enqueue_batch({"pack_id": pack_id, "batch_id": batch.batch_id, "user_id": 42})
    assert (result["status"], result["planned_count"], result["enqueued_count"]) == ("completed", 0, 0)
    assert not children(service)


def test_lost_child_ack_keeps_its_place_and_replay_across_queues_skips_existing_work(service, pack_id, monkeypatch):
    """A durable child still owns one place after its enqueue response is lost."""
    from tldw_Server_API.app.core.VN_Assets import worker as worker_module

    service.item_limit = 1
    row = service.repo.create_batch(pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=1)
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager, item_limit=1)
    msg = {"pack_id": pack_id, "user_id": 42, "batch_id": row["id"]}
    enqueue = worker_module.create_generate_variant_job

    def lose_response(*args, **kwargs):
        enqueue(*args, **kwargs)
        raise RuntimeError("child acknowledgement lost")

    with monkeypatch.context() as m:
        m.setattr(worker_module, "create_generate_variant_job", lose_response)
        with pytest.raises(RuntimeError, match="acknowledgement lost"):
            worker.handle_enqueue_batch(msg)
    assert len(children(service)) == 1
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.start_generation(pack_id)
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_QUEUE", "replacement")
    assert worker.handle_enqueue_batch(msg)["enqueued_count"] == 1
    assert len(children(service)) == 1


def test_retry_competes_with_an_unclaimed_variant_in_another_slot(service, pack_id):
    (slot,) = service.repo.list_slots(pack_id)
    other = service.create_slot(pack_id, VNAssetSlotCreate(slot_key="other", asset_type="sprite"))
    service.item_limit = 1
    failed = service.start_generation(pack_id, VNAssetGenerationRequest(slot_ids=[slot["id"]]))
    service.repo.fail_variant(batch_id=failed.batch_id, slot_id=slot["id"], variant_index=0, error="fixture failure")
    pending = service.start_generation(pack_id, VNAssetGenerationRequest(slot_ids=[other.id]))
    retry = VNAssetGenerationRequest(source_batch_id=failed.batch_id)
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.retry_slot(pack_id, slot["id"], retry)
    service.repo.cancel_batch(pending.batch_id)
    assert service.retry_slot(pack_id, slot["id"], retry).source_batch_id == failed.batch_id


def test_concurrent_v0_parents_with_different_queues_dispatch_each_variant_once(
    service, pack_id, tmp_path, monkeypatch
):
    """Two parent processes may resolve different settings before either child exists."""
    from threading import local

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.VN_Assets import jobs, worker

    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    row = service.repo.create_batch(pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=1)
    payload = {"batch_id": row["id"], "pack_id": pack_id, "user_id": 42}
    local_config = local()
    rendezvous = Barrier(2)
    enqueue = worker.create_generate_variant_job

    def overlap(*args, **kwargs):
        rendezvous.wait(timeout=8)
        return enqueue(*args, **kwargs)

    def fanout(queue):
        local_config.queue = queue
        db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id="concurrent-parent")
        try:
            manager = JobManager(db_path=tmp_path / "jobs.db")
            owner = VNAssetPackService(db, owner_user_id=42, jobs_manager=manager)
            return VNAssetGenerationWorker(repo=owner.repo, jobs_manager=manager).handle_enqueue_batch(payload)
        finally:
            db.close_connection()

    with monkeypatch.context() as m:
        m.setattr(worker, "create_generate_variant_job", overlap)
        m.setattr(jobs, "vn_asset_generation_jobs_queue", lambda: local_config.queue)
        with ThreadPoolExecutor(2) as pool:
            assert [r["enqueued_count"] for r in pool.map(fanout, ("generation", "high"))] == [1, 1]
    assert children(service) == [(slot_id, 0)]
    assert (
        VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager).handle_enqueue_batch(payload)[
            "enqueued_count"
        ]
        == 1
    )


def test_legacy_parent_adopts_existing_child_queue_and_pins_new_dispatches(service, pack_id, monkeypatch):
    from tldw_Server_API.app.core.VN_Assets.jobs import create_generate_variant_job

    slot_id = service.repo.list_slots(pack_id)[0]["id"]
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=2, options={"variant_count": 2}
    )
    payload = {"batch_id": row["id"], "pack_id": pack_id, "user_id": 42}
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_QUEUE", "high")
    create_generate_variant_job(service.jobs_manager, **payload, slot_id=slot_id, variant_index=0)
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_QUEUE", "generation")
    worker = VNAssetGenerationWorker(repo=service.repo, jobs_manager=service.jobs_manager)
    assert worker.handle_enqueue_batch(payload)["enqueued_count"] == 2
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_QUEUE", "high")
    assert worker.handle_enqueue_batch(payload)["enqueued_count"] == 2
    jobs = service.jobs_manager.list_jobs(domain="vn_assets", owner_user_id="42")
    assert sorted((job["payload"]["variant_index"], job["queue"]) for job in jobs) == [
        (0, "high"),
        (1, "generation"),
    ]


def test_overlapping_v0_parent_completion_after_partial_failure_restores_full_capacity(service, pack_id):
    """Completing fanout after an overlapping parent's partial failure must reserve all planned places."""
    service.item_limit = 2
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=2, options={"variant_count": 2}
    )
    failed = service.repo.fail_batch_fanout_if_active(
        row["id"],
        error="second child enqueue failed",
        planned_count=2,
        enqueued_count=1,
        reserved_count=1,
    )
    assert (failed["status"], failed["legacy_reserved_count"]) == ("failed", 1)
    assert service.repo.generation_capacity_used(pack_id) == 1

    completed = service.repo.complete_batch_fanout(
        row["id"],
        planned_count=2,
        enqueued_count=2,
        total_slots=1,
    )
    assert (completed["status"], completed["legacy_reserved_count"]) == ("enqueued", 2)
    assert service.repo.generation_capacity_used(pack_id) == 2
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.start_generation(pack_id)
    assert len(service.repo.list_batches(pack_id)) == 1


def test_non_failed_v0_batch_does_not_under_count_capacity_from_stale_legacy_reserved_count(service, pack_id):
    """Only failed V0 batches may narrow their reserved places via legacy_reserved_count."""
    service.item_limit = 2
    row = service.repo.create_batch(
        pack_id=pack_id, requested_by_user_id=42, status="queued", total_variants=2, options={"variant_count": 2}
    )
    service.repo.fail_batch_fanout_if_active(
        row["id"],
        error="partial failure",
        planned_count=2,
        enqueued_count=1,
        reserved_count=1,
    )
    active = service.repo.update_batch(row["id"], {"status": "processing"})
    assert active is not None
    assert (active["status"], active["legacy_reserved_count"]) == ("processing", 1)
    assert service.repo.generation_capacity_used(pack_id) == 2
    with pytest.raises(ValueError, match="vn_asset_pack_item_limit_exceeded"):
        service.start_generation(pack_id)
    assert len(service.repo.list_batches(pack_id)) == 1
