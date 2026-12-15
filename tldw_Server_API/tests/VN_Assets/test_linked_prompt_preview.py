"""Compare public VN prompt previews with stored and delivered prompts."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import VNAssetPackCreate, VNAssetSlotCreate
from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import (
    FakeGenerationGate,
    FakeImageAdapter,
    FakeImageRegistry,
    FakeJobs,
    RecordingVNSaver,
)
from tldw_Server_API.tests.VN_Assets.test_vn_assets_api import (
    chacha_db as chacha_db,
)
from tldw_Server_API.tests.VN_Assets.test_vn_assets_api import (
    character_id as character_id,
)
from tldw_Server_API.tests.VN_Assets.test_vn_assets_api import (
    client as client,
)
from tldw_Server_API.tests.VN_Assets.test_vn_assets_api import (
    current_user_id as current_user_id,
)
from tldw_Server_API.tests.VN_Assets.test_vn_assets_api import (
    service as service,
)

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", [True, False])
async def test_preview_matches_generation_and_item_snapshot(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    linked: bool,
) -> None:
    """Default previews match generation, while a preview budget affects only that request."""
    ids = []
    if linked:
        books = WorldBookService(service.repo.db)
        ids = [books.create_world_book(title) for title in ("City", "Archive")]
        books.add_entry(ids[0], ["city"], "Blue doors.", priority=1)
        books.add_entry(ids[1], ["archive"], "Silver lamps.", priority=2)
        books.add_entry(ids[1], ["archive"], "Hidden stairs.", enabled=False)
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Archive",
            primary_character_id=character_id,
            source_world_book_ids=ids,
            style_prompt="watercolor",
            style_lock={"palette": "cool"},
            negative_prompt="blur",
        )
    )
    slot = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type="sprite",
            slot_key="sprite.main",
            prompt_template="portrait",
            labels={"mood": " calm "},
            negative_prompt_template="glare",
        ),
    )
    url = f"/api/v1/vn/vn-assets/packs/{pack.id}/prompt-preview"
    response = client.post(url, json={"slot_id": slot.id})
    assert response.status_code == 200
    preview = response.json()
    prompt = preview["prompt"]
    assert prompt.index("portrait") < prompt.index("watercolor") < prompt.index("Mira")
    assert "palette=cool" in prompt
    assert "mood=calm" in prompt
    assert preview["negative_prompt"] == "blur glare"
    limited = client.post(url, json={"slot_id": slot.id, "budgets": {"world_book": 0}}).json()
    if linked:
        assert prompt.index("Mira") < prompt.index("Silver lamps.") < prompt.index("Blue doors.")
        assert "Hidden stairs." not in prompt
        assert limited["prompt"] == prompt.split("\n\nWorld book:")[0]
        assert limited["negative_prompt"] == preview["negative_prompt"]
        assert limited["token_estimates"]["world_book"] == 0
        assert limited["omitted_source_counts"]["world_book"] == preview["token_estimates"]["world_book"] > 0
        assert any("world_book truncated" in warning for warning in limited["warnings"])
    else:
        assert preview["token_estimates"]["world_book"] == 0
        assert limited == preview

    jobs = FakeJobs()
    batch = service.start_generation(pack.id, jobs_manager=jobs)
    accepted = service.repo.get_batch(batch.batch_id)
    assert accepted is not None
    assert json.loads(accepted["recipe_json"])["slots"][0]["prompt_snapshot"] == preview
    adapter = FakeImageAdapter()
    worker = VNAssetGenerationWorker(
        repo=service.repo,
        jobs_manager=jobs,
        image_registry=FakeImageRegistry(adapter),
        backend_gate=FakeGenerationGate(),
        save_vn_asset_image=RecordingVNSaver(),
    )
    payload = {"pack_id": pack.id, "batch_id": batch.batch_id, "user_id": service.owner_user_id}
    worker.handle_enqueue_batch(payload)
    result = await worker.handle_generate_variant({**payload, "slot_id": slot.id, "variant_index": 0})
    assert adapter.requests[0].prompt == prompt
    assert adapter.requests[0].negative_prompt == preview["negative_prompt"]
    item = service.repo.get_item(result["item_id"])
    assert item is not None
    assert json.loads(item["source_prompt_snapshot_json"]) == preview


@pytest.mark.parametrize("missing", [True, False])
def test_preview_reports_unavailable_context_like_generation(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
    missing: bool,
) -> None:
    """Missing books and failed reads produce the same safe errors as generation."""
    books = WorldBookService(service.repo.db)
    book_id = books.create_world_book("Archive")
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Archive",
            primary_character_id=character_id,
            source_world_book_ids=[book_id],
        )
    )
    slot = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="sprite.main"))
    if missing:
        books.delete_world_book(book_id)
        expected = "vn_asset_world_book_unavailable"
    else:

        def fail_read(*_args: object, **_kwargs: object) -> None:
            """Simulate a failure in the configured book lookup."""
            raise OSError("private database detail")

        monkeypatch.setattr(WorldBookService, "get_entries", fail_read)
        expected = "vn_asset_world_book_context_unavailable"

    with pytest.raises(ValueError, match=expected):
        service.start_generation(pack.id, jobs_manager=FakeJobs())
    response = client.post(f"/api/v1/vn/vn-assets/packs/{pack.id}/prompt-preview", json={"slot_id": slot.id})
    assert response.status_code == 400
    assert response.json() == {"detail": expected}
