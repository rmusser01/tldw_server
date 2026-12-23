"""Exercise import admission through real archive, API, worker and SQLite components."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.vn_asset_constants import ERROR_ITEM_LIMIT_EXCEEDED
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    FakeJobManager,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    chacha_db as chacha_db,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    character_id as character_id,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    client as client,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    current_user_id as current_user_id,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    fake_jobs as fake_jobs,
)
from tldw_Server_API.tests.VN_Assets.test_portability_api import (
    service as service,
)
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    _create_completed_preview,
    _pack_payload,
    _slot_payload,
    _write_import_archive_from_payloads,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("mode", "last_count", "accepted"),
    [("untrusted_import", 1, False), ("untrusted_import", 0, True), ("trusted_restore", 1, True)],
)
@pytest.mark.asyncio
async def test_import_admission_preserves_lazy_slots_and_existing_restore_contract(
    tmp_path: Path,
    client: TestClient,
    fake_jobs: FakeJobManager,
    service: VNAssetPackService,
    character_id: int,
    mode: str,
    last_count: int,
    accepted: bool,
) -> None:
    """An untrusted overflow reports the normal failed import status without any staged writes."""
    template = _slot_payload()["slots"][0]
    slots = [
        dict(template, source_slot_id=i, slot_key=f"stage-{i}", variant_count=count)
        for i, count in enumerate([6, last_count], start=1)
    ]
    archive = _write_import_archive_from_payloads(
        tmp_path / "planned.tldw-vnpack", pack=_pack_payload(), slots={"slots": slots}, items={"items": []}
    )
    repo = service.repo
    preview = await _create_completed_preview(repo, archive)
    queued = client.post(
        "/api/v1/vn/vn-assets/import/commit",
        json={
            "preview_id": preview["id"],
            "trust_mode": mode,
            "target_mode": "create_new",
            "character_action": "link_existing_character",
            "target_character_id": character_id,
            "idempotency_key": "planned-import",
        },
    )
    assert queued.status_code == 202
    job_id = queued.json()["job_id"]
    job = fake_jobs.jobs[int(job_id)]
    worker = VNAssetGenerationWorker(repo=repo, jobs_manager=fake_jobs, item_limit=6, save_vn_asset_image=pytest.fail)
    if accepted:
        result = await worker.handle_import_commit(job["payload"])
        pack_id = result["pack_id"]
        assert service.get_pack(pack_id).planned_output_count == 6 + last_count
        assert [slot.variant_count for slot in service.list_slots(pack_id)] == [6, last_count]
    else:
        with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
            await worker.handle_import_commit(job["payload"])
        job["status"] = "failed"
        status = client.get(f"/api/v1/vn/vn-assets/portability/imports/{job_id}")
        assert status.status_code == 200
        assert status.json()["vn_status"] == "failed"
        assert status.json()["error_code"] == "import_failed"
        assert status.json()["error_message"] == ERROR_ITEM_LIMIT_EXCEEDED
        assert not status.json()["created_records"].get("slot_ids")
        assert repo.db.execute_query("SELECT COUNT(*) FROM vn_asset_packs").fetchone()[0] == 0
        assert repo.db.execute_query("SELECT COUNT(*) FROM vn_asset_slots").fetchone()[0] == 0
