"""Planned-output limits under concurrent writes to a real VN SQLite database."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import ERROR_ITEM_LIMIT_EXCEEDED
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetPackCreate, VNAssetSlotCreate, VNAssetSlotUpdate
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


@pytest.fixture
def pack_id(service: VNAssetPackService, character_id: int) -> int:
    """Create an empty owned pack."""
    return service.create_pack(VNAssetPackCreate(title="Limit", primary_character_id=character_id)).id


@pytest.mark.parametrize("actions", [("create", "create"), ("edit", "edit"), ("matrix", "edit")])
def test_concurrent_requests_compete_for_the_last_six_outputs(
    service: VNAssetPackService, pack_id: int, tmp_path: Path, actions: tuple[str, str]
) -> None:
    """Both contenders finish any optimistic reads before either acquires the writer lock."""
    slots = [
        service.create_slot(pack_id, VNAssetSlotCreate(asset_type="sprite", slot_key=key, variant_count=0))
        for key in ("idle-a", "idle-b")
    ]
    barrier = Barrier(2)

    def compete(index: int) -> str:
        db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id=f"slot-{index}")
        try:
            contender = VNAssetPackService(db, owner_user_id=42, item_limit=6)
            started = False

            def synchronize(statement: str) -> None:
                nonlocal started
                if not started and statement.startswith("BEGIN IMMEDIATE"):
                    started = True
                    barrier.wait(timeout=10)

            db.get_connection().set_trace_callback(synchronize)
            try:
                if actions[index] == "create":
                    contender.create_slot(
                        pack_id, VNAssetSlotCreate(asset_type="sprite", slot_key=f"new-{index}", variant_count=6)
                    )
                elif actions[index] == "edit":
                    contender.update_slot_for_pack(pack_id, slots[index].id, VNAssetSlotUpdate(variant_count=6))
                else:
                    contender.apply_matrix(pack_id, "starter", {})
            except ValueError as exc:
                return str(exc)
            finally:
                db.get_connection().set_trace_callback(None)
                assert started and not barrier.broken
            return "accepted"
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(compete, range(2)))
    assert sorted(outcomes) == ["accepted", ERROR_ITEM_LIMIT_EXCEEDED]
    assert sum(slot.variant_count for slot in service.list_slots(pack_id)) == 6
    if actions[0] == "matrix":
        assert len(service.list_slots(pack_id)) == (10 if outcomes[0] == "accepted" else 2)


def test_replace_count_and_release_capacity_at_the_limit(service: VNAssetPackService, pack_id: int) -> None:
    """Lazy slots cost zero, and a replacement only spends the difference."""
    service.item_limit = 6
    matrix = service.apply_matrix(pack_id, "starter", {})
    lazy = next(slot for slot in matrix if slot.asset_type == "depth_companion")
    other = next(slot for slot in matrix if slot.asset_type == "sprite")
    assert lazy.variant_count == 0
    service.update_slot(other.id, VNAssetSlotUpdate(variant_count=1))
    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        service.update_slot(lazy.id, VNAssetSlotUpdate(variant_count=1, slot_key="must-not-stick"))
    assert service.repo.get_slot(lazy.id)["slot_key"] == lazy.slot_key
    service.update_slot(other.id, VNAssetSlotUpdate(variant_count=0))
    service.update_slot(lazy.id, VNAssetSlotUpdate(variant_count=1))
    assert service.get_pack(pack_id).planned_output_count == 6


def test_matrix_failure_inside_existing_transaction_restores_capacity(
    service: VNAssetPackService, pack_id: int
) -> None:
    """A caller catching a late dependency error must not commit a partial matrix."""
    with service.repo.db.transaction():
        with pytest.raises(ValueError, match="dependent_slot_not_found"):
            service.repo.create_slots_for_matrix(
                pack_id=pack_id,
                slot_specs=[
                    {"asset_type": "sprite", "slot_key": "first"},
                    {"asset_type": "depth_companion", "slot_key": "second", "depends_on_slot_key": "missing"},
                ],
            )
        service.create_slot(pack_id, VNAssetSlotCreate(asset_type="sprite", slot_key="kept"))
    assert [slot.slot_key for slot in service.list_slots(pack_id)] == ["kept"]


def test_http_creation_over_full_pack_returns_existing_error(
    service: VNAssetPackService, pack_id: int, client: TestClient
) -> None:
    """An over-budget request reports the public error and leaves the plan intact."""
    service.repo.create_slots_for_matrix(
        pack_id=pack_id,
        slot_specs=[{"asset_type": "sprite", "slot_key": str(i), "variant_count": 6} for i in range(50)],
    )
    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots", json={"asset_type": "sprite", "slot_key": "overflow"}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == ERROR_ITEM_LIMIT_EXCEEDED
    assert service.get_pack(pack_id).planned_output_count == 300


def test_list_and_detail_read_narrow_totals_in_constant_queries(
    service: VNAssetPackService, pack_id: int, character_id: int
) -> None:
    """Read only count inputs from slots, including empty packs and lazy zeroes."""
    db = service.repo.db
    connection = db.get_connection()
    statements: list[str] = []
    slot_columns: set[str] = set()

    def observe(action: int, table: str, column: str, database: str, source: str) -> int:
        if action == sqlite3.SQLITE_READ and table == "vn_asset_slots":
            slot_columns.add(column)
        return sqlite3.SQLITE_OK

    def read_totals() -> tuple[dict[int, int], int]:
        statements.clear()
        connection.set_trace_callback(statements.append)
        connection.set_authorizer(observe)
        try:
            totals = {pack.id: pack.planned_output_count for pack in service.list_packs()}
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)
        return totals, len(statements)

    expected = {pack_id: 0}
    single, query_count = read_totals()
    assert single == expected
    for count in (0, 1, 3):
        pack = service.create_pack(VNAssetPackCreate(title=f"Pack {count}", primary_character_id=character_id))
        service.create_slot(
            pack.id,
            VNAssetSlotCreate(asset_type="sprite", slot_key="custom", variant_count=count, prompt_template="private"),
        )
        expected[pack.id] = count
    service.apply_matrix(pack.id, "starter", {})
    expected[pack.id] += 6
    service.repo.create_pack(owner_user_id=7, primary_character_id=character_id, title="Foreign")
    assert read_totals() == (expected, query_count)
    assert "variant_count" in slot_columns <= {"id", "pack_id", "variant_count"}

    for target, count in expected.items():
        statements.clear()
        slot_columns.clear()
        connection.set_authorizer(observe)
        connection.set_trace_callback(statements.append)
        try:
            assert service.get_pack(target).planned_output_count == count
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)
        assert "variant_count" in slot_columns <= {"id", "pack_id", "variant_count"}
        assert sum("vn_asset_slots" in sql.lower() for sql in statements) == 1

    statements.clear()
    connection.set_trace_callback(statements.append)
    try:
        setup, _ = service.list_packs_for_setup()
    finally:
        connection.set_trace_callback(None)
    assert all(pack.planned_output_count == 0 for pack in setup)
    assert not any("vn_asset_slots" in sql.lower() for sql in statements)


@pytest.mark.parametrize("mode", ["create_new", "update_existing"])
def test_import_staging_stays_private_until_publication(service: VNAssetPackService, pack_id: int, mode: str) -> None:
    """A checkpoint hides a new pack or the new slot of an existing pack."""
    repo = service.repo
    slot = service.create_slot(pack_id, VNAssetSlotCreate(asset_type="sprite", slot_key="unpublished"))
    preview = repo.create_import_preview(owner_user_id=42, job_id="preview", status="ready", archive_path="pack")
    journal = repo.create_import_journal(
        owner_user_id=42,
        preview_id=preview["id"],
        job_id="import",
        status="processing",
        stage="copying_assets",
        trust_mode="untrusted",
        target_mode=mode,
        target_pack_id=pack_id,
        created_records={"checkpoint_version": 1, "pack_id": pack_id, "slot_ids": [slot.id], "item_ids": []},
    )
    if mode == "create_new":
        assert service.list_packs() == []
        with pytest.raises(ValueError, match="pack_not_found"):
            service.get_pack(pack_id)
    else:
        assert [pack.planned_output_count for pack in service.list_packs()] == [0]
        assert service.get_pack(pack_id).planned_output_count == 0
        service.item_limit = 1
        with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
            service.create_slot(pack_id, VNAssetSlotCreate(asset_type="sprite", slot_key="racing-import"))
    repo.update_import_journal(journal["id"], {"status": "completed", "completed_at": "2026-01-01T00:00:00Z"})
    assert [pack.planned_output_count for pack in service.list_packs()] == [1]
    assert service.get_pack(pack_id).planned_output_count == 1


def test_repository_enforces_default_limit_for_direct_writes(service: VNAssetPackService, pack_id: int) -> None:
    """Callers without a service override still receive the standard per-pack limit."""
    repo = service.repo
    repo.create_slots_for_matrix(
        pack_id=pack_id,
        slot_specs=[{"asset_type": "sprite", "slot_key": str(i), "variant_count": 6} for i in range(50)],
    )
    lazy = repo.create_slot(pack_id=pack_id, asset_type="depth_companion", slot_key="lazy", variant_count=0)
    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        repo.create_slot(pack_id=pack_id, asset_type="sprite", slot_key="overflow")
    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        repo.update_slot(lazy["id"], {"variant_count": 1})
    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        repo.create_slots_for_matrix(pack_id=pack_id, slot_specs=[{"asset_type": "sprite", "slot_key": "matrix"}])
    assert service.get_pack(pack_id).planned_output_count == 300
