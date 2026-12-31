"""Real ChaChaNotes regressions for VN schema checks, provenance and bulk reviews."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import vn_assets, vn_play
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import VNAssetBulkReviewRequest, VNAssetPackCreate
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.exceptions import VNAssetApprovalConflict
from tldw_Server_API.app.core.VN_Assets.cleanup_blockers import VNAssetCleanupBlockerProvider
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import FakeJobs

pytestmark = pytest.mark.integration


@pytest.fixture
def db(tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Use a real file so a second request can open the same database."""
    database = CharactersRAGDB(str(tmp_path / "user.db"), client_id="vn-queries")
    try:
        yield database
    finally:
        database.close_connection()


@contextmanager
def _trace(db: CharactersRAGDB) -> Iterator[list[str]]:
    """Capture SQLite statements only for the operation under test."""
    statements: list[str] = []
    conn = db.get_connection()
    conn.set_trace_callback(lambda sql: statements.append(sql.strip().upper()))
    try:
        yield statements
    finally:
        conn.set_trace_callback(None)


def test_warm_pack_play_and_cleanup_skip_ddl(db: CharactersRAGDB) -> None:
    """Rebuild endpoint dependencies on each read, write and blocker lookup."""
    owner = User(id=42, username="owner")
    card = db.add_character_card({"name": "Primary"})
    assert not vn_assets.list_packs(service=vn_assets._service(db, owner, None))
    assert not vn_play.list_sessions(vn_play._service(db, owner))
    VNAssetCleanupBlockerProvider(db)
    with _trace(db) as queries:
        pack = vn_assets.create_pack(
            VNAssetPackCreate(primary_character_id=card, title="New"),
            service=vn_assets._service(db, owner, None),
        )
        assert vn_assets.list_packs(service=vn_assets._service(db, owner, None))[0].id == pack.id
        assert not vn_play.list_sessions(vn_play._service(db, owner))
        assert not VNAssetCleanupBlockerProvider(db).find_blockers(pack_id=pack.id, owner_user_id=42, candidates=[])
    ddl = [sql.split("(")[0] for sql in queries if sql.startswith(("CREATE", "ALTER", "DROP")) and "VN_" in sql]
    assert ddl == []


def test_skip_duplicate_lookup_indexes(db: CharactersRAGDB) -> None:
    """Keep native uniqueness and omit redundant secondary lookups."""
    VNAssetPacksRepository.initialized(db)
    VNPlayRepository.initialized(db)
    for table in (
        "vn_pack_portability_jobs",
        "vn_asset_idempotency_records",
        "vn_play_events",
        "vn_play_generation_actions",
    ):
        indexes = db.execute_query("SELECT name, [unique] FROM pragma_index_list(?)", (table,)).fetchall()
        signatures = [
            (unique, tuple(row[0] for row in db.execute_query("SELECT name FROM pragma_index_info(?)", (name,))))
            for name, unique in indexes
        ]
        unique_keys = {columns for unique, columns in signatures if unique}
        assert unique_keys
        assert not any(columns in unique_keys for unique, columns in signatures if not unique)


@pytest.mark.parametrize("repo", [VNAssetPacksRepository, VNPlayRepository])
def test_concurrent_opens_share_one_install(db: CharactersRAGDB, repo: type[Any]) -> None:
    """Start four initializations against independent thread-local handles."""
    barrier = Barrier(4)

    def open_repo() -> int:
        try:
            with _trace(db) as trace:
                barrier.wait(timeout=10)
                repo.initialized(db)
            return int(any(sql.startswith("CREATE TABLE") and "VN_" in sql for sql in trace))
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(open_repo) for _ in range(4)]
        assert sum(future.result() for future in futures) == 1


def test_warm_schema_repairs_missing_columns_and_recreated_files(db: CharactersRAGDB, tmp_path: Path) -> None:
    """Preserve legacy migrations even when the path and inode have not changed."""
    VNAssetPacksRepository.initialized(db)
    VNPlayRepository.initialized(db)
    with db.transaction() as conn:
        conn.execute("ALTER TABLE vn_asset_batches DROP COLUMN planned_count")
        conn.execute("ALTER TABLE vn_asset_idempotency_records DROP COLUMN status")
        conn.execute("ALTER TABLE vn_play_generation_revisions DROP COLUMN status")
    VNAssetPacksRepository.initialized(db)
    VNPlayRepository.initialized(db)
    db.execute_query("SELECT planned_count FROM vn_asset_batches")
    db.execute_query("SELECT status FROM vn_asset_idempotency_records")
    db.execute_query("SELECT status FROM vn_play_generation_revisions")
    db.close_connection()
    (tmp_path / "user.db").rename(tmp_path / "previous.db")
    for path in (tmp_path / "user.db", tmp_path / "other.db"):
        fresh = CharactersRAGDB(str(path), client_id="other")
        try:
            assert not VNAssetPacksRepository.initialized(fresh).list_packs()
            assert not VNPlayRepository.initialized(fresh).list_sessions(owner_user_id=9)
        finally:
            fresh.close_connection()


@pytest.mark.parametrize("column", ["storage_token", "storage_progress_json"])
def test_warm_schema_restores_each_missing_storage_column(db: CharactersRAGDB, column: str) -> None:
    """A pre-receipt file restored in place must still support the next storage transaction."""
    VNAssetPacksRepository.initialized(db)
    with db.transaction() as conn:
        if column == "storage_token":
            conn.execute("ALTER TABLE vn_asset_idempotency_records DROP COLUMN storage_token")
        else:
            conn.execute("ALTER TABLE vn_asset_idempotency_records DROP COLUMN storage_progress_json")
    VNAssetPacksRepository.initialized(db)
    db.execute_query("SELECT storage_token, storage_progress_json FROM vn_asset_idempotency_records")


def test_latest_provenance_transfers_only_winning_journals(db: CharactersRAGDB) -> None:
    """An older full journal must never cross the SQLite row-factory boundary."""
    repo = VNAssetPacksRepository.initialized(db)
    for owner, pack_ids in [(42, [1, 2]), (17, [1, 3])]:
        preview = repo.create_import_preview(
            owner_user_id=owner, job_id=str(owner), status="completed", archive_path="preview.vnpack"
        )
        for pack_id in pack_ids:
            for n in range(16):
                repo.create_import_journal(
                    owner_user_id=owner,
                    preview_id=preview["id"],
                    job_id=f"{owner}-{pack_id}-{n}",
                    status="completed" if n < 15 else "failed",
                    stage="completed",
                    trust_mode="trusted_restore",
                    target_mode="create_new",
                    target_pack_id=pack_id,
                    completed_at=f"2026-05-{min(n + 1, 14):02d}T00:00:00Z",
                    id_maps={"payload": "x" * 500},
                )

    payloads = []
    conn = db.get_connection()
    original = conn.row_factory

    def count_payloads(cursor: Any, values: tuple[Any, ...]) -> Any:
        row = original(cursor, values)
        if any(column[0] == "id_maps_json" for column in cursor.description):
            payloads.append(row["job_id"])
        return row

    conn.row_factory = count_payloads
    try:
        result = repo.latest_completed_import_provenance_by_pack_ids(owner_user_id=42, pack_ids=[2, 1, 3, 4, 2])
    finally:
        conn.row_factory = original
    assert {key: row["job_id"] for key, row in result.items()} == {1: "42-1-14", 2: "42-2-14"}
    assert sorted(payloads) == ["42-1-14", "42-2-14"]


def _items(db: CharactersRAGDB, size: int, owner: int = 42) -> tuple[VNAssetPackService, int, list[int]]:
    """Seed enough rows to cross multiple review batches."""
    service = VNAssetPackService(db, owner_user_id=owner)
    card_id = db.add_character_card({"name": f"Character {owner}"})
    pack_id = service.repo.create_pack(owner_user_id=owner, primary_character_id=card_id, title="Pack")["id"]
    slot = service.repo.create_slot(pack_id=pack_id, slot_key="main", asset_type="sprite")
    with db.transaction() as conn:
        conn.executemany(
            """INSERT INTO vn_asset_items(pack_id,slot_id,generated_file_id,review_status,preferred)
               VALUES (?, ?, ?, 'approved', ?)""",
            [(pack_id, slot["id"], n + 1, n == 0) for n in range(size)],
        )
    return service, pack_id, [item["id"] for item in service.repo.list_items(pack_id)]


@pytest.mark.parametrize("size", [1, 5, 1001])
def test_batch_review_uses_bounded_queries(db: CharactersRAGDB, size: int) -> None:
    """The count follows the number of chunks, preserving duplicate IDs and order."""
    service, pack, ids = _items(db, size)
    requested = [*reversed(ids), ids[0]]
    request = VNAssetBulkReviewRequest(item_ids=requested, review_status="rejected")
    with _trace(db) as trace:
        reviewed = service.bulk_review_items_for_pack(pack, request)
    assert [item.id for item in reviewed] == requested
    assert all(item.review_status == "rejected" and not item.preferred for item in reviewed)
    batches = (size + 399) // 400
    assert sum(sql.startswith("UPDATE VN_ASSET_ITEMS") for sql in trace) == batches
    assert sum(sql.startswith("SELECT") for sql in trace) <= 4 + 2 * batches


def test_invalid_item_in_last_batch_prevents_any_writes(db: CharactersRAGDB) -> None:
    """Missing, foreign, deleted and wrong-pack entries fail before the first write."""
    service, pack_id, ids = _items(db, 405)
    _, foreign, other = _items(db, 1, owner=17)
    for bad in [other[0], -1]:
        with _trace(db) as trace, pytest.raises(ValueError, match="item_not_found"):
            service.bulk_review_items_for_pack(
                pack_id, VNAssetBulkReviewRequest(item_ids=[*ids, bad], review_status="hidden")
            )
        assert not any(sql.startswith("UPDATE VN_ASSET_ITEMS") for sql in trace)
    with db.transaction() as conn:
        conn.execute("UPDATE vn_asset_packs SET owner_user_id=42 WHERE id=?", (foreign,))
    with pytest.raises(ValueError, match="item_not_found"):
        service.bulk_review_items_for_pack(
            pack_id, VNAssetBulkReviewRequest(item_ids=[*ids, *other], review_status="hidden")
        )
    with db.transaction() as conn:
        conn.execute("UPDATE vn_asset_packs SET deleted=1 WHERE id=?", (foreign,))
    with pytest.raises(ValueError, match="item_not_found"):
        service.bulk_review_items(VNAssetBulkReviewRequest(item_ids=[*ids, *other], review_status="hidden"))
    assert all(item["review_status"] == "approved" for item in service.repo.list_items(pack_id))


def test_bulk_approval_rechecks_file_before_mutation(db: CharactersRAGDB) -> None:
    """Treat stale verification in a later batch as one failed operation."""
    service, pack_id, ids = _items(db, 405)
    rejected = VNAssetBulkReviewRequest(item_ids=ids, review_status="rejected")
    service.bulk_review_items_for_pack(pack_id, rejected)
    checked = {item_id: (index + 1, None) for index, item_id in enumerate(ids)}
    with db.transaction() as conn:
        conn.execute("UPDATE vn_asset_items SET mime_type='image/png' WHERE id=?", (ids[-1],))
    approved = VNAssetBulkReviewRequest(item_ids=ids, review_status="approved")
    with pytest.raises(VNAssetApprovalConflict) as error:
        service.bulk_review_items_for_pack(pack_id, approved, verified_files=checked)
    assert error.value.item_id == ids[-1]
    assert all(item["review_status"] == "rejected" for item in service.repo.list_items(pack_id))


@pytest.mark.asyncio
async def test_bulk_approval_batches_preflight_and_keeps_preferred(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch file preflight and skip depth work for sprite-only approvals."""
    service, pack, ids = _items(db, 8)
    service.jobs_manager = object()
    inspected: list[int] = []

    async def inspect(references: list[Any], **kwargs: Any) -> list[Any]:
        inspected.extend(ref.item_id for ref in references)
        return []

    monkeypatch.setattr(vn_assets, "inspect_runtime_assets", inspect)
    requested = [*ids, ids[0]]
    request = VNAssetBulkReviewRequest(item_ids=requested, review_status="approved")
    # SQLite traces are connection-local. Use the caller transaction so both
    # approval phases run on the traced connection instead of separate workers.
    with db.transaction(), _trace(db) as trace:
        approved = await vn_assets.bulk_review_items(pack, request, service)
    assert inspected == ids
    assert [item.id for item in approved] == requested
    assert approved[0].preferred
    assert 0 < sum(sql.startswith("SELECT") for sql in trace) <= 10


def test_late_database_failure_rolls_back_first_batch_in_outer_transaction(db: CharactersRAGDB) -> None:
    """An enclosing caller may catch a review error and still commit other work."""

    service, pack, ids = _items(db, 405)
    with db.transaction() as conn:
        conn.execute(
            """CREATE TRIGGER fail_last BEFORE UPDATE ON vn_asset_items
               WHEN NEW.generated_file_id = 405 BEGIN SELECT RAISE(ABORT, 'failed'); END"""
        )
        request = VNAssetBulkReviewRequest(item_ids=ids, review_status="rejected")
        with pytest.raises(sqlite3.IntegrityError, match="failed"):
            service.bulk_review_items_for_pack(pack, request)
    assert all(item["review_status"] == "approved" for item in service.repo.list_items(pack))


def test_mixed_bulk_approval_enqueues_only_missing_depth_for_approved_parent(db: CharactersRAGDB) -> None:
    """A background needs its lazy depth job even when reviewed alongside sprites."""
    jobs = FakeJobs()
    owner, pack_id, ids = _items(db, 2)
    service = VNAssetPackService(db, owner_user_id=owner.owner_user_id, jobs_manager=jobs)
    background = service.repo.create_slot(pack_id=pack_id, asset_type="background", slot_key="interior")
    depth = service.repo.create_slot(
        pack_id=pack_id,
        asset_type="depth_companion",
        slot_key="depth",
        variant_count=0,
        required_for_runtime=False,
        depends_on_slot_id=background["id"],
    )
    parent = service.repo.create_item(pack_id=pack_id, slot_id=background["id"])
    request = VNAssetBulkReviewRequest(item_ids=[ids[1], parent["id"], ids[0]], review_status="approved")
    service.bulk_review_items_for_pack(pack_id, request)
    assert len(jobs.created) == 1
    batch = service.repo.get_batch(jobs.created[0]["payload"]["batch_id"])
    assert batch is not None
    assert json.loads(batch["options_json"])["slot_ids"] == [depth["id"]]
    assert json.loads(batch["recipe_json"])["slots"][0]["parent_item_id"] == parent["id"]


def test_bulk_review_rejects_pending_upload_reservation_as_not_found(db: CharactersRAGDB) -> None:
    """Unpublished upload placeholders must never be exposed or mutated by bulk review."""
    service, pack_id, ids = _items(db, 1)
    slot = service.repo.list_slots(pack_id)[0]
    with db.transaction() as conn:
        cur = conn.execute(
            """INSERT INTO vn_asset_items(pack_id, slot_id, source, review_status, generated_file_id)
               VALUES (?, ?, 'uploaded', 'hidden', NULL)""",
            (pack_id, slot["id"]),
        )
        pending_upload_id = int(cur.lastrowid)

    for status in ("draft", "rejected", "approved"):
        with pytest.raises(ValueError, match="item_not_found"):
            service.bulk_review_items_for_pack(
                pack_id,
                VNAssetBulkReviewRequest(item_ids=[ids[0], pending_upload_id], review_status=status),
            )
    with pytest.raises(ValueError, match="item_not_found"):
        service.repo.review_references([pending_upload_id], owner_user_id=42, pack_id=pack_id)

    row = db.execute_query(
        "SELECT review_status, generated_file_id FROM vn_asset_items WHERE id = ?",
        (pending_upload_id,),
    ).fetchone()
    assert row["review_status"] == "hidden"
    assert row["generated_file_id"] is None
