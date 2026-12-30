"""Regression tests for TASK-17886 (#5026, #5007, #4995, #4994, #5005)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import UserNotFoundError
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import (
    RETENTION_POLICY_PURGE_PENDING,
    AuthnzGeneratedFilesRepo,
)
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import (
    _OriginalFileReader,
    _register_or_rollback_original_file,
)
from tldw_Server_API.app.core.Storage import generated_file_helpers as gf_helpers
from tldw_Server_API.app.core.Storage.filesystem_storage import _ordinary_windows_path
from tldw_Server_API.app.core.Utils.path_utils import _normalize_windows_extended_prefix
from tldw_Server_API.app.services import admin_data_ops_service as admin_ops
from tldw_Server_API.app.services import storage_cleanup_service as cleanup_svc
from tldw_Server_API.app.services import storage_quota_service as quota_mod

pytestmark = pytest.mark.unit


def _make_sqlite_pool(db_path: Path) -> DatabasePool:
    ensure_authnz_tables(db_path)
    return DatabasePool(Settings(DATABASE_URL=f"sqlite:///{db_path}"))


def test_original_file_reader_blocks_bypass_and_nonsequential_seeks(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    payload = b"0123456789abcdef"
    sample.write_bytes(payload)
    with sample.open("rb") as fh:
        reader = _OriginalFileReader(fh)
        assert not hasattr(reader, "raw")
        assert not hasattr(reader, "fileno")
        assert not hasattr(reader, "detach")

        # Size-probe seek(0, SEEK_END) followed by rewind to 0 must succeed cleanly
        assert reader.seek(0, os.SEEK_END) == len(payload)
        assert reader.tell() == len(payload)
        assert reader.seek(0, os.SEEK_SET) == 0
        assert reader.read1(6) == payload[:6]
        buf = bytearray(10)
        assert reader.readinto1(buf) == 10
        assert bytes(buf) == payload[6:]
        assert reader.digest.hexdigest() == hashlib.sha256(payload).hexdigest()

        # Non-sequential seek followed by read must raise rather than silently corrupt digest
        reader.seek(4, os.SEEK_SET)
        with pytest.raises(io.UnsupportedOperation):
            reader.read(4)


def test_windows_extended_prefix_normalization() -> None:
    assert _normalize_windows_extended_prefix("\\\\?\\C:\\data\\file.txt") == "C:\\data\\file.txt"
    assert _normalize_windows_extended_prefix("\\\\?\\UNC\\server\\share\\file.txt") == "\\\\server\\share\\file.txt"
    assert _normalize_windows_extended_prefix("\\\\?\\unc\\server\\share\\file.txt") == "\\\\server\\share\\file.txt"
    from pathlib import PureWindowsPath

    assert str(_ordinary_windows_path(PureWindowsPath("\\\\?\\C:\\data\\file.txt"))) == "C:\\data\\file.txt"
    assert str(_ordinary_windows_path(PureWindowsPath("\\\\?\\unc\\server\\share\\file.txt"))) == "\\\\server\\share\\file.txt"


@pytest.mark.asyncio
async def test_storage_quota_missing_user_and_retained_floor(tmp_path: Path) -> None:
    db_path = tmp_path / "authnz.db"
    pool = _make_sqlite_pool(db_path)
    await pool.initialize()
    try:
        with sqlite3.connect(db_path) as raw_conn:
            raw_conn.execute(
                "INSERT INTO users (id, uuid, username, email, password_hash, storage_used_mb, retained_media_bytes) "
                "VALUES (77, 'uuid-u77', 'u77', 'u77@example.com', 'hash', 5.0, ?)",
                (2 * 1024 * 1024,),
            )
            raw_conn.commit()
        svc = quota_mod.StorageQuotaService(db_pool=pool)
        await svc.initialize()
        with pytest.raises(UserNotFoundError):
            await svc.calculate_user_storage(999999, update_database=True)
        assert "storage_calc:999999" not in svc.storage_cache
        with pytest.raises(UserNotFoundError):
            await svc.calculate_user_storage(999999, update_database=False)
        assert "storage_calc:999999" not in svc.storage_cache

        # Removing 10MB must clamp to retained_media_bytes floor (2.0 MB), not 0.0
        res = await svc.update_usage(77, 10 * 1024 * 1024, operation="remove")
        assert pytest.approx(res["legacy_storage_used_mb"], abs=1e-4) == 2.0
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_get_storage_service_does_not_publish_uninitialized_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    await quota_mod.reset_storage_service()
    gate = asyncio.Event()
    inits = 0

    class SlowService(quota_mod.StorageQuotaService):
        async def initialize(self) -> None:
            nonlocal inits
            inits += 1
            await gate.wait()
            self._initialized = True

    monkeypatch.setattr(quota_mod, "StorageQuotaService", SlowService)
    t1 = asyncio.create_task(quota_mod.get_storage_service())
    await asyncio.sleep(0)
    assert quota_mod._storage_service is None
    t2 = asyncio.create_task(quota_mod.get_storage_service())
    await asyncio.sleep(0)
    gate.set()
    s1, s2 = await asyncio.gather(t1, t2)
    assert s1 is s2 and s1._initialized is True and inits == 1
    await quota_mod.reset_storage_service()


@pytest.mark.asyncio
async def test_generated_file_helpers_cleanup_on_cancelled_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(gf_helpers, "_get_user_outputs_dir", lambda _uid: tmp_path)

    class CancellingService:
        async def check_combined_quota(self, *args: Any, **kwargs: Any) -> tuple[bool, dict[str, Any]]:
            return True, {}

        async def register_generated_file(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise asyncio.CancelledError()

    async def fake_get_storage_service() -> Any:
        return CancellingService()

    monkeypatch.setattr(gf_helpers, "get_storage_service", fake_get_storage_service)
    with pytest.raises(asyncio.CancelledError):
        await gf_helpers.save_and_register_file_export(
            user_id=1,
            file_bytes=b"hello export",
            file_format="txt",
        )
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


@pytest.mark.asyncio
async def test_purge_old_trashed_files_handles_purge_pending_and_poison_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "trash.db"
    pool = _make_sqlite_pool(db_path)
    with sqlite3.connect(db_path) as raw_conn:
        raw_conn.execute(
            "INSERT INTO users (id, uuid, username, email, password_hash) "
            "VALUES (88, 'uuid-u88', 'u88', 'u88@example.com', 'h')"
        )
        raw_conn.commit()
    await pool.initialize()
    try:
        repo = AuthnzGeneratedFilesRepo(db_pool=pool)
        old_iso = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
        recent_iso = datetime.now(timezone.utc).isoformat()
        async with pool.transaction() as conn:
            # id=1: poison old trashed row
            await conn.execute(
                "INSERT INTO generated_files (id, uuid, user_id, filename, storage_path, file_category, "
                "source_feature, file_size_bytes, is_deleted, deleted_at, retention_policy) "
                "VALUES (1, 'u-1', 88, 'poison.txt', 'a/poison.txt', 'export', 'export', 10, 1, ?, 'standard')",
                (old_iso,),
            )
            # id=2: brand-new purge_pending row (deleted just now — must NOT wait 30 days)
            await conn.execute(
                "INSERT INTO generated_files (id, uuid, user_id, filename, storage_path, file_category, "
                "source_feature, file_size_bytes, is_deleted, deleted_at, retention_policy) "
                "VALUES (2, 'u-2', 88, 'pending.txt', 'a/pending.txt', 'export', 'export', 10, 1, ?, ?)",
                (recent_iso, RETENTION_POLICY_PURGE_PENDING),
            )

        seen_ids: list[int] = []

        async def fake_purge(self: Any, records: list[dict[str, Any]], *, trash_only: bool = True) -> int:
            rec_id = int(records[0]["id"])
            seen_ids.append(rec_id)
            if rec_id == 1:
                raise OSError("poison row")
            await repo.hard_delete_file(rec_id)
            return 1

        monkeypatch.setattr(cleanup_svc.StorageQuotaService, "purge_generated_files", fake_purge)
        purged = await cleanup_svc.purge_old_trashed_files(repo, retention_days=30, batch_size=1)
        assert purged == 1
        assert seen_ids == [1, 2]
        assert await repo.get_file_by_id(2) is None
    finally:
        await pool.close()


def test_backup_cache_bounds_high_offset_and_prevents_stale_republication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    admin_ops._reset_backup_cache_for_tests()
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setattr(admin_ops, "_MAX_BACKUP_CACHE_WINDOW", 2)
    bdir = tmp_path / "authnz"
    bdir.mkdir(parents=True)
    for idx in range(5):
        p = bdir / f"backup_{idx}.db"
        p.write_text(f"data-{idx}")

    # High offset exceeding _MAX_BACKUP_CACHE_WINDOW caches a bounded prefix + total (not all 5 rows)
    page, total = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=3)
    assert total == 5 and len(page) == 2
    cached = admin_ops._backup_cache.get(("authnz", None))
    assert cached is not None
    assert cached.total == 5
    assert len(cached.rows) == 2

    # Repeated out-of-range offset is served from cached total without rescanning
    scan_calls = 0
    real_scan = admin_ops._scan_backup_window

    def counting_scan(dataset: str | None, user_id: int | None, size: int) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return real_scan(dataset, user_id, size)

    monkeypatch.setattr(admin_ops, "_scan_backup_window", counting_scan)
    empty_page, empty_total = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=50)
    assert empty_page == [] and empty_total == 5 and scan_calls == 0

    # Fresh cache with known total scans only once (not twice) for a deeper page window.
    deep_page, deep_total = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=3)
    assert deep_total == 5 and len(deep_page) == 2 and scan_calls == 1

    # Stale older scan of equal length must not overwrite a fresher cached snapshot
    older = admin_ops._BackupWindow(scanned_at=cached.scanned_at - 1.0, rows=cached.rows, total=5)
    admin_ops._publish_backup_window(("authnz", None), older, admin_ops._backup_cache_state.generation)
    assert admin_ops._backup_cache[("authnz", None)].scanned_at == cached.scanned_at

    # Invalidation during an in-flight scan must block publishing the stale pre-invalidation snapshot
    admin_ops._reset_backup_cache_for_tests()

    def invalidating_scan(dataset: str | None, user_id: int | None, size: int) -> Any:
        win = real_scan(dataset, user_id, size)
        admin_ops._invalidate_backup_cache()
        return win

    monkeypatch.setattr(admin_ops, "_scan_backup_window", invalidating_scan)
    page2, total2 = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=0)
    assert total2 == 5 and len(page2) == 2
    assert ("authnz", None) not in admin_ops._backup_cache


@pytest.mark.asyncio
async def test_permanent_delete_and_empty_trash_reconcile_retained_media_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """#5026: Permanent media delete and empty-trash reconcile retained_media_bytes best-effort."""
    from types import SimpleNamespace

    from fastapi import Response

    from tldw_Server_API.app.api.v1.endpoints.media import item as media_item
    from tldw_Server_API.app.api.v1.endpoints.media import listing as media_listing

    reconcile_calls: list[tuple[int, Any]] = []
    should_fail = False

    class FakeQuotaService:
        async def reconcile_media_originals(self, user_id: int, db: Any) -> int:
            reconcile_calls.append((user_id, db))
            if should_fail:
                raise RuntimeError("reconcile boom")
            return 0

    async def fake_get_storage_service() -> Any:
        return FakeQuotaService()

    async def noop_delete_vectors(*_a: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr(quota_mod, "get_storage_service", fake_get_storage_service)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.utils.rag_cache.invalidate_rag_caches", lambda *_a, **_kw: None)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.utils.rag_cache.delete_media_vectors", noop_delete_vectors)

    db = create_media_database(db_path=str(tmp_path / "media.db"), client_id="7")
    try:
        mid1, _, _ = db.add_media_with_keywords(title="One", media_type="text", content="alpha", keywords=[])
        mid2, _, _ = db.add_media_with_keywords(title="Two", media_type="text", content="beta", keywords=[])
        mid3, _, _ = db.add_media_with_keywords(title="Three", media_type="text", content="gamma", keywords=[])
        assert db.mark_as_trash(mid1) is True
        assert db.mark_as_trash(mid2) is True

        user = SimpleNamespace(id=7)
        resp = await media_item.permanently_delete_media_item(media_id=mid1, db=db, current_user=user)
        assert resp.status_code == 204
        assert reconcile_calls == [(7, db)]

        # Best-effort: reconciliation error must not fail already-committed 204 response
        should_fail = True
        resp_err = await media_item.permanently_delete_media_item(media_id=mid2, db=db, current_user=user)
        assert resp_err.status_code == 204
        assert len(reconcile_calls) == 2

        # empty_media_trash_endpoint skips reconciliation when trash is empty
        reconcile_calls.clear()
        res_empty = await media_listing.empty_media_trash_endpoint(
            response=Response(),
            db=db,
            current_user=user,
        )
        assert res_empty["deleted_count"] == 0
        assert reconcile_calls == []

        # Trashing mid3 and emptying trash reconciles best-effort even when reconcile raises
        assert db.mark_as_trash(mid3) is True
        res_deleted = await media_listing.empty_media_trash_endpoint(
            response=Response(),
            db=db,
            current_user=user,
        )
        assert res_deleted["deleted_count"] == 1
        assert reconcile_calls == [(7, db)]
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_register_or_rollback_original_file_shields_delete_from_task_cancel() -> None:
    """Task.cancel() during registration must still finish compensating storage.delete()."""
    entered = asyncio.Event()
    delete_completed = False

    class CancellingQuota:
        async def register_media_original(self, *_a: Any, **_kw: Any) -> None:
            entered.set()
            await asyncio.sleep(10)

    class SlowDeleteStorage:
        async def get_size(self, _path: str) -> int:
            return 12

        async def delete(self, _path: str) -> bool:
            nonlocal delete_completed
            await asyncio.sleep(0.03)
            delete_completed = True
            return True

    class EmptyMediaFilesDB:
        def get_media_files(self, _media_id: int) -> list[dict[str, Any]]:
            return []

    task = asyncio.create_task(
        _register_or_rollback_original_file(
            storage=SlowDeleteStorage(),
            quota_service=CancellingQuota(),
            db=EmptyMediaFilesDB(),
            user_id=7,
            media_id=42,
            storage_path="storage/42/doc.pdf",
            original_filename="doc.pdf",
            mime_type="application/pdf",
            checksum="abc",
            result={},
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert delete_completed is True
