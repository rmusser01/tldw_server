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
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import (
    RETENTION_POLICY_PURGE_PENDING,
    AuthnzGeneratedFilesRepo,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import _OriginalFileReader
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
    from pathlib import PureWindowsPath

    assert str(_ordinary_windows_path(PureWindowsPath("\\\\?\\C:\\data\\file.txt"))) == "C:\\data\\file.txt"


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
        assert "storage:999999" not in svc.storage_cache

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

    # High offset exceeding _MAX_BACKUP_CACHE_WINDOW must not pin all 5 rows in _backup_cache
    page, total = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=3)
    assert total == 5 and len(page) == 2
    assert ("authnz", None) not in admin_ops._backup_cache

    # Invalidation during an in-flight scan must block publishing the stale pre-invalidation snapshot
    real_scan = admin_ops._scan_backup_window

    def invalidating_scan(dataset: str | None, user_id: int | None, size: int) -> Any:
        win = real_scan(dataset, user_id, size)
        admin_ops._invalidate_backup_cache()
        return win

    monkeypatch.setattr(admin_ops, "_scan_backup_window", invalidating_scan)
    page2, total2 = admin_ops.list_backup_items(dataset="authnz", user_id=None, limit=2, offset=0)
    assert total2 == 5 and len(page2) == 2
    assert ("authnz", None) not in admin_ops._backup_cache
