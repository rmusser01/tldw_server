from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.services import media_files_cleanup_service as cleanup


pytestmark = pytest.mark.unit

_LEAK = "cleanup failed for /tmp/secret-media-token"


def _capture_logs():
    records: list[str] = []
    sink_id = logger.add(lambda message: records.append(str(message)), format="{message} {extra}")
    return records, sink_id


def _assert_log_sanitized(rendered: str) -> None:
    assert "cleanup failed" not in rendered
    assert "/tmp/secret-media-token" not in rendered
    assert "RuntimeError" in rendered


@pytest.mark.parametrize("failure", ["storage", "enumerate", "query"])
def test_incomplete_inventory_logs_only_the_error_type(tmp_path, monkeypatch, failure, media_directory_api):
    (tmp_path / "77" / "media").mkdir(parents=True)
    monkeypatch.setattr(cleanup, "_get_storage_base_path", lambda: tmp_path)
    monkeypatch.setattr(cleanup, "_enumerate_user_ids", lambda _shared: {77})

    def fail(*_args, **_kwargs):
        raise RuntimeError(_LEAK)

    patch = {"storage": "_get_storage_base_path", "enumerate": "_enumerate_user_ids",
             "query": "_owner_references"}
    monkeypatch.setattr(cleanup, patch[failure], fail)
    records, sink_id = _capture_logs()
    try:
        result = cleanup._cleanup_files(dry_run=False)
    finally:
        logger.remove(sink_id)
    assert result["status"] == "degraded"
    assert result["files_removed"] == 0
    _assert_log_sanitized("\n".join(records))


def test_missing_directory_support_preserves_files(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    path = root / "77" / "media" / "1" / "orphan"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"preserved")
    os.utime(path, (1, 1))
    monkeypatch.setattr(cleanup, "_get_storage_base_path", lambda: root)
    monkeypatch.setattr(cleanup, "_enumerate_user_ids", lambda _: {77})
    monkeypatch.setattr(cleanup, "_owner_references", lambda *a, **kw: contextlib.nullcontext(set()))
    if hasattr(cleanup.os, "O_DIRECTORY"):
        unsupported = SimpleNamespace(**vars(cleanup.os))
        del unsupported.O_DIRECTORY
        monkeypatch.setattr(cleanup, "os", unsupported)
    result = cleanup._cleanup_files(dry_run=False)
    assert result["status"] == "degraded" and result["reason"] == "inventory_unavailable"  # nosec B101
    assert result["files_removed"] == result["files_selected"] == 0  # nosec B101
    assert path.read_bytes() == b"preserved"  # nosec B101


def test_owner_references_use_existing_managed_media_database(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    path = tmp_path / "77" / cleanup.DatabasePaths.MEDIA_DB_NAME
    path.parent.mkdir()
    path.touch()
    calls = []

    @contextlib.contextmanager
    def fake_db(client_id, **kwargs):
        calls.append((client_id, kwargs))
        yield SimpleNamespace(
            backend_type=BackendType.SQLITE,
            transaction=lambda **_: contextlib.nullcontext(object()),
            _fetchall_with_connection=lambda *_: [{"storage_path": "77/media/1/original"}],
        )

    monkeypatch.setattr(cleanup.DatabasePaths, "resolve_user_db_base_dir", lambda: tmp_path)
    monkeypatch.setattr(cleanup, "managed_media_database", fake_db)
    with cleanup._owner_references(77, shared=False) as refs:
        assert refs == {"77/media/1/original"}
    assert calls == [("cleanup_service", {"db_path": str(path), "existing_only": True})]


@pytest.mark.asyncio
async def test_cleanup_orphaned_files_removal_failure_log_is_sanitized(
    media_directory_api,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_base = tmp_path / "media_storage"
    orphan_path = storage_base / "1" / "media" / "99" / "secret-file.txt"
    orphan_path.parent.mkdir(parents=True)
    orphan_path.write_text("payload")
    old_time = orphan_path.stat().st_mtime - 3600
    os.utime(orphan_path, (old_time, old_time))

    def _fail_unlink():
        raise RuntimeError(_LEAK)

    monkeypatch.setattr(cleanup, "_get_storage_base_path", lambda: storage_base)
    monkeypatch.setattr(cleanup, "_enumerate_user_ids", lambda _shared: {1})
    monkeypatch.setattr(cleanup, "_owner_references", lambda *_args, **_kwargs: contextlib.nullcontext(set()))
    monkeypatch.setattr(cleanup, "GRACE_PERIOD_DAYS", 0)
    monkeypatch.setattr(cleanup.os, "unlink", lambda name, **_: _fail_unlink() if name == orphan_path.name else None)
    monkeypatch.setattr(
        cleanup,
        "get_metrics_registry",
        lambda: SimpleNamespace(
            increment=lambda *args, **kwargs: None,
            observe=lambda *args, **kwargs: None,
        ),
    )

    records, sink_id = _capture_logs()
    try:
        result = await cleanup.cleanup_orphaned_files()
    finally:
        logger.remove(sink_id)

    assert result["status"] == "degraded"
    assert result["files_selected"] == 1 and result["files_removed"] == result["bytes_freed"] == 0
    assert result["errors"] == [str(orphan_path)]
    rendered = "\n".join(records)
    assert "cleanup failed" not in rendered
    assert "/tmp/secret-media-token" not in rendered
    assert str(orphan_path) not in rendered
    assert "failed to remove orphaned media file" in rendered
    assert "RuntimeError" in rendered


@pytest.mark.asyncio
async def test_cleanup_loop_failure_log_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records, sink_id = _capture_logs()
    metrics_calls: list[tuple[str, dict[str, object]]] = []
    sleep_calls = {"count": 0}

    async def _fake_cleanup_orphaned_files():
        raise RuntimeError("cannot clean /tmp/media-loop-secret")

    async def _fake_sleep(_seconds: float) -> None:
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(cleanup, "cleanup_orphaned_files", _fake_cleanup_orphaned_files)
    monkeypatch.setattr(cleanup.asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(
        cleanup,
        "get_metrics_registry",
        lambda: SimpleNamespace(
            increment=lambda metric, **kwargs: metrics_calls.append((metric, kwargs))
        ),
    )

    try:
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup._cleanup_loop()
    finally:
        logger.remove(sink_id)

    rendered = "\n".join(records)
    assert "cannot clean" not in rendered
    assert "/tmp/media-loop-secret" not in rendered
    assert "media_files_cleanup: error in cleanup cycle" in rendered
    assert "RuntimeError" in rendered
    assert metrics_calls == [
        (
            "media_files_cleanup_runs_total",
            {"labels": {"status": "error"}},
        )
    ]


@pytest.mark.asyncio
async def test_cleanup_loop_success_result_log_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records, sink_id = _capture_logs()
    sleep_calls = {"count": 0}

    async def _fake_cleanup_orphaned_files():
        return {
            "status": "completed",
            "files_removed": 0,
            "bytes_freed": 0,
            "errors": ["/tmp/media-loop-secret"],
        }

    async def _fake_sleep(_seconds: float) -> None:
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(cleanup, "cleanup_orphaned_files", _fake_cleanup_orphaned_files)
    monkeypatch.setattr(cleanup.asyncio, "sleep", _fake_sleep)

    try:
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup._cleanup_loop()
    finally:
        logger.remove(sink_id)

    rendered = "\n".join(records)
    assert "/tmp/media-loop-secret" not in rendered
    assert "media_files_cleanup: cycle completed" in rendered
    assert "files_removed=0" in rendered
    assert "bytes_freed=0" in rendered
