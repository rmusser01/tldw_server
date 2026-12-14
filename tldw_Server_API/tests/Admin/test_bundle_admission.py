"""Cross-process bundle admission using private SQLite targets and the real service."""

from __future__ import annotations

import multiprocessing
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.exceptions import BundleConcurrencyError, BundleRateLimitError
from tldw_Server_API.app.services import admin_bundle_service as bundles
from tldw_Server_API.app.services import admin_data_ops_service as backups


@contextmanager
def _targets(root: Path):
    """Resolve the same isolated targets in both freshly spawned interpreters."""
    with patch.dict(
        backups.DATASET_DB_RESOLVERS,
        media=lambda owner: root / f"media-{owner}.db",
        prompts=lambda owner: root / f"prompts-{owner}.db",
    ):
        yield


@pytest.fixture
def targets(backup_workspace, monkeypatch):
    root = backup_workspace
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.delenv("CONTENT_DB_MODE", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{root / 'auth.db'}")
    for name in ("media-1", "media-2", "prompts-1", "auth"):
        with closing(sqlite3.connect(root / f"{name}.db")) as db:
            db.execute("CREATE TABLE marker(value TEXT)")
    with _targets(root):
        yield root


def _pause_restore(root: Path, archive: str, started, release) -> None:
    def pause(**kwargs):
        started.set()
        if not release.wait(60):
            raise TimeoutError("parent failed to release restore")

    with _targets(root), patch.object(bundles, "restore_backup_file", pause):
        bundles.import_bundle(file_path=archive, user_id=1, admin_user_id=7)


def test_crashed_restore_releases_every_target(targets):
    """Pause before the first write and contend on a later target as another admin."""
    metadata = bundles.create_bundle(datasets=["prompts", "media", "authnz"], user_id=1)
    archive = bundles.get_bundle_path(metadata.bundle_id)
    ctx = multiprocessing.get_context("spawn")
    started, release = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_pause_restore, args=(targets, archive, started, release))
    worker.start()
    try:
        assert started.wait(45)
        with pytest.raises(BundleConcurrencyError, match="bundle_operation_in_progress"):
            bundles.create_bundle(datasets=["media"], user_id=1, admin_user_id=8)
        with pytest.raises(BundleConcurrencyError, match="bundle_operation_in_progress"):
            bundles.create_bundle(datasets=["authnz"], user_id=None, admin_user_id=8)
        with pytest.raises(BundleConcurrencyError, match="bundle_operation_in_progress"):
            bundles.import_bundle(file_path=archive, user_id=1, admin_user_id=8)
        assert bundles.create_bundle(datasets=["media"], user_id=2, admin_user_id=8)
    finally:
        worker.terminate()
        worker.join(timeout=10)
    assert not worker.is_alive()
    assert bundles.create_bundle(datasets=["media", "prompts", "authnz"], user_id=1)


def _export_to_limit(root: Path) -> None:
    with _targets(root):
        for _ in range(5):
            bundles.create_bundle(datasets=["media"], user_id=1, admin_user_id=9)


def test_success_window_survives_worker_exit(targets):
    worker = multiprocessing.get_context("spawn").Process(target=_export_to_limit, args=(targets,))
    worker.start()
    try:
        worker.join(timeout=45)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=10)
    with pytest.raises(BundleRateLimitError) as exc:
        bundles.create_bundle(datasets=["prompts"], user_id=1, admin_user_id=9)
    assert 0 < exc.value.retry_after <= 3600
    assert bundles.create_bundle(datasets=["media"], user_id=1, admin_user_id=10)


def test_final_slot_cannot_be_double_spent_and_returns_after_failure(targets):
    for _ in range(4):
        bundles.create_bundle(datasets=["media"], user_id=1)
    with pytest.raises(RuntimeError, match="failed export"):
        with bundles._bundle_admission(["media"], 1, 0, "export"):
            with pytest.raises(BundleConcurrencyError):
                bundles.create_bundle(datasets=["prompts"], user_id=1)
            raise RuntimeError("failed export")
    assert bundles.create_bundle(datasets=["prompts"], user_id=1)
    with pytest.raises(BundleRateLimitError):
        bundles.create_bundle(datasets=["media"], user_id=2)


def test_preview_and_failed_restore_leave_import_slot_available(targets, monkeypatch):
    metadata = bundles.create_bundle(datasets=["media"], user_id=1)
    archive = bundles.get_bundle_path(metadata.bundle_id)
    monkeypatch.setattr(bundles, "_RATE_LIMIT_MAX", 1)
    with patch.object(bundles, "restore_backup_file", side_effect=RuntimeError("failure")):
        with pytest.raises(bundles.BundleImportError, match="restore_failed"):
            bundles.import_bundle(file_path=archive, user_id=1)
    assert bundles.import_bundle(file_path=archive, user_id=1, dry_run=True)["status"] == "compatible"
    assert bundles.import_bundle(file_path=archive, user_id=1)["status"] == "imported"
    with pytest.raises(BundleRateLimitError):
        bundles.import_bundle(file_path=archive, user_id=1)
    monkeypatch.setattr(bundles, "_RATE_LIMIT_WINDOW_SECONDS", 0)
    assert bundles.import_bundle(file_path=archive, user_id=1)["status"] == "imported"


def test_aliases_share_claims_and_partial_acquisition_unwinds(targets):
    with patch.dict(backups.DATASET_DB_RESOLVERS, prompts=lambda owner: targets / "media-1.db"):
        with bundles._bundle_admission(["media"], 1, 0, "import"):
            with pytest.raises(BundleConcurrencyError):
                bundles.create_bundle(datasets=["authnz", "prompts"], user_id=2)
            assert bundles.create_bundle(datasets=["authnz"], user_id=None)


def test_postgresql_scopes_share_one_deployment_claim(targets):
    with patch.object(bundles, "_resolve_dataset_db_path", return_value=("postgresql://example/db", None)):
        with bundles._bundle_admission(["postgresql"], None, 0, "export"):
            with pytest.raises(BundleConcurrencyError):
                with bundles._bundle_admission(["authnz"], 1, 2, "import"):
                    pytest.fail("shared PostgreSQL scope was admitted")
