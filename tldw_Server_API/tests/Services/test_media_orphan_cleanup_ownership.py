"""Exercise original-file cleanup against isolated writers and existing Media databases."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import MediaFilesRepository
from tldw_Server_API.app.core.Storage import get_storage_backend
from tldw_Server_API.app.services import media_files_cleanup_service as cleanup

pytestmark = pytest.mark.integration


@pytest.fixture
def roots(tmp_path, monkeypatch):
    dbs, blobs = tmp_path / "databases", tmp_path / "writer"
    dbs.mkdir()
    blobs.mkdir()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(dbs))
    monkeypatch.setenv("FILE_STORAGE_PATH", str(blobs))
    monkeypatch.setattr(cleanup, "GRACE_PERIOD_DAYS", 1)
    return dbs, blobs


def _database(dbs: Path, owner: int, references=()):
    target = dbs / str(owner) / cleanup.DatabasePaths.MEDIA_DB_NAME
    target.parent.mkdir(exist_ok=True)
    with managed_media_database("fixture", db_path=str(target)) as db:
        with db.transaction() as conn:
            conn.execute("""INSERT INTO Media (id, title, type, content_hash, uuid, last_modified, client_id)
                            VALUES (1,'fixture','document','fixture','fixture', CURRENT_TIMESTAMP,'fixture')""")
            for i, (name, deleted) in enumerate(references):
                conn.execute(
                    """INSERT INTO MediaFiles(media_id, storage_path, deleted, uuid, last_modified, client_id)
                                VALUES (1,?,?,?,CURRENT_TIMESTAMP,'fixture')""",
                    (f"{owner}/media/1/{name}", deleted, f"file-{i}"),
                )
            assert isinstance(conn.execute("SELECT 1").fetchone(), sqlite3.Row)
    return target


def _file(blobs: Path, owner: int, name: str, *, old: bool = True) -> Path:
    path = blobs / str(owner) / "media" / "1" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic")
    if old:
        os.utime(path, (1, 1))
    return path


@pytest.mark.asyncio
async def test_real_writer_root_and_native_rows_preserve_active_deleted_and_fresh(roots):
    dbs, blobs = roots
    assert get_storage_backend().base_path == blobs
    _database(dbs, 21, (("active", 0), ("deleted", 1)))
    paths = [_file(blobs, 21, name, old=name != "fresh") for name in ("active", "deleted", "fresh", "orphan")]
    preview = await cleanup.cleanup_orphaned_files(dry_run=True)
    assert preview["status"] == "completed" and preview["files_selected"] == 1 and preview["files_removed"] == 0
    assert all(path.is_file() for path in paths)
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "completed" and result["files_removed"] == 1 and result["bytes_freed"] == 9
    assert [p.exists() for p in paths] == [True, True, True, False]


@pytest.mark.asyncio
async def test_missing_corrupt_and_unknown_owners_cannot_authorize_removal(roots):
    dbs, blobs = roots
    _database(dbs, 11)
    (dbs / "12").mkdir()
    (dbs / "13").mkdir()
    (dbs / "13" / cleanup.DatabasePaths.MEDIA_DB_NAME).write_bytes(b"unreadable synthetic fixture")
    files = [_file(blobs, owner, "orphan") for owner in (11, 12, 13, 14)]
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 1 and result["bytes_freed"] == 9
    assert [p.exists() for p in files] == [False, True, True, True]
    assert not (dbs / "12" / cleanup.DatabasePaths.MEDIA_DB_NAME).exists()
    assert not (dbs / "14").exists()


@pytest.mark.asyncio
async def test_partial_owner_enumeration_discards_all_candidates(roots, monkeypatch):
    dbs, blobs = roots
    _database(dbs, 11)
    orphan = _file(blobs, 11, "orphan")
    iterator = Path.iterdir

    def fail_partway(path):
        if path == dbs:
            yield dbs / "11"
            raise OSError("fixture enumeration unavailable")
        yield from iterator(path)

    monkeypatch.setattr(Path, "iterdir", fail_partway)
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 0
    assert orphan.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_metadata", [b"", b"\xff"], ids=["empty-path", "partial-decode"])
async def test_incomplete_rows_discard_only_the_affected_owner(roots, missing_metadata):
    dbs, blobs = roots
    _database(dbs, 10)
    _database(dbs, 11, (("preserved", 0),))
    path = dbs / "11" / cleanup.DatabasePaths.MEDIA_DB_NAME
    with sqlite3.connect(path) as db:
        db.execute("""INSERT INTO MediaFiles(media_id,storage_path,uuid,last_modified,client_id)
                      VALUES(1,CAST(? AS TEXT),'incomplete',CURRENT_TIMESTAMP,'fixture')""", (missing_metadata,))
    good = _file(blobs, 10, "orphan")
    damaged = _file(blobs, 11, "uncertain")
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 1
    assert not good.exists() and damaged.exists()


@pytest.mark.asyncio
async def test_aliases_and_symlinks_never_authorize_another_tree(roots, tmp_path):
    dbs, blobs = roots
    for owner in (7, 8, 9, 10):
        _database(dbs, owner)
    outside = tmp_path / "outside"
    preserved = _file(outside, 5, "sentinel")
    padded = _file(blobs, "007", "ambiguous")
    (blobs / "7").symlink_to(outside / "5", target_is_directory=True)
    (blobs / "8").mkdir()
    (blobs / "8" / "media").symlink_to(outside / "5" / "media", target_is_directory=True)
    (blobs / "9" / "media").mkdir(parents=True)
    (blobs / "9" / "media" / "1").symlink_to(preserved.parent, target_is_directory=True)
    orphan = _file(blobs, 10, "orphan")
    alias = orphan.with_name("alias")
    alias.symlink_to(preserved)
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 1
    assert alias.is_symlink() and padded.exists() and preserved.exists() and not orphan.exists()


@pytest.mark.asyncio
async def test_rechecks_late_registrations_and_replaced_files(roots, monkeypatch):
    dbs, blobs = roots
    path = _database(dbs, 11)
    claimed, replaced = [_file(blobs, 11, name) for name in ("claimed", "replaced")]
    scan = cleanup._find_orphaned_files

    def change_after_scan(*args):
        candidates = scan(*args)
        with sqlite3.connect(path) as db:
            db.execute("""INSERT INTO MediaFiles(media_id, storage_path, uuid, last_modified, client_id)
                          VALUES (1, '11/media/1/claimed', 'claimed',CURRENT_TIMESTAMP,'fixture')""")
        replaced.write_bytes(b"newer")
        return candidates

    monkeypatch.setattr(cleanup, "_find_orphaned_files", change_after_scan)
    result = await cleanup.cleanup_orphaned_files()
    assert result["files_removed"] == 0 and claimed.is_file() and replaced.read_bytes() == b"newer"


@pytest.mark.asyncio
async def test_partial_storage_scan_discards_the_whole_owner(roots, monkeypatch):
    dbs, blobs = roots
    _database(dbs, 11)
    orphan = _file(blobs, 11, "orphan")
    (orphan.parent.parent / "2").mkdir()
    from contextlib import contextmanager

    directory = cleanup._directory

    @contextmanager
    def fail_second(name, *, parent=None):
        if name == "2":
            raise OSError("unavailable")
        with directory(name, parent=parent) as fd:
            yield fd

    monkeypatch.setattr(cleanup, "_directory", fail_second)
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 0 and orphan.exists()


@pytest.mark.asyncio
async def test_shared_postgres_uses_database_owners_and_retains_all_registrations(
    roots, pg_database_config, monkeypatch
):
    from dataclasses import replace

    import psycopg

    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    dbs, blobs = roots
    backend = PostgreSQLBackend(pg_database_config)
    config = replace(
        cleanup.media_db.build_media_runtime_config(), postgres_content_mode=True, backend_loader=lambda: backend
    )
    monkeypatch.setattr(cleanup.media_db, "build_media_runtime_config", lambda: config)
    try:
        with psycopg.connect(pg_database_config.postgres_connection_string(), autocommit=True) as conn:
            conn.execute("CREATE TABLE media(id integer PRIMARY KEY, owner_user_id integer, deleted boolean)")
            conn.execute("CREATE TABLE mediafiles(media_id integer, storage_path text, deleted boolean)")
            conn.execute("INSERT INTO media VALUES (1, 21, false), (2, 22, true)")
            conn.execute("""INSERT INTO mediafiles VALUES (1,'21/media/1/active', false),
                             (1,'21/media/1/deleted', true), (2,'21/media/1/retained', true)""")
            files = [_file(blobs, 21, name) for name in ("active", "deleted", "retained", "orphan")]
            unknown = _file(blobs, 25, "unknown")
            result = await cleanup.cleanup_orphaned_files()
            assert result["status"] == "degraded" and result["files_removed"] == 1
            assert [f.exists() for f in files] == [True, True, True, False]
            assert unknown.exists() and not list(dbs.iterdir())
            conn.execute("DROP TABLE mediafiles")
            retry = _file(blobs, 21, "retry")
            result = await cleanup.cleanup_orphaned_files()
            assert result["status"] == "degraded" and result["files_selected"] == 0 and retry.exists()
    finally:
        backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", [False, True])
async def test_shared_postgres_cleanup_works_for_the_restricted_runtime_role(
    roots, pg_restricted_backend, monkeypatch, drift
):
    """Row security on file registrations must neither stop cleanup nor hide a registration (TASK-16935)."""
    from dataclasses import replace

    _, blobs = roots
    config = replace(
        cleanup.media_db.build_media_runtime_config(),
        postgres_content_mode=True,
        backend_loader=lambda: pg_restricted_backend,
    )
    monkeypatch.setattr(cleanup.media_db, "build_media_runtime_config", lambda: config)
    with cleanup.scoped_context(user_id=21, is_admin=False):
        db = MediaDatabase(":memory:", client_id="21", backend=pg_restricted_backend)
        kept, _, _ = db.add_media_with_keywords(
            title="Kept", content="Kept.", media_type="document", keywords=[], owner_user_id=21
        )
        trashed, _, _ = db.add_media_with_keywords(
            title="Deleted", content="Deleted.", media_type="document", keywords=[], owner_user_id=21
        )
        repository = MediaFilesRepository(db)
        repository.insert(kept, "original", "21/media/1/active")
        repository.insert(trashed, "original", "21/media/1/retained")
        assert db.soft_delete_media(trashed)
        if drift:
            db.execute_query("CREATE POLICY extra ON mediafiles AS RESTRICTIVE USING (false)", commit=True)
        db.close_connection()
    files = [_file(blobs, 21, name) for name in ("active", "retained", "orphan")]
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == ("degraded" if drift else "completed")
    assert [f.exists() for f in files] == [True, True, drift]


@pytest.mark.asyncio
async def test_owner_directory_reassigned_after_selection_is_preserved(roots, monkeypatch):
    dbs, blobs = roots
    _database(dbs, 11)
    _file(blobs, 11, "retained")
    scan = cleanup._find_orphaned_files

    def reassign(*args):
        found = scan(*args)
        (blobs / "11").rename(blobs / "12")
        (blobs / "11").symlink_to(blobs / "12", target_is_directory=True)
        return found

    monkeypatch.setattr(cleanup, "_find_orphaned_files", reassign)
    result = await cleanup.cleanup_orphaned_files()
    assert result["status"] == "degraded" and result["files_removed"] == 0
    assert (blobs / "12" / "media" / "1" / "retained").is_file()


@pytest.mark.asyncio
async def test_equivalent_filename_spellings_preserve_registered_content(roots):
    dbs, blobs = roots
    _database(dbs, 21, (("Résumé.pdf", 0),))
    retained = _file(blobs, 21, "RE\u0301SUME\u0301.PDF")
    result = await cleanup.cleanup_orphaned_files()
    assert result["files_selected"] == 0 and retained.exists()
