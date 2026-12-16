"""File publication through the real admin bundle and backup inventory services."""

import errno
import hashlib
import json
import os
import sqlite3
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import DB_Backups
from tldw_Server_API.app.services import admin_bundle_service as bundles
from tldw_Server_API.app.services import admin_data_ops_service as backups


class FixedTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2031, 5, 6, 7, 8, 9, tzinfo=timezone.utc).astimezone(tz) if tz else cls(2031, 5, 6, 7, 8, 9)


def write_marker(path, value):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS dataset_marker (value TEXT NOT NULL)")
        conn.execute("DELETE FROM dataset_marker")
        conn.execute("INSERT INTO dataset_marker VALUES (?)", (value,))


def read_marker_bytes(blob):
    with sqlite3.connect(":memory:") as conn:
        conn.deserialize(blob)
        return conn.execute("SELECT value FROM dataset_marker").fetchone()[0]


def bundle_data(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        (filename,) = manifest["files"]
        blob = archive.read(filename)
    assert hashlib.sha256(blob).hexdigest() == manifest["files"][filename]["sha256"]  # nosec B101
    return manifest, read_marker_bytes(blob)


@pytest.fixture
def sources(backup_workspace, monkeypatch):
    root = backup_workspace
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.delenv("CONTENT_DB_MODE", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{root / 'authnz.db'}")
    monkeypatch.setattr(bundles, "_rate_limit_windows", {})
    monkeypatch.setattr(bundles, "datetime", FixedTime)
    monkeypatch.setattr(DB_Backups, "datetime", FixedTime)
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    reset_settings()
    for name in ("media", "prompts", "authnz"):
        path = root / (name + ".db")
        write_marker(path, name)
        if name != "authnz":
            monkeypatch.setitem(backups.DATASET_DB_RESOLVERS, name, lambda _owner, p=path: p)
    return root


@pytest.mark.parametrize(("owner", "first", "second"), [(17, "media", "prompts"), (None, "authnz", "authnz")])
def test_same_second_exports_keep_each_committed_dataset_and_sidecar(sources, owner, first, second):
    a = bundles.create_bundle(datasets=[first], user_id=owner, notes="first")
    path_a = Path(bundles.get_bundle_path(a.bundle_id))
    bytes_a = path_a.read_bytes()
    write_marker(sources / (second + ".db"), "a later revision")
    b = bundles.create_bundle(datasets=[second], user_id=owner, notes="second")
    assert a.bundle_id != b.bundle_id  # nosec B101
    assert path_a.read_bytes() == bytes_a  # nosec B101
    for item, expected in ((a, first), (b, "a later revision")):
        path = Path(bundles.get_bundle_path(item.bundle_id))
        manifest, actual = bundle_data(path)
        assert actual == expected  # nosec B101
        assert json.loads(Path(str(path) + ".manifest.json").read_bytes()) == manifest  # nosec B101
        assert bundles.get_bundle_metadata(item.bundle_id).notes == item.notes  # nosec B101
    assert {v.bundle_id for v in bundles.list_bundles(user_id=owner)[0]} == {a.bundle_id, b.bundle_id}  # nosec B101


def test_overlapping_same_dataset_exports_keep_private_bytes_during_inventory_rotation(sources, monkeypatch):
    captured, second_done = threading.Event(), threading.Event()
    actual = bundles.create_backup_snapshot

    def pause_after_real_backup(**kwargs):
        result = actual(**kwargs)
        if threading.current_thread() is not threading.main_thread():
            captured.set()
            if not second_done.wait(timeout=10):
                raise TimeoutError("second export did not finish")
        return result

    monkeypatch.setattr(bundles, "create_backup_snapshot", pause_after_real_backup)

    def export(note):
        return bundles.create_bundle(datasets=["media"], user_id=17, notes=note, max_backups=1)

    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(export, "first")
        try:
            assert captured.wait(timeout=10)  # nosec B101
            write_marker(sources / "media.db", "committed after first snapshot")
            b = export("second")
        finally:
            second_done.set()
        a = pending.result(timeout=10)
    assert bundle_data(bundles.get_bundle_path(a.bundle_id))[1] == "media"  # nosec B101
    assert bundle_data(bundles.get_bundle_path(b.bundle_id))[1] == "committed after first snapshot"  # nosec B101
    assert a.bundle_id != b.bundle_id  # nosec B101
    items, total = backups.list_backup_items(dataset="media", user_id=17, limit=10, offset=0)
    assert total == len(items) == 1  # nosec B101
    assert read_marker_bytes(Path(items[0].path).read_bytes()) == "committed after first snapshot"  # nosec B101


def test_interrupted_publication_keeps_prior_archive_and_no_partial_file(sources, monkeypatch):
    original = bundles.create_bundle(datasets=["media"], user_id=17)
    directory = Path(bundles.get_bundle_path(original.bundle_id)).parent
    visible = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    ordinary_rename, ordinary_replace, ordinary_copy = os.rename, os.replace, bundles.shutil.copyfile

    def is_zip_target(dst):
        path = Path(dst)
        return path.parent == directory and path.suffix == ".zip"

    def cross_device(src, dst, *args, **kwargs):
        if is_zip_target(dst):
            raise OSError(errno.EXDEV, "separate system temporary filesystem")
        return ordinary_rename(src, dst, *args, **kwargs)

    def late_copy_failure(src, dst, *args, **kwargs):
        if is_zip_target(dst):
            Path(dst).write_bytes(b"unfinished zip")
            raise OSError("publication interrupted")
        return ordinary_copy(src, dst, *args, **kwargs)

    def late_rename_failure(src, dst, *args, **kwargs):
        if is_zip_target(dst):
            assert Path(src).is_relative_to(directory)  # nosec B101
            assert os.stat(src).st_dev == directory.stat().st_dev  # nosec B101
            assert zipfile.is_zipfile(src)  # nosec B101
            raise OSError("publication interrupted")
        return ordinary_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "rename", cross_device)
        m.setattr(os, "replace", late_rename_failure)
        m.setattr(bundles.shutil, "copyfile", late_copy_failure)
        with pytest.raises(OSError, match="publication interrupted"):
            bundles.create_bundle(datasets=["prompts"], user_id=17)
    assert {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()} == visible  # nosec B101
    assert not [p for p in directory.iterdir() if p.is_dir()]  # nosec B101
    retry = bundles.create_bundle(datasets=["prompts"], user_id=17)
    assert bundle_data(bundles.get_bundle_path(retry.bundle_id))[1] == "prompts"  # nosec B101


@pytest.mark.parametrize("cache_outcome", ["ok", "interrupted", "concurrent_delete"])
def test_complete_archive_precedes_atomic_optional_cache(sources, monkeypatch, cache_outcome):
    ordinary = os.replace
    observed = []

    def observe(src, dst, *args, **kwargs):
        if str(dst).endswith(".zip.manifest.json"):
            sidecar = Path(dst)
            archive = Path(str(dst).removesuffix(".manifest.json"))
            assert not sidecar.exists()  # nosec B101
            if os.name != "nt":
                assert Path(src).parent.stat().st_mode & 0o777 == 0o700  # nosec B101
            assert Path(src).is_relative_to(archive.parent)  # nosec B101
            assert json.loads(Path(src).read_bytes()) == bundle_data(archive)[0]  # nosec B101
            observed.append(bundles.get_bundle_metadata(archive.name).notes)
            if cache_outcome == "interrupted":
                raise OSError("interrupted cache publication")
            if cache_outcome == "concurrent_delete":
                bundles.delete_bundle(archive.name)
        return ordinary(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", observe)
    record = bundles.create_bundle(datasets=["media"], user_id=17, notes="published")
    archive = sources / "backups" / "bundles" / record.bundle_id
    assert observed == ["published"]  # nosec B101
    assert archive.exists() == (cache_outcome != "concurrent_delete")  # nosec B101
    assert Path(str(archive) + ".manifest.json").exists() == (cache_outcome == "ok")  # nosec B101
    if archive.exists():
        assert bundle_data(archive)[1] == "media"  # nosec B101


@pytest.mark.parametrize("occupied", ["archive", "orphan_sidecar", "private_stage"])
def test_publication_retries_an_occupied_id_and_preserves_its_data(sources, monkeypatch, occupied):
    from uuid import UUID

    candidate, alternate, inventory = UUID(int=121), UUID(int=122), UUID(int=123)
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)
    name = f"tldw-backup-bundle-17-20310506_070809-{candidate.hex}.zip"
    if occupied == "archive":
        preserved = directory / name
        with zipfile.ZipFile(preserved, "w") as zf:
            zf.writestr("manifest.json", json.dumps({"user_id": 17, "datasets": ["prompts"], "notes": "retained"}))
    elif occupied == "orphan_sidecar":
        preserved = directory / (name + ".manifest.json")
        preserved.write_text(json.dumps({"notes": "historical cache"}))
    else:
        active = directory / ("." + name + ".staging")
        active.mkdir(mode=0o700)
        preserved = active / "in-progress"
        preserved.write_bytes(b"another writer")
    before = preserved.read_bytes()
    candidates = iter((candidate, alternate, inventory))
    monkeypatch.setattr(backups, "uuid4", lambda: next(candidates), raising=False)
    result = bundles.create_bundle(datasets=["media"], user_id=17)
    assert result.bundle_id != name and preserved.read_bytes() == before  # nosec B101
    assert bundle_data(bundles.get_bundle_path(result.bundle_id))[1] == "media"  # nosec B101
    if occupied == "archive":
        assert bundles.get_bundle_metadata(name).notes == "retained"  # nosec B101


def test_a_failed_direct_cache_write_cannot_leave_truncated_public_json(sources, monkeypatch):
    import builtins

    ordinary_open = builtins.open

    def deny_partial_json(path, mode="r", *args, **kwargs):
        if str(path).endswith(".zip.manifest.json") and "w" in mode:
            with ordinary_open(path, mode, *args, **kwargs) as output:
                output.write("{")
            raise OSError("cache interrupted after its first bytes")
        return ordinary_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", deny_partial_json)
    record = bundles.create_bundle(datasets=["media"], user_id=17)
    archive = Path(bundles.get_bundle_path(record.bundle_id))
    sidecar = Path(str(archive) + ".manifest.json")
    assert not sidecar.exists() or json.loads(sidecar.read_bytes()) == bundle_data(archive)[0]  # nosec B101


@pytest.fixture
def listing_reads(monkeypatch):
    """Track real ZIP opens and direct sidecar reads without replacing the manifest loader."""
    import builtins
    import io

    reads = []
    # Bounded archive readers open a raw FileIO handle before constructing ZipFile.
    for module, name in ((io, "open"), (builtins, "open"), (io, "FileIO")):
        original = getattr(module, name)

        def observe(path, mode="r", *args, _open=original, **kwargs):
            if "r" in mode and str(path).endswith((".zip", ".zip.manifest.json")):
                reads.append(Path(path).name)
            return _open(path, mode, *args, **kwargs)

        monkeypatch.setattr(module, name, observe)
    return reads


async def test_fresh_app_services_rebuild_bundle_inventory(sources, listing_reads) -> None:
    """A fresh service container must not use another container's cached metadata."""
    from tldw_Server_API.tests._plugins.app_services_fixtures import fresh_app_services

    record = bundles.create_bundle(datasets=["media"], user_id=17)
    listing_reads.clear()
    async with fresh_app_services():
        for _ in range(2):
            page, total = bundles.list_bundles(user_id=17, limit=1)
            assert total == 1 and page[0].bundle_id == record.bundle_id  # nosec B101
    bundles.list_bundles(user_id=17, limit=1)
    assert listing_reads == [record.bundle_id]  # nosec B101


@pytest.mark.parametrize("sidecars", [True, False])
def test_published_bundles_are_indexed_before_the_first_page(sources, listing_reads, sidecars):
    records = [
        bundles.create_bundle(datasets=["media"], user_id=17 + i % 2, admin_user_id=i, notes=str(i)) for i in range(25)
    ]
    if not sidecars:
        for sidecar in (sources / "backups" / "bundles").glob("*.manifest.json"):
            sidecar.unlink()
    expected = sorted((r for r in records if r.user_id == 17), key=lambda r: r.bundle_id)
    listing_reads.clear()
    for offset in (0, 1):
        page, total = bundles.list_bundles(user_id=17, limit=1, offset=offset)
        assert listing_reads == []  # nosec B101
        assert total == 13 and [r.bundle_id for r in page] == [expected[offset].bundle_id]  # nosec B101
    bundles.delete_bundle(expected[0].bundle_id)
    page, total = bundles.list_bundles(user_id=17, limit=1)
    assert total == 12 and page[0].notes == expected[1].notes  # nosec B101
    assert listing_reads == []  # nosec B101
    assert page[0] == bundles.get_bundle_metadata(page[0].bundle_id)  # nosec B101


@pytest.mark.parametrize("sidecars", [True, False])
def test_listing_reconciles_only_unknown_or_changed_zip_manifests(sources, listing_reads, sidecars):
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)

    def publish(path, owner, year=2025, version=1):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "created_at": f"{year}-01-01T00:00:00+00:00",
                        "user_id": owner,
                        "manifest_version": version,
                    }
                ),
            )

    for i in reversed(range(64)):
        path = directory / f"external-{i:02d}.zip"
        publish(path, 17 + i % 2, version=2 if i % 4 == 0 else 1)
        if sidecars:
            Path(str(path) + ".manifest.json").write_text('{"user_id":17}')
    broken = directory / "broken.zip"
    broken.write_bytes(b"partial")
    listing_reads.clear()
    page, total = bundles.list_bundles(user_id=17, limit=1, include_database=False)
    assert sorted(listing_reads) == sorted(p.name for p in directory.glob("*.zip"))  # nosec B101
    assert total == 16 and page[0].bundle_id == "external-02.zip"  # nosec B101

    listing_reads.clear()
    assert bundles.list_bundles(user_id=17, limit=1, offset=32) == ([], 32)  # nosec B101
    assert bundles.list_bundles(user_id=18, limit=1)[1] == 32  # nosec B101
    assert listing_reads == []  # nosec B101

    replaced = directory / page[0].bundle_id
    previous = replaced.stat()
    pending = directory / "copy.partial"
    publish(pending, 18)
    os.utime(pending, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    pending.replace(replaced)
    (directory / "external-06.zip").unlink()
    publish(broken, 17, year=2026)
    page, total = bundles.list_bundles(user_id=17, limit=1, include_database=False)
    assert total == 15 and page[0].bundle_id == "broken.zip"  # nosec B101
    assert sorted(listing_reads) == ["broken.zip", "external-02.zip"]  # nosec B101
    assert bundles.list_bundles(user_id=18, limit=1)[1] == 33  # nosec B101


def test_transient_inventory_read_error_retries_without_a_file_change(sources, monkeypatch):
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)
    with zipfile.ZipFile(directory / "temporary.zip", "w") as archive:
        archive.writestr("manifest.json", '{"user_id": 17}')

    def unavailable(path):
        raise PermissionError("temporarily locked")

    with monkeypatch.context() as context:
        context.setattr(bundles, "_read_manifest_from_zip", unavailable)
        assert bundles.list_bundles(user_id=17) == ([], 0)  # nosec B101
    assert bundles.list_bundles(user_id=17)[1] == 1  # nosec B101


def test_changed_archive_during_manifest_read_is_not_cached_under_wrong_owner(sources, monkeypatch):
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)
    for name, owner in (("copy.zip", 17), ("later.partial", 18)):
        with zipfile.ZipFile(directory / name, "w") as archive:
            archive.writestr("manifest.json", json.dumps({"user_id": owner}))

    read = bundles._read_manifest_from_zip

    def replace_during_read(path):
        manifest = read(path)
        (directory / "later.partial").replace(path)
        return manifest

    with monkeypatch.context() as context:
        context.setattr(bundles, "_read_manifest_from_zip", replace_during_read)
        assert bundles.list_bundles(user_id=17) == ([], 0)  # nosec B101
    assert bundles.list_bundles(user_id=18)[1] == 1  # nosec B101


@pytest.mark.parametrize(
    "fields",
    [
        {"notes": ["broken"]},
        {"app_version": {}},
        {"manifest_version": "bad"},
        {"user_id": True},
        {"schema_versions": {"media": {}}},
        {"datasets": "media"},
        {"datasets": [None]},
    ],
)
def test_invalid_list_metadata_is_cached_until_repaired(sources, listing_reads, fields):
    """Exclude unreadable rows before pagination and retry only changed files."""
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)
    path = directory / "external.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(fields))
    assert bundles.list_bundles(limit=1) == ([], 0)
    listing_reads.clear()
    assert bundles.list_bundles(limit=1) == ([], 0)
    assert listing_reads == []
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", '{"user_id":17,"datasets":["media"]}')
    page, total = bundles.list_bundles(user_id=17, limit=1)
    assert total == 1 and page[0].bundle_id == path.name
    assert listing_reads == [path.name]


def test_create_and_list_use_the_same_manifest_timestamp(sources):
    created = bundles.create_bundle(datasets=["media"], user_id=17)
    page, total = bundles.list_bundles(user_id=17, limit=1)
    assert total == 1
    assert created == page[0] == bundles.get_bundle_metadata(created.bundle_id)


def test_inventory_omits_names_that_cannot_be_retrieved(sources):
    directory = sources / "backups" / "bundles"
    directory.mkdir(parents=True)
    for name in ("-invalid.zip", "valid.zip"):
        with zipfile.ZipFile(directory / name, "w") as archive:
            archive.writestr("manifest.json", '{"user_id":17}')
    page, total = bundles.list_bundles(limit=1)
    assert total == 1
    assert page[0] == bundles.get_bundle_metadata("valid.zip")
