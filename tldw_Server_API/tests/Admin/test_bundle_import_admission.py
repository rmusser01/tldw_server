"""Admin import admission must finish before any live restore."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_bundle_ops as endpoint
from tldw_Server_API.app.core.exceptions import BundleDiskSpaceError, BundleImportError
from tldw_Server_API.app.services import admin_bundle_service as bundles

pytestmark = pytest.mark.unit

MEDIA = b"SQLite format 3\0" + b"m" * 8192
AUDIT = b"SQLite format 3\0" + b"a" * 4096


def _manifest():
    return {
        "manifest_version": 1,
        "datasets": ["media", "audit"],
        "schema_versions": {"media": 1, "audit": None},
        "files": {
            name + ".db": {
                "dataset": name,
                "size_bytes": str(len(data)),
                "sha256": hashlib.sha256(data).hexdigest(),
                "hash_algorithm": "sha256",
            }
            for name, data in [("media", MEDIA), ("audit", AUDIT)]
        },
    }


def _archive(root, manifest, *, extra=None, name="media.db"):
    path = root / "input.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, MEDIA)
        archive.writestr("audit.db", AUDIT)
        archive.writestr("manifest.json", json.dumps(manifest))
        if extra:
            archive.writestr(extra, MEDIA)
    return path


@pytest.fixture()
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path / "backups"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(bundles, "_get_schema_versions", lambda: {"media": 2, "audit": None})
    monkeypatch.setattr(
        bundles, "_resolve_dataset_db_path", lambda ds, uid: (str(tmp_path / "live" / (ds + ".db")), uid)
    )
    snapshot = Mock(return_value=SimpleNamespace(filename="safety.db"))
    restore = Mock()
    monkeypatch.setattr(bundles, "create_backup_snapshot", snapshot)
    monkeypatch.setattr(bundles, "restore_backup_file", restore)
    monkeypatch.setattr(bundles, "_rate_limit_windows", {})
    return snapshot, restore


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(
    "issue", ["extra", "duplicate", "nested", "algorithm", "schema", "missing_schema", "bad_size", "bool_schema"]
)
def test_unverifiable_data_never_reaches_safety_or_restore(tmp_path, environment, issue, dry_run):
    manifest = _manifest()
    name = "media.db"
    extra = None
    if issue == "duplicate":
        extra = name
    if issue == "extra":
        extra = "other.db"
    if issue == "nested":
        name = "dir/media.db"
        manifest["files"][name] = manifest["files"].pop("media.db")
    if issue == "algorithm":
        manifest["files"][name]["hash_algorithm"] = "unsupported"
    if issue == "schema":
        manifest["schema_versions"]["media"] = "1"
    if issue == "missing_schema":
        del manifest["schema_versions"]["media"]
    if issue == "bad_size":
        manifest["files"][name]["size_bytes"] = "many"
    if issue == "bool_schema":
        manifest["schema_versions"]["media"] = True
    path = _archive(tmp_path, manifest, name=name, extra=extra)
    with pytest.raises(BundleImportError):
        bundles.import_bundle(file_path=str(path), user_id=7, dry_run=dry_run)
    assert all(not action.called for action in environment)


def test_second_snapshot_failure_leaves_every_target_untouched(tmp_path, environment):
    snapshot, restore = environment
    snapshot.side_effect = [SimpleNamespace(filename="media.db"), OSError("disk full")]
    with pytest.raises(BundleImportError, match="safety_snapshot_failed"):
        bundles.import_bundle(file_path=str(_archive(tmp_path, _manifest())), user_id=7)
    restore.assert_not_called()


@pytest.mark.parametrize("version", [0, 1])
def test_restores_only_verified_bytes_after_all_snapshots(tmp_path, environment, version):
    snapshot, restore = environment
    manifest = _manifest()
    if version == 0:
        del manifest["manifest_version"]
        del manifest["schema_versions"]
        for row in manifest["files"].values():
            del row["hash_algorithm"]
            del row["size_bytes"]
    seen = []

    def capture(dataset, user_id, backup_path):
        seen.append((dataset, user_id, Path(backup_path).read_bytes(), snapshot.call_count))

    restore.side_effect = capture
    result = bundles.import_bundle(file_path=str(_archive(tmp_path, manifest)), user_id=7)
    assert result["datasets_restored"] == ["media", "audit"]
    assert seen == [("media", 7, MEDIA, 2), ("audit", 7, AUDIT, 2)]


@pytest.mark.parametrize("limit", ["UPLOAD_BYTES", "EXPANDED_BYTES", "MEMBERS", "MANIFEST_BYTES"])
def test_import_budgets_cover_staged_archive(tmp_path, monkeypatch, environment, limit):
    path = _archive(tmp_path, _manifest())
    monkeypatch.setenv("TLDW_BUNDLE_MAX_" + limit, "2")
    with pytest.raises(BundleImportError, match="bundle_limit_exceeded"):
        bundles.import_bundle(file_path=str(path), user_id=7)
    assert all(not action.called for action in environment)


def test_compressed_payload_checks_actual_live_target_space(tmp_path, monkeypatch, environment):
    path = _archive(tmp_path, _manifest())

    def check(directory, required):
        if Path(directory) == tmp_path / "live" and required >= len(MEDIA):
            raise BundleDiskSpaceError("insufficient_disk_space")

    monkeypatch.setattr(bundles, "_check_disk_space", check)
    with pytest.raises(BundleDiskSpaceError):
        bundles.import_bundle(file_path=str(path), user_id=7, dry_run=True)


def test_upload_limit_and_cleanup_through_multipart_route(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.get_auth_principal] = lambda: SimpleNamespace(user_id=7)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TLDW_BUNDLE_MAX_UPLOAD_BYTES", "65536")
    with TestClient(app) as client:
        response = client.post("/backups/bundles/import", files={"file": ("b.zip", b"x" * 65537)})
    assert response.status_code == 413
    assert not list(tmp_path.glob("tldw_bundle_import_*"))


@pytest.mark.asyncio
async def test_mid_copy_error_removes_partial_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    file = SimpleNamespace(read=AsyncMock(side_effect=[b"chunk", OSError("interrupted")]))
    with pytest.raises(HTTPException) as error:
        await endpoint.import_bundle(None, file=file, user_id=None, principal=SimpleNamespace(user_id=7))
    assert error.value.status_code == 500
    assert not list(tmp_path.glob("tldw_bundle_import_*"))


@pytest.mark.parametrize("delta", [-1, 1])
def test_short_or_overlong_stream_fails_before_safety(tmp_path, environment, monkeypatch, delta):
    archive = _archive(tmp_path, _manifest())
    original = zipfile.ZipFile.open

    def dishonest_stream(self, name, *args, **kwargs):
        if getattr(name, "filename", name) == "media.db":
            return io.BytesIO(MEDIA[:-1] if delta < 0 else MEDIA + b"+")
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", dishonest_stream)
    expected = "size_verification_failed" if delta < 0 else "bundle_limit_exceeded"
    with pytest.raises(BundleImportError, match=expected):
        bundles.import_bundle(file_path=str(archive), user_id=7)
    assert not list((tmp_path / "backups").iterdir())
    assert all(not action.called for action in environment)


def test_duplicate_manifest_keys_fail_before_staging(tmp_path, environment):
    text = json.dumps(_manifest()).replace('"media.db":', '"media.db": {}, "media.db":')
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("manifest.json", text)
        bundle.writestr("media.db", MEDIA)
        bundle.writestr("audit.db", AUDIT)
    with pytest.raises(BundleImportError, match="invalid_bundle_manifest"):
        bundles.import_bundle(file_path=str(archive), user_id=7, dry_run=True)
    assert not (tmp_path / "backups").exists()


def test_exact_byte_limits_allow_multichunk_zip64_payload(tmp_path, environment, monkeypatch):
    data = MEDIA + bytes(2 * 1024 * 1024)
    manifest = _manifest()
    manifest["files"]["media.db"].update(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    raw = json.dumps(manifest).encode()
    path = tmp_path / "zip64.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", raw)
        with archive.open("media.db", "w", force_zip64=True) as member:
            member.write(data)
        archive.writestr("audit.db", AUDIT)
    monkeypatch.setenv("TLDW_BUNDLE_MAX_UPLOAD_BYTES", str(path.stat().st_size))
    monkeypatch.setenv("TLDW_BUNDLE_MAX_MANIFEST_BYTES", str(len(raw)))
    monkeypatch.setenv("TLDW_BUNDLE_MAX_EXPANDED_BYTES", str(len(data) + len(AUDIT) + len(raw)))
    monkeypatch.setenv("TLDW_BUNDLE_MAX_MEMBERS", "3")
    result = bundles.import_bundle(file_path=str(path), user_id=7, dry_run=True)
    assert result["status"] == "compatible"
    assert all(not action.called for action in environment)


def test_oversized_zip_directory_is_refused_before_enumeration(tmp_path):
    path = tmp_path / "directory.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for number in range(20):
            member = zipfile.ZipInfo(str(number))
            member.comment = bytes(60_000)
            archive.writestr(member, b"")
    with pytest.raises(BundleImportError, match="bundle_limit_exceeded"):
        bundles.import_bundle(file_path=str(path), user_id=7, dry_run=True)


@pytest.mark.asyncio
async def test_full_temporary_volume_returns_507_and_cleans_partial(tmp_path, monkeypatch):
    import errno

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    file = SimpleNamespace(read=AsyncMock(side_effect=[b"chunk", OSError(errno.ENOSPC, "full")]))
    with pytest.raises(HTTPException) as error:
        await endpoint.import_bundle(None, file=file, user_id=None, principal=SimpleNamespace(user_id=7))
    assert error.value.status_code == 507
    assert not list(tmp_path.glob("tldw_bundle_import_*"))


def test_expanded_limit_survives_route_manifest_inspection(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.get_auth_principal] = lambda: SimpleNamespace(user_id=7)
    monkeypatch.setenv("TLDW_BUNDLE_MAX_EXPANDED_BYTES", "1024")
    archive = _archive(tmp_path, _manifest())
    with TestClient(app) as client:
        response = client.post("/backups/bundles/import", files={"file": ("b.zip", archive.read_bytes())})
    assert response.status_code == 413
    assert response.json()["detail"] == "bundle_limit_exceeded"


def test_archive_reader_bounds_none_from_current_offset(tmp_path, monkeypatch):
    from tldw_Server_API.app.services import admin_bundle_archive as archive

    monkeypatch.setattr(archive, "_CHUNK_BYTES", 4)
    path = tmp_path / "input.bin"
    path.write_bytes(b"12345")
    with archive._ArchiveReader(io.FileIO(path, "rb")) as reader:
        with pytest.raises(BundleImportError, match="bundle_limit_exceeded"):
            reader.read(None)
        reader.seek(1)
        assert reader.read(None) == b"2345"
