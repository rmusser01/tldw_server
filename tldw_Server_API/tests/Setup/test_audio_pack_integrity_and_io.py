"""Exercise managed audio pack import/export with real files and an ASGI event loop."""
import asyncio
import hashlib
import json
import os
import stat
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import setup
from tldw_Server_API.app.core.Setup import audio_pack_service as packs
from tldw_Server_API.app.core.Setup import audio_readiness_store, setup_manager
from tldw_Server_API.app.core.Setup.audio_readiness_store import AudioReadinessStore


@pytest.fixture
def pack_case(tmp_path, monkeypatch):
    store = AudioReadinessStore(tmp_path / "readiness.json")
    model = tmp_path / "sample.bin"
    monkeypatch.setenv("TLDW_AUDIO_PACK_ASSET_ROOTS", str(tmp_path))
    model.write_bytes(b"model A")
    assets = [{"asset_path": str(model)}]
    store.update(installed_asset_manifests=assets)
    monkeypatch.setattr(packs, "CONFIG_ROOT", tmp_path)
    monkeypatch.setattr(setup_manager, "get_status_snapshot", lambda: {"enabled": True})
    monkeypatch.setattr(audio_readiness_store, "get_audio_readiness_store", lambda: store)
    packs.write_audio_pack_manifest(pack_name="sample.json", bundle_id="cpu_local", installed_assets=assets)
    return model, store


def test_changed_asset_checksums_stop_registration(pack_case):
    model, store = pack_case
    assert packs.validate_audio_pack_manifest("sample.json")["compatible"]
    model.write_bytes(b"model B")
    before = store.path.read_bytes()
    result = packs.validate_audio_pack_manifest("sample.json")
    assert "asset_checksum_mismatch" in result["issue_codes"]
    with pytest.raises(ValueError, match="checksum mismatch"):
        packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert store.path.read_bytes() == before


def test_missing_asset_and_legacy_pack_are_portable(pack_case):
    model, store = pack_case
    manifest_path = packs.resolve_audio_pack_path("sample.json")
    manifest = json.loads(manifest_path.read_text())
    del manifest["checksums"]["assets"]
    _use_legacy_checksum(manifest)
    manifest_path.write_text(json.dumps(manifest))
    legacy = packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert legacy["compatible"] and legacy["warnings"]
    model.unlink()
    missing = packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert missing["compatible"] and any("not present" in w for w in missing["warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["export", "import"])
async def test_pack_io_allows_another_request(pack_case, monkeypatch, operation):
    _, store = pack_case
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    worker_threads = []
    target, name = (packs, "_sha256_file_hexdigest") if operation == "export" else (store, "_save_locked")
    original = getattr(target, name)

    def slow_io(*args, **kwargs):
        worker_threads.append(threading.get_ident())
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() != loop_thread:
            assert release.wait(4), "Another request did not release the worker"
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, slow_io)
    app = FastAPI()
    app.include_router(setup.router)
    app.dependency_overrides[setup.require_local_setup_access] = lambda: None

    @app.get("/ready")
    async def ready():
        return {"ok": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        payload = {"pack_name": "sample.json"}
        if operation == "export":
            payload["bundle_id"] = "cpu_local"
        url = app.url_path_for(f"{operation}_audio_pack")
        task = asyncio.create_task(client.post(url, json=payload))
        try:
            await asyncio.wait_for(entered.wait(), 4)
            assert (await client.get("/ready")).json() == {"ok": True}
            assert worker_threads and loop_thread not in worker_threads
        finally:
            release.set()
            response = await task
        assert response.status_code == 200


@pytest.mark.parametrize("invalid", [None, "broken", 123])
def test_invalid_local_digests_block_import(pack_case, invalid):
    model, store = pack_case
    path = packs.resolve_audio_pack_path("sample.json")
    manifest = json.loads(path.read_text())
    manifest["checksums"]["assets"][str(model)] = invalid
    _use_legacy_checksum(manifest)
    path.write_text(json.dumps(manifest))
    assert "asset_checksum_unverifiable" in packs.validate_audio_pack_manifest("sample.json")["issue_codes"]
    with pytest.raises(ValueError, match="Invalid audio asset checksum"):
        packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert store.load()["imported_packs"] == []


def test_checksum_map_does_not_add_asset_paths(pack_case, monkeypatch):
    model, _ = pack_case
    path = packs.resolve_audio_pack_path("sample.json")
    extra = model.with_name("different.bin")
    extra.write_bytes(b"another model file")
    manifest = json.loads(path.read_text())
    manifest["checksums"]["assets"][str(extra)] = "0" * 64
    _use_legacy_checksum(manifest)
    path.write_text(json.dumps(manifest))
    original = packs._sha256_file_hexdigest
    reads = []

    def read(asset):
        reads.append(asset)
        return original(asset)

    monkeypatch.setattr(packs, "_sha256_file_hexdigest", read)
    assert packs.validate_audio_pack_manifest("sample.json")["compatible"]
    assert reads == [model]


def test_concurrent_imports_preserve_both_receipts(pack_case, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _, store = pack_case
    packs.write_audio_pack_manifest(pack_name="other.json", bundle_id="cpu_local")
    both_ready = threading.Barrier(2)
    original = AudioReadinessStore.update

    def update(self, **fields):
        both_ready.wait(timeout=5)
        return original(self, **fields)

    monkeypatch.setattr(AudioReadinessStore, "update", update)
    names = ["sample.json", "other.json"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(packs.register_imported_audio_pack, name, readiness_store=AudioReadinessStore(store.path)) for name in names]
        for job in jobs:
            assert job.result()["compatible"]
    assert {entry["pack_path"] for entry in store.load()["imported_packs"]} == {
        str(Path("audio_packs") / name) for name in names
    }


def test_failed_export_keeps_previous_pack(pack_case, monkeypatch):
    path = packs.resolve_audio_pack_path("sample.json")
    previous = path.read_bytes()

    def fail_after_partial_write(manifest, handle, **kwargs):
        handle.write("{")
        raise OSError("write failed")

    monkeypatch.setattr(packs.json, "dump", fail_after_partial_write)
    with pytest.raises(OSError, match="write failed"):
        packs.write_audio_pack_manifest(pack_name="sample.json", bundle_id="cpu_local")
    assert list(path.parent.iterdir()) == [path]
    assert path.read_bytes() == previous


def _use_legacy_checksum(manifest):
    manifest.pop("asset_checksums_sha256", None)
    payload = json.dumps({**manifest, "checksums": {}}, sort_keys=True, separators=(",", ":")).encode()
    manifest["checksums"]["manifest_sha256"] = hashlib.sha256(payload).hexdigest()


def test_removing_one_exported_digest_blocks_registration(pack_case):
    model, store = pack_case
    path = packs.resolve_audio_pack_path("sample.json")
    manifest = json.loads(path.read_text())
    del manifest["checksums"]["assets"][str(model)]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Audio asset checksum map mismatch"):
        packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert store.load()["imported_packs"] == []


def test_local_asset_approval_applies_on_export_and_import(pack_case, monkeypatch, tmp_path):
    model, store = pack_case
    monkeypatch.setenv("TLDW_AUDIO_PACK_ASSET_ROOTS", str(tmp_path / "approved"))
    def unexpected_read(path):
        pytest.fail(f"Read outside the configured audio asset roots: {path}")
    monkeypatch.setattr(packs, "_sha256_file_hexdigest", unexpected_read)
    with pytest.raises(ValueError, match="approved"):
        packs.register_imported_audio_pack("sample.json", readiness_store=store)
    with pytest.raises(ValueError, match="approved"):
        packs.build_audio_pack_manifest(bundle_id="cpu_local", installed_assets=[{"path": str(model)}])


@pytest.mark.parametrize("layout", ["non_directory_parent", "symlink_loop"])
def test_unresolvable_asset_on_another_host_is_portable(pack_case, tmp_path, layout):
    model, store = pack_case
    if layout == "non_directory_parent":
        asset = model / "absent.bin"
    else:
        asset = tmp_path / "loop"
        try:
            asset.symlink_to(asset)
        except OSError:
            pytest.skip("symlink creation unavailable")
    path = packs.resolve_audio_pack_path("sample.json")
    manifest = json.loads(path.read_text())
    manifest["assets"] = [{"path": str(asset)}]
    manifest["checksums"]["assets"] = {}
    _use_legacy_checksum(manifest)
    path.write_text(json.dumps(manifest))
    result = packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert result["compatible"] and "not present" in result["warnings"][0]


@pytest.mark.parametrize("winerror", [1921, 5])
def test_windows_asset_lookup_distinguishes_link_loops_from_access_denied(pack_case, monkeypatch, winerror):
    model, store = pack_case
    original_stat = Path.stat

    def stat_with_windows_error(path, *args, **kwargs):
        if path == model:
            error = OSError("synthetic Windows lookup failure")
            error.winerror = winerror
            raise error
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_with_windows_error)
    if winerror == 1921:
        result = packs.register_imported_audio_pack("sample.json", readiness_store=store)
        assert result["compatible"] and "not present" in result["warnings"][0]
    else:
        before = store.path.read_bytes()
        with pytest.raises(ValueError, match="Could not verify local audio asset"):
            packs.register_imported_audio_pack("sample.json", readiness_store=store)
        assert store.path.read_bytes() == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission modes")
def test_pack_permissions_follow_creation_and_preserve_replacement_mode(pack_case):
    path = packs.resolve_audio_pack_path("sample.json")
    normal = path.with_name("ordinary.json")
    normal.touch()
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(normal.stat().st_mode)
    path.chmod(0o640)
    packs.write_audio_pack_manifest(pack_name="sample.json", bundle_id="cpu_local")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
