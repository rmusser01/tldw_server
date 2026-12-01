"""Exercise managed audio pack import/export with real files and an ASGI event loop."""
import asyncio
import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import setup
from tldw_Server_API.app.core.Setup import audio_pack_service as packs
from tldw_Server_API.app.core.Setup.audio_readiness_store import AudioReadinessStore


@pytest.fixture
def pack_case(tmp_path, monkeypatch):
    store = AudioReadinessStore(tmp_path / "readiness.json")
    model = tmp_path / "sample.bin"
    model.write_bytes(b"model A")
    assets = [{"asset_path": str(model)}]
    store.update(installed_asset_manifests=assets)
    monkeypatch.setattr(packs, "CONFIG_ROOT", tmp_path)
    monkeypatch.setattr(setup.setup_manager, "get_status_snapshot", lambda: {"enabled": True})
    monkeypatch.setattr(setup.audio_readiness_store, "get_audio_readiness_store", lambda: store)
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
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="asset checksum"):
        packs.register_imported_audio_pack("sample.json", readiness_store=store)
    assert store.load()["imported_packs"] == []


def test_checksum_map_does_not_add_asset_paths(pack_case, monkeypatch):
    model, _ = pack_case
    path = packs.resolve_audio_pack_path("sample.json")
    extra = model.with_name("different.bin")
    extra.write_bytes(b"another model file")
    manifest = json.loads(path.read_text())
    manifest["checksums"]["assets"][str(extra)] = "0" * 64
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
