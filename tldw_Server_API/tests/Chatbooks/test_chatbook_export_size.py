"""Exercise actual Chatbook compression, size accounting and restore compatibility."""

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookManifest, ChatbookVersion, ContentType
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.chatbook_validators import ChatbookValidator
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    source = CharactersRAGDB(tmp_path / "source.db", client_id="1")
    target = CharactersRAGDB(tmp_path / "target.db", client_id="2")
    try:
        yield (
            ChatbookService(user_id="1", user_id_int=1, db=source),
            ChatbookService(user_id="2", user_id_int=2, db=target),
        )
    finally:
        source.close_all_connections()
        target.close_all_connections()


async def _export(service, content: str):
    note = service.db.add_note("Portable note", content)
    return await service.create_chatbook(
        name="Archive size",
        description="Inventory and contents",
        content_selections={ContentType.NOTE: [note]},
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )


@pytest.mark.integration
async def test_payload_compressed_once_and_size_includes_manifest(stores, monkeypatch):
    source, _ = stores
    writes = Counter()
    original = zipfile.ZipFile.open

    def track(self, name, mode="r", *args, **kwargs):
        if mode == "w" and isinstance(name, zipfile.ZipInfo) and name.compress_type == zipfile.ZIP_DEFLATED:
            writes[name.filename] += 1
        return original(self, name, mode, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", track)
    ok, message, path = await _export(source, "A normal note with some text.")
    assert ok, message
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert archive.namelist().count("manifest.json") == 1
        payload = set(archive.namelist()) - {"manifest.json"}
        assert len(payload) >= 2
        assert writes == Counter(payload)
        manifest = json.loads(archive.read("manifest.json"))
        for entry in manifest["file_inventory"]:
            assert "sha256:" + hashlib.sha256(archive.read(entry["path"])).hexdigest() == entry["integrity"]["value"]
        assert manifest["statistics"]["total_size_bytes"] == Path(path).stat().st_size
        assert manifest["account_inventory_summary"]["archive_size_bytes"] == Path(path).stat().st_size


@pytest.mark.integration
async def test_repetitive_note_round_trips_under_unchanged_limits(stores):
    source, target = stores
    text = "Repeated line. " * 25_000
    ok, message, path = await _export(source, text)
    assert ok, message
    assert ChatbookValidator.validate_zip_file(path)[0]
    incoming = target.import_dir / "portable.chatbook"
    incoming.write_bytes(Path(path).read_bytes())
    path = str(incoming)
    manifest, error = target.preview_chatbook(path)
    assert manifest, error
    ok, message, _ = await target.import_chatbook(path, async_mode=False, prefix_imported=False)
    assert ok, message
    assert target.db.list_notes()[0]["content"] == text


@pytest.mark.integration
@pytest.mark.parametrize("limits", [(100, 1_000_000), (1_000_000, 100)])
async def test_export_member_and_total_limits_still_apply(stores, monkeypatch, limits):
    source, _ = stores
    monkeypatch.setattr(source, "_get_archive_limits", lambda: limits)
    ok, _, path = await _export(source, "x" * 1000)
    assert not ok
    assert not path


@pytest.mark.integration
async def test_size_field_grows_across_decimal_boundary(stores, tmp_path):
    source, _ = stores
    work = tmp_path / "payload"
    work.mkdir()
    output = tmp_path / "example.zip"
    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="Café", description="")
    source._create_zip_archive(work, output, manifest)
    manifest.description = "a" * (10_000 - output.stat().st_size)
    source._create_zip_archive(work, output, manifest)
    assert manifest.total_size_bytes == output.stat().st_size == 10_001
