"""Importing a pack never changes a document the user already had, and repeating it adds nothing."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookVersion, ConflictResolution, ContentType
from tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts import upsert_transcript
from tldw_Server_API.tests.Chatbooks.test_chatbooks_retry_identity import stores  # noqa: F401 -- fixture

pytestmark = pytest.mark.integration

PACK_FILE = b"%PDF-1.7 the file inside the pack"
OWN_FILE = b"%PDF-1.7 the importing user's own upload"


@pytest.fixture
def blobs(tmp_path, monkeypatch):
    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "blobs"))
    return tmp_path / "blobs"


async def add_document(service, owner, title, data=None, transcript=None):
    db = service._get_media_db()
    media_id, _, _ = db.add_media_with_keywords(
        title=title, media_type="document", content="Exact PDF text", keywords=[], owner_user_id=owner
    )
    if data:
        key = await Storage.get_storage_backend().store(str(owner), media_id, "original.pdf", data, "application/pdf")
        db.insert_media_file(
            media_id=media_id, file_type="original", storage_path=key, original_filename="original.pdf",
            mime_type="application/pdf", file_size=len(data), checksum=hashlib.sha256(data).hexdigest(),
        )
    if transcript:
        upsert_transcript(db, media_id, transcript, "whisper", set_as_latest=True)
    return media_id


async def pack(source, media_id):
    selection = {ContentType.MEDIA: [str(media_id)]}
    okay, message, archive = await source.create_chatbook(
        name="Pack", description="d", format_version=ChatbookVersion.V1_1, content_selections=selection,
        include_media=True, include_embeddings=False, async_mode=False,
    )
    assert okay, message
    return selection, Path(archive).read_bytes()


async def load(destination, selection, archive, conflict=ConflictResolution.RENAME):
    target = destination.import_dir / "pack.chatbook"
    target.write_bytes(archive)
    return await destination.import_chatbook(
        str(target), content_selections=selection, conflict_resolution=conflict,
        prefix_imported=False, async_mode=False,
    )


async def served(service, media_id):
    row = service._get_media_db().get_media_file(media_id, "original")
    stream = await Storage.get_storage_backend().retrieve(row["storage_path"])
    return stream.read()


@pytest.mark.asyncio
async def test_a_pack_cannot_replace_the_original_of_a_document_the_user_had(stores, blobs):  # noqa: F811 -- fixture
    source, destination = stores
    own = await add_document(destination, 202, "My document", OWN_FILE, "My transcript")
    selection, archive = await pack(source, await add_document(source, 101, "Pack", PACK_FILE, "Pack transcript"))

    okay, _, result = await load(destination, selection, archive)

    db = destination._get_media_db()
    assert await served(destination, own) == OWN_FILE
    assert len(db.get_media_files(own)) == 1
    assert "Pack transcript" not in [r["transcription"] for r in db.execute_query(
        "SELECT transcription FROM Transcripts WHERE media_id = ? AND deleted = 0", (own,)).fetchall()]
    assert not okay and own not in ((result or {}).get("id_maps", {}).get("media") or {}).values()


@pytest.mark.asyncio
@pytest.mark.parametrize("own_file", [None, PACK_FILE], ids=["no-original", "same-original"])
async def test_a_pack_links_to_an_identical_document_the_user_had(stores, blobs, own_file):  # noqa: F811 -- fixture
    source, destination = stores
    own = await add_document(destination, 202, "My document", own_file)
    media_id = await add_document(source, 101, "Pack", PACK_FILE)
    selection, archive = await pack(source, media_id)

    okay, message, result = await load(destination, selection, archive)

    assert okay, message
    assert result["id_maps"]["media"][str(media_id)] == own
    assert await served(destination, own) == PACK_FILE
    assert len(destination._get_media_db().get_media_files(own)) == 1


@pytest.mark.asyncio
async def test_importing_a_pack_again_adds_no_files(stores, blobs):  # noqa: F811 -- fixture
    source, destination = stores
    media_id = await add_document(source, 101, "Pack", PACK_FILE)
    selection, archive = await pack(source, media_id)

    ids = set()
    for _ in range(3):
        okay, message, result = await load(destination, selection, archive)
        assert okay, message
        ids.add(result["id_maps"]["media"][str(media_id)])

    assert len(ids) == 1
    assert len(destination._get_media_db().get_media_files(ids.pop())) == 1
    assert len([path for path in (blobs / "202").rglob("*") if path.is_file()]) == 1


@pytest.mark.asyncio
async def test_a_pack_links_to_a_document_saved_before_owners_were_recorded(stores, blobs):  # noqa: F811 -- fixture
    source, destination = stores
    own = await add_document(destination, 202, "My document")
    db = destination._get_media_db()
    db.execute_query("UPDATE Media SET owner_user_id = NULL, client_id = '202', version = version + 1 WHERE id = ?",
                     (own,), commit=True)
    media_id = await add_document(source, 101, "Pack", PACK_FILE)
    selection, archive = await pack(source, media_id)

    okay, message, result = await load(destination, selection, archive)

    assert okay, message
    assert result["id_maps"]["media"][str(media_id)] == own


@pytest.mark.asyncio
async def test_a_document_in_the_trash_is_named_as_the_reason(stores, blobs):  # noqa: F811 -- fixture
    source, destination = stores
    own = await add_document(destination, 202, "My document")
    destination._get_media_db().mark_as_trash(own)
    selection, archive = await pack(source, await add_document(source, 101, "Pack", PACK_FILE))

    okay, message, result = await load(destination, selection, archive)

    assert not okay and "in your trash" in message + str(result)
    assert destination._get_media_db().get_media_files(own) == []


@pytest.mark.asyncio
async def test_one_archived_file_is_stored_once(stores, blobs):  # noqa: F811 -- fixture
    """A small pack cannot fill the disk by naming one file many times."""
    source, destination = stores
    media_id = await add_document(source, 101, "Pack", PACK_FILE)
    selection, archive = await pack(source, media_id)
    with zipfile.ZipFile(io.BytesIO(archive)) as old:
        files = {name: old.read(name) for name in old.namelist()}
    name = f"content/media/media_{media_id}.json"
    payload = json.loads(files[name])
    payload["stored_artifacts"] = [{**payload["stored_artifacts"][0], "file_type": f"copy{n}"} for n in range(20)]
    files[name] = json.dumps(payload).encode()
    manifest = json.loads(files["manifest.json"])
    entry = next(item for item in manifest["file_inventory"] if item["path"] == name)
    entry["size_bytes"], entry["integrity"]["value"] = (
        len(files[name]), "sha256:" + hashlib.sha256(files[name]).hexdigest())
    files["manifest.json"] = json.dumps(manifest).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as new:
        for path, data in files.items():
            new.writestr(path, data)

    okay, message, result = await load(destination, selection, out.getvalue())

    assert not okay and "listed more than once" in str(result), message
    assert len([path for path in (blobs / "202").rglob("*") if path.is_file()]) == 1
