"""Projection of native Studio jobs into passive, owner-bound file revisions."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import anyio
import pytest

from tldw_Server_API.app.core.DB_Management import research_studio_projection as projection
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Research_Workspace.output_jobs import persist_research_workspace_output_bytes
from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase

WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + bytes(28)
PNG = b"\x89PNG\r\n\x1a\n" + bytes(4) + b"IHDR" + bytes(32)
MP4 = b"\x00\x00\x00\x18ftypisom" + bytes(32)
OWNER = SimpleNamespace(owner_user_id="101")


@pytest.fixture(autouse=True)
def private_store(monkeypatch, tmp_path):
    def base(user_id):
        path = tmp_path / str(user_id)
        path.mkdir(exist_ok=True)
        return path

    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(base))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")


def _row(kind, **client):
    return {
        "id": "original",
        "workspace_id": "native-space",
        "owner_id": "101",
        "artifact_type": kind,
        "title": "Teaching",
        "status": "completed",
        "content_type": "text/markdown",
        "content": "Rendered draft",
        "version_metadata": {"workspaceClient": {"schemaVersion": 1, **client}},
    }


@pytest.fixture
def audio(monkeypatch):
    from tldw_Server_API.app.services import storage_quota_service

    path = DatabasePaths.get_user_outputs_dir(101) / "tts_audio" / "private.wav"
    path.parent.mkdir()
    path.write_bytes(WAV)
    saved = {
        "id": 34,
        "user_id": 101,
        "storage_path": "tts_audio/private.wav",
        "file_category": "tts_audio",
        "source_feature": "tts",
        "mime_type": "audio/wav",
        "is_deleted": False,
        "file_size_bytes": len(WAV),
        "checksum": hashlib.sha256(WAV).hexdigest(),
    }
    repo = SimpleNamespace(get_file_by_id=AsyncMock(return_value=saved))
    service = SimpleNamespace(get_generated_files_repo=AsyncMock(return_value=repo))
    monkeypatch.setattr(storage_quota_service, "get_storage_service", AsyncMock(return_value=service))
    row = _row("audio_overview", audioFormat="wav", data={"actualBackend": "private", "fallbackUsed": True})
    row["export_refs"] = [{"sourceType": "storage_file", "fileId": 34, "status": "ready", "format": "wav"}]
    return row, saved


def test_native_audio_keeps_the_script_and_bytes_but_no_storage_handles(audio):
    row, _ = audio
    descriptor, data = projection.native_file(OWNER, row)
    assert data == WAV and descriptor["mime_type"] == "audio/wav"
    workspace = str(uuid4())
    record = projection.capture(OWNER, None, workspace, row, file=descriptor)
    assert record["v"] == 2 and record["artifact"]["content"] == row["content"]
    assert record["artifact"]["data"] == {} and "private" not in json.dumps(record)
    synced = projection.restore(OWNER, None, record, native_id="copy")
    assert synced["version_metadata"]["studioFile"] == descriptor
    assert projection.capture(OWNER, None, workspace, synced, file=descriptor) == record
    updated = projection.restore(OWNER, None, record, native_id=row["id"], previous=row)
    assert updated["export_refs"] == []
    assert projection.native_file(OWNER, {**row, **updated}) is None
    removed = {"v": 2, "workspace_id": workspace, "deleted": True, "artifact": None}
    mutation = projection.restore(OWNER, None, removed, native_id="copy", previous=synced)
    assert projection.capture(OWNER, None, workspace, {**synced, **mutation}) == removed


@pytest.mark.asyncio
async def test_storage_lookup_uses_the_request_event_loop_in_an_api_worker(audio):
    row, _ = audio
    _, data = await anyio.to_thread.run_sync(projection.native_file, OWNER, row)
    assert data == WAV


@pytest.mark.parametrize(
    "change",
    [
        {"user_id": 202},
        {"is_deleted": True},
        {"source_feature": "voice_studio"},
        {"file_category": "voice_clone"},
        {"storage_path": "../foreign.wav"},
        {"file_size_bytes": 4},
        {"checksum": "e" * 64},
        {"mime_type": "audio/mpeg"},
    ],
)
def test_audio_holds_unavailable_unrelated_and_corrupt_files(audio, change):
    row, saved = audio
    saved.update(change)
    assert projection.native_file(OWNER, row) is None


def test_audio_does_not_follow_external_or_ambiguous_references(audio):
    row, _ = audio
    assert projection.native_file(OWNER, {**row, "export_refs": row["export_refs"] * 2}) is None
    assert projection.native_file(OWNER, {**row, "export_refs": [{"url": "https://external.test/speech"}]}) is None
    with pytest.raises(ValueError):
        projection.capture(OWNER, None, str(uuid4()), row)


def test_generic_upload_retains_annotations_and_replacement_updates_the_original_mime(audio):
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import describe_file

    descriptor, _ = projection.native_file(OWNER, audio[0])
    source = _row("audio_overview", sourceCoverage={"selectedSourceIds": []})
    source.update(content_type="audio/wav", producer_metadata={"annotation": "author"})
    row = {**source, **projection.native_file_updates(OWNER, source, descriptor)}
    assert row["producer_metadata"] == source["producer_metadata"]
    assert row["version_metadata"]["workspaceClient"]["sourceCoverage"] == {"selectedSourceIds": []}
    next_file = describe_file("audio_overview", "Lecture.mp3", b"ID3" + bytes(32))
    assert projection.native_file_updates(OWNER, row, next_file)["content_type"] == "audio/mpeg"


@pytest.mark.parametrize(
    ("kind", "ext", "mime", "data"),
    [
        ("infographic", "png", "image/png", PNG),
        ("video_overview", "mp4", "video/mp4", MP4),
    ],
)
def test_generated_output_requires_the_matching_workspace_artifact_and_media(monkeypatch, kind, ext, mime, data):
    row = _row(kind)
    row.pop("version_metadata")
    with CollectionsDatabase.for_user("101") as db:
        output = persist_research_workspace_output_bytes(
            collections_db=db,
            user_id=101,
            job_id=4,
            artifact_type=kind,
            title=row["title"],
            content=data,
            format_=ext,
            content_type=mime,
            workspace_id=row["workspace_id"],
            workspace_artifact_id=row["id"],
        )
    ref = {
        "id": output.output_id,
        "fileId": output.output_id,
        "status": "ready",
        "bytes": len(data),
        "format": ext,
        "content_type": mime,
        "url": output.download_url,
    }
    lineage = {
        "selected_source_ids": ["s", "t"],
        "usable_source_ids": ["s"],
        "skipped_source_ids": ["t"],
        "media_ids": [23],
        "context_char_limit": 1024,
        "context_truncated": True,
    }
    row.update(content=None, content_type=mime, status="complete", export_refs=[ref], source_lineage=lineage)
    descriptor, payload = projection.native_file(OWNER, row)
    assert payload == data and descriptor["mime_type"] == mime
    assert projection.native_file(OWNER, dict(row, workspace_id="other")) is None
    assert projection.native_file(OWNER, dict(row, id="different")) is None
    links = {"s": (23, str(uuid4()), str(uuid4())), "t": (24, str(uuid4()), str(uuid4()))}
    monkeypatch.setattr(projection, "_sources", lambda *_: links)
    workspace = str(uuid4())
    record = projection.capture(OWNER, None, workspace, row, file=descriptor)
    assert record["artifact"]["source_ids"] == [{"id": a, "media_id": m} for _, a, m in links.values()]
    assert record["artifact"]["content"] == ""
    coverage = record["artifact"]["metadata"]["sourceCoverage"]
    assert coverage["usableSources"] == [{"sourceId": links["s"][1], "mediaId": links["s"][2]}]
    assert coverage["skippedSources"] == [{"sourceId": links["t"][1], "reason": "unknown"}]
    restored = projection.restore(OWNER, None, record, native_id="copy")
    assert projection.capture(OWNER, None, workspace, restored, file=descriptor) == record
    lineage["media_ids"] = [24]
    with pytest.raises(ValueError):
        projection.capture(OWNER, None, workspace, row, file=descriptor)


def test_native_presentation_uses_only_the_referenced_version_without_generation_data(monkeypatch):
    db = SlidesDatabase(str(DatabasePaths.get_slides_db_path(101)), client_id="101")
    slide = {"layout": "title", "order": 0, "title": "Title", "content": "First version", "speaker_notes": "Notes"}
    try:
        deck = db.create_presentation(
            presentation_id=None,
            title="Class",
            description=None,
            theme="white",
            marp_theme=None,
            settings=None,
            studio_data='{"private": true}',
            slides=json.dumps([slide]),
            slides_text="First version",
            source_type="media",
            source_ref="23",
            source_query=None,
            custom_css=None,
        )
        db.update_presentation(
            presentation_id=deck.id,
            expected_version=deck.version,
            update_fields={"slides": json.dumps([{**slide, "metadata": {"images": [{"asset_ref": "output:12"}]}}])},
        )
    finally:
        db.close_connection()
    row = _row("slides", presentationId=deck.id, presentationVersion=deck.version)
    descriptor, payload = projection.native_file(OWNER, row)
    assert descriptor["mime_type"] == "application/json"
    assert json.loads(payload) == {"title": "Class", "description": None, "theme": "white", "slides": [slide]}
    links = {"s": (23, str(uuid4()), str(uuid4()))}
    monkeypatch.setattr(projection, "_sources", lambda *_: links)
    record = projection.capture(OWNER, None, str(uuid4()), row, file=descriptor)
    assert record["artifact"]["content"] == row["content"]
    assert record["artifact"]["data"]["sourceMediaIds"] == [links["s"][2]]
    updates = projection.native_file_updates(OWNER, row, descriptor)
    client = updates["version_metadata"]["workspaceClient"]
    assert client["data"] == {"sourceMediaIds": [23]}
    assert client.keys().isdisjoint({"presentationId", "presentationVersion"})
    assert projection.capture(OWNER, None, record["workspace_id"], {**row, **updates}, file=descriptor) == record
    for version in (deck.version + 1, 999):
        row["version_metadata"]["workspaceClient"]["presentationVersion"] = version
        assert projection.native_file(OWNER, row) is None
