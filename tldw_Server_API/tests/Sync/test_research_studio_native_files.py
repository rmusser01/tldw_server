"""Projection of native Studio jobs into passive, owner-bound file revisions."""

import base64
import hashlib
import json
import subprocess
import sys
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


def test_database_only_process_loads_studio_sources_lazily():
    """Direct database clients receive working adapters without starting the HTTP server."""
    script = """
import sys
import tldw_Server_API.app

assert not any(name.startswith((
    "tldw_Server_API.app.core.DB_Management",
    "tldw_Server_API.app.core.Sync.",
    "tldw_Server_API.app.core.Sync_Contracts.",
    "tldw_Server_API.app.core.Slides",
    "tldw_Server_API.app.services",
)) for name in sys.modules)
from tldw_Server_API.app.core.DB_Management import research_studio_native as native
assert "tldw_Server_API.app.services.research_studio_sources" not in sys.modules
assert native.native_sources().output_id("output:11") == 11
assert "tldw_Server_API.app.services.storage_quota_service" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr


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


def _presentation(*metadata):
    """Reference version one after editing the native deck."""
    slides = [
        {"order": i, "layout": "title", "title": "Intro", "content": str(i), "speaker_notes": "Notes", "metadata": m}
        for i, m in enumerate(metadata)
    ]
    db = SlidesDatabase(str(DatabasePaths.get_slides_db_path(101)), client_id="101")
    try:
        deck = db.create_presentation(
            presentation_id=None,
            title="Lecture",
            description=None,
            theme="white",
            marp_theme=None,
            settings=None,
            studio_data=None,
            slides=json.dumps(slides),
            slides_text="Lecture",
            source_type="media",
            source_ref="23",
            source_query=None,
            custom_css=None,
        )
        db.update_presentation(
            presentation_id=deck.id,
            expected_version=deck.version,
            update_fields={"slides": json.dumps([{**slides[0], "content": "newer", "metadata": {}}])},
        )
    finally:
        db.close_connection()
    return _row("slides", presentationId=deck.id, presentationVersion=deck.version)


def _saved_output(data=PNG, *, owner=101, kind="generated_image", fmt="png", metadata=None):
    path = DatabasePaths.get_user_outputs_dir(owner) / f"private-{uuid4()}.{fmt}"
    path.write_bytes(data)
    with CollectionsDatabase.for_user(str(owner)) as db:
        output = db.create_output_artifact(
            type_=kind,
            title=path.name,
            format_=fmt,
            storage_path=path.name,
            metadata_json=json.dumps(metadata) if metadata is not None else None,
        )
    return f"output:{output.id}", path


def test_native_presentation_bundles_exact_slide_links_and_resolves_each_output_once(monkeypatch):
    image, _ = _saved_output()
    audio_ref, _ = _saved_output(WAV, kind="tts_audio", fmt="wav", metadata={"mime": "audio/x-wav"})
    gif = b"GIF89a" + bytes(32)
    inline = {"mime": "image/gif", "data_b64": base64.b64encode(gif).decode(), "alt": "Intro"}
    timing = {"transition": "wipe", "timing_mode": "manual", "manual_duration_ms": 6000}
    row = _presentation(
        {
            "images": [inline, {"asset_ref": image, "id": "private", "alt": "Chart", "width": 800, "height": 400}],
            "studio": {
                **timing,
                "slideId": "private",
                "image": {"status": "ready", "asset_ref": image},
                "audio": {"status": "ready", "asset_ref": audio_ref, "duration_ms": 1500},
            },
        },
        {"studio": {"image": {"asset_ref": image}, "audio": {"asset_ref": audio_ref}}},
        {"studio": {"transition": "cut", "audio": {"status": "missing"}}},
    )
    lookup = CollectionsDatabase.get_output_artifact
    seen = set()

    def lookup_once(db, output_id):
        assert output_id not in seen
        seen.add(output_id)
        return lookup(db, output_id)

    monkeypatch.setattr(CollectionsDatabase, "get_output_artifact", lookup_once)
    descriptor, data = projection.native_file(OWNER, row)
    assert descriptor["mime_type"] == "application/json"
    assert b"output:" not in data and b"private" not in data
    deck = json.loads(data)
    png_key, wav_key, gif_key = [f"sha256:{hashlib.sha256(raw).hexdigest()}" for raw in (PNG, WAV, gif)]
    assert deck["assets"] == {
        png_key: {"mime": "image/png", "data_b64": base64.b64encode(PNG).decode()},
        wav_key: {"mime": "audio/wav", "data_b64": base64.b64encode(WAV).decode()},
        gif_key: {"mime": "image/gif", "data_b64": inline["data_b64"]},
    }
    assert [s["content"] for s in deck["slides"]] == ["0", "1", "2"]
    assert [s["metadata"] for s in deck["slides"]] == [
        {
            "images": [
                {"asset_ref": gif_key, "alt": "Intro"},
                {"asset_ref": png_key, "alt": "Chart", "width": 800, "height": 400},
            ],
            "studio": {**timing, "audio": {"asset_ref": wav_key, "duration_ms": 1500}},
        },
        {"images": [{"asset_ref": png_key}], "studio": {"audio": {"asset_ref": wav_key}}},
        {"studio": {"transition": "cut"}},
    ]
    links = {"s": (23, str(uuid4()), str(uuid4()))}
    monkeypatch.setattr(projection, "_sources", lambda *_: links)
    record = projection.capture(OWNER, None, str(uuid4()), row, file=descriptor)
    assert record["artifact"]["data"]["sourceMediaIds"] == [links["s"][2]]


def test_native_presentation_preserves_image_occurrences_and_distinct_studio_image():
    image, _ = _saved_output()
    inline = {"mime": "image/jpg", "data_b64": base64.b64encode(b"\xff\xd8\xff" + bytes(32)).decode()}
    row = _presentation(
        {"images": [dict(inline, alt="First"), dict(inline, alt="Second")], "studio": {"image": {"asset_ref": image}}}
    )
    _, payload = projection.native_file(OWNER, row)
    deck = json.loads(payload)
    entries = deck["slides"][0]["metadata"]["images"]
    assert [e.get("alt") for e in entries] == ["First", "Second", None]
    assert [deck["assets"][e["asset_ref"]]["mime"] for e in entries] == ["image/jpeg", "image/jpeg", "image/png"]
    assert len(deck["assets"]) == 2


def test_native_presentation_missing_placeholders_keep_plain_deck_export():
    missing = {"status": "missing", "asset_ref": None}
    row = _presentation({"studio": {"image": missing, "audio": missing, "transition": "fade"}})
    _, payload = projection.native_file(OWNER, row)
    deck = json.loads(payload)
    assert "assets" not in deck and "metadata" not in deck["slides"][0]


def test_native_presentation_preserves_supplementary_studio_image_details_and_inline_media():
    image, _ = _saved_output()
    inline = {"mime": "image/png", "data_b64": base64.b64encode(PNG).decode()}
    row = _presentation(
        {
            "images": [{"asset_ref": image, "alt": "Map", "width": None}],
            "studio": {"image": {"asset_ref": image, "width": 200}},
        },
        {"studio": {"image": inline}},
    )
    _, payload = projection.native_file(OWNER, row)
    ref = f"sha256:{hashlib.sha256(PNG).hexdigest()}"
    first, second = json.loads(payload)["slides"]
    assert first["metadata"]["images"] == [{"asset_ref": ref, "alt": "Map", "width": 200}]
    assert second["metadata"]["images"] == [{"asset_ref": ref}]


@pytest.mark.parametrize(
    "bad_image",
    [
        {"status": "stale"},
        {"status": "missing"},
        {"status": "ready", "asset_ref": None},
        {"asset_ref": "output:9223372036854775808"},
        {"asset_ref": "https://external.test/cover.png"},
        {"url": "https://external.test/cover.png", "asset_ref": None},
        {"mime": "image/webp"},
        {"mime_type": "image/webp"},
        {"data_b64": "abc="},
    ],
)
def test_native_presentation_rejects_unavailable_or_inconsistent_studio_image(bad_image):
    image, _ = _saved_output()
    row = _presentation({"studio": {"image": {"asset_ref": image, **bad_image}}})
    assert projection.native_file(OWNER, row) is None


def test_native_presentation_holds_conflicting_details_for_the_same_studio_image():
    image, _ = _saved_output()
    row = _presentation(
        {"images": [{"asset_ref": image, "width": 200}], "studio": {"image": {"asset_ref": image, "width": 800}}}
    )
    assert projection.native_file(OWNER, row) is None


@pytest.mark.parametrize(
    "problem",
    ["deleted", "missing", "symlink", "foreign", "wrong-type", "wrong-mime", "wrong-size", "oversized", "bad-bytes"],
)
def test_native_presentation_holds_entire_revision_when_image_cannot_be_verified(problem, tmp_path):
    image, path = _saved_output(
        WAV if problem == "bad-bytes" else PNG,
        owner=202 if problem == "foreign" else 101,
        kind="tts_audio" if problem == "wrong-type" else "generated_image",
        metadata={
            "content_type": "image/jpeg" if problem == "wrong-mime" else "image/png",
            **({"byte_size": 4} if problem == "wrong-size" else {}),
        },
    )
    if problem == "deleted":
        with CollectionsDatabase.for_user("101") as db:
            db.delete_output_artifact(int(image.split(":")[1]))
    if problem == "missing":
        path.unlink()
    if problem == "symlink":
        target = path.rename(tmp_path / "foreign.png")
        path.symlink_to(target)
    if problem == "oversized":
        with path.open("ab") as stream:
            stream.truncate(5 * 1024 * 1024 + 1)
    row = _presentation(
        {"images": [{"mime": "image/png", "data_b64": base64.b64encode(PNG).decode()}]},
        {"studio": {"image": {"asset_ref": image}}},
    )
    assert projection.native_file(OWNER, row) is None


def test_native_presentation_uses_saved_workspace_images_and_narration():
    with CollectionsDatabase.for_user("101") as db:
        picture, speech = [
            persist_research_workspace_output_bytes(
                collections_db=db,
                user_id=101,
                job_id=4,
                artifact_type=kind,
                title=kind,
                content=raw,
                format_=fmt,
                content_type=mime,
                workspace_id="native-space",
                workspace_artifact_id="original",
            )
            for kind, raw, fmt, mime in (
                ("infographic", PNG, "png", "image/png"),
                ("video_overview_narration", b"ID3" + bytes(32), "mp3", "audio/mpeg"),
            )
        ]
    image = {"asset_ref": f"output:{picture.output_id}"}
    audio_ref = {"asset_ref": f"output:{speech.output_id}"}
    row = _presentation({"images": [image], "studio": {"audio": audio_ref}})
    _, payload = projection.native_file(OWNER, row)
    assert {item["mime"] for item in json.loads(payload)["assets"].values()} == {"image/png", "audio/mpeg"}
    for unavailable in (image, dict(audio_ref, status="stale"), dict(audio_ref, mime="audio/wav")):
        row = _presentation({"images": [image], "studio": {"audio": unavailable}})
        assert projection.native_file(OWNER, row) is None
