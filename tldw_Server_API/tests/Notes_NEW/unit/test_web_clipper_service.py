"""Unit tests for web clipper service orchestration."""

from __future__ import annotations

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.web_clipper_schemas import (
    WebClipperEnrichmentPayload,
    WebClipperSaveRequest,
)
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media_db_api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Notes.attachment_policy import note_attachment_max_bytes
from tldw_Server_API.app.core.Notes.organization_capture import stable_note_id
from tldw_Server_API.app.core.WebClipper.schemas import MAX_CAPTURE_METADATA_JSON_CHARS
from tldw_Server_API.app.core.WebClipper.service import WebClipperService, _attachment_bytes

pytestmark = pytest.mark.unit


@pytest.fixture()
def clipper_db(tmp_path: Path):
    db = CharactersRAGDB(str(tmp_path / "web_clipper_unit.db"), client_id="web_clipper_unit")
    db.workspace_store.upsert_workspace("ws-1", "Research Workspace")
    yield db
    db.close_connection()


@pytest.fixture()
def media_db(tmp_path: Path):
    db = MediaDatabase(db_path=str(tmp_path / "media_unit.db"), client_id="1")
    db.initialize_db()
    yield db


def _save_request(
    *,
    clip_id: str = "clip-123",
    destination_mode: str = "both",
    include_attachment: bool = False,
    full_extract: str | None = "Alpha paragraph.\n\nBeta paragraph.",
    default_review_state: str | None = None,
) -> WebClipperSaveRequest:
    attachments: list[WebClipperSaveRequest.AttachmentPayload] = []
    if include_attachment:
        attachments.append(
            WebClipperSaveRequest.AttachmentPayload(
                slot="page-screenshot",
                file_name="page-screenshot.txt",
                media_type="text/plain",
                text_content="captured attachment payload",
            )
        )
    return WebClipperSaveRequest(
        clip_id=clip_id,
        clip_type="article",
        source_url="https://example.com/story",
        source_title="Example Story",
        destination_mode=destination_mode,  # type: ignore[arg-type]
        note=WebClipperSaveRequest.NotePayload(
            title="Example Story",
            comment="Saved from the browser clipper.",
            keywords=["example"],
        ),
        workspace=(
            WebClipperSaveRequest.WorkspacePayload(
                workspace_id="ws-1",
                **(
                    {"default_review_state": default_review_state}
                    if default_review_state is not None
                    else {}
                ),
            )
            if destination_mode in {"workspace", "both"}
            else None
        ),
        content=WebClipperSaveRequest.ContentPayload(
            visible_body="Alpha paragraph.",
            full_extract=full_extract,
            selected_text="Alpha paragraph.",
        ),
        attachments=attachments,
        enhancements=WebClipperSaveRequest.EnhancementOptions(run_ocr=False, run_vlm=False),
        capture_metadata={"fallback_path": ["article"]},
    )


def _canonical_note(db: CharactersRAGDB, clip_id: str) -> dict:
    document = db.get_note_clipper_document_by_clip_id(clip_id)
    assert document is not None
    note = db.get_note_by_id(str(document["note_id"]))
    assert note is not None
    return note


def test_workspace_payload_accepts_only_needs_review_default():
    payload = WebClipperSaveRequest.WorkspacePayload(
        workspace_id="ws-1",
        default_review_state="needs_review",
    )

    assert payload.default_review_state == "needs_review"
    with pytest.raises(ValueError):
        WebClipperSaveRequest.WorkspacePayload(
            workspace_id="ws-1",
            default_review_state="reviewed",
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload: payload.update(
            {
                "content": {
                    "visible_body": "x" * 1_000_001,
                    "full_extract": None,
                    "selected_text": None,
                }
            }
        ),
        lambda payload: payload.update(
            {
                "note": {
                    "title": "Example Story",
                    "comment": None,
                    "keywords": ["k" * 129],
                }
            }
        ),
        lambda payload: payload.update(
            {
                "attachments": [
                    {
                        "slot": f"slot-{index}",
                        "file_name": f"slot-{index}.txt",
                        "media_type": "text/plain",
                        "text_content": "payload",
                    }
                    for index in range(17)
                ]
            }
        ),
        lambda payload: payload.update({"capture_metadata": {"oversized": "x" * 65_537}}),
        lambda payload: payload.update({"clip_id": "   "}),
        lambda payload: payload.update({"clip_type": "   "}),
    ],
)
def test_web_clipper_request_rejects_unbounded_payloads(mutation):
    payload = _save_request(destination_mode="note", clip_id="clip-bounds").model_dump()
    mutation(payload)

    with pytest.raises(ValueError):
        WebClipperSaveRequest.model_validate(payload)


def test_save_clip_creates_canonical_note_and_sidecar(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)

    result = service.save_clip(_save_request())

    assert result.status == "saved"
    expected_note_id = stable_note_id("web-clipper", "1\0clip-123")
    assert result.note.id == expected_note_id
    assert result.note.title == "Example Story"
    assert result.workspace_placement is not None
    assert result.workspace_placement.workspace_id == "ws-1"

    note = _canonical_note(clipper_db, "clip-123")
    assert note["title"] == "Example Story"
    assert "Capture date:" in note["content"]
    assert "Clip type: article" in note["content"]

    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-123")
    assert clip_doc is not None
    assert clip_doc["note_id"] == expected_note_id


def test_save_clip_rejects_existing_non_clipper_note_id(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    canonical_note_id = stable_note_id("web-clipper", "1\0existing-note")
    clipper_db.add_note(
        title="Existing user note",
        content="This note must not be claimed by a clipper request.",
        note_id=canonical_note_id,
    )

    request = _save_request(destination_mode="note", clip_id="existing-note")

    with pytest.raises(ConflictError):
        service.save_clip(request)

    note = clipper_db.get_note_by_id(canonical_note_id)
    assert note is not None
    assert note["title"] == "Existing user note"
    assert note["content"] == "This note must not be claimed by a clipper request."
    assert clipper_db.get_note_clipper_document_by_clip_id("existing-note") is None


def test_concurrent_first_clip_saves_and_retry_preserve_ordinary_note(clipper_db, monkeypatch):
    clip_id = "clip-race"
    clipper_db.add_note(title="Imported note", content="Original text", note_id=clip_id)
    ordinary_note = clipper_db.get_note_by_id(clip_id)
    assert ordinary_note is not None
    expected_note_id = stable_note_id("web-clipper", f"1\0{clip_id}")
    request = _save_request(clip_id=clip_id, destination_mode="note")
    request.note.keywords = []
    both_read = Barrier(2)
    read_document = WebClipperService._document_for_save
    connections = []

    def read_before_either_write(service, clip_id, *, conn=None):
        document = read_document(service, clip_id, conn=conn)
        if conn is None:
            assert document is None
            connections.append(service.db.get_connection())
            both_read.wait(timeout=10)
        return document

    def save():
        db = CharactersRAGDB(clipper_db.db_path_str, client_id=clipper_db.client_id)
        try:
            return WebClipperService(db=db, user_id=1).save_clip(request)
        finally:
            db.close_connection()

    with monkeypatch.context() as patch:
        patch.setattr(WebClipperService, "_document_for_save", read_before_either_write)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(save) for _ in range(2)]
            first, second = (future.result(timeout=20) for future in futures)

    assert len(connections) == 2 and connections[0] is not connections[1]
    retry = WebClipperService(db=clipper_db, user_id=1).save_clip(request)
    for result in (first, second, retry):
        assert result.status == "saved", result.warnings
        assert result.note is not None
        assert result.note.id == expected_note_id
    assert first.note.version == second.note.version == retry.note.version

    assert clipper_db.get_note_by_id(clip_id) == ordinary_note
    assert clipper_db.get_note_clipper_document_by_note_id(clip_id) is None
    assert clipper_db.count_notes(include_deleted=True) == 2
    assert _canonical_note(clipper_db, clip_id)["id"] == expected_note_id
    assert clipper_db.get_note_clipper_document_by_note_id(expected_note_id)["clip_id"] == clip_id


@pytest.mark.parametrize("clip_id, note_id", [
    pytest.param("b1ded865-21f7-412a-a722-121636d92501", "b1ded865-21f7-412a-a722-121636d92501", id="legacy-uuid"),
    pytest.param("historical-clip", stable_note_id("web-clipper-migration", "historical-clip"), id="v56-rekeyed"),
])
def test_existing_clip_with_historical_note_id_reuses_its_association(clipper_db, clip_id, note_id):
    clipper_db.add_note(title="Previous clip title", content="Previous body", note_id=note_id)
    clipper_db.upsert_note_clipper_document(
        clip_id=clip_id,
        note_id=note_id,
        clip_type="article",
        source_url="https://example.com/story",
        source_title="Previous clip title",
        capture_metadata={"captured_at": "2026-01-01T00:00:00+00:00"},
        enrichments={},
        content_budget={},
        source_note_version=1,
    )
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(clip_id=clip_id, destination_mode="note")
    updated = service.save_clip(request)
    replay = service.save_clip(request)

    assert updated.status == replay.status == "saved"
    assert updated.note.id == replay.note.id == note_id
    assert updated.note.version == replay.note.version
    note = _canonical_note(clipper_db, clip_id)
    assert note["id"] == note_id
    assert note["title"] == "Example Story"
    assert "Alpha paragraph." in note["content"]
    assert clipper_db.count_notes(include_deleted=True) == 1
    assert clipper_db.get_note_by_id(stable_note_id("web-clipper", f"1\0{clip_id}")) is None


def test_attachment_directories_match_notes_and_isolate_clipper_slots(clipper_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.notes import _get_note_attachments_dir

    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _user: tmp_path)
    service = WebClipperService(db=clipper_db, user_id=1)
    note_uuid = "cdef0123-1234-4567-890a-123456789abc"
    assert service._get_note_attachments_dir(note_uuid) == tmp_path.resolve() / "notes_attachments" / note_uuid
    assert service._get_note_attachments_dir("a b").name == ".note-" + hashlib.sha256(b"a b").hexdigest()
    keys = set()
    for note_id in (note_uuid, note_uuid.upper(), "a b", "a_b", "a b ", "a" * 97, "a" * 96 + "b"):
        directory = service._get_note_attachments_dir(note_id)
        assert directory == _get_note_attachments_dir(1, note_id)
        assert directory.name.casefold() not in keys
        keys.add(directory.name.casefold())
        assert not service._list_attachments(note_id=note_id)
        attachment = _save_request(include_attachment=True).attachments[0]
        attachment.text_content = note_id
        record = service._persist_attachment(note_id=note_id, attachment=attachment, max_bytes=1024)
        assert (directory / record.file_name).read_text() == note_id


def test_attachment_directories_preserve_service_error_for_invalid_root(clipper_db, tmp_path, monkeypatch):
    user_root = tmp_path / "owner"
    user_root.mkdir()
    try:
        (user_root / "notes_attachments").symlink_to(tmp_path, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("filesystem symlinks are unavailable")
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _user: user_root)
    service = WebClipperService(db=clipper_db, user_id=1)
    with pytest.raises(CharactersRAGDBError, match="Invalid attachment storage path"):
        service._get_note_attachments_dir("a_b")


def test_save_clip_retry_reuses_note_workspace_and_attachment(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(include_attachment=True)

    first = service.save_clip(request)
    second = service.save_clip(request)
    status = service.get_clip_status("clip-123")

    assert first.note.id == second.note.id == stable_note_id("web-clipper", "1\0clip-123")
    assert first.workspace_placement is not None
    assert second.workspace_placement is not None
    assert first.workspace_placement.workspace_note_id == second.workspace_placement.workspace_note_id
    assert len(status.workspace_placements) == 1
    assert len(status.attachments) == 1
    assert status.attachments[0].slot == "page-screenshot"


def test_save_clip_rejects_active_html_and_svg_attachments(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(destination_mode="note", clip_id="clip-active-attachments")
    request.attachments = [
        WebClipperSaveRequest.AttachmentPayload(
            slot="html-capture",
            file_name="html-capture.html",
            media_type="text/html",
            text_content="<script>window.pwned = true</script>",
        ),
        WebClipperSaveRequest.AttachmentPayload(
            slot="svg-capture",
            file_name="svg-capture.svg",
            media_type="image/svg+xml",
            text_content="<svg><script>window.pwned = true</script></svg>",
        ),
    ]

    result = service.save_clip(request)
    status = service.get_clip_status("clip-active-attachments")

    assert result.status == "saved_with_warnings"
    assert result.attachments == []
    assert status.attachments == []
    assert len(result.warnings) == 2
    assert all("not allowed" in warning for warning in result.warnings)


def test_save_clip_rejects_oversized_merged_capture_metadata(clipper_db):
    existing_metadata = {"stored": "x" * (MAX_CAPTURE_METADATA_JSON_CHARS - len(json.dumps({"stored": ""})) - 64)}
    note_id = stable_note_id("web-clipper", "1\0clip-metadata")
    clipper_db.add_note(title="Existing Clip", content="Previous body", note_id=note_id)
    clipper_db.upsert_note_clipper_document(
        clip_id="clip-metadata",
        note_id=note_id,
        clip_type="article",
        source_url="https://example.com/story",
        source_title="Example Story",
        capture_metadata=existing_metadata,
        enrichments={},
        content_budget={},
        source_note_version=1,
    )
    service = WebClipperService(db=clipper_db, user_id=1)

    with pytest.raises(InputError, match="capture_metadata JSON"):
        service.save_clip(_save_request(clip_id="clip-metadata", destination_mode="note"))


def test_save_clip_creates_media_backed_workspace_source(clipper_db, media_db):
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)

    result = service.save_clip(_save_request(clip_id="clip-source", destination_mode="workspace"))

    assert result.status == "saved"
    assert result.workspace_placement is not None

    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    source = sources[0]
    assert source["id"] == "web-clipper:clip-source"
    assert source["title"] == "Example Story"
    assert source["source_type"] == "web_clip"
    assert source["url"] == "https://example.com/story"
    assert source["selected"] == 1
    assert source["review_state"] == "unset"

    media = media_db_api.get_media_by_id(media_db, int(source["media_id"]))
    assert media is not None
    assert media["title"] == "Example Story"
    assert media["type"] == "article"
    assert "Alpha paragraph." in media["content"]
    assert "Beta paragraph." in media["content"]


def test_save_clip_can_default_promoted_workspace_source_to_needs_review(
    clipper_db,
    media_db,
):
    service = WebClipperService(
        db=clipper_db,
        media_db=media_db,
        user_id=1,
        promote_workspace_sources=True,
    )

    service.save_clip(
        _save_request(
            clip_id="clip-source-review",
            destination_mode="workspace",
            default_review_state="needs_review",
        )
    )

    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    assert sources[0]["review_state"] == "needs_review"


def test_save_clip_notifies_workspace_source_job_enqueuer(clipper_db, media_db):
    calls: list[tuple[str, dict]] = []
    service = WebClipperService(
        db=clipper_db,
        media_db=media_db,
        user_id=1,
        promote_workspace_sources=True,
        workspace_source_job_enqueuer=lambda workspace_id, source: calls.append((workspace_id, source)),
    )

    service.save_clip(_save_request(clip_id="clip-source-job", destination_mode="workspace"))

    assert len(calls) == 1
    workspace_id, source = calls[0]
    assert workspace_id == "ws-1"
    assert source["id"] == "web-clipper:clip-source-job"
    assert source["media_id"] > 0


def test_save_clip_retry_reuses_workspace_source_and_still_attempts_job_enqueue(clipper_db, media_db):
    calls: list[tuple[str, dict]] = []
    service = WebClipperService(
        db=clipper_db,
        media_db=media_db,
        user_id=1,
        promote_workspace_sources=True,
        workspace_source_job_enqueuer=lambda workspace_id, source: calls.append((workspace_id, source)),
    )
    request = _save_request(clip_id="clip-source-retry", destination_mode="workspace")

    service.save_clip(request)
    service.save_clip(request)

    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    assert sources[0]["id"] == "web-clipper:clip-source-retry"
    assert len(calls) == 2
    assert calls[0][0] == calls[1][0] == "ws-1"
    assert calls[0][1]["id"] == calls[1][1]["id"] == "web-clipper:clip-source-retry"
    assert calls[0][1]["media_id"] == calls[1][1]["media_id"] == sources[0]["media_id"]


def test_save_clip_returns_partially_saved_when_workspace_creation_fails_after_note(
    clipper_db, monkeypatch: pytest.MonkeyPatch
):
    service = WebClipperService(db=clipper_db, user_id=1)

    def _boom(*_args, **_kwargs):
        raise CharactersRAGDBError("workspace note persistence failed")

    monkeypatch.setattr(clipper_db.workspace_store, "add_workspace_note", _boom)

    result = service.save_clip(_save_request())

    assert result.status == "partially_saved"
    assert result.note.id == stable_note_id("web-clipper", "1\0clip-123")
    assert any("workspace" in warning.lower() for warning in result.warnings)
    assert _canonical_note(clipper_db, "clip-123") is not None


def test_persist_enrichment_skips_inline_writeback_on_version_mismatch_but_stores_structured_data(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    save_result = service.save_clip(_save_request(destination_mode="note"))

    current_note = _canonical_note(clipper_db, "clip-123")
    clipper_db.update_note(
        note_id=str(current_note["id"]),
        update_data={"content": f"{current_note['content']}\n\nUser edit."},
        expected_version=int(current_note["version"]),
    )

    enrichment = service.persist_enrichment(
        "clip-123",
        WebClipperEnrichmentPayload(
            clip_id="clip-123",
            enrichment_type="ocr",
            status="complete",
            inline_summary="Captured text summary.",
            structured_payload={"raw_text": "Captured text summary."},
            source_note_version=save_result.note.version,
        ),
    )

    assert enrichment.inline_applied is False
    assert enrichment.conflict_reason == "source_note_version_mismatch"

    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-123")
    assert clip_doc is not None
    assert clip_doc["analysis_json"]["ocr"]["structured_payload"]["raw_text"] == "Captured text summary."

    note_after = _canonical_note(clipper_db, "clip-123")
    assert "Captured text summary." not in note_after["content"]
    assert note_after["content"].endswith("User edit.")


def test_persist_enrichment_stores_ocr_and_vlm_structured_payloads_when_inline_writeback_is_skipped(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    save_result = service.save_clip(_save_request(destination_mode="note", clip_id="clip-enrichment-mismatch"))

    current_note = _canonical_note(clipper_db, "clip-enrichment-mismatch")
    clipper_db.update_note(
        note_id=str(current_note["id"]),
        update_data={"content": f"{current_note['content']}\n\nUser edit remains."},
        expected_version=int(current_note["version"]),
    )

    ocr_enrichment = service.persist_enrichment(
        "clip-enrichment-mismatch",
        WebClipperEnrichmentPayload(
            clip_id="clip-enrichment-mismatch",
            enrichment_type="ocr",
            status="complete",
            inline_summary="OCR machine summary.",
            structured_payload={"raw_text": "OCR raw text"},
            source_note_version=save_result.note.version,
        ),
    )
    vlm_enrichment = service.persist_enrichment(
        "clip-enrichment-mismatch",
        WebClipperEnrichmentPayload(
            clip_id="clip-enrichment-mismatch",
            enrichment_type="vlm",
            status="complete",
            inline_summary="VLM machine summary.",
            structured_payload={"caption": "VLM caption"},
            source_note_version=save_result.note.version,
        ),
    )

    assert ocr_enrichment.inline_applied is False
    assert ocr_enrichment.conflict_reason == "source_note_version_mismatch"
    assert vlm_enrichment.inline_applied is False
    assert vlm_enrichment.conflict_reason == "source_note_version_mismatch"

    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-enrichment-mismatch")
    assert clip_doc is not None
    assert clip_doc["analysis_json"]["ocr"]["structured_payload"]["raw_text"] == "OCR raw text"
    assert clip_doc["analysis_json"]["vlm"]["structured_payload"]["caption"] == "VLM caption"

    note_after = _canonical_note(clipper_db, "clip-enrichment-mismatch")
    assert "OCR machine summary." not in note_after["content"]
    assert "VLM machine summary." not in note_after["content"]
    assert note_after["content"].endswith("User edit remains.")


def test_persist_enrichment_preserves_visible_body_without_comment(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(destination_mode="note", clip_id="clip-visible-preserve", full_extract=None)
    request.note = WebClipperSaveRequest.NotePayload(
        title="Example Story",
        comment=None,
        keywords=[],
    )
    request.content = WebClipperSaveRequest.ContentPayload(
        visible_body="para1\n\npara2",
        full_extract=None,
        selected_text=None,
    )

    save_result = service.save_clip(request)
    enrichment = service.persist_enrichment(
        "clip-visible-preserve",
        WebClipperEnrichmentPayload(
            clip_id="clip-visible-preserve",
            enrichment_type="ocr",
            status="complete",
            inline_summary="Captured text summary.",
            structured_payload={"raw_text": "Captured text summary."},
            source_note_version=save_result.note.version,
        ),
    )

    note = _canonical_note(clipper_db, "clip-visible-preserve")
    assert enrichment.inline_applied is True
    assert note is not None
    content_before_analysis = note["content"].split("## Web Clipper Analysis", maxsplit=1)[0]
    assert "para1" in content_before_analysis
    assert "para2" in content_before_analysis


def test_persist_enrichment_clamps_inline_summaries_to_per_type_and_combined_budgets(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    service.save_clip(_save_request(destination_mode="note", clip_id="clip-enrichment-budgets"))

    ocr_summary = "O" * 1800
    vlm_summary = "V" * 1400

    ocr_result = service.persist_enrichment(
        "clip-enrichment-budgets",
        WebClipperEnrichmentPayload(
            clip_id="clip-enrichment-budgets",
            enrichment_type="ocr",
            status="complete",
            inline_summary=ocr_summary,
            structured_payload={"raw_text": ocr_summary},
            source_note_version=1,
        ),
    )
    vlm_result = service.persist_enrichment(
        "clip-enrichment-budgets",
        WebClipperEnrichmentPayload(
            clip_id="clip-enrichment-budgets",
            enrichment_type="vlm",
            status="complete",
            inline_summary=vlm_summary,
            structured_payload={"caption": vlm_summary},
            source_note_version=ocr_result.source_note_version,
        ),
    )

    assert ocr_result.inline_applied is True
    assert len(ocr_result.inline_summary or "") == 1500
    assert vlm_result.inline_applied is True
    assert len(vlm_result.inline_summary or "") == 1000

    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-enrichment-budgets")
    assert clip_doc is not None
    assert len(clip_doc["analysis_json"]["ocr"]["inline_summary"]) == 1500
    assert len(clip_doc["analysis_json"]["vlm"]["inline_summary"]) == 1000

    note = _canonical_note(clipper_db, "clip-enrichment-budgets")
    assert note is not None
    machine_section = note["content"].split("## Web Clipper Analysis", maxsplit=1)[1]
    ocr_section, vlm_section = machine_section.split("### VLM", maxsplit=1)
    ocr_body = ocr_section.split("### OCR", maxsplit=1)[1]
    assert ocr_body.count("O") == 1500
    assert vlm_section.count("V") == 1000
    assert ocr_body.count("O") + vlm_section.count("V") == 2500


def test_save_clip_prefers_visible_body_over_full_extract(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(destination_mode="note", clip_id="clip-visible-vs-full")
    request.content = WebClipperSaveRequest.ContentPayload(
        visible_body="VISIBLE BODY",
        full_extract="FULL EXTRACT",
        selected_text="SELECTED TEXT",
    )

    service.save_clip(request)

    note = _canonical_note(clipper_db, "clip-visible-vs-full")
    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-visible-vs-full")
    assert note is not None
    assert clip_doc is not None
    assert note["content"].endswith("VISIBLE BODY")
    assert "FULL EXTRACT" not in note["content"]
    assert clip_doc["content_budget_json"]["visible_body"] == "VISIBLE BODY"


def test_save_clip_truncates_visible_body_to_content_budget(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    oversized_extract = "\n\n".join(["Paragraph " + ("A" * 3000) for _ in range(8)])
    request = _save_request(destination_mode="note", full_extract=oversized_extract)
    request.content = WebClipperSaveRequest.ContentPayload(
        visible_body=oversized_extract,
        full_extract=oversized_extract,
        selected_text=None,
    )

    result = service.save_clip(request)

    note = _canonical_note(clipper_db, "clip-123")
    assert note is not None
    assert result.status in {"saved", "saved_with_warnings"}
    assert "Truncated. Full extract attached." not in note["content"]
    assert "Truncated. Full extract preserved in clip metadata." in note["content"]

    clip_doc = clipper_db.get_note_clipper_document_by_clip_id("clip-123")
    assert clip_doc is not None
    assert clip_doc["content_budget_json"]["visible_body_truncated"] is True
    assert len(clip_doc["content_budget_json"]["visible_body"]) <= 12029


@pytest.mark.parametrize("length", [12_000, 12_001, 15_000, 20_000, 20_001])
def test_note_only_clip_preserves_the_body_at_each_budget_boundary(clipper_db, length, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    service = WebClipperService(db=clipper_db, user_id=1)
    body = "α" * (length - 4) + "TAIL"
    request = _save_request(destination_mode="note", full_extract=None)
    request.content = WebClipperSaveRequest.ContentPayload(visible_body=body)

    service.save_clip(request)
    note = _canonical_note(clipper_db, request.clip_id)
    status = service.get_clip_status(request.clip_id)
    budget = status.content_budget
    assert budget["visible_body_length"] == length
    assert status.attachments == []
    if length == 12_000:
        assert note["content"].endswith(body)
        assert budget["visible_body_truncated"] is False
        assert budget["full_extract_spillover"] is None
    else:
        assert budget["visible_body_truncated"] is True
        assert "TAIL" not in note["content"]
        assert note["content"].endswith("Truncated. Full extract preserved in clip metadata.")
        assert budget["full_extract_spillover"] == body
        assert budget.get("visible_body_spillover") is None


@pytest.mark.parametrize("alternate_length", [20, 20_000, 20_001])
def test_truncated_clip_retains_the_cut_source_across_replay(clipper_db, alternate_length, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    service = WebClipperService(db=clipper_db, user_id=1)
    first_paragraph = "A" * 10_000
    body = "  " + first_paragraph + "\n\n" + "B" * 5_000 + "\r\n  "
    alternate = "C" * alternate_length
    request = _save_request(destination_mode="note", include_attachment=True)
    request.content = WebClipperSaveRequest.ContentPayload(selected_text=body, full_extract=alternate)

    first = service.save_clip(request)
    second = service.save_clip(request)
    assert first.note.id == second.note.id
    note = _canonical_note(clipper_db, request.clip_id)
    status = service.get_clip_status(request.clip_id)
    assert note["content"].endswith(first_paragraph + "\nTruncated. Full visible body preserved in clip metadata.")
    assert status.content_budget["visible_body_spillover"] == body
    assert status.content_budget["full_extract_spillover"] == (alternate if alternate_length > 20_000 else None)
    assert [attachment.slot for attachment in status.attachments] == ["page-screenshot"]


def test_save_clip_records_pending_enhancement_requests_and_status(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)
    request = _save_request(destination_mode="note")
    request.enhancements = WebClipperSaveRequest.EnhancementOptions(run_ocr=True, run_vlm=True)

    result = service.save_clip(request)
    status = service.get_clip_status("clip-123")

    assert result.status == "saved"
    assert status.status == "saved"
    assert status.analysis["ocr"]["status"] == "pending"
    assert status.analysis["vlm"]["status"] == "pending"


def test_save_clip_attachment_io_failure_becomes_saved_with_warnings(clipper_db, monkeypatch: pytest.MonkeyPatch):
    service = WebClipperService(db=clipper_db, user_id=1)

    def _boom(*_args, **_kwargs):
        raise CharactersRAGDBError("disk full")

    monkeypatch.setattr(WebClipperService, "_persist_attachment", _boom)

    result = service.save_clip(_save_request(destination_mode="note", include_attachment=True))
    status = service.get_clip_status("clip-123")

    assert result.status == "saved_with_warnings"
    assert status.status == "saved_with_warnings"
    assert any("attachment" in warning.lower() for warning in result.warnings)


def test_save_clip_resyncs_existing_workspace_note_and_keywords(clipper_db):
    service = WebClipperService(db=clipper_db, user_id=1)

    first_request = _save_request(destination_mode="both", clip_id="clip-workspace-sync", full_extract=None)
    first_request.note = WebClipperSaveRequest.NotePayload(
        title="Title One",
        comment="First comment.",
        keywords=["one"],
    )
    first_request.content = WebClipperSaveRequest.ContentPayload(
        visible_body="body one",
        full_extract=None,
        selected_text=None,
    )
    service.save_clip(first_request)

    second_request = _save_request(destination_mode="both", clip_id="clip-workspace-sync", full_extract=None)
    second_request.note = WebClipperSaveRequest.NotePayload(
        title="Title Two",
        comment="Second comment.",
        keywords=["two"],
    )
    second_request.content = WebClipperSaveRequest.ContentPayload(
        visible_body="body two",
        full_extract=None,
        selected_text=None,
    )
    result = service.save_clip(second_request)

    placement = clipper_db.workspace_store.list_note_clipper_workspace_placements("clip-workspace-sync")[0]
    workspace_note = clipper_db.execute_query(
        "SELECT title, content, keywords_json FROM workspace_notes WHERE workspace_id = ? AND id = ? AND deleted = 0",
        ("ws-1", int(placement["workspace_note_id"])),
    ).fetchone()
    note = _canonical_note(clipper_db, "clip-workspace-sync")
    keywords = [row["keyword"] for row in clipper_db.get_keywords_for_note(str(note["id"]))]

    assert result.workspace_placement is not None
    assert note is not None
    assert workspace_note is not None
    assert note["title"] == "Title Two"
    assert "body two" in note["content"]
    assert keywords == ["two"]
    assert workspace_note["title"] == "Title Two"
    assert "body two" in workspace_note["content"]
    assert json.loads(workspace_note["keywords_json"]) == ["two"]


def test_save_clip_returns_failed_when_canonical_note_cannot_be_created(clipper_db, monkeypatch: pytest.MonkeyPatch):
    service = WebClipperService(db=clipper_db, user_id=1)

    def _boom(*_args, **_kwargs):
        raise CharactersRAGDBError("write failed")

    monkeypatch.setattr(clipper_db, "add_note", _boom)

    result = service.save_clip(_save_request(destination_mode="note"))

    assert result.status == "failed"
    assert result.note is None
    assert clipper_db.get_note_clipper_document_by_clip_id("clip-123") is None


def test_save_clip_rejects_oversized_attachment_payloads_as_warnings(clipper_db, tmp_path, monkeypatch):
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _user: tmp_path)
    service = WebClipperService(db=clipper_db, user_id=1)
    monkeypatch.setitem(config.settings, "NOTES_ATTACHMENT_MAX_BYTES", 16)

    def unexpected_decode(*args, **kwargs):
        pytest.fail("over-limit attachment reached the Base64 decoder")

    monkeypatch.setattr(base64, "b64decode", unexpected_decode)

    request = _save_request(destination_mode="note", clip_id="clip-oversized")
    request.attachments = [
        WebClipperSaveRequest.AttachmentPayload(
            slot="page-screenshot",
            file_name="page-screenshot.txt",
            media_type="text/plain",
            content_base64=base64.b64encode(b"x" * 17).decode("ascii"),
        )
    ]

    result = service.save_clip(request)
    status = service.get_clip_status("clip-oversized")

    assert result.status == "saved_with_warnings"
    assert status.status == "saved_with_warnings"
    assert status.attachments == []
    assert not (tmp_path / "notes_attachments").exists()


@given(content=st.one_of(st.binary(max_size=40), st.text(max_size=40)), limit=st.integers(1, 40))
def test_clip_attachment_limit_counts_bytes(content: bytes | str, limit: int):
    if isinstance(content, bytes):
        attachment = WebClipperSaveRequest.AttachmentPayload(
            slot="binary", media_type="image/png", content_base64=base64.b64encode(content).decode("ascii"),
        )
        expected = content
    else:
        attachment = WebClipperSaveRequest.AttachmentPayload(slot="text", media_type="text/plain", text_content=content)
        expected = content.encode("utf-8")
    if len(expected) <= limit:
        assert _attachment_bytes(attachment, limit) == expected
    else:
        with pytest.raises(InputError, match="exceeds maximum size"):
            _attachment_bytes(attachment, limit)


@pytest.mark.parametrize("setting", [None, "invalid", "0", "-1"])
def test_missing_or_invalid_attachment_limit_uses_25_mib(monkeypatch: pytest.MonkeyPatch, setting):
    monkeypatch.setitem(config.settings, "NOTES_ATTACHMENT_MAX_BYTES", setting)
    assert note_attachment_max_bytes() == 25 * 1024 * 1024


def _capture_request(*, text: str = "  accepted café article  ", clip_id: str = "11111111-1111-4111-8111-111111111111"):
    payload = _save_request(clip_id=clip_id, destination_mode="workspace", full_extract=text).model_dump()
    payload["capture_metadata"] = {
        "web_capture_v1": {
            "mode": "server_article",
            "requested_url": "https://example.com/story",
            "captured_at": "2026-10-07T18:00:00Z",
            "content_sha256": hashlib.sha256(text.strip().encode("utf-8")).hexdigest(),
            "refresh_of": None,
        }
    }
    return payload


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mode", "browser_article"),
        ("requested_url", "file:///etc/passwd"),
        ("requested_url", "https://user:secret@example.com/story"),
        ("requested_url", "https://@example.com/story"),
        ("requested_url", "https://localhost/story"),
        ("requested_url", "http://127.0.0.1/story"),
        ("requested_url", "http://[::1]/story"),
        ("requested_url", "https://example.com/" + "x" * 4096),
        ("requested_url", "https://example.com:invalid/story"),
        ("captured_at", "2026-10-07T18:00:00"),
        ("captured_at", "2026-10-07T18:00:00+01:00"),
        ("captured_at", "not-a-time"),
        ("captured_at", 1791396000),
        ("content_sha256", "A" * 64),
        ("content_sha256", "0" * 63),
        ("refresh_of", "previous-clip"),
        ("raw_headers", {"Authorization": "secret"}),
    ],
)
def test_capture_descriptor_rejects_invalid_reserved_field(field, value):
    payload = _capture_request()
    payload["capture_metadata"]["web_capture_v1"][field] = value
    if field == "requested_url":
        payload["source_url"] = value
    with pytest.raises(ValueError):
        WebClipperSaveRequest.model_validate(payload)


@pytest.mark.parametrize("descriptor", [None, [], "capture", {}])
def test_capture_descriptor_requires_complete_object(descriptor):
    payload = _capture_request()
    payload["capture_metadata"]["web_capture_v1"] = descriptor
    with pytest.raises(ValueError):
        WebClipperSaveRequest.model_validate(payload)


@pytest.mark.parametrize("text", [None, "   ", "different text"])
def test_capture_digest_rejected_before_note_save(clipper_db, media_db, text):
    payload = _capture_request()
    payload["content"]["full_extract"] = text
    request = WebClipperSaveRequest.model_validate(payload)
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    with pytest.raises(InputError, match="full_extract|SHA-256"):
        service.save_clip(request)
    assert clipper_db.get_note_clipper_document_by_clip_id(request.clip_id) is None
    assert clipper_db.get_note_by_id(stable_note_id("web-clipper", f"1\0{request.clip_id}")) is None
    assert clipper_db.workspace_store.list_workspace_sources("ws-1") == []


def test_capture_full_text_retry_and_refresh_preserve_exact_versions(clipper_db, media_db):
    text = "  " + ("café paragraph.\n\n" * 1800) + "  "
    payload = _capture_request(text=text)
    request = WebClipperSaveRequest.model_validate(payload)
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    first = service.save_clip(request)
    retry = service.save_clip(request)
    assert first.note.id == retry.note.id
    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    media_id = int(sources[0]["media_id"])
    versions = media_db_api.list_document_versions(media_db, media_id, include_content=True)
    assert len(versions) == 1
    assert versions[0]["content"] == text.strip()
    descriptor = json.loads(versions[0]["safe_metadata"])["capture_metadata"]["web_capture_v1"]
    assert descriptor == payload["capture_metadata"]["web_capture_v1"]
    assert len(_canonical_note(clipper_db, request.clip_id)["content"]) < len(text.strip())
    refresh_payload = _capture_request(text="new article", clip_id="22222222-2222-4222-8222-222222222222")
    refresh_payload["capture_metadata"]["web_capture_v1"]["refresh_of"] = request.clip_id
    refresh = service.save_clip(WebClipperSaveRequest.model_validate(refresh_payload))
    assert refresh.note.id != first.note.id
    assert len(clipper_db.workspace_store.list_workspace_sources("ws-1")) == 2
    assert (
        media_db_api.get_document_version(media_db, media_id, versions[0]["version_number"])["content"] == text.strip()
    )


def test_capture_identical_refresh_keeps_distinct_media_and_prior_snapshots(clipper_db, media_db):
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    requests = []
    snapshots = {}
    note_ids = set()
    for index, text in enumerate(["accepted café article", "accepted café article", "changed café article"], 1):
        payload = _capture_request(text=text, clip_id=f"{index:08d}-1111-4111-8111-111111111111")
        payload["capture_metadata"]["web_capture_v1"]["refresh_of"] = requests[-1].clip_id if requests else None
        payload["capture_metadata"]["web_capture_v1"]["captured_at"] = f"2026-10-07T18:00:0{index}Z"
        request = WebClipperSaveRequest.model_validate(payload)
        result = service.save_clip(request)
        assert result.status == "saved"
        note_ids.add(result.note.id)
        source = next(
            row for row in clipper_db.workspace_store.list_workspace_sources("ws-1") if row["id"] == f"web-clipper:{request.clip_id}"
        )
        media_id = int(source["media_id"])
        assert media_id not in snapshots
        media = media_db_api.get_media_by_id(media_db, media_id)
        assert media["uuid"] not in {snapshot[1]["uuid"] for snapshot in snapshots.values()}
        for old_media_id, (old_source, old_media, old_version, old_chunk) in snapshots.items():
            assert old_source in clipper_db.workspace_store.list_workspace_sources("ws-1")
            assert media_db_api.get_media_by_id(media_db, old_media_id) == old_media
            assert media_db_api.get_document_version(media_db, old_media_id, 1) == old_version
            assert media_db_api.get_unvectorized_chunks_in_range(media_db, old_media_id, 0, 0) == old_chunk
        requests.append(request)
        retry = service.save_clip(request)
        assert retry.status == "saved"
        assert retry.note.id == result.note.id
        version = media_db_api.get_document_version(media_db, media_id, 1)
        assert version["content"] == text
        assert (
            json.loads(version["safe_metadata"])["capture_metadata"]["web_capture_v1"]
            == payload["capture_metadata"]["web_capture_v1"]
        )
        assert len(media_db_api.list_document_versions(media_db, media_id)) == 1
        snapshots[media_id] = (
            source,
            media_db_api.get_media_by_id(media_db, media_id),
            version,
            media_db_api.get_unvectorized_chunks_in_range(media_db, media_id, 0, 0),
        )
    assert len(note_ids) == 3
    for request, (media_id, snapshot) in zip(requests, snapshots.items(), strict=True):
        retry = service.save_clip(request)
        assert retry.note.id in note_ids
        source, _media, version, chunk = snapshot
        assert source in clipper_db.workspace_store.list_workspace_sources("ws-1")
        current = media_db_api.get_document_version(media_db, media_id, 1)
        assert (current["uuid"], current["content"], current["safe_metadata"]) == (
            version["uuid"],
            version["content"],
            version["safe_metadata"],
        )
        current_chunk = media_db_api.get_unvectorized_chunks_in_range(media_db, media_id, 0, 0)
        assert [{k: v for k, v in row.items() if k != "uuid"} for row in current_chunk] == [
            {k: v for k, v in row.items() if k != "uuid"} for row in chunk
        ]
        for other_media_id, other_snapshot in snapshots.items():
            if other_media_id != media_id:
                assert media_db_api.get_document_version(media_db, other_media_id, 1) == other_snapshot[2]
                assert (
                    media_db_api.get_unvectorized_chunks_in_range(media_db, other_media_id, 0, 0) == other_snapshot[3]
                )
        snapshots[media_id] = (source, _media, current, current_chunk)
    assert len(clipper_db.workspace_store.list_workspace_sources("ws-1")) == 3


def test_capture_descriptor_url_must_match_source_without_rewriting():
    payload = _capture_request()
    payload["source_url"] = "https://example.com/other"
    with pytest.raises(ValueError, match="requested_url"):
        WebClipperSaveRequest.model_validate(payload)


def test_capture_descriptor_preserves_exact_url_timestamp_and_parent():
    payload = _capture_request()
    url = "https://EXAMPLE.com:443/story?x=%2F"
    payload["source_url"] = url
    descriptor = payload["capture_metadata"]["web_capture_v1"]
    descriptor["requested_url"] = url
    descriptor["captured_at"] = "2026-10-07T18:00:00.123+00:00"
    descriptor["refresh_of"] = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    request = WebClipperSaveRequest.model_validate(payload)
    assert request.capture_metadata["web_capture_v1"] == descriptor


def test_capture_partial_promotion_retries_same_note_and_source(clipper_db, media_db):
    request = WebClipperSaveRequest.model_validate(_capture_request())
    service = WebClipperService(db=clipper_db, user_id=1, promote_workspace_sources=True)
    partial = service.save_clip(request)
    assert partial.note is not None
    assert any("promotion" in warning for warning in partial.warnings)
    assert clipper_db.workspace_store.list_workspace_sources("ws-1") == []
    service.media_db = media_db
    recovered = service.save_clip(request)
    assert recovered.status == "saved"
    assert recovered.note.id == partial.note.id
    assert len(clipper_db.workspace_store.list_workspace_sources("ws-1")) == 1


def test_capture_removed_workspace_retains_note_without_source(clipper_db, media_db):
    request = WebClipperSaveRequest.model_validate(_capture_request())
    clipper_db.workspace_store.delete_workspace("ws-1", clipper_db.workspace_store.get_workspace("ws-1")["version"])
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    result = service.save_clip(request)
    assert result.status == "partially_saved"
    assert _canonical_note(clipper_db, request.clip_id) is not None
    assert clipper_db.workspace_store.list_workspace_sources("ws-1") == []


@pytest.mark.parametrize("stage", ["add_workspace_note", "add_workspace_source"])
def test_capture_backend_workspace_failure_keeps_note_and_recovers_exact_retry(
    clipper_db, media_db, monkeypatch, stage
):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    request = WebClipperSaveRequest.model_validate(_capture_request())
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    original = WebClipperSaveRequest.model_validate(_capture_request(clip_id="33333333-3333-4333-8333-333333333333"))
    assert service.save_clip(original).status == "saved"
    original_source = clipper_db.workspace_store.list_workspace_sources("ws-1")[0]
    original_media_id = int(original_source["media_id"])
    original_version = media_db_api.get_document_version(media_db, original_media_id, 1)
    original_chunk = media_db_api.get_unvectorized_chunk_by_index(media_db, original_media_id, 0)

    def fail(*_args, **_kwargs):
        raise DatabaseError("workspace database temporarily unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(clipper_db.workspace_store, stage, fail)
        partial = service.save_clip(request)
    assert partial.note is not None
    assert partial.status in {"partially_saved", "saved_with_warnings"}
    assert partial.warnings
    assert _canonical_note(clipper_db, request.clip_id)["id"] == partial.note.id
    assert clipper_db.workspace_store.list_workspace_sources("ws-1") == [original_source]
    recovered = service.save_clip(request)
    assert recovered.status == "saved"
    assert recovered.note.id == partial.note.id
    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 2
    recovered_source = next(row for row in sources if row["id"] == f"web-clipper:{request.clip_id}")
    assert recovered_source["media_id"] != original_media_id
    assert media_db_api.get_document_version(media_db, original_media_id, 1) == original_version
    assert media_db_api.get_unvectorized_chunk_by_index(media_db, original_media_id, 0) == original_chunk


def test_ordinary_clips_keep_same_content_deduplication(clipper_db, media_db):
    service = WebClipperService(db=clipper_db, media_db=media_db, user_id=1, promote_workspace_sources=True)
    first = service.save_clip(_save_request(clip_id="ordinary-first"))
    second = service.save_clip(_save_request(clip_id="ordinary-second"))
    assert first.status == second.status == "saved"
    sources = clipper_db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 2
    assert sources[0]["media_id"] == sources[1]["media_id"]
