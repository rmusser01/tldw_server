"""Exercise VisualDocuments mutations through the persisted Media DB sync log."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing import visual_ingestion

pytestmark = pytest.mark.integration
CLIENT = "visual-sync-tests"


@pytest.fixture
def media(tmp_path: Path) -> tuple[str, int]:
    """Create a file-backed media source shared by the writer and reader."""
    path = str(tmp_path / "media.db")
    with managed_media_database(CLIENT, db_path=path) as db:
        media_id, _, _ = db.add_media_with_keywords(
            title="Illustrated document", media_type="document", content="Text", keywords=[]
        )
    assert isinstance(media_id, int)
    return path, media_id


@pytest.fixture
def sync_warnings() -> Iterator[list[str]]:
    """Capture only visual sync warnings while leaving the real logger in place."""
    warnings: list[str] = []
    sink = logger.add(
        warnings.append,
        level="WARNING",
        filter=lambda record: "VisualDocuments sync event" in record["message"],
    )
    try:
        yield warnings
    finally:
        logger.remove(sink)


def _events(path: str) -> list[tuple[str, str, int, dict[str, Any]]]:
    """Read decoded changes in the order a Sync client sees after reopening."""
    with managed_media_database(CLIENT, db_path=path, initialize=False) as db:
        events = [entry for entry in db.get_sync_log_entries() if entry["entity"] == "VisualDocuments"]
    assert all(entry["client_id"] == CLIENT for entry in events)
    return [(e["entity_uuid"], e["operation"], e["version"], e["payload"]) for e in events]


@pytest.mark.parametrize("hard", [False, True], ids=["soft", "hard"])
def test_visual_create_and_delete_emit_one_structured_event_each(
    media: tuple[str, int], hard: bool, sync_warnings: list[str]
) -> None:
    path, media_id = media
    caption = 'Figure 1: "Δ"'
    ocr = "Column A\nColumn B"
    with managed_media_database(CLIENT, db_path=path, initialize=False) as db:
        document_id = db.insert_visual_document(media_id, caption=caption, ocr_text=ocr, page_number=1)
        db.soft_delete_visual_documents_for_media(media_id, hard_delete=hard)
        if not hard:
            db.soft_delete_visual_documents_for_media(media_id)

    created = (document_id, "create", 1, {"media_id": media_id, "caption": caption, "ocr_text": ocr})
    deleted = (
        (f"media:{media_id}", "delete", 1, {"media_id": media_id, "mode": "hard"})
        if hard
        else (document_id, "delete", 2, {"media_id": media_id})
    )
    assert _events(path) == [created, deleted]
    assert sync_warnings == []


def test_rescanning_pdf_logs_only_changes_with_stable_identity(
    media: tuple[str, int], monkeypatch: pytest.MonkeyPatch, sync_warnings: list[str]
) -> None:
    path, media_id = media
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    visual_ingestion._visual_rag_settings.cache_clear()
    scan = [{"page": 1, "detections": [{"label": "table", "score": 0.9}]}]
    try:
        for pages in (scan, scan, [], scan):
            visual_ingestion.persist_visual_documents_from_analysis(
                db_path=path,
                client_id=CLIENT,
                media_id=media_id,
                analysis_details={"vlm": {"complete": True, "by_page": pages}},
            )
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()
    with managed_media_database(CLIENT, db_path=path, initialize=False) as db:
        (row,) = db.list_visual_documents_for_media(media_id)
    document_id = row["uuid"]
    assert _events(path) == [
        (document_id, "create", 1, {"media_id": media_id, "caption": "Detected table", "ocr_text": ""}),
        (document_id, "delete", 2, {"media_id": media_id, "deleted": True}),
        (document_id, "update", 3, {"media_id": media_id, "deleted": False}),
    ]
    assert sync_warnings == []


def test_logging_outage_keeps_visual_mutations(
    media: tuple[str, int], monkeypatch: pytest.MonkeyPatch, sync_warnings: list[str]
) -> None:
    path, media_id = media
    with managed_media_database(CLIENT, db_path=path, initialize=False) as db:
        monkeypatch.setattr(db, "_log_sync_event", Mock(side_effect=RuntimeError("sync write unavailable")))
        document_id = db.insert_visual_document(media_id, caption="Figure")
        db.soft_delete_visual_documents_for_media(media_id)
        (row,) = db.list_visual_documents_for_media(media_id, include_deleted=True)
        assert row["uuid"] == document_id and row["deleted"] and row["version"] == 2
        db.soft_delete_visual_documents_for_media(media_id, hard_delete=True)
    with managed_media_database(CLIENT, db_path=path, initialize=False) as db:
        assert db.list_visual_documents_for_media(media_id, include_deleted=True) == []
    assert _events(path) == []
    assert len(sync_warnings) == 3
    assert all("sync write unavailable" in warning for warning in sync_warnings)
