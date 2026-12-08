from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Ingestion_Media_Processing import visual_ingestion


@pytest.mark.unit
def test_persist_visual_documents_from_analysis(tmp_path, monkeypatch):
    db_path = Path(tmp_path) / "media.db"
    db = MediaDatabase(db_path=str(db_path), client_id="tests-visual")
    media_id, _, _ = db.add_media_with_keywords(
        title="Visual Source",
        media_type="document",
        content="base content",
        keywords=[],
    )
    db.close_connection()

    monkeypatch.setenv("VISUAL_RAG_ENABLE", "1")
    monkeypatch.setenv("VISUAL_RAG_MAX_IMAGES_PER_MEDIA", "1")
    visual_ingestion._visual_rag_settings.cache_clear()
    events = []

    @contextlib.contextmanager
    def _fake_managed_media_database(client_id, **kwargs):
        events.append(("open", client_id, kwargs))
        helper_db = MediaDatabase(db_path=str(db_path), client_id=client_id)
        try:
            yield helper_db
        finally:
            helper_db.close_connection()

    monkeypatch.setattr(
        visual_ingestion,
        "MediaDatabase",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("visual_ingestion should not construct MediaDatabase directly")
        ),
        raising=False,
    )
    monkeypatch.setattr(
        visual_ingestion,
        "managed_media_database",
        _fake_managed_media_database,
        raising=False,
    )

    analysis_details = {
        "vlm": {
            "by_page": [
                {
                    "page": 1,
                    "detections": [
                        {"label": "table", "score": 0.9, "bbox": [0.0, 0.0, 1.0, 1.0]}
                    ],
                }
            ]
        }
    }

    created = visual_ingestion.persist_visual_documents_from_analysis(
        db_path=str(db_path),
        client_id="tests-visual",
        media_id=int(media_id),
        analysis_details=analysis_details,
    )

    assert created == 1
    assert events == [
        (
            "open",
            "tests-visual",
            {
                "db_path": str(db_path),
                "initialize": False,
            },
        )
    ]

    db_verify = MediaDatabase(db_path=str(db_path), client_id="tests-visual")
    docs = db_verify.list_visual_documents_for_media(media_id)
    db_verify.close_connection()

    assert len(docs) == 1
    assert docs[0]["caption"].lower().startswith("detected")


@pytest.fixture
def visual_media(tmp_path, monkeypatch):
    db_path = tmp_path / "visual.sqlite"
    db = MediaDatabase(db_path=str(db_path), client_id="7")
    media_id, _, _ = db.add_media_with_keywords(title="Scan", media_type="pdf", content="Offline report", keywords=[])
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    monkeypatch.setenv("VISUAL_RAG_MAX_IMAGES_PER_MEDIA", "2")
    visual_ingestion._visual_rag_settings.cache_clear()

    def persist(*labels):
        return visual_ingestion.persist_visual_documents_from_analysis(
            db_path=str(db_path),
            client_id="7",
            media_id=media_id,
            analysis_details={
                "vlm": {
                    "by_page": [
                        {
                            "page": 1,
                            "detections": [{"label": label, "score": 0.7, "bbox": [1, 2, 3, 4]} for label in labels],
                        }
                    ]
                }
            },
        )

    try:
        yield db, media_id, persist
    finally:
        db.close_connection()
        visual_ingestion._visual_rag_settings.cache_clear()


def test_regeneration_preserves_manual_records_and_stable_generated_rows(visual_media):
    from concurrent.futures import ThreadPoolExecutor

    db, media_id, persist = visual_media
    manual = db.insert_visual_document(
        media_id,
        caption="Detected chart",
        page_number=1,
        extra_metadata='{"label":"chart","score":0.7,"bbox":[1,2,3,4],"page":1}',
    )
    assert persist("figure", "table", "chart") == 1
    original = db.list_visual_documents_for_media(media_id)
    assert len(original) == 2
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda _: persist("figure"), range(2))) == [0, 0]
    assert db.list_visual_documents_for_media(media_id, include_deleted=True) == original

    assert persist("table") == 1
    rows = db.list_visual_documents_for_media(media_id)
    assert [(r["uuid"], r["caption"]) for r in rows if r["uuid"] == manual] == [(manual, "Detected chart")]
    assert [r["caption"] for r in rows if r["uuid"] != manual] == ["Detected table"]
    assert persist() == 0
    assert [r["uuid"] for r in db.list_visual_documents_for_media(media_id)] == [manual]


def test_failed_visual_replacement_rolls_back_old_and_new_rows(visual_media):
    db, media_id, persist = visual_media
    persist("original")
    old_rows = db.list_visual_documents_for_media(media_id, include_deleted=True)
    with db.transaction() as conn:
        conn.execute(
            """CREATE TRIGGER reject_visual BEFORE INSERT ON VisualDocuments WHEN NEW.caption = 'Detected broken'
               BEGIN SELECT RAISE(ABORT, 'test visual write failure'); END"""
        )
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    with pytest.raises(DatabaseError):
        persist("new", "broken")
    assert db.list_visual_documents_for_media(media_id, include_deleted=True) == old_rows


def test_disabled_visual_rag_preserves_saved_rows(visual_media, monkeypatch):
    db, media_id, persist = visual_media
    persist("original")
    old_rows = db.list_visual_documents_for_media(media_id, include_deleted=True)
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "false")
    visual_ingestion._visual_rag_settings.cache_clear()
    assert persist("changed") == 0
    assert db.list_visual_documents_for_media(media_id, include_deleted=True) == old_rows


@pytest.mark.postgres
def test_postgres_pdf_detections_reuse_identity_after_removal(pg_database_config, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=str(tmp_path / "visual-pg"), client_id="7", backend=backend)
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    visual_ingestion._visual_rag_settings.cache_clear()
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="Table scan", media_type="pdf", content="Table text.", keywords=[]
        )
        args = {"db": db, "db_path": str(db.db_path_str), "client_id": "7", "media_id": media_id}

        def persist(detections):
            return visual_ingestion.persist_visual_documents_from_analysis(
                **args, analysis_details={"vlm": {"by_page": [{"page": 1, "detections": detections}]}}
            )

        table = [{"label": "table", "score": 0.9, "bbox": [1, 2, 3, 4]}]
        assert persist(table) == 1
        initial = db.list_visual_documents_for_media(media_id)[0]
        assert persist([]) == 0 and db.list_visual_documents_for_media(media_id) == []
        assert persist(table) == 0
        restored = db.list_visual_documents_for_media(media_id)[0]
        assert (restored["uuid"], restored["version"]) == (initial["uuid"], 3)
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["audio", "video"])
async def test_av_persistence_ignores_pdf_detections(kind, tmp_path, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
    from tldw_Server_API.app.core.Ingestion_Media_Processing.media_request_models import AddMediaForm

    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    visual_ingestion._visual_rag_settings.cache_clear()
    path = tmp_path / "av.sqlite3"
    result = {
        "status": "Success",
        "transcript": "Offline AV transcript.",
        "metadata": {"title": "Talk"},
        "analysis_details": {"vlm": {"by_page": [{"page": 1, "detections": [{"label": "table"}]}]}},
    }
    try:
        await persistence.persist_primary_av_item(
            process_result=result,
            media_type=kind,
            form_data=AddMediaForm(media_type=kind, perform_chunking=False),
            original_input_ref=f"talk.{kind}",
            chunk_options=None,
            path_kind="upload",
            db_path=str(path),
            client_id="7",
            loop=asyncio.get_running_loop(),
            claims_context=None,
        )
        assert result["db_id"], result
        with visual_ingestion.managed_media_database("7", db_path=str(path), initialize=False) as db:
            assert db.list_visual_documents_for_media(result["db_id"]) == []
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()


def test_identical_regions_with_unknown_geometry_survive_replay(visual_media):
    db, media_id, persist = visual_media
    assert persist("table", "table") == 2
    original = db.list_visual_documents_for_media(media_id)
    assert len({row["uuid"] for row in original}) == 2
    assert persist("table", "table") == 0
    assert db.list_visual_documents_for_media(media_id, include_deleted=True) == original


@pytest.mark.unit
def test_visual_document_reconcile_writes_sync_log_events(visual_media):
    import json

    db, media_id, persist = visual_media
    assert persist("table") == 1
    entity_uuid = db.list_visual_documents_for_media(media_id)[0]["uuid"]

    assert persist() == 0
    assert db.list_visual_documents_for_media(media_id) == []

    assert persist("table") == 0
    restored = db.list_visual_documents_for_media(media_id)
    assert [(row["uuid"], row["version"]) for row in restored] == [(entity_uuid, 3)]

    with db.transaction() as conn:
        events = conn.execute(
            "SELECT entity_uuid, operation, version, payload FROM sync_log "
            "WHERE entity = 'VisualDocuments' ORDER BY change_id"
        ).fetchall()

    assert [(event["entity_uuid"], event["operation"], event["version"]) for event in events] == [
        (entity_uuid, "create", 1),
        (entity_uuid, "delete", 2),
        (entity_uuid, "update", 3),
    ]
    assert json.loads(events[0]["payload"]) == {
        "media_id": media_id,
        "caption": "Detected table",
        "ocr_text": "",
    }
    assert json.loads(events[1]["payload"]) == {"media_id": media_id, "deleted": True}
    assert json.loads(events[2]["payload"]) == {"media_id": media_id, "deleted": False}
