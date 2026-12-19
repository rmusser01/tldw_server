"""Compare accepted email child writes through both ingestion paths."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import fetch_keywords_for_media, get_document_version
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_BODY = "First stored sentence. Second stored sentence."


async def _ingest(path: Path, *, archive: bool, body: str = _BODY, overwrite: bool = False) -> dict[str, Any]:
    """Save the same child with its own attachment inside a loose or archived message."""
    source = "batch.zip" if archive else "batch.eml"
    child = {
        "status": "Success",
        "content": body,
        "keywords": ["Child"],
        "metadata": {
            "title": "Child title",
            "author": "Ada",
            "filename": "child.eml",
            "email": {"subject": "Child subject", "message_id": "<child@example.test>"},
        },
        "children": [
            {
                "status": "Success",
                "content": "Nested content.",
                "metadata": {"title": "Nested", "filename": "nested.txt"},
            }
        ],
    }
    result = {
        "status": "Success",
        "content": "" if archive else "Parent body.",
        "metadata": {"parser_used": "fixture-parser"},
        "children": [child],
    }
    with scoped_context(user_id=42):
        await persistence.persist_doc_item_and_children(
            final_result=result,
            form_data=SimpleNamespace(
                accept_archives=archive,
                ingest_attachments=True,
                keywords=["Common"],
                custom_prompt="Review",
                overwrite_existing=overwrite,
            ),
            media_type="email",
            item_input_ref=source,
            processing_filename=source,
            chunk_options={"method": "sentences", "max_size": 1, "overlap": 0},
            path_kind="upload",
            db_path=str(path),
            client_id="owner-42",
            email_tenant_id="42",
            loop=asyncio.get_running_loop(),
            claims_context=None,
        )
    return result


def _saved(path: Path, result: dict[str, Any], *, archive: bool) -> tuple[Any, ...]:
    """Assert path-dependent provenance separately from the common payload."""
    child, nested = result["child_db_results"]
    media_id = child["db_id"]
    source = "batch.zip::archive::child.eml" if archive else "batch.eml::child::child.eml"
    db = MediaDatabase(db_path=str(path), client_id="owner-42")
    try:
        media = db.get_media_by_id(media_id)
        assert media["url"].startswith("email://identity/")
        assert media["uuid"] == child["media_uuid"]
        version = get_document_version(db, media_id)
        metadata = json.loads(version["safe_metadata"])
        assert metadata.pop("source_key") == source
        assert metadata.pop("parent_media_uuid", None) == (None if archive else result["media_uuid"])
        nested_version = get_document_version(db, nested["db_id"])
        assert json.loads(nested_version["safe_metadata"])["parent_media_uuid"] == media["uuid"]
        assert json.loads(nested_version["safe_metadata"])["source_key"] == f"{source}::child::nested.txt"
        keywords = set(fetch_keywords_for_media(db, media_id))
        if archive:
            keywords.remove("email_archive:batch")
        assert keywords == {"Common", "Child"}
        chunks = db.get_unvectorized_chunks_in_range(media_id, 0, 10)
        assert " ".join(row["chunk_text"] for row in chunks) == media["content"]
        messages, _ = db.search_email_messages(tenant_id="42")
        message_id = next(row["email_message_id"] for row in messages if row["media_id"] == media_id)
        native = db.get_email_message_detail(tenant_id="42", email_message_id=message_id)
        assert native["source"]["source_key"] == source
        assert native["source"]["provider"] == "upload"
        graph = (native["subject"], native["body_text"], native["message_id"])
        assert graph == ("Child subject", media["content"], "<child@example.test>")
        return (
            tuple(media[k] for k in ("title", "author", "type", "content", "transcription_model")),
            version["prompt"],
            metadata,
            [tuple(row[k] for k in ("chunk_text", "start_char", "end_char", "chunk_type")) for row in chunks],
            graph,
        )
    finally:
        db.close_connection()


async def test_loose_and_archive_children_share_saved_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(persistence, "_is_email_native_persist_enabled", lambda: True)
    snapshots = []
    for archive in (False, True):
        path = tmp_path / ("archive.db" if archive else "loose.db")
        result = await _ingest(path, archive=archive)
        saved = _saved(path, result, archive=archive)
        assert saved[0] == ("Child title", "Ada", "email", _BODY, "fixture-parser")
        assert saved[1] == "Review"
        snapshots.append(saved)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
async def test_graph_uses_accepted_child_bytes_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive: bool, overwrite: bool
) -> None:
    monkeypatch.setattr(persistence, "_is_email_native_persist_enabled", lambda: True)
    path = tmp_path / "retry.db"
    initial = await _ingest(path, archive=archive)
    changed = "Replacement content."
    retried = await _ingest(path, archive=archive, body=changed, overwrite=overwrite)
    assert initial["child_db_results"][0]["db_id"] == retried["child_db_results"][0]["db_id"]
    saved = _saved(path, retried, archive=archive)
    assert saved[0][3] == (changed if overwrite else _BODY)


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_native_failure_and_disabled_graph_keep_links_and_distinct_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive: bool, enabled: bool
) -> None:
    metrics = []
    transactions = []
    graph = MediaDatabase.upsert_email_message_graph

    def fail_first_child(db: MediaDatabase, **kwargs: Any) -> dict[str, Any]:
        key = kwargs["source_key"]
        if key.endswith(".eml") and "::" in key:
            raise ValueError("Synthetic native graph failure")
        if key.endswith("nested.txt"):
            transactions.append(db._get_txn_conn() is not None)
        return graph(db, **kwargs)

    monkeypatch.setattr(persistence, "_is_email_native_persist_enabled", lambda: enabled)
    monkeypatch.setattr(MediaDatabase, "upsert_email_message_graph", fail_first_child)
    monkeypatch.setattr(
        persistence,
        "_emit_email_native_persist_metric",
        lambda **event: metrics.append((event["path_kind"], event["outcome"])),
    )
    path = tmp_path / "fault.db"
    result = await _ingest(path, archive=archive)
    assert [row["title"] for row in result["child_db_results"]] == ["Child title", "Nested"]
    assert metrics[-2:] == [
        ("archive_child" if archive else "attachment_child", "error" if enabled else "skipped_flag"),
        ("attachment_child", "success" if enabled else "skipped_flag"),
    ]
    assert transactions == ([archive] if enabled else [])
