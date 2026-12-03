"""Real XML, native SQLite and controlled interruptions at yielded import events."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from xml.etree import ElementTree as ET  # nosec B405 -- builds fictional XML, never parses external data.

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_repository, managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki


def _dump(path, pages):
    """Write the same compact export format accepted by the upload endpoints."""
    root = ET.Element("mediawiki", xmlns="http://www.mediawiki.org/xml/export-0.10/")
    site = ET.SubElement(root, "siteinfo")
    for key, value in {
        "sitename": "Harbor",
        "dbname": "harbor",
        "base": "https://example.invalid/wiki/Harbor",
        "generator": "MediaWiki 1.42",
        "case": "first-letter",
    }.items():
        ET.SubElement(site, key).text = value
    for page_id, title, revisions in pages:
        page = ET.SubElement(root, "page")
        for key, value in (("title", title), ("ns", "0"), ("id", str(page_id))):
            ET.SubElement(page, key).text = value
        for revision_id in revisions:
            revision = ET.SubElement(page, "revision")
            for key, value in (
                ("id", str(revision_id)),
                ("timestamp", "2025-01-02T01:02:03Z"),
                ("model", "wikitext"),
                ("format", "text/x-wiki"),
                ("text", f"{title} recorded fictional entry {revision_id}."),
            ):
                ET.SubElement(revision, key).text = value
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


@pytest.fixture
def writer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with managed_media_database(client_id="71", db_path=str(tmp_path / "owner.db")) as db:
        yield get_media_repository(db)


def _import(path, writer, **options):
    return Media_Wiki.import_mediawiki_dump(
        file_path=str(path),
        wiki_name="Harbor",
        allowed_dir=path.parent,
        media_writer=writer,
        store_to_vector_db=options.pop("store_to_vector_db", False),
        checkpoint_identity_scope=options.pop("checkpoint_identity_scope", "owner-71"),
        **options,
    )


def _processed(events):
    return [event["data"]["revision_id"] for event in events if event["type"] == "item_result"]


def _first_result(stream):
    assert next(stream)["type"] == "progress_total"  # nosec B101
    event = next(stream)
    assert event["type"] == "item_result", event  # nosec B101
    assert event["data"]["status"] == "Success", event  # nosec B101
    return event["data"]["revision_id"]


def test_resume_replays_only_the_unfinished_revisions_and_preserves_native_media(tmp_path, writer):
    dump = _dump(tmp_path / "first.xml", [(70, "Harbor", [701, 702]), (5, "Marsh", [51])])
    with closing(_import(dump, writer)) as interrupted:
        assert _first_result(interrupted) == 701  # nosec B101
    # The mounted endpoint stages each upload under a fresh temporary path.
    renamed = tmp_path / "another-upload.xml"
    renamed.write_bytes(dump.read_bytes())
    resumed = list(_import(renamed, writer))
    assert _processed(resumed) == [702, 51]  # nosec B101
    assert [event["page_id"] for event in resumed if event["type"] == "progress_item"] == [70]  # nosec B101
    assert resumed[-1]["type"] == "summary"  # nosec B101
    with closing(sqlite3.connect(tmp_path / "owner.db")) as connection:
        rows = connection.execute("SELECT id, title, content, version FROM Media ORDER BY id").fetchall()
        sync_events = connection.execute("SELECT COUNT(*) FROM sync_log").fetchone()
        assert [row[1] for row in rows] == ["Harbor", "Marsh"]  # nosec B101
        assert _processed(list(_import(dump, writer))) == [701, 702, 51]  # nosec B101
        assert connection.execute("SELECT id, title, content, version FROM Media ORDER BY id").fetchall() == rows  # nosec B101
        assert connection.execute("SELECT COUNT(*) FROM sync_log").fetchone() == sync_events  # nosec B101
    assert not list((tmp_path / "checkpoints").glob("*.json"))  # nosec B101


@pytest.mark.parametrize("failed_store", ["media", "vector"])
def test_item_failure_keeps_only_the_contiguous_prefix_and_reports_partial(tmp_path, writer, monkeypatch, failed_store):
    dump = _dump(tmp_path / "fixture.xml", [(1, "Dock", [11]), (2, "Marsh", [21]), (3, "Grove", [31])])
    fail_once = True

    def vector_store(**kwargs):
        return (False, "temporarily unavailable") if fail_once and kwargs["title"] == "Marsh" else (True, "stored")

    class Writer:
        def add_media_with_keywords(self, **kwargs):
            if fail_once and failed_store == "media" and kwargs["title"] == "Marsh":
                return None, "temporarily unavailable"
            return writer.add_media_with_keywords(**kwargs)

    monkeypatch.setattr(Media_Wiki, "_store_mediawiki_chunks_in_vector_db", vector_store)
    options = {"store_to_vector_db": failed_store == "vector"}
    failed = list(_import(dump, Writer(), **options))
    statuses = [event["data"]["status"] for event in failed if event["type"] == "item_result"]
    assert statuses == ["Success", "Error" if failed_store == "media" else "Warning", "Success"]  # nosec B101
    assert failed[-1]["type"] == "summary"  # nosec B101
    assert failed[-1].get("status") == "partial", failed[-1]  # nosec B101
    assert failed[-1]["failed_revisions"] == 1  # nosec B101
    assert "successfully" not in failed[-1]["message"].lower()  # nosec B101
    assert list((tmp_path / "checkpoints").glob("*.json"))  # nosec B101
    fail_once = False
    retried = list(_import(dump, Writer(), **options))
    assert _processed(retried) == [21, 31]  # nosec B101
    assert all(event["data"]["status"] == "Success" for event in retried if event["type"] == "item_result")  # nosec B101
    assert not list((tmp_path / "checkpoints").glob("*.json"))  # nosec B101


@pytest.mark.parametrize("change", ["dump", "owner", "namespaces", "redirects", "vectors"])
def test_overlapping_imports_remove_only_their_own_checkpoint(tmp_path, writer, monkeypatch, change):
    dump = _dump(tmp_path / "a.xml", [(1, "Dock", [11]), (2, "Marsh", [21])])
    other = _dump(tmp_path / "b.xml", [(1, "Grove", [31])]) if change == "dump" else dump
    options = {
        "owner": {"checkpoint_identity_scope": "owner-72"},
        "namespaces": {"namespaces": [0]},
        "redirects": {"skip_redirects": True},
        "vectors": {"store_to_vector_db": True},
    }
    monkeypatch.setattr(Media_Wiki, "_store_mediawiki_chunks_in_vector_db", lambda **kwargs: (True, "stored"))
    with closing(_import(dump, writer)) as first:
        assert _first_result(first) == 11  # nosec B101
        second = list(_import(other, writer, **options.get(change, {})))
        assert _processed(second) == ([31] if change == "dump" else [11, 21])  # nosec B101
        assert len(list((tmp_path / "checkpoints").glob("*.json"))) == 1  # nosec B101
    assert _processed(list(_import(dump, writer))) == [21]  # nosec B101


def test_simultaneous_identical_import_leaves_the_active_cursor_owned(tmp_path, writer):
    dump = _dump(tmp_path / "a.xml", [(1, "Dock", [11]), (2, "Grove", [21])])
    with closing(_import(dump, writer, namespaces=[1, 0, 0])) as active:
        assert _first_result(active) == 11  # nosec B101
        with ThreadPoolExecutor(max_workers=1) as executor:
            contender = executor.submit(list, _import(dump, writer, namespaces=[0, 1])).result(timeout=5)
        assert contender[-1]["type"] == "error", contender[-1]  # nosec B101
        assert "in progress" in contender[-1]["message"].lower()  # nosec B101
        assert _processed(contender) == []  # nosec B101
    assert _processed(list(_import(dump, writer, namespaces=[0, 1]))) == [21]  # nosec B101


@pytest.mark.parametrize("old_scope", [None, "owner-71"])
def test_unverifiable_legacy_page_cursor_is_left_intact_and_replayed(tmp_path, writer, old_scope):
    dump = _dump(tmp_path / "a.xml", [(1, "Dock", [11, 12])])
    historic = Media_Wiki.get_safe_checkpoint_path("Harbor", identity_scope=old_scope)
    historic.write_text(json.dumps({"last_processed_id": 1}))
    assert _processed(list(_import(dump, writer))) == [11, 12]  # nosec B101
    assert json.loads(historic.read_text()) == {"last_processed_id": 1}  # nosec B101


@pytest.mark.parametrize("blocked_directory", [False, True])
def test_ephemeral_import_never_needs_checkpoint_storage(tmp_path, monkeypatch, blocked_directory):
    monkeypatch.chdir(tmp_path)
    dump = _dump(tmp_path / "a.xml", [(1, "Dock", [11])])
    checkpoints = Path("checkpoints")
    if blocked_directory:
        checkpoints.write_text("unavailable")
    events = list(_import(dump, None, store_to_db=False))
    assert _processed(events) == [11]  # nosec B101
    assert events[-1]["type"] == "summary"  # nosec B101
    assert not checkpoints.is_dir()  # nosec B101


def test_mounted_retry_uses_the_same_cursor_for_a_restaged_upload(tmp_path, writer, monkeypatch):
    from tldw_Server_API.tests.test_mediawiki_ephemeral_smoke import _build_mediawiki_client

    dump = _dump(tmp_path / "fixture.xml", [(7, "Dock", [71, 72]), (4, "Marsh", [41])])
    fail_vector = True

    def store_vectors(**kwargs):
        return (False, "unavailable") if fail_vector and kwargs["revision_id"] == 72 else (True, "stored")

    monkeypatch.setattr(Media_Wiki, "_store_mediawiki_chunks_in_vector_db", store_vectors)
    with _build_mediawiki_client(monkeypatch, tmp_path, user_id=71, media_db=writer.session) as client:

        def upload(filename):
            response = client.post(
                "/api/v1/media/mediawiki/ingest-dump",
                files={"dump_file": (filename, dump.read_bytes(), "text/xml")},
                data={"wiki_name": "Harbor"},
            )
            assert response.status_code == 200  # nosec B101
            return [json.loads(line) for line in response.text.splitlines()]

        failed = upload("first.xml")
        assert failed[-1].get("status") == "partial", failed[-1]  # nosec B101
        fail_vector = False
        assert _processed(upload("restaged.xml")) == [72, 41]  # nosec B101


def test_zero_prefix_failure_can_retry_and_anonymous_writers_do_not_share_it(tmp_path, writer):
    dump = _dump(tmp_path / "first.xml", [(7, "Grove", [71])])

    class FailingWriter:
        def add_media_with_keywords(self, **kwargs):
            return None, "unavailable"

    failed = list(_import(dump, FailingWriter()))
    assert failed[-1].get("status") == "failed"  # nosec B101
    (saved,) = (tmp_path / "checkpoints").glob("*.json")
    assert json.loads(saved.read_text()) == {"completed_revisions": 0}  # nosec B101
    anonymous = list(_import(dump, FailingWriter(), checkpoint_identity_scope=None))
    assert anonymous[-1].get("status") == "failed"  # nosec B101
    assert list((tmp_path / "checkpoints").glob("*.json")) == [saved]  # nosec B101
    assert _processed(list(_import(dump, writer))) == [71]  # nosec B101
    assert not saved.exists()  # nosec B101


@pytest.mark.parametrize("vector_owner", [None, "shared-vector"])
def test_reusing_two_native_writers_without_an_explicit_owner_is_independent(tmp_path, writer, vector_owner):
    dump = _dump(tmp_path / "first.xml", [(7, "Grove", [71]), (8, "Dock", [81])])
    options = {"checkpoint_identity_scope": None, "vector_user_id": vector_owner}
    with managed_media_database(client_id="72", db_path=str(tmp_path / "other.db")) as other_db:
        with closing(_import(dump, writer, **options)) as first:
            assert _first_result(first) == 71  # nosec B101
            other = list(_import(dump, get_media_repository(other_db), **options))
            assert _processed(other) == [71, 81]  # nosec B101
    assert _processed(list(_import(dump, writer, **options))) == [81]  # nosec B101


def test_changed_revision_still_indexes_new_text_and_ordinary_writes_keep_their_contract(tmp_path, writer, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id

    seen = []

    def store_vectors(**kwargs):
        seen.append((kwargs["revision_id"], kwargs["chunks"][0]["text"]))
        return True, "stored"

    monkeypatch.setattr(Media_Wiki, "_store_mediawiki_chunks_in_vector_db", store_vectors)
    dump = _dump(tmp_path / "first.xml", [(7, "Grove", [71])])
    indexed = list(_import(dump, writer, store_to_vector_db=True))
    first = next(e["data"] for e in indexed if e["type"] == "item_result")
    media_id = first["media_id"]
    initial = get_media_by_id(writer.session, media_id)
    changed = _dump(tmp_path / "second.xml", [(7, "Grove", [72])])
    assert _processed(list(_import(changed, writer, store_to_vector_db=True))) == [72]  # nosec B101
    assert seen == [(71, "Grove recorded fictional entry 71."), (72, "Grove recorded fictional entry 72.")]  # nosec B101
    assert get_media_by_id(writer.session, media_id)["content"] == initial["content"]  # nosec B101
    # The ordinary repository API still touches duplicates and honors a requested overwrite.
    values = {"url": initial["url"], "title": "Grove", "media_type": "mediawiki_page", "content": initial["content"]}
    writer.add_media_with_keywords(**values)
    assert get_media_by_id(writer.session, media_id)["version"] == initial["version"] + 1  # nosec B101
    writer.add_media_with_keywords(**dict(values, content="New primary text"), overwrite=True, touch_existing=False)
    assert get_media_by_id(writer.session, media_id)["content"] == "New primary text"  # nosec B101


@pytest.mark.postgres
def test_native_postgres_replays_revisions_without_synthetic_owner_edits(tmp_path, monkeypatch, pg_restricted_backend):
    from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    monkeypatch.chdir(tmp_path)
    dump = _dump(tmp_path / "first.xml", [(7, "Grove", [71, 72]), (3, "Dock", [31])])
    with scoped_context(user_id=71, is_admin=False):
        with managed_media_database(client_id="71", db_path=":memory:", backend=pg_restricted_backend) as db:
            repository = get_media_repository(db)
            with closing(_import(dump, repository)) as active:
                assert _first_result(active) == 71  # nosec B101
            recovered = list(_import(dump, repository))
            assert _processed(recovered) == [72, 31]  # nosec B101
            ids = [e["data"]["media_id"] for e in recovered if e["type"] == "item_result"]
            before = [get_media_by_id(db, media_id) for media_id in ids]
            assert _processed(list(_import(dump, repository))) == [71, 72, 31]  # nosec B101
            assert [get_media_by_id(db, media_id) for media_id in ids] == before  # nosec B101


@pytest.mark.parametrize("change", ["provider_model", "chunk_size", "collection", "endpoint", "vector_owner"])
def test_resume_identity_differentiates_effective_vector_settings(tmp_path, writer, monkeypatch, change):
    options = {"store_to_vector_db": True}
    config = {
        "embeddings": {"provider": "local_api", "model": "fixture", "local_url": "http://fixture.invalid/one"},
        "chunking": {"default_size": 1000},
        "chromadb": {"collection_prefix": "first_"},
    }
    monkeypatch.setattr(Media_Wiki, "get_mediawiki_import_config", lambda: config)
    monkeypatch.setattr(Media_Wiki, "_store_mediawiki_chunks_in_vector_db", lambda **kwargs: (True, "stored"))
    dump = _dump(tmp_path / "a.xml", [(1, "Dock", [11]), (2, "Grove", [21])])
    with closing(_import(dump, writer, **options)) as first:
        assert _first_result(first) == 11  # nosec B101
    if change == "provider_model":
        options["api_name_vector_db"] = "huggingface:another-model"
    elif change == "chunk_size":
        options["chunk_options_override"] = {"max_size": 200}
    elif change == "collection":
        config["chromadb"]["collection_prefix"] = "second_"
    elif change == "endpoint":
        config["embeddings"]["local_url"] = "http://fixture.invalid/two"
    else:
        options["vector_user_id"] = "alternate-owner"
    assert _processed(list(_import(dump, writer, **options))) == [11, 21]  # nosec B101
