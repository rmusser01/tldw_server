"""Native transaction and identifier behavior of the public Media version routes."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event
from time import monotonic, sleep
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing, versions
from tldw_Server_API.app.api.v1.schemas.sync_server_models import SyncLogEntry
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    DocumentVersionsRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.External_Sources import connectors_service, reference_manager_import
from tldw_Server_API.app.core.External_Sources.reference_manager_types import NormalizedReferenceItem

pytestmark = pytest.mark.integration

ORDINARY = {"content": "Second text", "prompt": "Second prompt", "analysis_content": "Second analysis"}
ALIASES = {
    "DOI": " 10.1000/Example ",
    "PMID": "PMID 00123",
    "PMCID": "pmc456",
    "arXiv": " 2301.01234v2 ",
    "paperId": " paper-9 ",
    "custom": {"names": ["Zoë", "杭"]},
}


def _client(db):
    app = FastAPI()
    app.include_router(versions.router, prefix="/api/v1/media")
    app.include_router(listing.router, prefix="/api/v1/media")

    async def database():
        with scoped_context(user_id=401, is_admin=False):
            yield db

    app.dependency_overrides[versions.get_media_db_for_user] = database
    app.dependency_overrides[listing.try_get_media_db_for_user] = database
    app.dependency_overrides[versions.get_request_user] = lambda: User(id=401, username="media-owner", is_active=True)
    return TestClient(app)


@pytest.fixture(params=["sqlite", "postgres"])
def version_store(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    path = str(tmp_path / "media.db")
    with scoped_context(user_id=401, is_admin=False):
        db = MediaDatabase(db_path=path, client_id="401", backend=backend)
        try:
            media_id, _, _ = MediaRepository(db).add_text_media(
                title="Versions",
                media_type="document",
                content="First text",
                prompt="First prompt",
                analysis_content="First analysis",
                safe_metadata=json.dumps({"historical": {"source": "archive"}}),
                owner_user_id=401,
            )
            other = MediaDatabase(db_path=path, client_id="401", backend=backend, existing_only=True)
            try:
                with _client(db) as client, _client(other) as concurrent:
                    yield db, other, client, concurrent, media_id, f"/api/v1/media/{media_id}"
            finally:
                other.close_connection()
        finally:
            db.close_connection()


def _index(db, media_id):
    return [
        dict(row)
        for row in db.execute_query(
            """SELECT dv.version_number, dv.safe_metadata, dv.deleted, i.doi, i.pmid, i.pmcid, i.arxiv_id, i.s2_paper_id
           FROM DocumentVersions dv LEFT JOIN DocumentVersionIdentifiers i ON i.dv_id=dv.id
           WHERE dv.media_id=? ORDER BY dv.version_number""",
            (media_id,),
        ).fetchall()
    ]


@pytest.mark.parametrize("source", ["matching", "stale", "invalid"])
def test_analysis_save_retains_only_exact_pdf_page_locations(version_store, source):
    from tldw_Server_API.app.api.v1.utils.media_analysis import media_source_sha256
    from tldw_Server_API.app.core.Media.navigation import get_media_page_map
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    db, _, client, _, media_id, url = version_store
    text = "First text"
    metadata = {
        "page_map_content_hash": media_source_sha256("other text" if source == "stale" else text),
        "page_map": [
            {"page_number": 1, "start_char": 0, "end_char": 6, "printed_page_label": "9"},
            {"page_number": 2, "start_char": 5 if source == "invalid" else 6, "end_char": 10,
             "printed_page_label": "10"},
        ],
    }
    patch = client.patch(url + "/metadata", json={"safe_metadata": metadata})
    assert patch.status_code == 200, patch.text
    for _ in range(2):
        response = client.post(url + "/versions", json={
            "source_sha256": media_source_sha256(text), "prompt": "Summarize", "analysis_content": "Brief",
        })
        assert response.status_code == 201, response.text
        pages = get_media_page_map({"id": media_id}, text, db)
        if source != "matching":
            assert not pages
            continue
        assert pages == metadata["page_map"]
        chapter = {"id": "chapter", "source": "generated_toc", "target_type": "page", "target_start": 10}
        assert resolve_navigation_span(chapter, [chapter], pages, len(text), content=text) == (6, 10)


def test_only_responses_with_the_text_carry_the_page_map(version_store):
    from tldw_Server_API.app.api.v1.utils.media_analysis import media_source_sha256

    db, _, client, _, media_id, url = version_store
    text = "First text"
    page_map = {
        "page_map_content_hash": media_source_sha256(text),
        "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(text)}],
        "page_map_source_hash": "a" * 64,
    }
    assert client.patch(url + "/metadata", json={"safe_metadata": {**ALIASES, **page_map}}).status_code == 200

    lists = [
        client.get(url + "/versions", params={"include_content": False}).json(),
        client.get("/api/v1/media/metadata-search", params={"q": "2301.01234"}).json()["results"],
        client.get("/api/v1/media/by-identifier", params={"pmcid": "PMC456"}).json()["results"],
    ]
    for rows in lists:
        assert [row["safe_metadata"]["pmcid"] for row in rows] == ["456"]
        assert not page_map.keys() & rows[0]["safe_metadata"].keys()
    version = lists[0][0]["version_number"]
    for row in (
        client.get(url + "/versions", params={"include_content": True}).json()[0],
        client.get(url + f"/versions/{version}", params={"include_content": True}).json(),
    ):
        assert {key: row["safe_metadata"][key] for key in page_map} == page_map


def test_a_text_knows_whether_another_one_was_saved_since(version_store):
    db, _, client, _, media_id, url = version_store
    versions_repo = DocumentVersionsRepository.from_legacy_db(db)

    def other_text_since(text):
        return versions_repo.has_other_text_since(media_id, text)

    versions_repo.create(media_id, "First text", analysis_content="Another analysis")
    assert not other_text_since("First text")
    versions_repo.create(media_id, "50% of the text, 'quoted'")
    assert other_text_since("First text")
    assert not other_text_since("50% of the text, 'quoted'")
    assert "success" in db.rollback_to_version(media_id, 1)
    assert client.delete(url + "/versions/1").status_code == 204
    assert client.delete(url + "/versions/3").status_code == 204
    assert other_text_since("First text")


def test_version_routes_use_the_same_identifiers_and_keep_historical_metadata(version_store):
    db, _, client, _, media_id, url = version_store
    assert client.post(url + "/versions", json={**ORDINARY, "safe_metadata": ALIASES}).status_code == 201  # nosec B101
    assert client.post(url + "/versions/advanced", json={"safe_metadata": ALIASES, "merge": False}).status_code == 200  # nosec B101
    assert (
        client.patch(
            url + "/metadata", json={"safe_metadata": ALIASES, "new_version": True, "merge": False}
        ).status_code
        == 200
    )  # nosec B101
    rows = _index(db, media_id)
    for row in rows[1:]:
        assert tuple(row[k] for k in ("doi", "pmid", "pmcid", "arxiv_id", "s2_paper_id")) == (
            "10.1000/Example",
            "00123",
            "456",
            "2301.01234v2",
            "paper-9",
        )  # nosec B101
        stored = client.get(url + f"/versions/{row['version_number']}").json()["safe_metadata"]
        assert stored["custom"] == ALIASES["custom"] and stored["PMCID"] == "pmc456"  # nosec B101
        assert stored["pmcid"] == "456"  # nosec B101
    assert len(rows) == 4 and json.loads(rows[0]["safe_metadata"]) == {"historical": {"source": "archive"}}  # nosec B101
    matches = client.get("/api/v1/media/by-identifier", params={"pmcid": "PMC456", "group_by_media": False})
    assert matches.status_code == 200, matches.text  # nosec B101
    assert {row["version_number"] for row in matches.json()["results"]} == {2, 3, 4}  # nosec B101


@pytest.mark.parametrize("invalid", [{"DOI": "invalid-doi"}, {"PMCID": "PMCwrong"}])
def test_invalid_identifiers_leave_versions_and_index_unchanged(version_store, invalid, monkeypatch):
    db, _, client, _, media_id, url = version_store
    before = _index(db, media_id)
    write_transaction = Mock(wraps=db.transaction)
    monkeypatch.setattr(db, "transaction", write_transaction)
    for method, path, payload in (
        ("POST", "/versions", {**ORDINARY, "safe_metadata": invalid}),
        ("POST", "/versions/advanced", {"safe_metadata": invalid}),
        ("PATCH", "/metadata", {"safe_metadata": invalid}),
        ("PUT", "/versions/1/metadata", {"safe_metadata": invalid}),
    ):
        response = client.request(method, url + path, json=payload)
        assert response.status_code == 400, response.text  # nosec B101
        write_transaction.assert_not_called()
        assert _index(db, media_id) == before  # nosec B101


@contextmanager
def _pending_write(db, monkeypatch, action, *args, **kwargs):
    """Pause the request at its first writer transaction while another connection commits."""
    started, finish = Event(), Event()
    original = db.transaction

    @contextmanager
    def pause_once():
        if not started.is_set():
            started.set()
            if not finish.wait(15):
                raise TimeoutError("first writer was not released")
        with original() as conn:
            yield conn

    with monkeypatch.context() as local, ThreadPoolExecutor(1) as worker:
        local.setattr(db, "transaction", pause_once)
        future = worker.submit(action, *args, **kwargs)
        try:
            assert started.wait(15), "request never reached its writer transaction"  # nosec B101
            yield future
        finally:
            finish.set()


@pytest.mark.parametrize(
    "method,path", [("PATCH", "/metadata"), ("PUT", "/versions/1/metadata"), ("POST", "/versions/advanced")]
)
def test_concurrent_metadata_merges_preserve_both_native_changes(version_store, monkeypatch, method, path):
    db, other, client, concurrent, media_id, url = version_store
    with _pending_write(
        db,
        monkeypatch,
        client.request,
        method,
        url + path,
        json={"safe_metadata": {"PMCID": "PMC20"}, "new_version": False},
    ) as pending:
        changed = concurrent.patch(url + "/metadata", json={"safe_metadata": {"PMID": "PMID 31", "independent": [7]}})
        assert changed.status_code == 200, changed.text  # nosec B101
    assert pending.result().status_code == 200, pending.result().text  # nosec B101
    (row,) = _index(other, media_id)
    assert (row["pmid"], row["pmcid"]) == ("31", "20")  # nosec B101
    metadata = json.loads(row["safe_metadata"])
    assert metadata["independent"] == [7] and metadata["historical"] == {"source": "archive"}  # nosec B101


@pytest.mark.parametrize(
    "method,path,new_version,target",
    [
        ("PATCH", "/metadata", False, 2),
        ("PATCH", "/metadata", True, 3),
        ("POST", "/versions/advanced", True, 3),
        ("PUT", "/versions/1/metadata", False, 1),
    ],
)
def test_pending_version_edits_resolve_the_intended_head_after_rollover(
    version_store, monkeypatch, method, path, new_version, target
):
    db, _, client, concurrent, media_id, url = version_store
    with _pending_write(
        db,
        monkeypatch,
        client.request,
        method,
        url + path,
        json={"safe_metadata": {"edited": True}, "new_version": new_version},
    ) as pending:
        changed = concurrent.post(
            url + "/versions", json={**ORDINARY, "safe_metadata": {"head": "second", "pmid": "42"}}
        )
        assert changed.status_code == 201, changed.text  # nosec B101
    assert pending.result().status_code == 200, pending.result().text  # nosec B101
    rows = _index(db, media_id)
    assert [r["version_number"] for r in rows if json.loads(r["safe_metadata"]).get("edited")] == [target]  # nosec B101
    edited = client.get(url + f"/versions/{target}").json()
    if target > 1:
        assert (edited["content"], edited["prompt"], edited["analysis_content"]) == tuple(ORDINARY.values())  # nosec B101
        assert edited["safe_metadata"]["head"] == "second" and rows[target - 1]["pmid"] == "42"  # nosec B101
    else:
        assert edited["safe_metadata"]["historical"] == {"source": "archive"}  # nosec B101


@pytest.mark.parametrize("remove", ["version", "trash", "parent"])
def test_a_deleted_version_or_inactive_parent_cannot_acknowledge_metadata(version_store, monkeypatch, remove):
    db, other, client, concurrent, media_id, url = version_store
    assert concurrent.post(url + "/versions", json={**ORDINARY, "safe_metadata": {"pmcid": "90"}}).status_code == 201  # nosec B101
    before = _index(db, media_id)[1]
    with _pending_write(
        db, monkeypatch, client.request, "PUT", url + "/versions/2/metadata", json={"safe_metadata": {"pmcid": "99"}}
    ) as pending:
        if remove == "version":
            assert concurrent.delete(url + "/versions/2").status_code == 204  # nosec B101
        elif remove == "trash":
            assert other.mark_as_trash(media_id)  # nosec B101
        else:
            with scoped_context(user_id=401, is_admin=True):
                assert other.soft_delete_media(media_id, cascade=False)  # nosec B101
    assert pending.result().status_code in (404, 409)  # nosec B101
    with scoped_context(user_id=401, is_admin=True):  # only an administrator still sees versions of deleted media
        after = _index(db, media_id)[1]
    assert (after["safe_metadata"], after["pmcid"]) == (before["safe_metadata"], before["pmcid"])  # nosec B101


@pytest.mark.parametrize("rollover", [False, True])
def test_patching_latest_waits_for_an_uncommitted_version_write(version_store, monkeypatch, rollover):
    db, other, _, concurrent, media_id, url = version_store
    entered, identified = Event(), Event()
    postgres = db.backend_type.value == "postgresql"
    pids = []
    original = other.transaction

    @contextmanager
    def observe_transaction():
        entered.set()
        with original() as conn:
            if postgres and not identified.is_set():
                pids.append(other.execute_query("SELECT pg_backend_pid() AS pid", connection=conn).fetchone()["pid"])
                identified.set()
            yield conn

    monkeypatch.setattr(other, "transaction", observe_transaction)
    with ThreadPoolExecutor(1) as worker:
        with db.transaction() as first:
            if rollover:
                db.create_document_version(media_id=media_id, **ORDINARY, safe_metadata='{"pmid":"71"}')
            else:
                asyncio.run(
                    versions.patch_metadata(
                        media_id=media_id, body=versions.MetadataPatchRequest(safe_metadata={"PMID": "PMID 71"}), db=db
                    )
                )
            pending = worker.submit(concurrent.patch, url + "/metadata", json={"safe_metadata": {"pmcid": "88"}})
            assert entered.wait(10)  # nosec B101
            if postgres:
                assert identified.wait(10)  # nosec B101
                timeout = monotonic() + 10
                while not pending.done():
                    blockers = db.execute_query(
                        "SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS waiting", (pids[0],), connection=first
                    ).fetchone()
                    if blockers["waiting"]:
                        break
                    assert monotonic() < timeout  # nosec B101
                    sleep(0.01)
        assert pending.result().status_code == 200  # nosec B101
    rows = _index(db, media_id)
    expected = [(None, None), ("71", "88")] if rollover else [("71", "88")]
    assert [(row["pmid"], row["pmcid"]) for row in rows] == expected  # nosec B101


@pytest.mark.parametrize("operation", ["create", "delete", "delete_other"])
def test_competing_version_mutations_preserve_active_history(version_store, monkeypatch, operation):
    db, other, client, concurrent, media_id, url = version_store
    deleting = operation != "create"
    delete_url = url
    if deleting:
        assert client.post(url + "/versions", json=ORDINARY).status_code == 201  # nosec B101
        first_uuid = DocumentVersionsRepository(db).get(media_id, 1)["uuid"]
    if operation == "delete_other":
        sibling_id, _, _ = MediaRepository(db).add_text_media(
            title="Other document", media_type="document", content="Other first text", owner_user_id=401,
        )
        delete_url = f"/api/v1/media/{sibling_id}"
        assert client.post(delete_url + "/versions", json=ORDINARY).status_code == 201  # nosec B101

    entered = Event()
    identified = Event()
    postgres = db.backend_type.value == "postgresql"
    pids: list[int] = []
    original = other.transaction

    @contextmanager
    def observe_transaction(*, immediate=True):
        if immediate:
            entered.set()
        with original(immediate=immediate) as conn:
            if immediate and postgres and not identified.is_set():
                pids.append(conn.info.backend_pid)
                identified.set()
            yield conn

    monkeypatch.setattr(other, "transaction", observe_transaction)
    waited = False
    with ThreadPoolExecutor(1) as worker:
        with db.transaction() as first:
            if deleting:
                assert db.soft_delete_document_version(first_uuid)  # nosec B101
                pending = worker.submit(concurrent.delete, delete_url + "/versions/2")
            else:
                assert db.create_document_version(media_id, **ORDINARY)["version_number"] == 2  # nosec B101
                pending = worker.submit(
                    concurrent.post, url + "/versions", json={**ORDINARY, "content": "Third text"}
                )
            assert entered.wait(10), pending.result().text if pending.done() else "Write did not start"  # nosec B101
            if postgres:
                assert identified.wait(10)  # nosec B101
                deadline = monotonic() + 10
                # Let the second transaction finish or wait on the uncommitted
                # first mutation. Separate snapshots expose competing counts.
                while not pending.done():
                    blockers = db.execute_query(
                        "SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS waiting",
                        (pids[0],),
                        connection=first,
                    ).fetchone()
                    if blockers["waiting"]:
                        waited = True
                        break
                    assert monotonic() < deadline  # nosec B101
                    sleep(0.01)
        response = pending.result(timeout=10)

    rows = _index(db, media_id)
    if deleting:
        assert [(row["version_number"], row["deleted"]) for row in rows] == [(1, 1), (2, 0)]  # nosec B101
        if operation == "delete":
            assert response.status_code == 400, response.text  # nosec B101
            assert response.json()["detail"] == "Cannot delete the only active version of the document."  # nosec B101
        else:
            assert response.status_code == 204, response.text  # nosec B101
            assert [row["deleted"] for row in _index(db, sibling_id)] == [0, 1]  # nosec B101
    else:
        assert response.status_code == 201, response.text  # nosec B101
        assert [row["version_number"] for row in rows] == [1, 2, 3]  # nosec B101
    if postgres:
        assert waited == (operation != "delete_other")  # nosec B101


def test_identifier_write_failure_rolls_back_all_version_routes(version_store):
    db, _, client, _, media_id, url = version_store
    assert client.patch(url + "/metadata", json={"safe_metadata": {"pmcid": "69"}}).status_code == 200  # nosec B101
    db.execute_query(
        "CREATE UNIQUE INDEX test_distinct_version_identifier ON DocumentVersionIdentifiers(pmcid)", commit=True
    )
    assert client.post(url + "/versions", json=ORDINARY).status_code == 201  # nosec B101
    before = _index(db, media_id)
    for method, path, data in (
        ("POST", "/versions", ORDINARY),
        ("POST", "/versions/advanced", {}),
        ("PATCH", "/metadata", {}),
    ):
        response = client.request(method, url + path, json={**data, "safe_metadata": {"pmcid": "69"}})
        assert response.status_code >= 400  # nosec B101
        assert _index(db, media_id) == before  # nosec B101


@pytest.mark.parametrize("operation", ["create", "update", "reference"])
def test_caught_identifier_failure_only_rolls_back_the_version_operation(version_store, operation):
    db, reader, client, _, media_id, url = version_store
    assert client.patch(url + "/metadata", json={"safe_metadata": {"pmcid": "69"}}).status_code == 200  # nosec B101
    assert client.post(url + "/versions", json=ORDINARY).status_code == 201  # nosec B101
    db.execute_query("CREATE UNIQUE INDEX distinct_test_pmcid ON DocumentVersionIdentifiers(pmcid)", commit=True)
    db.execute_query("CREATE TABLE version_transaction_markers (id INTEGER PRIMARY KEY)", commit=True)
    before = _index(reader, media_id)
    revision = DocumentVersionsRepository(reader).get(media_id)["version"]
    with db.transaction() as conn:
        db.execute_query("INSERT INTO version_transaction_markers VALUES (1)", connection=conn)
        with pytest.raises(DatabaseError):
            if operation == "create":
                db.create_document_version(media_id, **ORDINARY, safe_metadata='{"pmcid":"69"}')
            elif operation == "update":
                DocumentVersionsRepository(db).update_metadata(media_id, {"pmcid": "69"})
            else:
                reference_manager_import._merge_missing_reference_metadata(
                    db, media_id=media_id, incoming_safe_metadata={"pmcid": "69"}
                )
        db.execute_query("INSERT INTO version_transaction_markers VALUES (2)", connection=conn)
    assert [row["id"] for row in reader.execute_query("SELECT id FROM version_transaction_markers ORDER BY id")] == [
        1,
        2,
    ]  # nosec B101
    assert _index(reader, media_id) == before  # nosec B101
    assert DocumentVersionsRepository(reader).get(media_id)["version"] == revision  # nosec B101


def test_suppressed_version_update_does_not_write_identifiers_or_report_success(version_store):
    db, _, client, _, media_id, url = version_store
    before = _index(db, media_id)
    cursor = db.get_sync_log_entries()[-1]["change_id"]
    if db.backend_type.value == "postgresql":
        db.execute_query(
            "CREATE FUNCTION ignore_test_version() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END'",
            commit=True,
        )
        db.execute_query(
            "CREATE TRIGGER ignore_test_version BEFORE UPDATE OF safe_metadata ON DocumentVersions FOR EACH ROW EXECUTE FUNCTION ignore_test_version()",
            commit=True,
        )
    else:
        db.execute_query(
            "CREATE TRIGGER ignore_test_version BEFORE UPDATE OF safe_metadata ON DocumentVersions BEGIN SELECT RAISE(IGNORE); END",
            commit=True,
        )
    response = client.patch(url + "/metadata", json={"safe_metadata": {"pmid": "55"}})
    assert response.status_code == 409  # nosec B101
    assert db.get_sync_log_entries(cursor) == []
    assert _index(db, media_id) == before  # nosec B101


def test_advanced_inheritance_and_explicit_replacement_keep_empty_contracts(version_store):
    db, _, client, _, media_id, url = version_store
    assert client.post(url + "/versions/advanced", json={"merge": False}).status_code == 200  # nosec B101
    assert json.loads(_index(db, media_id)[1]["safe_metadata"]) == {"historical": {"source": "archive"}}  # nosec B101
    assert client.put(url + "/versions/1/metadata", json={"merge": False, "safe_metadata": {}}).status_code == 200  # nosec B101
    assert client.post(url + "/versions/advanced", json={"merge": False, "safe_metadata": {}}).status_code == 200  # nosec B101
    rows = _index(db, media_id)
    assert rows[0]["safe_metadata"] == "{}" and rows[2]["safe_metadata"] is None  # nosec B101


def test_historical_metadata_remains_usable_without_the_optional_identifier_table(version_store):
    db, _, client, _, media_id, url = version_store
    historical = {"odd_key": {"legacy": ["readable"]}, "DOI": "old text from import"}
    created = db.create_document_version(media_id=media_id, **ORDINARY, safe_metadata=json.dumps(historical))
    db.execute_query("DROP TABLE DocumentVersionIdentifiers", commit=True)
    saved = client.patch(url + "/metadata", json={"safe_metadata": {"PMCID": "PMC8"}})
    assert saved.status_code == 200, saved.text  # nosec B101
    assert client.get(url + f"/versions/{created['version_number']}").json()["safe_metadata"] == {
        **historical,
        "PMCID": "PMC8",
        "pmcid": "8",
    }  # nosec B101
    result = client.post(url + "/versions", json={**ORDINARY, "safe_metadata": {"PMID": "PMID 60"}})
    assert result.status_code == 201, result.text  # nosec B101
    assert client.get(url + "/versions/3").json()["safe_metadata"]["pmid"] == "60"  # nosec B101


def test_every_native_arxiv_alias_updates_the_canonical_index(version_store):
    db, _, client, _, media_id, url = version_store
    for revision, spelling in enumerate(("arxiv_id", "arXiv", "ArXiv", "arxiv"), start=1):
        value = f"2301.12345v{revision}"
        response = client.patch(url + "/metadata", json={"safe_metadata": {spelling: f" {value} "}})
        assert response.status_code == 200  # nosec B101
        (row,) = _index(db, media_id)
        assert json.loads(row["safe_metadata"])["arxiv_id"] == row["arxiv_id"] == value  # nosec B101


@pytest.fixture
def import_reference(version_store, tmp_path):
    """Run the real connector sync for two stored source bindings against this Media store."""
    media_id = version_store[4]
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'connectors.db'}"))

    async def seed():
        await pool.initialize()
        sources = {}
        async with pool.transaction() as conn:
            account = await connectors_service.create_account(
                conn, user_id=401, provider="zotero", display_name="Reference catalog", email=None, tokens={}
            )
            for key in ("catalogA", "catalogB"):
                source = await connectors_service.create_source(
                    conn,
                    account_id=account["id"],
                    provider="zotero",
                    remote_id=key,
                    type_="collection",
                    path=None,
                    options={},
                )
                await connectors_service.upsert_reference_item_binding(
                    conn,
                    source_id=source["id"],
                    provider="zotero",
                    provider_item_key=key,
                    provider_library_id=None,
                    collection_key=key,
                    collection_name=None,
                    provider_version=None,
                    provider_updated_at=None,
                    media_id=media_id,
                    dedupe_match_reason="doi",
                    raw_reference_metadata=None,
                )
                sources[key] = source
        return account, sources

    account, sources = asyncio.run(seed())

    def run(media_db, key, **fields):
        item = NormalizedReferenceItem(provider="zotero", provider_item_key=key, doi="10.1000/reference", **fields)
        connector = Mock()
        connector.list_collection_items = AsyncMock(return_value=([item], "done"))
        with scoped_context(user_id=401, is_admin=False):
            result = asyncio.run(
                reference_manager_import.sync_reference_manager_source(
                    connectors_pool=pool,
                    connector=connector,
                    account=account,
                    source=sources[key],
                    sync_state=None,
                    media_db=media_db,
                    job_id=key,
                    convert_bytes_to_text=AsyncMock(),
                )
            )
        assert result["failed"] == 0 and result["duplicates"] == 1, result  # nosec B101

    try:
        yield run
    finally:
        asyncio.run(pool.close())


@pytest.mark.parametrize("pending_source", ["catalogA", "catalogB"])
def test_reference_imports_fill_distinct_fields_in_either_order(
    version_store, import_reference, monkeypatch, pending_source
):
    db, other, client, _, media_id, url = version_store
    fields = {"catalogA": {"journal": "Journal A"}, "catalogB": {"abstract": "Abstract B"}}
    first = "catalogB" if pending_source == "catalogA" else "catalogA"
    assert client.patch(
        url + "/metadata", json={"safe_metadata": {"doi": "10.1000/reference", "title": "User title"}}
    ).is_success  # nosec B101
    with _pending_write(
        db, monkeypatch, import_reference, db, pending_source, title="Imported title", **fields[pending_source]
    ) as pending:
        import_reference(other, first, title="Imported title", **fields[first])
    pending.result()
    (row,) = _index(db, media_id)
    metadata = json.loads(row["safe_metadata"])
    assert (metadata.get("journal"), metadata.get("abstract"), metadata["title"]) == (
        "Journal A",
        "Abstract B",
        "User title",
    )  # nosec B101
    assert row["doi"] == metadata["doi"] == "10.1000/reference"  # nosec B101
    assert metadata["historical"] == {"source": "archive"}  # nosec B101
    revision = db.execute_query("SELECT version FROM DocumentVersions WHERE media_id=?", (media_id,)).fetchone()[
        "version"
    ]
    import_reference(other, pending_source, title="Another title", **fields[pending_source])
    assert (
        db.execute_query("SELECT version FROM DocumentVersions WHERE media_id=?", (media_id,)).fetchone()["version"]
        == revision
    )  # nosec B101


@pytest.mark.parametrize("rollover", [False, True])
def test_reference_merge_preserves_a_public_edit_and_targets_the_latest_version(
    version_store, import_reference, monkeypatch, rollover
):
    db, _, _, concurrent, media_id, url = version_store
    with _pending_write(
        db, monkeypatch, import_reference, db, "catalogA", title="Catalog title", journal="Journal"
    ) as pending:
        public = {"title": "User title", "pmid": "61", "unrelated": {"team": "authors"}}
        if rollover:
            assert concurrent.post(url + "/versions", json={**ORDINARY, "safe_metadata": public}).status_code == 201  # nosec B101
        else:
            assert concurrent.patch(url + "/metadata", json={"safe_metadata": public}).is_success  # nosec B101
    pending.result()
    rows = _index(db, media_id)
    current = json.loads(rows[-1]["safe_metadata"])
    assert (current.get("title"), current.get("journal"), current.get("unrelated")) == (
        "User title",
        "Journal",
        {"team": "authors"},
    )  # nosec B101
    assert (rows[-1]["pmid"], rows[-1]["doi"]) == ("61", "10.1000/reference")  # nosec B101
    if rollover:
        assert json.loads(rows[0]["safe_metadata"]) == {"historical": {"source": "archive"}}  # nosec B101


def _canonical_timestamp(value) -> str:
    """Normalize DB datetime or ISO-8601 values to canonical UTC millisecond Z strings."""
    if isinstance(value, datetime):
        parsed = value
    else:
        raw = str(value).strip()
        parsed = datetime.fromisoformat(f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _version_state(db, uuid):
    row = db.execute_query(
        """SELECT dv.uuid, dv.version, dv.client_id, dv.safe_metadata, dv.last_modified,
                  i.doi, i.pmid, i.pmcid, i.arxiv_id, i.s2_paper_id
           FROM DocumentVersions dv LEFT JOIN DocumentVersionIdentifiers i ON i.dv_id=dv.id WHERE dv.uuid=?""",
        (uuid,),
    ).fetchone()
    state = dict(row)
    state["last_modified"] = _canonical_timestamp(state["last_modified"])
    return state


def _wire_event(event):
    """Convert the cursor's unpacked JSON into the client engine's change envelope."""
    data = jsonable_encoder(event)
    data["timestamp"] = _canonical_timestamp(event["timestamp"])
    if event.get("server_timestamp") is not None:
        data["server_timestamp"] = _canonical_timestamp(event["server_timestamp"])
    data["payload"] = json.dumps(data["payload"])
    return SyncLogEntry.model_validate(data).model_dump(mode="json")


@pytest.mark.parametrize(
    "method,path", [("PATCH", "/metadata"), ("PUT", "/versions/2/metadata"), ("POST", "/versions/advanced")]
)
def test_inplace_version_emits_one_replayable_metadata_change(version_store, method, path, tmp_path):
    from tldw_Server_API.app.core.Sync.Sync_Client import ClientSyncEngine

    db, _, client, _, media_id, url = version_store
    peer = MediaDatabase(str(tmp_path / "peer.sqlite"), client_id="original-device")
    try:
        peer_media_id, _, _ = MediaRepository(peer).add_text_media(
            title="Peer baseline", content="Baseline", media_type="document"
        )
        result = DocumentVersionsRepository(peer).create(
            peer_media_id, "Historical content", "Historical prompt", "Historical analysis"
        )
        original = peer.get_sync_log_entries()[-1]
        # A migrated personal snapshot retains the offline writer on the version row.
        # The account's incremental log starts from its own last visible cursor.
        snapshot = original["payload"]
        db.execute_query(
            """INSERT INTO DocumentVersions (
                media_id, version_number, content, prompt, analysis_content, safe_metadata,
                created_at, uuid, last_modified, version, client_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                media_id,
                snapshot["version_number"],
                snapshot["content"],
                snapshot["prompt"],
                snapshot["analysis_content"],
                snapshot["safe_metadata"],
                snapshot["created_at"],
                snapshot["uuid"],
                snapshot["last_modified"],
                snapshot["version"],
                snapshot["client_id"],
            ),
            commit=True,
        )
        assert _version_state(db, result["uuid"])["client_id"] == "original-device"
        cursor = db.get_sync_log_entries()[-1]["change_id"]
        engine = ClientSyncEngine(peer, "https://example.invalid", "original-device", str(tmp_path / "peer-state.json"))
        assert (
            client.request(method, url + path, json={"new_version": False, "safe_metadata": ALIASES}).status_code == 200
        )
        events = db.get_sync_log_entries(cursor)
        assert [(e["entity"], e["entity_uuid"], e["operation"], e["version"], e["client_id"]) for e in events] == [
            ("DocumentVersions", result["uuid"], "update", original["version"] + 1, "401")
        ]
        wire_change = _wire_event(events[0])
        state = _version_state(db, result["uuid"])
        assert state["last_modified"] == wire_change["timestamp"]  # nosec B101
        assert state["client_id"] == "401"
        assert state["safe_metadata"] == events[0]["payload"]["safe_metadata"]
        assert (state["doi"], state["pmid"], state["pmcid"], state["arxiv_id"], state["s2_paper_id"]) == (
            "10.1000/Example",
            "00123",
            "456",
            "2301.01234v2",
            "paper-9",
        )
        peer_cursor = peer.get_sync_log_entries()[-1]["change_id"]
        assert engine._apply_remote_changes_batch([wire_change])
        assert engine._apply_remote_changes_batch(events)
        peer_state = _version_state(peer, result["uuid"])
        assert peer_state == state
        assert peer.get_sync_log_entries(peer_cursor) == []
    finally:
        peer.close_connection()


def test_failed_sync_publication_rolls_back_version_and_identifiers_inside_owned_transaction(
    version_store, monkeypatch
):
    db, _, _, _, media_id, _ = version_store
    repo = DocumentVersionsRepository(db)
    version = repo.get(media_id)
    before = _version_state(db, version["uuid"])
    cursor = db.get_sync_log_entries()[-1]["change_id"]
    original = db._log_sync_event

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise DatabaseError("sync publication failed")

    monkeypatch.setattr(db, "_log_sync_event", fail)
    with db.transaction(), pytest.raises(DatabaseError, match="sync publication failed"):
        repo.update_metadata(media_id, {"pmid": "8"}, merge=True)
    assert _version_state(db, version["uuid"]) == before
    assert db.get_sync_log_entries(cursor) == []


def test_trashed_parent_rejects_all_version_mutations_without_side_effects(version_store):
    db, _, client, _, media_id, url = version_store
    assert db.mark_as_trash(media_id)
    before = _index(db, media_id)
    cursor = db.get_sync_log_entries()[-1]["change_id"]
    for method, path, body in (
        ("POST", "/versions", ORDINARY),
        ("POST", "/versions", {**ORDINARY, "content": None, "source_sha256": "0" * 64}),
        ("PATCH", "/metadata", {"new_version": False}),
        ("PATCH", "/metadata", {"new_version": True}),
        ("PUT", "/versions/1/metadata", {}),
        ("POST", "/versions/advanced", {"new_version": False}),
        ("POST", "/versions/advanced", {"new_version": True}),
    ):
        response = client.request(method, url + path, json={**body, "safe_metadata": {"pmid": "2"}})
        assert response.status_code == 404, response.text
        assert _index(db, media_id) == before
        assert db.get_sync_log_entries(cursor) == []
    assert client.get(url + "/versions/1").status_code == 200


def test_trash_winning_race_with_public_creation_has_no_version_side_effects(version_store, monkeypatch):
    db, other, client, _, media_id, url = version_store
    before = _index(db, media_id)
    with _pending_write(
        db, monkeypatch, client.post, url + "/versions", json={**ORDINARY, "safe_metadata": {"pmid": "1"}}
    ) as pending:
        assert other.mark_as_trash(media_id)
        cursor = other.get_sync_log_entries()[-1]["change_id"]
    assert pending.result().status_code == 404
    assert _index(db, media_id) == before
    assert db.get_sync_log_entries(cursor) == []
