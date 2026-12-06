"""Reingested version metadata stays searchable through the public identifier route."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

pytestmark = pytest.mark.integration

HISTORICAL = {"doi": "10.1000/history", "notes": {"source": "first"}}
ALIASES = {
    "DOI": " 10.1000/current ",
    "PMID": "PMID 00234",
    "PMCID": "PMC456",
    "arXiv": " 2301.01234v2 ",
    "paperId": " paper-9 ",
    "notes": {"authors": ["Renée", "田"]},
}


@pytest.fixture(params=["sqlite", "postgres"])
def native_media(request, tmp_path):
    """Write via the normal Media DB and search with a separate handle for the owner."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    path = str(tmp_path / "media.db")
    with scoped_context(user_id=401, is_admin=False):
        db = MediaDatabase(db_path=path, client_id="401", backend=backend)
        other = MediaDatabase(db_path=path, client_id="401", backend=backend, existing_only=True)
        app = FastAPI()
        app.include_router(listing.router, prefix="/api/v1/media")

        async def reader():
            with scoped_context(user_id=401, is_admin=False):
                yield other

        app.dependency_overrides[listing.try_get_media_db_for_user] = reader
        try:
            with TestClient(app) as client:
                yield db, other, client
        finally:
            other.close_connection()
            db.close_connection()


def _ingest(db, content, metadata=None, **kwargs):
    return db.add_media_with_keywords(
        url="https://example.org/paper",
        title="Paper",
        media_type="article",
        content=content,
        overwrite=True,
        safe_metadata=None if metadata is None else json.dumps(metadata),
        owner_user_id=401,
        **kwargs,
    )[0]


def _versions(db, media_id):
    return [
        dict(row)
        for row in db.execute_query(
            """SELECT v.id, v.uuid, v.version_number, v.version, v.content, v.safe_metadata,
                      i.doi, i.pmid, i.pmcid, i.arxiv_id, i.s2_paper_id
               FROM DocumentVersions v LEFT JOIN DocumentVersionIdentifiers i ON i.dv_id=v.id
               WHERE v.media_id=? ORDER BY v.version_number""",
            (media_id,),
        ).fetchall()
    ]


def _lookup(client, **params):
    response = client.get("/api/v1/media/by-identifier", params=params)
    assert response.status_code == 200, response.text  # nosec B101
    body = response.json()
    assert body["total"] == len(body["results"])  # nosec B101
    return [(row["version_number"], row["safe_metadata"]) for row in body["results"]]


def test_changed_body_projects_normalized_worker_metadata_into_the_new_version(native_media):
    db, reader, client = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    first = _versions(reader, media_id)[0]
    # The ordinary ingestion persistence path normalizes the safe subset before serialization.
    metadata = normalize_safe_metadata(ALIASES)
    assert _ingest(db, "Second body", metadata) == media_id  # nosec B101
    identifiers = {
        "doi": "10.1000/current",
        "pmid": "00234",
        "pmcid": "PMC456",
        "arxiv_id": "2301.01234v2",
        "s2_paper_id": "paper-9",
    }
    assert _lookup(client, **identifiers) == [(2, metadata)]  # nosec B101
    assert _lookup(client, doi=HISTORICAL["doi"], group_by_media=False) == [(1, HISTORICAL)]  # nosec B101
    history, latest = _versions(reader, media_id)
    assert history == first  # nosec B101
    assert latest["content"] == "Second body" and json.loads(latest["safe_metadata"]) == metadata  # nosec B101


@pytest.mark.parametrize("arxiv_alias", ["arxiv_id", "arxiv", "arXiv", "ArXiv"])
def test_same_body_replaces_omits_and_clears_only_its_version(native_media, arxiv_alias):
    db, reader, client = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    original = {"doi": "10.1000/before", "pmid": "999"}
    _ingest(db, "Second body", original)
    first, prior = _versions(reader, media_id)
    changed = {
        "DOI": "10.1000/after",
        "PMCID": "456",
        arxiv_alias: "2301.01234v2",
        "paperId": "s2",
        "custom": ["Ω", {"nested": True}],
    }
    _ingest(db, "Second body", changed)
    assert _lookup(client, doi=original["doi"]) == []  # nosec B101
    assert _lookup(client, pmid="999") == []  # nosec B101
    assert _lookup(client, doi=changed["DOI"], pmcid="PMC456", arxiv_id="2301.01234v2", s2_paper_id="s2") == [  # nosec B101
        (2, changed)
    ]
    historical, updated = _versions(reader, media_id)
    assert historical == first  # nosec B101
    assert (updated["id"], updated["uuid"], updated["version_number"]) == (prior["id"], prior["uuid"], 2)  # nosec B101
    assert updated["version"] == prior["version"] + 1  # nosec B101
    assert json.loads(updated["safe_metadata"]) == changed  # nosec B101

    _ingest(db, "Second body", prompt="Only update the prompt")
    omitted = _versions(reader, media_id)[1]
    assert omitted["safe_metadata"] == updated["safe_metadata"]  # nosec B101
    assert _lookup(client, doi=changed["DOI"]) == [(2, changed)]  # nosec B101

    _ingest(db, "Second body", {})
    assert _lookup(client, doi=changed["DOI"]) == []  # nosec B101
    assert _lookup(client, doi=HISTORICAL["doi"]) == [(1, HISTORICAL)]  # nosec B101
    historical, cleared = _versions(reader, media_id)
    assert historical == first and json.loads(cleared["safe_metadata"]) == {}  # nosec B101
    assert [cleared[k] for k in ("doi", "pmid", "pmcid", "arxiv_id", "s2_paper_id")] == [None] * 5  # nosec B101


@pytest.mark.parametrize("new_body", ["First body", "Changed body"])
def test_late_identifier_failure_in_a_caller_transaction_preserves_history_and_allows_retry(native_media, new_body):
    db, reader, client = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    before = _versions(reader, media_id)
    if db.backend_type == BackendType.POSTGRESQL:
        reject = """ALTER TABLE DocumentVersionIdentifiers ADD CONSTRAINT reject_test_identifier
                    CHECK (doi <> '10.1000/retry')"""
        recover = "ALTER TABLE DocumentVersionIdentifiers DROP CONSTRAINT reject_test_identifier"
    else:
        reject = """CREATE TRIGGER reject_test_identifier BEFORE INSERT ON DocumentVersionIdentifiers
                    WHEN NEW.doi='10.1000/retry' BEGIN SELECT RAISE(ABORT, 'rejected test DOI'); END"""
        recover = "DROP TRIGGER reject_test_identifier"
    with db.transaction() as conn:
        db.execute_query("CREATE TABLE ReingestControl (value TEXT)", connection=conn)
        db.execute_query(reject, connection=conn)
    with db.transaction() as conn:
        db.execute_query("INSERT INTO ReingestControl VALUES (?)", ("before",), connection=conn)
        with pytest.raises(DatabaseError):
            _ingest(db, new_body, {"doi": "10.1000/retry"})
        db.execute_query("INSERT INTO ReingestControl VALUES (?)", ("after",), connection=conn)

    assert [  # nosec B101
        row["value"] for row in reader.execute_query("SELECT value FROM ReingestControl ORDER BY value").fetchall()
    ] == ["after", "before"]
    assert _versions(reader, media_id) == before  # nosec B101
    assert (  # nosec B101
        reader.execute_query("SELECT content FROM Media WHERE id=?", (media_id,)).fetchone()["content"] == "First body"
    )
    assert _lookup(client, doi="10.1000/retry") == []  # nosec B101
    with db.transaction() as conn:
        db.execute_query(recover, connection=conn)
    _ingest(db, new_body, {"doi": "10.1000/retry"})
    expected_version = 1 if new_body == "First body" else 2
    assert _lookup(client, doi="10.1000/retry") == [(expected_version, {"doi": "10.1000/retry"})]  # nosec B101


@pytest.mark.parametrize("new_body", ["First body", "Changed body"])
def test_raw_identifier_aliases_remain_exactly_searchable_and_keep_the_submitted_json(native_media, new_body):
    db, reader, client = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    _ingest(db, new_body, ALIASES)
    identifiers = {
        "doi": "10.1000/current",
        "pmid": "00234",
        "pmcid": "PMC456",
        "arxiv_id": "2301.01234v2",
        "s2_paper_id": "paper-9",
    }
    number = 1 if new_body == "First body" else 2
    assert _lookup(client, **identifiers) == [(number, ALIASES)]  # nosec B101
    assert json.loads(_versions(reader, media_id)[-1]["safe_metadata"]) == ALIASES  # nosec B101


@pytest.mark.parametrize(
    "replacement",
    [{"doi": None, "extra": "preserve"}, {"doi": "  ", "DOI": HISTORICAL["doi"]}, ["legacy", "value"]],
)
def test_explicit_replacement_without_identifiers_removes_the_previous_lookup(native_media, replacement):
    db, reader, client = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    _ingest(db, "First body", replacement)
    assert _lookup(client, doi=HISTORICAL["doi"]) == []  # nosec B101
    (row,) = _versions(reader, media_id)
    assert row["doi"] is None and json.loads(row["safe_metadata"]) == replacement  # nosec B101


def test_one_malformed_historical_identifier_does_not_hide_other_valid_identifiers(native_media):
    db, reader, client = native_media
    bad = {"DOI": {"legacy": "unsearchable"}, "PMCID": "PMC456", "pmid": "old-invalid", "opaque": [1, 2]}
    media_id = _ingest(db, "First body", bad)
    assert _lookup(client, pmcid="456") == [(1, bad)]  # nosec B101
    (row,) = _versions(reader, media_id)
    assert json.loads(row["safe_metadata"]) == bad and row["doi"] is None  # nosec B101


def test_historical_database_without_projection_keeps_new_and_existing_version_metadata(native_media):
    db, reader, _ = native_media
    media_id = _ingest(db, "First body", HISTORICAL)
    with db.transaction() as conn:
        db.execute_query("DROP TABLE DocumentVersionIdentifiers", connection=conn)
    _ingest(db, "First body", {"doi": "10.1000/revised"})
    _ingest(db, "Second body", HISTORICAL)
    rows = reader.execute_query(
        "SELECT version_number, safe_metadata FROM DocumentVersions WHERE media_id=? ORDER BY version_number",
        (media_id,),
    ).fetchall()
    assert [(r["version_number"], json.loads(r["safe_metadata"])) for r in rows] == [  # nosec B101
        (1, {"doi": "10.1000/revised"}),
        (2, HISTORICAL),
    ]


def test_second_connection_sees_one_committed_metadata_and_identifier_snapshot(native_media):
    db, _, client = native_media
    _ingest(db, "First body", HISTORICAL)
    replacement = {"doi": "10.1000/commit"}
    with db.transaction():
        _ingest(db, "First body", replacement)
        assert _lookup(client, doi=HISTORICAL["doi"]) == [(1, HISTORICAL)]  # nosec B101
        assert _lookup(client, doi=replacement["doi"]) == []  # nosec B101
    assert _lookup(client, doi=HISTORICAL["doi"]) == []  # nosec B101
    assert _lookup(client, doi=replacement["doi"]) == [(1, replacement)]  # nosec B101
