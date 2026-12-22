"""Whole-tag filtering through the mounted list and export routes on native stores."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.test_cases import TestCasesRepository
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.tests.prompt_studio import test_bulk_test_case_transactions as bulk

cases_api = bulk.cases_api
pytestmark = pytest.mark.integration
BASE = "/api/v1/prompt-studio/test-cases"


def create(client, project, name, tags, golden=False):
    result = client.post(f"{BASE}/create", json={
        "name": name, "inputs": {}, "project_id": project, "tags": tags, "is_golden": golden,
    })
    assert result.status_code == 201, result.text
    return result.json()["data"]


def listing(client, project, tags, *, page=1, per_page=20):
    result = client.get(f"{BASE}/list/{project}", params={"tags": tags, "page": page, "per_page": per_page})
    assert result.status_code == 200, result.text
    payload = result.json()
    return [row["name"] for row in payload["data"]], payload["metadata"]


def exported(client, project, tags, fmt="json"):
    result = client.post(f"{BASE}/export/{project}", json={"format": fmt, "tag_filter": tags})
    assert result.status_code == 200, result.text
    data = result.json()["data"]["data"]
    rows = json.loads(data)["test_cases"] if fmt == "json" else list(csv.DictReader(StringIO(data)))
    return [row["name"] for row in rows]


def test_normalized_tag_membership_precedes_count_page_and_export(cases_api):
    _, db, project, client = cases_api
    for name, tags, golden in [
        ("oldest", [" beta ", "", "quiet"], False), ("near", ["alphabet", "1000", "aXb"], True),
        ("overlap", ["eta", "%", "_"], True), ("literal", ["100%", "a_b", "Case"], False),
        ("newest", ["beta", "quiet"], True), ("untagged", [], False),
    ]:
        create(client, project, name, tags, golden)
    # Tie timestamps so the public golden/creation/ID ordering has a deterministic last key.
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_cases SET created_at=? WHERE project_id=?", ("2025-01-01 00:00:00", project))
    for query, expected in [
        ("eta", ["overlap"]), ("%", ["overlap"]), ("_", ["overlap"]), ("100%", ["literal"]),
        ("a_b", ["literal"]), ("alpha", []), ("case", []), ("Case", ["literal"]),
        (" , ", ["newest", "overlap", "near", "untagged", "literal", "oldest"]),
    ]:
        names, metadata = listing(client, project, query)
        assert (names, metadata["total"]) == (expected, len(expected)), query

    ordered = ["newest", "overlap", "oldest"]
    for page, expected_page in [(1, ordered[:2]), (2, ordered[2:]), (3, [])]:
        names, metadata = listing(client, project, " beta, eta,quiet, ,beta ", page=page, per_page=2)
        assert (names, metadata["total"], metadata["total_pages"]) == (expected_page, 3, 2)
    for fmt in ("csv", "json"):
        assert exported(client, project, [" beta ", "eta", "", "beta"], fmt) == ordered


def test_boundaries_historical_and_stale_writers_match_the_tags_that_are_read(cases_api):
    _, db, project, client = cases_api
    compound = create(client, project, "compound", ['qa,"ready"', "current"])
    legacy = create(client, project, "legacy", [])
    stale = create(client, project, "stale", ["old,literal"])
    corrupt = create(client, project, "corrupt", [])
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_cases SET tags=? WHERE id=?", ("  beta , \t tea\t, ,", legacy["id"]))
        conn.execute("UPDATE prompt_studio_test_cases SET tags=? WHERE id=?", (" fresh, tea ", stale["id"]))
        conn.execute("UPDATE prompt_studio_test_cases SET tags=?, tag_list_json=? WHERE id=?",
                     (" tea,extra", "invalid JSON", corrupt["id"]))
    for record, expected in [
        (compound, ['qa,"ready"', "current"]), (legacy, ["beta", "tea"]), (stale, ["fresh", "tea"]),
        (corrupt, ["tea", "extra"]),
    ]:
        fetched = client.get(f"{BASE}/get/{record['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["data"]["tags"] == expected

    assert listing(client, project, "qa")[0] == []
    assert listing(client, project, "tea")[0] == ["corrupt", "stale", "legacy"]
    assert listing(client, project, "old,literal")[0] == []
    assert listing(client, project, "fresh")[0] == ["stale"]
    assert exported(client, project, ['qa,"ready"']) == ["compound"]
    assert exported(client, project, ["beta,tea"]) == []
    changed = client.put(f"{BASE}/update/{compound['id']}", json={"tags": ["new,compound", "  beta "]})
    assert changed.status_code == 200, changed.text
    assert changed.json()["data"]["tags"] == ["new,compound", "beta"]
    assert exported(client, project, ['qa,"ready"']) == []
    assert exported(client, project, ["new,compound"]) == ["compound"]
    assert listing(client, project, "compound")[0] == []
    assert listing(client, project, "beta")[0] == ["legacy", "compound"]

def test_legacy_tag_membership_uses_the_same_unicode_whitespace_as_reads(cases_api):
    _, db, project, client = cases_api
    row = create(client, project, "historical", [])
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_cases SET tags=?, tag_list_json=? WHERE id=?",
                     ("\u2007café\u00a0,\x1ffile\u202f", '["old", 3]', row["id"]))
    assert client.get(f"{BASE}/get/{row['id']}").json()["data"]["tags"] == ["café", "file"]
    for value in ("café", "file"):
        assert listing(client, project, value)[0] == ["historical"]
        assert exported(client, project, [value]) == ["historical"]


def test_concurrent_schema_owners_upgrade_an_existing_postgres_catalog_once(tmp_path, monkeypatch, pg_restricted_backend):
    backend = pg_restricted_backend
    path = str(tmp_path / "postgres-placeholder")
    # Reproduce the catalog as it existed before the membership function.
    with monkeypatch.context() as older:
        older.setattr(TestCasesRepository, "ensure_postgres_tag_function", lambda *_: None)
        old = PromptStudioDatabase(path, "old", backend=backend)
        project = old.create_project("Concurrent upgrade", user_id="7")["id"]
        old.create_test_case(project, "compound", inputs={}, tags=["a,b"])
        old.close()
    barrier = Barrier(2)

    def reopen():
        barrier.wait(timeout=10)
        db = PromptStudioDatabase(path, "reopen", backend=backend)
        try:
            assert [r["name"] for r in db.list_test_cases(project, tags=["a,b"])] == ["compound"]
            return db.get_connection().execute(
                "SELECT to_regprocedure('public.tldw_studio_case_tags(text,text)')::oid AS oid"
            ).fetchone()["oid"]
        finally:
            db.close()

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.submit(reopen), pool.submit(reopen)
        assert first.result(timeout=30) == second.result(timeout=30) != 0
