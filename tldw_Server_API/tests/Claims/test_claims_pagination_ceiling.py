"""Exercise the largest public claims pages against persisted Media data."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.claims import router
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Utils.claims_pagination import claim_page_bounds

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", params=[1000, 1001], ids=["exactly-full", "one-more"])
def populated_claims(request, tmp_path_factory):
    count = request.param
    path = tmp_path_factory.mktemp("claims-pages") / "media.db"
    db = MediaDatabase(db_path=str(path), client_id="1")
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="Page boundary", media_type="text", content="Example claims", keywords=None
        )
        db.upsert_claims(
            [
                {
                    "media_id": media_id,
                    "chunk_index": n,
                    "claim_text": f"Claim {n}",
                    "extractor": "fixture",
                    "extractor_version": "1",
                    "chunk_hash": str(n),
                }
                for n in range(count)
            ]
        )
        claim_ids = [row[0] for row in db.execute_query("SELECT id FROM Claims ORDER BY id").fetchall()]
        assert len(claim_ids) == count
        db.execute_many(
            "INSERT INTO claim_clusters (id, user_id, canonical_claim_text, updated_at) VALUES (?, ?, ?, ?)",
            [(n, "1", f"Cluster {n}", "2026-01-01 00:00:00") for n in range(1, count + 1)],
            commit=True,
        )
        db.execute_many(
            "INSERT INTO claim_cluster_membership (cluster_id, claim_id, cluster_joined_at) VALUES (?, ?, ?)",
            [(1, claim_id, "2026-01-01 00:00:00") for claim_id in claim_ids],
            commit=True,
        )
    finally:
        db.close_connection()
    return path, count


@pytest.fixture
def claims_client(populated_claims, monkeypatch, tmp_path: Path):
    path, _ = populated_claims
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    def open_db():
        db = MediaDatabase(db_path=str(path), client_id="1")
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[get_media_db_for_user] = open_db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1, username="reviewer", is_admin=True)
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        permissions=["claims.review"],
        is_admin=True,
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("suffix", ["", "/review-queue", "/clusters", "/clusters/1/members", "/clusters/1/evidence"])
def test_public_pages_at_the_claims_limit(claims_client, populated_claims, suffix):
    _, count = populated_claims
    url = "/api/v1/claims" + suffix

    def page(limit, offset):
        response = claims_client.get(url, params={"envelope": True, "limit": limit, "offset": offset})
        assert response.status_code == 200, response.text
        body = response.json()
        rows = body["evidence"]["nei"] if suffix.endswith("evidence") else body["items"]
        if suffix.endswith("evidence"):
            assert sum(body["counts"].values()) == len(rows)
        assert body["has_more"] == body["pagination"]["has_more"]
        assert body["next_offset"] == body["pagination"]["next_offset"]
        return [row["id"] for row in rows], body["has_more"], body["next_offset"]

    first, has_more, next_offset = page(1000, 0)
    assert len(first) == len(set(first)) == 1000
    assert has_more is (count > 1000)
    assert next_offset == (1000 if count > 1000 else None)
    last, has_more, next_offset = page(1000, 1000)
    assert len(last) == count - 1000 and set(first).isdisjoint(last)
    assert (has_more, next_offset) == (False, None)
    if suffix.startswith("/clusters"):
        assert first + last == sorted(first + last, reverse=True)
    assert page(2, 0) == (first[:2], True, 2)
    legacy_response = claims_client.get(url, params={"limit": 1000})
    assert legacy_response.status_code == 200
    legacy = legacy_response.json()
    legacy_rows = legacy["evidence"]["nei"] if suffix.endswith("evidence") else legacy
    assert [row["id"] for row in legacy_rows] == first
    assert claims_client.get(url, params={"limit": 1001}).status_code == 422


def test_direct_claim_reads_remain_bounded(populated_claims):
    path, _ = populated_claims
    db = MediaDatabase(db_path=str(path), client_id="1")
    try:
        assert len(db.list_claims(limit=2000)) == 1000
        assert len(db.list_review_queue(limit=2000)) == 1000
        assert len(db.list_claim_clusters("1", limit=2000)) == 1000
        assert len(db.list_claim_cluster_members(1, limit=2000)) == 1000
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "limit, offset, expected",
    [(1001, 2, (1000, 2)), (0, -1, (1, 0)), (17, 3, (17, 3)), (None, 4, (100, 0))],
)
def test_claim_page_bounds_preserve_defaults_and_reserve_only_one_row(limit, offset, expected):
    assert claim_page_bounds(limit, offset) == expected
    assert claim_page_bounds(limit, offset, include_lookahead=True) == (expected[0] + 1, expected[1])
