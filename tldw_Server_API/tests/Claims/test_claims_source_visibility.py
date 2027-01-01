"""Exercise source lifecycle through ordinary and historical Claims reads."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import ClaimsRetriever

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=1, is_admin=True):
        db = MediaDatabase(str(tmp_path / "media.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()


def seed(db, owner, title):
    with scoped_context(user_id=owner, is_admin=True):
        media_id, _, _ = db.add_media_with_keywords(
            title=title, media_type="text", content=title, keywords=None, owner_user_id=owner
        )
        db.upsert_claims(
            [
                {
                    "media_id": media_id,
                    "chunk_index": 0,
                    "claim_text": "Lighthouse " + title,
                    "extractor": "heuristic",
                    "extractor_version": "1",
                    "chunk_hash": title,
                }
            ]
        )
        [claim] = db.get_claims_by_media(media_id)
        db.execute_query("UPDATE Claims SET reviewer_id = ? WHERE id = ?", (owner, claim["id"]), commit=True)
    return media_id, claim["id"]


@pytest.fixture
def client(store):
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    principal = AuthPrincipal(kind="user", user_id=1, subject="owner", roles=["user"], permissions=["claims.review"])
    app.dependency_overrides[claims.get_auth_principal] = lambda: principal
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=1, roles=["user"], permissions=[])
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: store
    with TestClient(app) as client:
        yield client


def assert_reads(store, client, media_id, target, control, visible, historical_visible=True):
    path = "/api/v1/claims"
    expected = {control, target} if visible else {control}
    indexed, total = store.search_claims("Lighthouse", fallback_to_like=False, include_total=True)
    assert {r["id"] for r in indexed} == expected and total == len(expected)
    assert store.search_claims("ghthou", fallback_to_like=False, include_total=True) == ([], 0)
    for query in ("Lighthouse", "ghthou"):
        res = client.get(path + "/search", params={"q": query, "limit": 1, "group_by_cluster": False})
        assert res.status_code == 200, res.text
        assert res.json()["total"] == len(expected)
        docs, total = store.search_claims(query, include_total=True)
        assert {r["id"] for r in docs} == expected and total == len(expected)
    for endpoint in ("", "/review-queue"):
        response = client.get(path + endpoint)
        assert response.status_code == 200, response.text
        assert {r["id"] for r in response.json()} == expected
        historical = client.get(path + endpoint, params={"include_deleted": True})
        assert {r["id"] for r in historical.json()} == ({control, target} if historical_visible else {control})
    page = client.get(f"{path}/{media_id}", params={"envelope": True}).json()
    assert page["total"] == int(visible)
    assert [r["id"] for r in page["items"]] == ([target] if visible else [])
    assert client.get(f"{path}/items/{target}").status_code == (200 if visible else 404)
    historical = client.get(f"{path}/items/{target}", params={"include_deleted": True})
    assert historical.status_code == (200 if historical_visible else 404)
    assert bool(asyncio.run(ClaimsRetriever(None, media_db=store).get_metadata(f"claim_{target}"))) == visible


@pytest.mark.parametrize("transition", ["direct", "mcp"])
def test_claims_follow_source_lifecycle(store, client, transition):
    media_id, target = seed(store, 1, "harbor")
    _, control = seed(store, 1, "coast")
    _, other = seed(store, 2, "island")
    module = MediaModule(ModuleConfig(name="media"))
    module.db = store
    module._media_cache = {}
    context = SimpleNamespace(user_id=1, db_paths={"media": store.db_path_str}, metadata={"roles": ["admin"]})
    with scoped_context(user_id=1):
        assert client.get(f"/api/v1/claims/items/{other}", params={"include_deleted": True}).status_code == 404
        assert_reads(store, client, media_id, target, control, True)
        if transition == "direct":
            assert store.mark_as_trash(media_id)
        else:
            assert asyncio.run(module.execute_tool("delete_media", {"media_id": media_id}, context))["success"]
        assert_reads(store, client, media_id, target, control, False)
        assert store.restore_from_trash(media_id)
        assert_reads(store, client, media_id, target, control, True)
        if transition == "direct":
            assert store.soft_delete_media(media_id)
        else:
            assert asyncio.run(module.execute_tool("delete_media", {"media_id": media_id, "permanent": True}, context))[
                "success"
            ]
        retained = transition == "direct"
        ordinary_history = retained and store.backend_type.value == "sqlite"
        assert_reads(store, client, media_id, target, control, False, historical_visible=ordinary_history)
        with scoped_context(user_id=1, is_admin=True):
            assert bool(store.get_claim_with_media(target, include_deleted=True)) == retained
            assert store.get_claim_with_media(target) is None


def test_cluster_reads_and_counts_only_include_visible_members(store, client):
    media_id, hidden = seed(store, 1, "harbor")
    _, kept = seed(store, 1, "coast")
    with scoped_context(user_id=1):
        cluster = store.create_claim_cluster(
            user_id="1", canonical_claim_text="Coastal landmarks", representative_claim_id=kept
        )
        cluster_id = cluster["id"]
        for claim_id in (hidden, kept):
            store.add_claim_to_cluster(cluster_id=cluster_id, claim_id=claim_id)
        for state in ("active", "trash", "restored"):
            if state == "trash":
                assert store.mark_as_trash(media_id)
            elif state == "restored":
                assert store.restore_from_trash(media_id)
            rows = client.get(f"/api/v1/claims/clusters/{cluster_id}/members").json()
            assert {r["id"] for r in rows} == ({kept} if state == "trash" else {kept, hidden})
            detail = client.get(f"/api/v1/claims/clusters/{cluster_id}").json()
            assert detail["member_count"] == len(rows)
            [summary] = client.get("/api/v1/claims/clusters").json()
            assert summary["member_count"] == len(rows)
            timeline = client.get(f"/api/v1/claims/clusters/{cluster_id}/timeline").json()["timeline"]
            assert sum(day["count"] for day in timeline) == len(rows)
            evidence = client.get(f"/api/v1/claims/clusters/{cluster_id}/evidence").json()
            assert sum(evidence["counts"].values()) == len(rows)


def test_inactive_source_blocks_ordinary_edit_and_preserves_authorized_history(store, client):
    media_id, target = seed(store, 1, "assigned")
    with scoped_context(user_id=1):
        store.execute_query(
            "INSERT INTO claims_review_log (claim_id, old_status, new_status, reviewer_id, notes) "
            "VALUES (?, 'pending', 'pending', 1, 'prior review')",
            (target,),
            commit=True,
        )
        assert store.mark_as_trash(media_id)
        history = client.get(f"/api/v1/claims/{target}/history")
        assert history.status_code == 200 and history.json()[0]["notes"] == "prior review"
        assert (
            client.patch(
                f"/api/v1/claims/{target}/review", json={"status": "approved", "review_version": 1}
            ).status_code
            == 404
        )
        assert client.patch(f"/api/v1/claims/items/{target}", json={"claim_text": "updated"}).status_code == 404
        assert store.restore_from_trash(media_id)
        row = store.get_claim_with_media(target)
        assert row["review_status"] == "pending" and row["claim_text"] == "Lighthouse assigned"


def test_shared_visibility_and_raw_retrieval_stay_source_scoped(store, monkeypatch):
    media_id, claim_id = seed(store, 2, "shared")
    with scoped_context(user_id=2, is_admin=True):
        assert store.share_media(media_id, "team", team_id=7)
    with scoped_context(user_id=1, team_ids=[7]):
        [row] = store.get_claims_by_media(media_id)
        assert row["id"] == claim_id
        uuid = row["uuid"]
        assert store.get_claims_by_uuid([uuid])[0]["id"] == claim_id
    with scoped_context(user_id=1, team_ids=[8]):
        assert not store.get_claims_by_media(media_id)
        assert not store.get_claims_by_uuid([uuid])
        assert not store.get_claim_with_media(claim_id, include_deleted=True)
    with scoped_context(user_id=2, is_admin=True):
        assert store.mark_as_trash(media_id)
    with scoped_context(user_id=1, team_ids=[7]):
        assert not store.get_claims_by_uuid([uuid])
        assert store.get_claim_with_media(claim_id, include_deleted=True)["id"] == claim_id
        if store.backend_type.value == "sqlite":
            monkeypatch.setattr(ClaimsRetriever, "_maybe_attach_media_db", lambda self, path: None)
            retriever = ClaimsRetriever(store.db_path_str)
            assert not asyncio.run(retriever.retrieve("Lighthouse"))
            assert not asyncio.run(retriever.retrieve("ghthou"))
            assert not asyncio.run(retriever.get_metadata(f"claim_{claim_id}"))
            with scoped_context(user_id=2, is_admin=True):
                assert store.restore_from_trash(media_id)
            assert [d.id for d in asyncio.run(retriever.retrieve("Lighthouse"))] == [f"claim_{claim_id}"]
            assert [d.id for d in asyncio.run(retriever.retrieve("ghthou"))] == [f"claim_{claim_id}"]


def test_ordinary_cluster_labels_follow_their_representative_source(store, client):
    media_id, representative = seed(store, 1, "harbor")
    _, member = seed(store, 1, "coast")
    with scoped_context(user_id=1):
        label = "Lighthouse harbor"
        cluster = store.create_claim_cluster(
            user_id="1", canonical_claim_text=label, representative_claim_id=representative
        )
        independent = store.create_claim_cluster(user_id="1", canonical_claim_text="Independent topic")
        for cid in (representative, member):
            store.add_claim_to_cluster(cluster_id=cluster["id"], claim_id=cid)
        for state in ("active", "trash", "restored"):
            if state == "trash":
                assert store.mark_as_trash(media_id)
            elif state == "restored":
                assert store.restore_from_trash(media_id)
            visible_label = None if state == "trash" else label
            results = client.get("/api/v1/claims/search", params={"q": "coast", "group_by_cluster": True}).json()
            [group] = results["clusters"]
            assert group["canonical_claim_text"] == visible_label
            assert group["top_claim"]["id"] == member and results["total"] == 1
            path = "/api/v1/claims/clusters"
            detail = client.get(f"{path}/{cluster['id']}").json()
            assert detail["canonical_claim_text"] == visible_label
            assert detail["representative_claim_id"] == (None if state == "trash" else representative)
            listed = {row["id"]: row for row in client.get(path).json()}
            assert listed[cluster["id"]]["canonical_claim_text"] == visible_label
            assert listed[independent["id"]]["canonical_claim_text"] == "Independent topic"
            assert bool(client.get(path, params={"keyword": "harbor"}).json()) == (state != "trash")
