"""Integration checks for explicit, owner-scoped feedback and ranking controls."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import research_radar as routes
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import academic_handoff
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import STALE
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import catalog as catalog
from tldw_Server_API.tests.Watchlists.test_radar_handoff_api import seed
from tldw_Server_API.tests.Watchlists.test_radar_ranking import rated as rated

pytestmark = pytest.mark.integration


@pytest.fixture
def updates(client, catalog, monkeypatch):
    """Mount the ranking controls with a reader and real member IDs."""
    db, monitor, _ = catalog
    app = client.app
    app.state.permissions = ["media.read"]
    monkeypatch.setattr(academic_handoff, "_media_allowed", lambda owner, **kw: "media.read" in app.state.permissions)

    async def principal(request: Request):
        request.state._api_key_scope = app.state.scope
        return SimpleNamespace(
            user_id=int(app.state.db.user_id), kind="user", roles=[], permissions=app.state.permissions, api_key_id=7
        )

    app.dependency_overrides[auth_deps.get_auth_principal] = principal
    app.dependency_overrides[routes.get_chacha_db_for_user] = lambda: None
    app.dependency_overrides[routes._ranking_quota] = lambda: None
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_MODEL", "local/radar-fixture")
    wid = monitor["watchlist_id"]
    match = RadarStore(db).matches(watchlist_id=wid, run_id=None)[0]
    return {"watchlist_id": wid, "match_id": match["id"], "rating": "relevant"}


def test_votes_are_explicit_reversible_and_isolated(client, updates):
    """Updating or clearing a judgment must leave the same work in a second Watchlist alone."""
    db = client.app.state.db
    other, pairs = seed(db, name="Second")

    def read(wid):
        return client.get(API + "/matches", params={"watchlist_id": wid}).json()["items"]

    before = read(updates["watchlist_id"])
    assert client.get(API + "/monitors").json()["settings"]["ranking_enabled"]
    for rating in ("relevant", "irrelevant", None, "irrelevant"):
        body = {**updates, "rating": rating}
        response = client.post(API + "/feedback", json=body)
        assert response.status_code == 200 and response.json() == body
        assert response.headers["cache-control"] == "no-store"
        assert read(updates["watchlist_id"])[0]["feedback"] == rating
        assert all(x["feedback"] is None for x in read(other["watchlist_id"]))
    assert client.post(API + "/feedback", json={**updates, "watchlist_id": other["watchlist_id"]}).status_code == 404
    assert (
        client.post(
            API + "/feedback", json={**updates, "watchlist_id": other["watchlist_id"], "match_id": pairs[0]["match_id"]}
        ).status_code
        == 200
    )
    for count in (1, 0):
        result = client.post(API + "/feedback/reset", json={"watchlist_id": updates["watchlist_id"], "confirm": True})
        assert result.json() == {"watchlist_id": updates["watchlist_id"], "cleared": count}
    assert before == read(updates["watchlist_id"])
    assert sum(x["feedback"] == "relevant" for x in read(other["watchlist_id"])) == 1


def test_invalid_inputs_scope_and_foreign_owner(client, updates, monkeypatch):
    """No mutation or scoring for foreign accounts, implicit confirmations or client-supplied vectors."""
    base = {"watchlist_id": updates["watchlist_id"], "confirm": True}
    for path, body in [("/feedback", updates), ("/feedback/reset", base), ("/ranking", base)]:
        assert client.post(API + path, json=body, headers=STALE).status_code == 412
        assert client.post(API + path, json={**body, "vectors": ["private"]}).status_code == 422
    for path in ["/feedback/reset", "/ranking"]:
        assert client.post(API + path, json={**base, "confirm": False}).status_code == 422
    assert client.post(API + "/feedback", json={**updates, "rating": "read"}).status_code == 422
    client.app.state.scope = ["read"]
    assert client.post(API + "/feedback", json=updates).status_code == 403
    assert client.post(API + "/feedback/reset", json=base).status_code == 403
    client.app.state.scope = ["write"]
    assert client.post(API + "/ranking", json=base).status_code == 403
    client.app.state.scope = ["read", "write"]
    client.app.state.db = WatchlistsDatabase("8", backend=client.app.state.db.backend)
    for path, body in [("/feedback", updates), ("/feedback/reset", base), ("/ranking", base)]:
        assert client.post(API + path, json=body).status_code == 404


def test_gate_and_cold_start_keep_date_order(client, updates, monkeypatch):
    """No model or profile is used without an explicit opt-in and enough judgments."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking

    embed = AsyncMock()
    monkeypatch.setattr(academic_ranking, "_embed", embed)
    payload = {"watchlist_id": updates["watchlist_id"], "confirm": True}
    assert client.post(API + "/feedback", json=updates).status_code == 200
    result = client.post(API + "/ranking", json=payload)
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    assert result.json()["status"] == "insufficient" and not result.json()["items"]
    assert result.json()["precision_at_10"] is None
    client.app.state.permissions = []
    assert client.post(API + "/ranking", json=payload).status_code == 403
    client.app.state.permissions = ["media.read"]
    monkeypatch.delenv("RESEARCH_RADAR_RANKING_ENABLED")
    assert not client.get(API + "/monitors").json()["settings"]["ranking_enabled"]
    assert client.post(API + "/ranking", json=payload).status_code == 404
    assert client.post(API + "/feedback", json=updates).status_code == 404
    assert client.post(API + "/feedback/reset", json=payload).json()["cleared"] == 1
    embed.assert_not_awaited()


def test_review_only_identity_conflicts_cannot_enter_feedback(client, updates):
    """The API must not invite a rating that will never enter the training or evaluation pool."""
    db = client.app.state.db
    second, pairs = seed(db, name="Conflict", doi_suffix="conflict")
    wid = second["watchlist_id"]
    rows = client.get(API + "/matches", params={"watchlist_id": wid}).json()["items"]
    assert rows and all(row["feedback_allowed"] is False for row in rows)
    vote = {**updates, "watchlist_id": wid, "match_id": pairs[0]["match_id"]}
    assert client.post(API + "/feedback", json=vote).status_code == 422


def test_ranked_result_is_scoped_and_date_paging_remains_unchanged(client, updates, rated):
    """The optional top ten is a separate view without training data or vectors."""
    ledger, wid, rows, reader, _ = rated
    client.app.state.db = ledger.db

    def page():
        return client.get(API + "/matches", params={"watchlist_id": wid, "limit": 10}).json()

    before = page()
    result = client.post(API + "/ranking", json={"watchlist_id": wid, "confirm": True})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["status"] == "ranked" and data["training_count"] == 5 and data["held_out_count"] == 20
    assert [item["id"] for item in data["items"]] == [rows[i]["id"] for i in (26, 27, 25)]
    assert data["candidate_count"] == 3 and data["precision_at_10"] == 1 and data["chronological_precision_at_10"] == 0
    assert page()["items"] == before["items"]
    more = client.get(
        API + "/matches", params={"watchlist_id": wid, "limit": 10, "cursor": before["pagination"]["next_cursor"]}
    )
    assert more.json()["items"][0]["id"] == rows[10]["id"]
    assert reader.await_count == 1
