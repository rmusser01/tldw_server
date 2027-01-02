"""Research Radar route contracts with isolated owners and offline provider boundaries."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.router_groups.content import iter_content_router_specs
from tldw_Server_API.app.core.Resource_Governance.policy_loader import default_policy_loader
from tldw_Server_API.app.core.Resource_Governance.policy_resolver import PolicyResolver
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

pytestmark = pytest.mark.integration
ROOT = "/api/v1/watchlists"
API = ROOT + "/academic"
QUERY = {"text": "maize", "providers": ["openalex", "arxiv"]}
SPEC = {
    "query": QUERY,
    "watchlist_id": 12,
    "schedule": {"local_time": "07:30", "timezone": "America/Denver"},
    "limits": {"initial_days": 7, "works_per_run": 200, "cards_per_day": 20},
    "confirmation_key": "demo-confirmation-01",
    "confirmed_ids": [],
    "analysis_enabled": False,
}
MONITOR = {
    "id": "m1",
    "watchlist_id": 12,
    "job_id": 2,
    "revision": 1,
    "status": "active",
    "generation": "g1",
    "spec": SPEC,
    "health": {},
    "next_run_at": None,
}
MATCH = {
    "first_seen": "2026-12-19T00:00:00Z",
    "eligible": 1,
    "review": 0,
    "id": "e1",
    "watchlist_id": 12,
    "work_id": "w1",
    "title": "Maize",
    "triage": "new",
}


@pytest.fixture()
def client(monkeypatch):
    """Mount the real content specs and scope all persistence to a test owner."""
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    app = FastAPI()
    for spec in iter_content_router_specs():
        if spec.route_key == "watchlists":
            app.include_router(spec.resolve_router(), prefix=spec.prefix)
    app.state.db = Mock(user_id="7")
    app.state.db.get_job.return_value = SimpleNamespace(
        schedule_expr=None, schedule_timezone="UTC", output_prefs_json=None, scope_json='{"academic_monitor_id":"m1"}'
    )
    app.state.scope = ["read", "write"]

    async def principal(request: Request):
        request.state._api_key_scope = app.state.scope
        return SimpleNamespace(user_id=int(app.state.db.user_id), kind="user", roles=[], permissions=[], api_key_id=7)

    app.dependency_overrides[auth_deps.get_auth_principal] = principal
    # The run route resolves its principal itself, so an override of the dependency does not reach it.
    monkeypatch.setattr(auth_deps, "_get_legacy_request_user_override_principal", principal)
    app.dependency_overrides[auth_deps.get_request_user] = lambda: SimpleNamespace(id=int(app.state.db.user_id))
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
    app.dependency_overrides[auth_deps.check_rate_limit] = lambda: None
    app.dependency_overrides[get_watchlists_db_for_user] = lambda: app.state.db
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    with TestClient(app) as session:
        yield session


@pytest.mark.asyncio
async def test_all_academic_routes_have_watchlists_policy(client):
    """Exercise the actual ingress mapping for every served route and verb."""
    routes = list(iter_served_routes(client.app.routes))
    resolver = PolicyResolver((await default_policy_loader().load_once()).route_map, routes)
    academic = [(r.path, method) for r in routes if r.path.startswith(API) for method in r.methods]
    assert len(academic) == 23
    assert all(resolver.resolve(path, method) == "watchlists.default" for path, method in academic)


def test_job_scope_cannot_claim_or_modify_monitor(client):
    """Both mixed scopes and indirect changes to a managed job are rejected."""
    payload = {"name": "mixed", "scope": {"academic_monitor_id": None, "sources": [1]}}
    assert client.post(ROOT + "/jobs", json=payload).status_code == 422
    assert client.patch(ROOT + "/jobs/2", json={"active": False}).status_code == 409
    assert client.delete(ROOT + "/jobs/2").status_code == 409
    assert client.post(ROOT + "/jobs/2/preview").status_code == 409
    client.app.state.db.create_job.assert_not_called()
    client.app.state.db.update_job.assert_not_called()


def test_preview_does_not_persist_or_attach(client, monkeypatch):
    """Only the bounded sample operation may run before confirmation."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    preview = AsyncMock(return_value={"query": QUERY, "providers": {}})
    monkeypatch.setattr(academic_monitor, "preview", preview)
    response = client.post(API + "/preview", json={"query": QUERY})
    assert response.status_code == 200
    assert response.json()["query"] == QUERY
    assert preview.await_args.args[1]["query"] == QUERY
    client.app.state.db.create_job.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"watchlist_id": 0},
        {"owner_id": 2},
        {"workspace_id": 1},
        {"schedule": {"local_time": "24:01", "timezone": "UTC"}},
        {"schedule": {"local_time": "07:30", "timezone": "Unknown/Place"}},
        {"limits": {"initial_days": 32}},
        {"limits": {"works_per_run": 501}},
        {"limits": {"cards_per_day": 101}},
        {"confirmation_key": " "},
    ],
)
def test_invalid_setup_never_admitted(client, changes):
    """Invalid limits, time zones and foreign ownership fields fail at admission."""
    assert client.post(API + "/monitors", json=SPEC | changes).status_code == 422


def test_disabled_or_read_only_cannot_create(client, monkeypatch):
    """A read-only key cannot schedule work even with the feature enabled."""
    client.app.state.scope = "read"
    assert client.post(API + "/monitors", json=SPEC).status_code == 403
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    assert client.get(API + "/monitors").status_code == 404


def test_monitor_lifecycle_and_failure_mapping(client, monkeypatch):
    """Keep the confirmation key, revision and explicit purge confirmation intact."""
    from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
    from tldw_Server_API.app.services import research_radar_monitors

    create = AsyncMock(return_value=MONITOR)
    patch = AsyncMock(side_effect=[MONITOR, RuntimeError("private"), MONITOR])
    delete = AsyncMock(return_value=MONITOR)
    purge = Mock(return_value={"purged": True})
    monkeypatch.setattr(research_radar_monitors, "create_monitor", create)
    monkeypatch.setattr(research_radar_monitors, "patch_monitor", patch)
    monkeypatch.setattr(research_radar_monitors, "delete_monitor", delete)
    monkeypatch.setattr(RadarStore, "purge", purge)
    monkeypatch.setattr(RadarStore, "list_monitors", lambda self, limit, offset: [MONITOR])
    monkeypatch.setattr(RadarStore, "get", Mock(side_effect=[MONITOR, KeyError("secret")]))
    collection = API + "/monitors"
    path = collection + "/m1"
    for _ in range(2):
        response = client.post(collection, json=SPEC)
        assert response.json()["id"] == "m1"
        create.assert_awaited_with(client.app.state.db, SPEC)
    assert client.get(collection).json()["items"][0]["id"] == "m1"
    assert client.get(path).json()["revision"] == 1
    assert client.get(path).status_code == 404
    assert client.patch(path, json={"revision": 1, "paused": True}).status_code == 200
    patch.assert_awaited_with(client.app.state.db, "m1", 1, {"paused": True})
    conflict = client.patch(path, json={"revision": 1, "paused": False})
    assert conflict.status_code == 409 and "private" not in conflict.text
    assert client.delete(path + "?revision=2").status_code == 200
    delete.assert_awaited_once_with(client.app.state.db, "m1", 2)
    assert client.patch(path, json={"revision": 3, "restore": True}).status_code == 200
    assert client.post(path + "/purge", json={"revision": 5, "confirm": 1}).status_code == 422
    purge.assert_not_called()
    assert client.post(path + "/purge", json={"revision": 5, "confirm": True}).status_code == 200
    purge.assert_called_once_with("m1", 5)


def test_cursor_bound_to_owner_and_selection(client, monkeypatch):
    """Continuation is invalid after changing owner or switching to a run filter."""
    from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore

    rows = [MATCH, MATCH | {"id": "e2"}]
    monkeypatch.setattr(RadarStore, "matches", lambda self, **kw: rows[kw["offset"] :][: kw["limit"]])
    monkeypatch.setattr(RadarStore, "match", lambda self, mid: MATCH | {"observations": [{"provider": "arxiv"}]})
    path = API + "/matches"
    assert client.get(path).status_code == 422
    assert client.get(path + "?watchlist_id=12&run_id=1").status_code == 422
    assert client.get(path + "/e1").json()["observations"][0]["provider"] == "arxiv"
    params = {"watchlist_id": 12, "limit": 1}
    page = client.get(path, params=params).json()
    params["cursor"] = page["pagination"]["next_cursor"]
    assert client.get(path, params=params).json()["items"][0]["id"] == "e2"
    assert client.get(path, params={"run_id": 12, "cursor": params["cursor"]}).status_code == 422
    client.app.state.db.user_id = "8"
    assert client.get(path, params=params).status_code == 422


def test_manual_check_reuses_request_key_and_skips_feed_pipeline(client, monkeypatch):
    """Only a verified monitor binding can start an academic check."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor, pipeline

    db = client.app.state.db
    db.get_run.return_value = SimpleNamespace(
        id=8,
        job_id=2,
        started_at=None,
        finished_at=None,
        status="partial",
        stats_json="{}",
        error_msg=None,
    )
    monkeypatch.setattr(pipeline, "academic_job_enabled", lambda db, job: True)
    manual = AsyncMock(side_effect=[{"run_id": 8, "status": "partial"}, {"run_id": None, "status": "skipped"}])
    monkeypatch.setattr(academic_monitor, "check_now", manual)
    path = ROOT + "/jobs/2/run"
    assert client.post(path, headers={"Idempotency-Key": "abc"}).json()["id"] == 8
    manual.assert_awaited_once_with(db, 2, "abc")
    assert client.post(path).status_code == 409


def test_scope_and_rate_limit_fail_before_provider_or_storage_calls(client, monkeypatch):
    """All monitor mutations require write scope, and rate-limit errors reach clients."""
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Watchlists import academic_monitor

    preview = AsyncMock()
    monkeypatch.setattr(academic_monitor, "preview", preview)
    client.app.state.scope = "read"
    path = API + "/monitors/m1"
    assert client.patch(path, json={"revision": 1, "paused": True}).status_code == 403
    assert client.delete(path + "?revision=1").status_code == 403
    assert client.post(path + "/purge", json={"revision": 2, "confirm": True}).status_code == 403
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock(side_effect=HTTPException(429)))
    assert client.post(API + "/preview", json={"query": QUERY}).status_code == 429
    preview.assert_not_called()


def test_owner_mismatch_and_missing_binding_fail_closed(client, monkeypatch):
    """Reject the wrong owner and a malformed link before any provider call."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor, pipeline

    manual = AsyncMock()
    monkeypatch.setattr(academic_monitor, "check_now", manual)
    monkeypatch.setattr(pipeline, "academic_job_enabled", Mock(side_effect=ValueError("offline")))
    assert client.post(ROOT + "/jobs/2/run").status_code == 409
    monkeypatch.setattr(pipeline, "academic_job_enabled", lambda db, job: True)
    client.app.state.scope = "read"
    assert client.post(ROOT + "/jobs/2/run").status_code == 403
    client.app.state.scope = ["read", "write"]
    client.app.dependency_overrides[auth_deps.get_request_user] = lambda: SimpleNamespace(id=9)
    assert client.get(API + "/monitors/m1").status_code == 403
    assert client.post(ROOT + "/jobs/2/run").status_code == 403
    manual.assert_not_awaited()


def test_filter_mutations_and_patch_cannot_rebind_monitor(client):
    """The generic filters and scope routes cannot bypass monitor revision checks."""
    assert client.patch(ROOT + "/jobs/2/filters", json={"filters": []}).status_code == 409
    assert client.post(ROOT + "/jobs/2/filters:add", json={"filters": []}).status_code == 409
    client.app.state.db.get_job.return_value.scope_json = '{"sources":[3]}'
    payload = {"scope": {"sources": [1], "academic_monitor_id": "m1"}}
    assert client.patch(ROOT + "/jobs/2", json=payload).status_code == 422
    client.app.state.db.update_job.assert_not_called()


def test_sqlite_replay_owner_isolation_and_pending_schedule(client, tmp_path, monkeypatch):
    """Exercise the service and owner DB without registering a live cron."""
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.services import workflows_scheduler

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", lambda *args, **kwargs: None)
    first = WatchlistsDatabase.for_user(7)
    second = WatchlistsDatabase.for_user(8)
    client.app.state.db = first
    watchlist_id = first.create_watchlist(name="Daily").id
    payload = SPEC | {"watchlist_id": watchlist_id}
    collection = API + "/monitors"
    response = client.post(collection, json=payload)
    assert response.status_code == 200, response.text
    row = response.json()
    assert row["status"] == "pending"
    assert "confirmation_key" not in row["spec"]
    assert client.post(collection, json=payload).json()["id"] == row["id"]
    assert client.post(collection, json=payload | {"analysis_enabled": True}).status_code == 409
    path = collection + "/" + row["id"]
    edited = client.patch(path, json={"revision": 1, "paused": True, "limits": {"works_per_run": 10}})
    assert edited.json()["spec"]["limits"] == {"works_per_run": 10, "cards_per_day": 20, "initial_days": 7}
    assert client.patch(path, json={"revision": 1, "paused": False}).status_code == 409
    client.app.state.db = second
    assert client.get(path).status_code == 404
    assert client.get(collection).json()["items"] == []
    assert client.delete(path + "?revision=2").status_code == 404
    client.app.state.db = first
    assert client.get(path).json()["status"] == "paused"


def test_unsupported_provider_filter_fails_before_preview(client):
    """Never silently widen a query by dropping filters unsupported by one provider."""
    response = client.post(API + "/preview", json={"query": QUERY | {"category": "cs.AI"}})
    assert response.status_code == 422
    assert response.json()["detail"] == "openalex_unsupported_filter"


def test_match_retains_review_and_eligibility_without_private_columns(client, monkeypatch):
    """Review candidates and historical memberships are distinguishable on the list."""
    from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore

    row = MATCH | {"review": 1, "eligible": 0, "first_seen": "2026-12-20T00:00:00Z", "owner_id": "7"}
    monkeypatch.setattr(RadarStore, "matches", lambda self, **kw: [row])
    value = client.get(API + "/matches?run_id=4").json()["items"][0]
    assert value["review"] is True and value["eligible"] is False
    assert value["first_seen"] == "2026-12-20T00:00:00Z" and "owner_id" not in value


EXACT = {
    "text": "maize",
    "providers": ["openalex"],
    "orcid": "0000-0002-1825-0097",
    "issn": "0028-0836",
}


def test_identity_proof_binds_owner_query_and_identifiers(monkeypatch):
    """Canonicalize field and identity order while rejecting a different scope or purpose."""
    from tldw_Server_API.app.core.Watchlists.radar_confirmation import generate, verify

    key = Fernet.generate_key()
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", key.decode())
    ids = ["A123", "S123"]
    token = generate("7", EXACT, ids)
    verify("7", dict(reversed(list(EXACT.items()))), ids[::-1], token)
    other_token = Fernet(key).encrypt(b'["radar-matches-v1", "7", 1, null]').decode()
    for owner, query, selection, proof in [
        ("8", EXACT, ids, token),
        ("7", EXACT | {"text": "oats"}, ids, token),
        ("7", EXACT, ["A9", "S123"], token),
        ("7", EXACT, ids, None),
        ("7", EXACT, ids, "invalid"),
        ("7", EXACT, ids, other_token),
    ]:
        with pytest.raises(ValueError, match="^confirm_exact_identities$"):
            verify(owner, query, selection, proof)


def test_identity_proof_expires_after_one_hour(monkeypatch):
    """A proof from an earlier session cannot authorize this save."""
    import time

    from tldw_Server_API.app.core.Watchlists.radar_confirmation import generate, verify

    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    issued = int(time.time())
    with monkeypatch.context() as clock:
        clock.setattr(time, "time", lambda: issued - 3601)
        token = generate("7", EXACT, ["A123", "S123"])
    with pytest.raises(ValueError, match="^confirm_exact_identities$"):
        verify("7", EXACT, ["A123", "S123"], token)


def test_exact_query_requires_a_successful_preview_for_create_and_edit(client, tmp_path, monkeypatch):
    """Unverified selection cannot register or revise a monitor, and the proof stays transient."""
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Research.discovery.monitoring import MonitoringPage
    from tldw_Server_API.app.core.Watchlists import academic_monitor
    from tldw_Server_API.app.services import workflows_scheduler

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", lambda *args, **kwargs: None)
    db = WatchlistsDatabase.for_user(7)
    client.app.state.db = db
    identities = {"A123": "Researcher", "S123": "Journal"}
    page = AsyncMock(return_value=MonitoringPage("complete", identities=identities))
    monkeypatch.setattr(academic_monitor, "_reader", lambda: SimpleNamespace(page=page))
    payload = SPEC | {
        "watchlist_id": db.create_watchlist(name="Daily").id,
        "query": EXACT,
        "confirmed_ids": list(identities),
    }
    collection = API + "/monitors"
    preview = API + "/preview"
    missing = client.post(collection, json=payload)
    assert missing.status_code == 422 and missing.json()["detail"] == "confirm_exact_identities"
    assert client.post(preview, json={"query": EXACT, "confirmed_ids": list(identities)}).status_code == 422
    page.assert_not_awaited()
    response = client.post(preview, json={"query": EXACT})
    token = response.json()["providers"]["openalex"]["identity_token"]
    assert (
        client.post(collection, json=payload | {"identity_token": token, "confirmed_ids": ["A1", "S123"]}).status_code
        == 422
    )
    assert client.get(collection).json()["items"] == []
    created = client.post(collection, json=payload | {"identity_token": token})
    assert created.status_code == 200, created.text
    assert "identity_token" not in created.text
    path = collection + "/" + created.json()["id"]
    change = {"revision": 1, "query": EXACT | {"text": "oats"}, "confirmed_ids": list(identities)}
    assert client.patch(path, json=change).status_code == 422
    assert client.patch(path, json=change | {"identity_token": token}).status_code == 422
    refreshed = client.post(preview, json={"query": change["query"]}).json()["providers"]["openalex"]
    edited = client.patch(path, json=change | {"identity_token": refreshed["identity_token"]})
    assert edited.status_code == 200 and "identity_token" not in edited.text
    assert "identity_token" not in client.get(path).text
    assert client.patch(path, json={"revision": 2, "paused": True}).status_code == 200


def test_failed_or_unfiltered_preview_never_issues_identity_proof(client, monkeypatch):
    """A failed exact lookup or ordinary search confers no identity confirmation."""
    from tldw_Server_API.app.core.Research.discovery.monitoring import MonitoringPage
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    page = AsyncMock(side_effect=[MonitoringPage("failed"), MonitoringPage("complete"), MonitoringPage("complete")])
    monkeypatch.setattr(academic_monitor, "_reader", lambda: SimpleNamespace(page=page))
    for query in (EXACT, QUERY):
        response = client.post(API + "/preview", json={"query": query})
        assert response.status_code == 200 and "identity_token" not in response.text


def test_card_consent_and_delivery_are_bounded(client, monkeypatch):
    """Only the disclosed target and the owner's existing delivery channels can be selected."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    monkeypatch.setattr(academic_monitor.RadarStore, "list_monitors", lambda *_: [])
    monkeypatch.setenv("RESEARCH_RADAR_CARD_PROVIDER", "local")
    monkeypatch.setenv("RESEARCH_RADAR_CARD_MODEL", "demo")
    path = API + "/monitors"
    assert client.get(path).json()["settings"]["model"] == "demo"
    assert client.post(path, json=SPEC | {"delivery": {"email": "other@example.org"}}).status_code == 422
    assert client.post(path, json=SPEC | {"delivery": {"max_items": 21}}).status_code == 422
    monkeypatch.setattr(academic_monitor.RadarStore, "confirmed", lambda *_: None)
    for target in [None, {"provider": "local", "model": "changed"}]:
        response = client.post(path, json=SPEC | {"analysis_enabled": True, "analysis_target": target})
        assert response.status_code == 422


def test_read_and_retry_own_cards(client, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore

    monkeypatch.setattr(BriefingStore, "latest", lambda self, mid: None)
    monkeypatch.setattr(CardStore, "summary", lambda self, wid: {"pending": 2})
    retry = Mock(return_value={"status": "pending", "observation_id": "old"})
    monkeypatch.setattr(CardStore, "retry", retry)
    assert client.get(API + "/monitors/m1/briefing").json() is None
    assert client.get(API + "/cards?watchlist_id=12").json()["pending"] == 2
    path = API + "/matches/paper/retry"
    assert client.post(path).json()["status"] == "pending"
    client.app.state.scope = ["read"]
    assert client.post(path).status_code == 403
    retry.assert_called_once_with("paper")
