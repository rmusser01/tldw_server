"""Exercise private handoff with real Watchlists storage and deterministic boundary faults."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, storage_quota_guard
from tldw_Server_API.app.api.v1.endpoints import research_radar as routes
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.research_radar_handoff import HandoffStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import academic_handoff as service
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_store import database as database
from tldw_Server_API.tests.Watchlists.test_radar_store import spec

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]
pytestmark = pytest.mark.integration


def seed(db, *, name="Research", title_suffix="", doi_suffix=""):
    """Retain evidence independent of a provider snapshot."""
    store = RadarStore(db)
    body = spec(db.create_watchlist(name=name).id)
    row = store.create(body, f"handoff-{name}")
    db.set_job_schedule_id(row["job_id"], "g")
    row = store.activate(row["id"], 1, "g", "2026-10-01T00:00:00+00:00")
    run, _ = store.admit(
        row,
        {"trigger": "manual", "generation": "g", "slot": "manual:test"},
        datetime.now(timezone.utc) - timedelta(days=2),
    )
    records = [
        {
            "provider": "openalex",
            "record_id": f"W{i}",
            "title": f"Study {i}{title_suffix}",
            "aliases": {"openalex": f"W{i}", "doi": f"10.1234/study{i}{doi_suffix}"},
        }
        for i in range(1, 4)
    ]
    store.save_page(row, run, "openalex", 0, {}, records, baseline=False)
    pairs = []
    for item in sorted(store.matches(run_id=run, watchlist_id=None), key=lambda m: m["title"]):
        detail = store.match(item["id"])
        pairs.append({"match_id": item["id"], "observation_id": detail["observations"][0]["id"]})
    return row, pairs


def test_claim_rechecks_exact_version_lease_and_purge(database):
    row, pairs = seed(database)
    ledger = HandoffStore(database)
    now = datetime.now(timezone.utc)
    first = ledger.claim(pairs[0], now)
    assert first.record["aliases"]["openalex"] == "W1"
    assert ledger.claim(pairs[0], now) is None
    with pytest.raises(KeyError):
        ledger.claim({**pairs[1], "observation_id": pairs[0]["observation_id"]}, now)
    other = HandoffStore(WatchlistsDatabase("7", backend=database.backend))
    with pytest.raises(KeyError):
        other.claim(pairs[0], now)
    replacement = ledger.claim(pairs[0], now + timedelta(hours=1))
    with pytest.raises(KeyError):
        ledger.save_media(first, 1)
    ledger.release(first)
    ledger.save_media(replacement, 9)
    ledger.save_attachment(replacement, "workspace", 9, "source")
    ledger.release(replacement)
    again = ledger.claim(pairs[0], now + timedelta(hours=2))
    assert again.media_id == 9
    # A fresh import replaces the receipt of a deleted item, but only under the current lease.
    with pytest.raises(KeyError):
        ledger.save_media(replacement, 10)
    ledger.save_media(again, 10)
    ledger.release(again)
    assert ledger.claim(pairs[0], now + timedelta(hours=3)).media_id == 10
    store = RadarStore(database)
    store.change(row["id"], 1, row["spec"], "deleted")
    store.purge(row["id"], 2)
    with pytest.raises(KeyError):
        ledger.claim(pairs[0], now + timedelta(days=1))


@pytest.fixture
def flow(client, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    _, pairs = seed(db)
    app = client.app
    app.state.db = db
    app.state.permissions = ["media.read", "media.create"]

    async def principal(request: Request):
        request.state._api_key_scope = app.state.scope
        return SimpleNamespace(user_id=7, kind="user", roles=[], permissions=app.state.permissions, api_key_id=7)

    app.dependency_overrides[auth_deps.get_auth_principal] = principal
    for dependency in routes.HANDOFF_QUOTAS:
        app.dependency_overrides[dependency.dependency] = lambda: None
    for dep in (routes.get_media_db_for_user, routes.get_chacha_db_for_user):
        app.dependency_overrides[dep] = lambda: SimpleNamespace(client_id="7")
    app.dependency_overrides[routes.get_usage_event_logger] = lambda: None
    app.dependency_overrides[routes.try_get_job_manager] = lambda: None
    private = AsyncMock(return_value=True)
    attach = Mock(return_value=SimpleNamespace(source_id="source", existing=False, state="ready"))
    media = AsyncMock(return_value=[SimpleNamespace(media_id=11, version_number=1, status="added", reason=None)])
    monkeypatch.setattr(service, "workspace_available", lambda *args, **kwargs: True)
    monkeypatch.setattr(service, "workspace_private", private)
    monkeypatch.setattr(service, "attach_workspace_media", attach)
    monkeypatch.setattr(service, "import_radar_media", media)
    return SimpleNamespace(
        post=lambda **kwargs: client.post(
            API + "/handoff",
            json={"workspace_id": "study", "confirm_full_text": True, "selections": pairs[:1], **kwargs},
        ),
        app=app,
        private=private,
        media=media,
        attach=attach,
        pairs=pairs,
    )


def test_strict_input_scope_and_owner(flow, monkeypatch):
    item = flow.pairs[0]
    for bad in (
        {"workspace_id": ""},
        {"owner_id": "8"},
        {"confirm_full_text": "true"},
        {"selections": []},
        {"selections": [item, item]},
        {"selections": [dict(item, url="https://example.org/untrusted")]},
    ):
        assert flow.post(**bad).status_code == 422
    flow.app.state.scope = ["read"]
    assert flow.post().status_code == 403
    flow.app.state.scope = ["write", "read"]
    flow.app.state.permissions = ["media.read"]
    assert flow.post().status_code == 403
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    assert flow.post().status_code == 404
    flow.media.assert_not_awaited()


def test_revoke_after_ingestion_and_retry_only_attachment(flow):
    flow.private.side_effect = [True, False]
    response = flow.post()
    assert response.status_code == 200, response.text
    assert response.json()["outcomes"][0]["status"] == "restricted"
    flow.attach.assert_not_called()
    flow.private.side_effect = None
    flow.media.return_value = [SimpleNamespace(media_id=11, version_number=1, status="existing", reason=None)]
    outcome = flow.post(confirm_full_text=False).json()["outcomes"][0]
    assert outcome["source_id"] == "source" and outcome["status"] == "existing"
    assert flow.media.await_args.args[0][0]["existing_media_id"] == 11
    assert flow.media.await_args.kwargs["allow_download"] is False
    flow.attach.return_value = SimpleNamespace(source_id="source", existing=True, state="ready")
    assert flow.post().json()["outcomes"][0]["source_id"] == "source"


def test_ordered_outcomes_with_invalid_version_and_processing(flow):
    invalid = dict(flow.pairs[1], observation_id="f" * 64)
    flow.media.return_value = [
        SimpleNamespace(status="metadata_only", media_id=None, reason=None),
        SimpleNamespace(status="added", media_id=9, version_number=1, reason=None),
    ]
    flow.attach.return_value = SimpleNamespace(source_id="new", existing=False, state="processing")
    items = [flow.pairs[2], invalid, flow.pairs[0]]
    response = flow.post(selections=items)
    outcomes = response.json()["outcomes"]
    assert [o["match_id"] for o in outcomes] == [i["match_id"] for i in items]
    assert [o["status"] for o in outcomes] == ["metadata_only", "failed", "processing"]
    assert flow.attach.call_count == 1


def test_rejected_workspace_has_no_network_effect(flow):
    flow.private.return_value = False
    assert flow.post().status_code == 404
    flow.media.assert_not_awaited()


def test_shared_observation_imports_once_and_receipts_each_membership(flow):
    """Both selected matches need their own evidence link and durable provenance."""
    db = flow.app.state.db
    _, other = seed(db, name="Other")
    selections = [flow.pairs[0], other[0]]
    with patch.object(HandoffStore, "save_attachment", autospec=True, side_effect=HandoffStore.save_attachment) as save:
        outcomes = flow.post(selections=selections).json()["outcomes"]
    assert [item["source_id"] for item in outcomes] == ["source", "source"]
    assert [item["observation_href"] for item in outcomes] == [
        f"{API}/matches/{pair['match_id']}/observations/{pair['observation_id']}" for pair in selections
    ]
    assert len(flow.media.await_args.args[0]) == 1
    assert [call.args[1].match_id for call in save.call_args_list] == [pair["match_id"] for pair in selections]


def test_shared_observation_failure_is_retryable_for_each_membership(flow):
    """A failed import must not leave a sibling waiting for a nonexistent job."""
    _, other = seed(flow.app.state.db, name="Other")
    flow.media.return_value = [SimpleNamespace(status="failed", media_id=None, reason="confirmation_required")]
    outcomes = flow.post(selections=[flow.pairs[0], other[0]], confirm_full_text=False).json()["outcomes"]
    assert [item["reason"] for item in outcomes] == ["confirmation_required", "confirmation_required"]


def test_shared_work_with_different_versions_requires_separate_retry(flow):
    """A second version cannot inherit the first version's Media receipt."""
    _, other = seed(flow.app.state.db, name="Other", title_suffix=" revised")
    first, second = flow.post(selections=[flow.pairs[0], other[0]]).json()["outcomes"]
    assert first["status"] == "added"
    assert (second["status"], second["reason"], second["source_id"]) == ("failed", "version_conflict", None)
    assert flow.post(selections=[other[0]]).json()["outcomes"][0]["source_id"] == "source"


def test_external_lease_does_not_join_shared_batch(flow):
    """Do not share another request's lease even if it selected the same observation."""
    db = flow.app.state.db
    _, other = seed(db, name="Other")
    HandoffStore(db).claim(flow.pairs[0], datetime.now(timezone.utc))
    outcomes = flow.post(selections=[flow.pairs[0], other[0]]).json()["outcomes"]
    assert [item["reason"] for item in outcomes] == ["import_in_progress", "import_in_progress"]
    flow.media.assert_not_awaited()


def test_shared_observation_rechecks_membership_after_purge(flow):
    """The remaining membership can continue without publishing a removed link."""
    db = flow.app.state.db
    monitor, other = seed(db, name="Other")

    async def interrupted(records, *, authorize, **kwargs):
        store = RadarStore(db)
        store.change(monitor["id"], 1, monitor["spec"], "deleted")
        store.purge(monitor["id"], 2)
        assert await authorize(0)
        return [SimpleNamespace(media_id=11, version_number=1, status="added", reason=None)]

    flow.media.side_effect = interrupted
    removed, retained = flow.post(selections=[other[0], flow.pairs[0]]).json()["outcomes"]
    assert (removed["status"], removed["source_id"]) == ("restricted", None)
    assert retained["source_id"] == "source"
    assert flow.attach.call_count == 1


def test_conflicted_aliases_allow_history_but_block_export(flow):
    """An inconsistent DOI quarantines the work even though evidence stays readable."""
    db = flow.app.state.db
    _, conflicts = seed(db, name="Other", doi_suffix="-conflict")
    store = HandoffStore(db)
    assert store.observation(**conflicts[0])["id"] == conflicts[0]["observation_id"]
    with pytest.raises(KeyError, match="ambiguous_work"):
        store.observation(**conflicts[0], require_identity=True)
    assert store.observation(**flow.pairs[0], require_identity=True)["id"] == flow.pairs[0]["observation_id"]


def test_role_revoked_during_download_blocks_attachment(flow, monkeypatch):
    """An admission-time credential cannot keep a revoked Media grant alive."""
    repo = Mock()
    repo.get_effective_permissions.side_effect = [["media.create", "media.read"], ["media.read"]]
    repo.get_user_roles.return_value = []
    monkeypatch.setattr(service, "get_settings", lambda: SimpleNamespace(AUTH_MODE="multi_user"))
    monkeypatch.setattr(service, "AuthnzRbacRepo", lambda: repo)
    outcome = flow.post().json()["outcomes"][0]
    assert outcome["status"] == "restricted" and outcome["media_id"] is None
    flow.attach.assert_not_called()


def test_exact_observation_link_and_replay_of_lost_attachment(flow, client, monkeypatch):
    """Recovery uses current source membership after a committed write loses its response."""
    original = HandoffStore.save_attachment
    monkeypatch.setattr(HandoffStore, "save_attachment", Mock(side_effect=RuntimeError("lost reply")))
    assert flow.post().json()["outcomes"][0]["status"] == "failed"
    monkeypatch.setattr(HandoffStore, "save_attachment", original)
    flow.attach.return_value = SimpleNamespace(source_id="original", existing=True, state="ready")
    result = flow.post(confirm_full_text=False).json()["outcomes"][0]
    assert result["source_id"] == "original"
    evidence = client.get(result["observation_href"])
    assert evidence.json()["record"]["title"] == "Study 1"
    flow.app.state.db = WatchlistsDatabase("8", backend=flow.app.state.db.backend)
    assert client.get(result["observation_href"]).status_code == 404


def test_older_than_live_window_remains_resolvable(tmp_path, monkeypatch):
    """Feed live detail more observations than its current display window."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(8)
    monitor, pairs = seed(db)
    store = RadarStore(db)
    current = datetime.now(timezone.utc)
    run, _ = store.admit(monitor, {"trigger": "manual", "generation": "g", "slot": "manual:second"}, current)
    version, _ = store.progress(monitor, "openalex")
    records = [
        {
            "provider": "openalex",
            "record_id": f"record-{i}",
            "title": f"Revision {i}",
            "aliases": {"doi": "10.1234/study1", "openalex": "W1"},
        }
        for i in range(101)
    ]
    store.save_page(monitor, run, "openalex", version, {}, records, baseline=False)
    pair = pairs[0]
    assert pair["observation_id"] not in {row["id"] for row in store.match(pair["match_id"])["observations"]}
    assert HandoffStore(db).claim(pair, current).record["title"] == "Study 1"


def test_removed_evidence_blocks_pending_download_and_source(flow):
    """Stop pending work after another tab purges the selected record."""

    async def interrupted(records, *, authorize, **kwargs):
        store = RadarStore(flow.app.state.db)
        monitor = store.list_monitors()[0]
        store.change(monitor["id"], 1, monitor["spec"], "deleted")
        store.purge(monitor["id"], 2)
        assert not await authorize(0)
        return [SimpleNamespace(status="restricted", media_id=None, reason=None)]

    flow.media.side_effect = interrupted
    assert flow.post().json()["outcomes"][0]["status"] == "restricted"
    flow.attach.assert_not_called()


def test_failed_source_is_recoverable_in_workspace(flow):
    """A failed lifecycle job already has membership and should be retried in the destination."""
    flow.attach.return_value = SimpleNamespace(source_id="saved", existing=False, state="failed")
    item = flow.post().json()["outcomes"][0]
    assert item["source_id"] == "saved" and item["reason"] == "source_failed"
    assert flow.attach.call_args.kwargs["version_number"] == 1


def test_full_storage_allows_attachment_only_recovery(flow, monkeypatch):
    """A first download may fill the quota before a lost attachment is retried."""
    from fastapi import HTTPException

    blocked = AsyncMock(side_effect=HTTPException(413, "quota"))
    monkeypatch.setattr(storage_quota_guard, "guard_storage_quota", blocked)
    flow.app.dependency_overrides.pop(routes._check_download_storage)

    assert flow.post(confirm_full_text=False).status_code == 200
    blocked.assert_not_called()
    assert flow.post(confirm_full_text=True).status_code == 413
    blocked.assert_awaited_once()


def take_over(flow):
    """Let another request claim the work after this request's lease expires."""
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    assert HandoffStore(flow.app.state.db).claim(flow.pairs[0], later)


def test_lease_lost_during_download_can_be_retried(flow):
    """A slow download is not an access problem, and must not publish over the new lease."""

    async def slow(records, **kwargs):
        take_over(flow)
        return [SimpleNamespace(media_id=11, version_number=1, status="added", reason=None)]

    flow.media.side_effect = slow
    outcome = flow.post().json()["outcomes"][0]
    assert (outcome["status"], outcome["reason"], outcome["media_id"]) == ("failed", "lease_expired", None)
    flow.attach.assert_not_called()


@pytest.mark.parametrize("revoked", [False, True])
def test_lease_lost_before_queued_download_is_not_restricted(flow, revoked):
    """A stopped queue names the lease only if access is still granted."""

    async def queued(records, *, authorize, **kwargs):
        take_over(flow)
        flow.private.return_value = not revoked
        assert not await authorize(0)
        return [SimpleNamespace(media_id=None, version_number=None, status="restricted", reason=None)]

    flow.media.side_effect = queued
    outcome = flow.post().json()["outcomes"][0]
    expected = ("restricted", None) if revoked else ("failed", "lease_expired")
    assert (outcome["status"], outcome["reason"]) == expected


def test_expired_own_lease_can_be_retried(flow):
    """An expired lease is retryable even if no other request took it."""

    async def slow(records, **kwargs):
        with flow.app.state.db.backend.transaction() as conn:
            flow.app.state.db.backend.execute(
                "UPDATE radar_imports SET expires_at=?", ("2026-01-01T00:00:00+00:00",), connection=conn
            )
        return [SimpleNamespace(media_id=11, version_number=1, status="added", reason=None)]

    flow.media.side_effect = slow
    outcome = flow.post().json()["outcomes"][0]
    assert (outcome["status"], outcome["reason"]) == ("failed", "lease_expired")
    flow.media.side_effect = None
    assert flow.post().json()["outcomes"][0]["source_id"] == "source"


@pytest.mark.parametrize(("cause", "reason"), [("media_version_changed", "media_changed"), ("media_unavailable", None)])
def test_copy_changed_before_attachment_is_explained(flow, cause, reason):
    """A copy edited after matching is refused with its cause. Lost access stays unexplained."""
    flow.attach.side_effect = PermissionError(cause)
    outcome = flow.post().json()["outcomes"][0]
    assert (outcome["status"], outcome["reason"], outcome["media_id"]) == ("restricted", reason, None)


def test_refusal_reason_reaches_the_reader(flow):
    """The dialog needs the cause of a refused personal copy."""
    flow.media.return_value = [SimpleNamespace(status="restricted", media_id=None, reason="multiple_copies")]
    outcome = flow.post().json()["outcomes"][0]
    assert (outcome["status"], outcome["reason"]) == ("restricted", "multiple_copies")
