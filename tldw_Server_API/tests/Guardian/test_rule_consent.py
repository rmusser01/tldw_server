"""Rule changes use the current owner state, including across request-local DB handles."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import self_monitoring as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.guardian_db_resolver import resolve_guardian_db_for_user_id
from tldw_Server_API.app.core.Monitoring.self_monitoring_service import SelfMonitoringService

pytestmark = pytest.mark.integration
RULES = "/api/v1/self-monitoring/rules"


@pytest.fixture
def owner(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return resolve_guardian_db_for_user_id(71)


def _client(uid: int) -> TestClient:
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1/self-monitoring")
    app.dependency_overrides[routes.get_request_user] = lambda: User(id=uid, username=f"user-{uid}")
    return TestClient(app)


def _create(client: TestClient, mode: str) -> str:
    response = client.post(
        RULES,
        json={
            "name": "Reading reminder",
            "category": "custom",
            "patterns": ["break"],
            "bypass_protection": mode,
            "bypass_partner_user_id": "72" if mode == "partner_approval" else None,
            "cooldown_minutes": 5 if mode == "cooldown" else 0,
        },
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def test_partner_approval_routes_to_owner_and_consumes_only_latest_request(owner):
    partner_db = resolve_guardian_db_for_user_id(72)
    assert owner.db_path != partner_db.db_path
    with _client(71) as author, _client(72) as partner, _client(73) as other:
        rule = _create(author, "partner_approval")
        path = f"{RULES}/{rule}"
        first, second = [author.post(f"{path}/deactivate").json()["confirmation_token"] for _ in range(2)]
        approve = f"{path}/approve-deactivation"
        denied = other.post(approve, json={"token": second})
        stale = partner.post(approve, json={"token": first})
        assert denied.status_code == stale.status_code == 400
        malformed = partner.post(approve, json={"token": f"unknown.{second}"})
        assert malformed.status_code == 400
        assert denied.json() == stale.json() == malformed.json()
        assert owner.get_self_monitoring_rule(rule).deactivation_confirmation_token == second
        response = partner.post(approve, json={"token": second})
        assert response.status_code == 200, response.text
        assert response.json() == {"ok": True, "status": "disabled"}
        assert partner.post(approve, json={"token": second}).status_code == 400
        assert partner_db.get_self_monitoring_rule(rule) is None
        assert not owner.get_self_monitoring_rule(rule).enabled
        assert author.delete(path).status_code == 200


@pytest.mark.parametrize("mode", ["cooldown", "partner_approval", "confirmation"])
def test_protected_state_checked_before_combined_edits_or_deletion(owner, mode):
    with _client(71) as author:
        rule = _create(author, mode)
        path = f"{RULES}/{rule}"
        changed = author.patch(path, json={"name": "Renamed", "context_note": "Personal note"})
        assert changed.status_code == 200
        assert changed.json()["can_disable"] is False
        baseline = owner.get_self_monitoring_rule(rule)
        author.post(f"{path}/deactivate").raise_for_status()
        edits: list[dict[str, object]] = [
            {"enabled": False},
            {"bypass_protection": "none"},
            {"bypass_partner_user_id": "73"},
            {"enabled": False, "cooldown_minutes": 0, "name": "Ignored"},
            {"patterns": []},
            {"notification_frequency": "every_message"},
            {"display_mode": "silent_log"},
            {"notification_channels": []},
            {"webhook_url": "https://example.invalid/hook"},
            {"trusted_contact_email": "ally@example.invalid"},
            {"crisis_resources_enabled": True},
        ]
        for edit in edits:
            assert author.patch(path, json=edit).status_code == 400, edit
        assert author.delete(path).status_code == 400
        assert owner.get_self_monitoring_rule(rule).name == baseline.name
        assert owner.get_self_monitoring_rule(rule).enabled


@pytest.mark.parametrize("mode", ["cooldown", "confirmation", "none"])
def test_consent_releases_edit_and_delete(owner, mode):
    with _client(71) as author:
        rule = _create(author, mode)
        path = f"{RULES}/{rule}"
        if mode == "none":
            assert author.patch(path, json={"enabled": False}).status_code == 200
        else:
            pending = author.post(f"{path}/deactivate").json()
            if mode == "confirmation":
                token = pending["confirmation_token"]
                confirm = f"{path}/confirm-deactivation"
                assert author.post(confirm, json={"token": token}).status_code == 200
                assert author.post(confirm, json={"token": token}).status_code == 400
            else:
                past = datetime.now(timezone.utc) - timedelta(minutes=1)
                owner.update_self_monitoring_rule(rule, pending_deactivation_at=past.isoformat())
                assert author.post(f"{path}/deactivate").json()["status"] == "disabled_immediately"
        assert not owner.get_self_monitoring_rule(rule).enabled
        assert author.patch(path, json={"bypass_protection": "none"}).status_code == 200
        assert author.delete(path).status_code == 200


@pytest.mark.parametrize("mode", ["partner_approval", "confirmation"])
def test_concurrent_consumers_have_one_winner(owner, mode):
    with _client(71) as author:
        rule = _create(author, mode)
        token = author.post(f"{RULES}/{rule}/deactivate").json()["confirmation_token"]
    barrier = Barrier(2)

    def consume(_):
        service = SelfMonitoringService(resolve_guardian_db_for_user_id(71))
        barrier.wait(timeout=10)
        if mode == "confirmation":
            return service.confirm_deactivation(rule, "71", token)["ok"]
        return service.approve_deactivation(rule, "72", token)["ok"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(consume, range(2))) == [False, True]
    assert owner.get_self_monitoring_rule(rule).deactivation_confirmation_token is None


def test_ordinary_write_observes_new_protection_even_from_stale_handle(owner):
    stale = resolve_guardian_db_for_user_id(71)
    rule = owner.create_self_monitoring_rule(user_id="71", name="Reminder", patterns=["break"])
    assert stale.get_self_monitoring_rule(rule.id).bypass_protection == "none"
    owner.update_self_monitoring_rule(rule.id, bypass_protection="confirmation")
    with pytest.raises(ValueError, match="deactivation"):
        stale.update_self_monitoring_rule(rule.id, enabled=False, bypass_protection="none")
    with pytest.raises(ValueError, match="deactivation"):
        stale.delete_self_monitoring_rule(rule.id)
    assert owner.get_self_monitoring_rule(rule.id).enabled


def test_legacy_token_with_explicit_owner(owner):
    with _client(71) as author, _client(72) as partner:
        rule = _create(author, "partner_approval")
        path = f"{RULES}/{rule}"
        issued = author.post(f"{path}/deactivate").json()["confirmation_token"]
        legacy = issued.split(".")[-1][:16]
        owner.update_self_monitoring_rule(rule, deactivation_confirmation_token=legacy)
        body = {"owner_user_id": "71", "token": legacy}
        assert partner.post(f"{path}/approve-deactivation", json=body).status_code == 200
        assert partner.post(f"{path}/approve-deactivation", json=body).status_code == 400


@pytest.mark.parametrize("method", ["patch", "delete"])
def test_stale_edit_does_not_overwrite_confirmation(owner, monkeypatch, method):
    with _client(71) as author:
        rule = _create(author, "confirmation")
        path = f"{RULES}/{rule}"
        token = author.post(f"{path}/deactivate").json()["confirmation_token"]
        get_rule = type(owner).get_self_monitoring_rule

        def confirm_after_read(db, rule_id):
            snapshot = get_rule(db, rule_id)
            if snapshot and snapshot.enabled:
                assert SelfMonitoringService(owner).confirm_deactivation(rule, "71", token)["ok"]
            return snapshot

        monkeypatch.setattr(type(owner), "get_self_monitoring_rule", confirm_after_read)
        if method == "patch":
            response = author.patch(path, json={"name": "Another name", "enabled": True})
        else:
            response = author.delete(path)
        assert response.status_code == 409
        assert not get_rule(owner, rule).enabled


@pytest.mark.parametrize("partner", [None, "71", " 72 "])
def test_require_distinct_designated_partner_when_arming(owner, partner):
    with _client(71) as author:
        protection = {"bypass_protection": "partner_approval", "bypass_partner_user_id": partner}
        body = {"name": "Reminder", "category": "custom", "patterns": ["break"], **protection}
        assert author.post(RULES, json=body).status_code == 400
        rule = _create(author, "none")
        assert author.patch(f"{RULES}/{rule}", json=protection).status_code == 400
        assert owner.get_self_monitoring_rule(rule).bypass_protection == "none"
