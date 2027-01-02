"""Exercise the real per-user Guardian dependency with synthetic accounts."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.guardian_controls import router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.DB_Management.guardian_db_resolver import (
    resolve_existing_guardian_db_for_user_id,
)
from tldw_Server_API.app.core.Moderation.supervised_policy import SupervisedPolicyEngine


@pytest.fixture
def participants(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    user = User(id=11, username="synthetic")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_request_user] = lambda: user
    with TestClient(app) as client:
        yield client, user


def _create(client, *, visible=True):
    response = client.post("/relationships", json={"dependent_user_id": "22", "dependent_visible": visible})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _queue_plan(db, rid):
    draft = db.create_household_draft(owner_user_id="11", mode="family", name="Home")
    guardian = db.add_household_member_draft(
        household_draft_id=draft, role="guardian", display_name="Parent", user_id="11"
    )
    child = db.add_household_member_draft(
        household_draft_id=draft, role="dependent", display_name="Child", user_id="22"
    )
    mapping = db.create_relationship_draft(
        household_draft_id=draft, guardian_member_draft_id=guardian, dependent_member_draft_id=child
    )
    db.link_relationship_draft(relationship_draft_id=mapping, relationship_id=rid, status="pending")
    return db.create_guardrail_plan_draft(
        household_draft_id=draft,
        dependent_user_id="22",
        relationship_draft_id=mapping,
        template_id="default-child-safe",
        overrides={"category": "example", "pattern": "synthetic"},
    )


def test_consent_plans_and_revocation_share_the_owner_store(participants):
    client, user = participants
    rid = _create(client)
    owner = resolve_existing_guardian_db_for_user_id(11)
    plan = _queue_plan(owner, rid)
    assert client.get("/relationships?status=pending").json()["total"] == 1
    user.id = 22
    url = f"/relationships/{rid}"
    assert client.get("/relationships?role=dependent&status=pending").json()["total"] == 1
    assert client.get(url).json()["status"] == "pending"
    assert client.get("/dependent/status").json()["supervised"] is False
    assert client.post(url + "/accept").status_code == 200
    assert client.post(url + "/accept").status_code == 400
    assert client.get("/relationships?role=dependent&status=pending").json()["total"] == 0
    assert client.get("/relationships?role=dependent&status=active").json()["items"][0]["id"] == rid
    child = resolve_existing_guardian_db_for_user_id(22)
    assert child.db_path != owner.db_path
    assert child.get_relationship(rid) is None
    assert owner.get_relationship(rid).consent_given_by_dependent
    assert owner.get_guardrail_plan_draft(plan)["status"] == "active"
    assert client.get("/dependent/status").json()["guardians"] == [
        {
            "relationship_id": rid,
            "relationship_type": "parent",
            "monitoring_active": True,
            "policy_count": 1,
            "categories": ["example"],
        }
    ]
    disabled = owner.create_governance_policy(owner_user_id="11", name="Paused", enabled=False)
    owner.create_policy(relationship_id=rid, pattern="paused", governance_policy_id=disabled.id)
    engine = SupervisedPolicyEngine(child)
    assert engine.check_text("paused", "22").action == "pass"
    assert engine.check_text("synthetic", "22").action == "block"
    assert client.get(f"/audit/{rid}").status_code in (403, 404)
    assert client.post(url + "/suspend").status_code in (403, 404)
    user.id = 11
    assert client.get("/relationships?status=active").json()["total"] == 1
    assert client.post(url + "/suspend").status_code == 200
    user.id = 22
    assert client.get("/dependent/status").json()["supervised"] is False
    user.id = 11
    assert client.post(url + "/reactivate").status_code == 200
    user.id = 22
    assert client.post(url + "/dissolve").status_code == 200
    assert client.get("/dependent/status").json()["supervised"] is False
    assert client.post(url + "/accept").status_code == 400
    assert owner.get_relationship(rid).status == "dissolved"
    assert engine.check_text("synthetic", "22").action == "pass"
    user.id = 11
    entries = client.get(f"/audit/{rid}").json()["items"]
    assert {e["action"] for e in entries if e["actor_user_id"] == "22"} == {
        "wizard_plan_materialized",
        "relationship_accepted",
        "relationship_dissolved",
    }


def test_hidden_monitoring_and_unrelated_accounts(participants, monkeypatch):
    client, user = participants
    rid = _create(client, visible=False)
    user.id = 33
    other = _create(client)
    user.id = 22
    assert client.post(f"/relationships/{rid}/accept").status_code == 200
    assert client.get("/relationships?role=dependent").json()["total"] == 2
    assert client.get("/dependent/status").json()["guardians"] == [
        {"relationship_id": rid, "relationship_type": "parent"}
    ]
    opened = set()
    connect = GuardianDB._connect

    def track(db):
        opened.add(db.db_path)
        return connect(db)

    monkeypatch.setattr(GuardianDB, "_connect", track)
    assert client.get(f"/relationships/{other}").status_code == 200
    assert str(DatabasePaths.resolve_guardian_db_path(11)) not in opened
    opened.clear()
    user.id = 44
    assert client.get("/relationships?role=dependent").json()["total"] == 0
    assert client.get("/dependent/status").json()["supervised"] is False
    assert client.get(f"/relationships/{rid}").status_code == 404
    for action in ("accept", "dissolve", "suspend", "reactivate"):
        assert client.post(f"/relationships/{other}/{action}").status_code == 404
    assert opened == {str(DatabasePaths.resolve_guardian_db_path(44))}


@pytest.mark.parametrize("offline", [True, False])
def test_pre_index_owner_records_are_discoverable(tmp_path, monkeypatch, offline):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    legacy = GuardianDB(str(tmp_path / "pre-index.db"))
    rel = legacy.create_relationship("11", "22")
    owner_path = DatabasePaths.get_guardian_db_path(11)
    (tmp_path / "pre-index.db").rename(owner_path)
    legacy = GuardianDB(str(owner_path))
    app = FastAPI()
    app.include_router(router)
    user = User(id=22, username="dependent")
    app.dependency_overrides[get_request_user] = lambda: user
    with TestClient(app) as client:
        assert client.get("/relationships?role=dependent").json()["total"] == 0
        if offline:
            from tldw_Server_API.app.core.DB_Management.guardian_relationship_index import backfill_owner

            backfill_owner(11)
            backfill_owner(11)
        else:
            user.id = 11
            assert client.get("/relationships").json()["total"] == 1
            user.id = 22
        assert client.get("/relationships?role=dependent").json()["total"] == 1
        assert client.post(f"/relationships/{rel.id}/accept").status_code == 200
    assert legacy.get_relationship(rel.id).status == "active"


def test_stale_index_cannot_authorize_a_different_dependent(participants, tmp_path):
    client, user = participants
    rid = _create(client)
    with closing(sqlite3.connect(tmp_path / "guardian_relationship_index.db")) as index, index:
        index.execute("UPDATE participants SET dependent = '33'")
    user.id = 33
    assert client.get("/relationships?role=dependent").json()["total"] == 0
    assert client.post(f"/relationships/{rid}/accept").status_code == 404
    assert resolve_existing_guardian_db_for_user_id(11).get_relationship(rid).status == "pending"


def test_failed_registration_rolls_back_relationship(participants, tmp_path):
    client, user = participants
    _create(client)
    with closing(sqlite3.connect(tmp_path / "guardian_relationship_index.db")) as index, index:
        index.execute(
            """CREATE TRIGGER reject BEFORE INSERT ON participants
               BEGIN SELECT RAISE(ABORT, 'registration failed'); END"""
        )
    owner = resolve_existing_guardian_db_for_user_id(user.id)
    with pytest.raises(ValueError):
        owner.create_relationship("11", "33")
    assert owner.get_relationships_for_dependent("33") == []


def test_gateway_moderation_enforces_owner_policy_without_dependent_guardian_db(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation import gateway_hooks
    from tldw_Server_API.app.core.Moderation.moderation_service import ModerationPolicy

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr("tldw_Server_API.app.core.feature_flags.is_guardian_enabled", lambda: True)
    with gateway_hooks._GUARDIAN_LOCK:
        gateway_hooks._GUARDIAN_ENGINES.clear()
        gateway_hooks._GUARDIAN_MISSING.clear()
    try:
        owner = GuardianDB(str(DatabasePaths.get_guardian_db_path(11)))
        rel = owner.create_relationship("11", "22")
        owner.accept_relationship(rel.id)
        owner.create_policy(relationship_id=rel.id, category="custom", pattern="forbidden-secret", action="block")

        dependent_db_path = DatabasePaths.resolve_guardian_db_path(22)
        unrelated_db_path = DatabasePaths.resolve_guardian_db_path(44)
        assert not dependent_db_path.exists()
        assert not unrelated_db_path.exists()

        base_policy = ModerationPolicy(enabled=False, input_enabled=True, output_enabled=True, block_patterns=[])
        overlaid = gateway_hooks._with_guardian(base_policy, 22)
        assert overlaid.enabled is True
        assert any(rule.regex.search("forbidden-secret") for rule in (overlaid.block_patterns or []))
        assert not dependent_db_path.exists()

        unrelated = gateway_hooks._with_guardian(base_policy, 44)
        assert unrelated is base_policy
        assert not unrelated_db_path.exists()
    finally:
        with gateway_hooks._GUARDIAN_LOCK:
            gateway_hooks._GUARDIAN_ENGINES.clear()
            gateway_hooks._GUARDIAN_MISSING.clear()
