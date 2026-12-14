"""End-to-end failure and writer race coverage for household relationship creation."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.family_wizard import save_relationship_mapping
from tldw_Server_API.app.api.v1.schemas.family_wizard_schemas import RelationshipDraftCreate
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.tests.Guardian.test_family_wizard_endpoints import client as client

pytestmark = pytest.mark.integration


@pytest.fixture
def home(client: TestClient):
    """Keep unrelated historical runtime and wizard rows around every attempt."""
    db = client.app.state.guardian_db
    draft = db.create_household_draft("guardian-1", "family", "Home")
    guardian = db.add_household_member_draft(draft, "guardian", "Guardian", user_id="guardian-1")
    dependent = db.add_household_member_draft(draft, "dependent", "New", user_id="child")
    prior = db.add_household_member_draft(draft, "dependent", "Earlier", user_id="earlier")
    runtime = db.create_relationship("guardian-1", "earlier")
    mapping = db.create_relationship_draft(draft, guardian, prior)
    db.link_relationship_draft(mapping, runtime.id)
    payload = {
        "guardian_member_draft_id": guardian,
        "dependent_member_draft_id": dependent,
        "dependent_visible": False,
        "relationship_type": "legal_guardian",
    }
    return SimpleNamespace(
        db=db,
        draft=draft,
        payload=payload,
        endpoint=f"/api/v1/guardian/wizard/drafts/{draft}/relationships",
        history=db.get_relationship_draft(mapping),
        runtime=runtime,
    )


def check_link(home, created):
    """The linked pair and all older records survive together."""
    drafts = {row["id"]: row for row in home.db.list_relationship_drafts(home.draft)}
    relationships = {row.id: row for row in home.db.get_relationships_for_guardian("guardian-1")}
    assert set(drafts) == {home.history["id"], created["id"]}  # nosec B101
    assert drafts[home.history["id"]] == home.history  # nosec B101
    assert set(relationships) == {home.runtime.id, created["relationship_id"]}  # nosec B101
    assert relationships[home.runtime.id] == home.runtime  # nosec B101
    linked_id = drafts[created["id"]]["relationship_id"]
    assert linked_id == created["relationship_id"]  # nosec B101
    linked = relationships[linked_id]
    assert (linked.status, linked.dependent_user_id) == ("pending", "child")  # nosec B101
    assert linked.relationship_type == created["relationship_type"] == "legal_guardian"  # nosec B101
    assert linked.dependent_visible is created["dependent_visible"] is False  # nosec B101


@pytest.mark.parametrize(
    ("trigger", "expected_status"),
    [
        (
            """CREATE TRIGGER reject_mapping BEFORE INSERT ON guardian_relationship_drafts
            BEGIN SELECT RAISE(ABORT, 'mapping refused'); END""",
            409,
        ),
        (
            """CREATE TRIGGER reject_mapping BEFORE UPDATE OF relationship_id ON guardian_relationship_drafts
            BEGIN SELECT RAISE(ABORT, 'link refused'); END""",
            500,
        ),
        (
            """CREATE TRIGGER reject_mapping BEFORE UPDATE OF relationship_id ON guardian_relationship_drafts
            BEGIN SELECT RAISE(IGNORE); END""",
            500,
        ),
        (
            """CREATE TRIGGER reject_mapping AFTER UPDATE OF relationship_id ON guardian_relationship_drafts
            BEGIN DELETE FROM guardian_relationship_drafts WHERE id = NEW.id; END""",
            500,
        ),
        (
            """CREATE TRIGGER reject_mapping BEFORE INSERT ON guardian_relationships
            BEGIN SELECT RAISE(IGNORE); END""",
            500,
        ),
    ],
    ids=["mapping-aborted", "link-aborted", "link-ignored", "mapping-lost", "runtime-ignored"],
)
def test_failed_insert_or_link_rolls_back_both_records_and_retry_works(home, client, trigger, expected_status):
    with closing(home.db._connect()) as connection:
        connection.execute(trigger)
        with TestClient(client.app, raise_server_exceptions=False) as api:
            response = api.post(home.endpoint, json=home.payload)
        assert response.status_code == expected_status  # nosec B101
        assert home.db.get_relationships_for_guardian("guardian-1") == [home.runtime]  # nosec B101
        assert home.db.list_relationship_drafts(home.draft) == [home.history]  # nosec B101
        connection.execute("DROP TRIGGER reject_mapping")
    retry = client.post(home.endpoint, json=home.payload)
    assert retry.status_code == 201  # nosec B101
    check_link(home, retry.json())


def test_two_independent_writers_have_one_linked_winner_and_one_conflict(home, client):
    handles = [GuardianDB(home.db.db_path), GuardianDB(home.db.db_path)]
    start = Barrier(2)

    def create(db):
        start.wait(timeout=10)
        try:
            return save_relationship_mapping(
                home.draft, RelationshipDraftCreate(**home.payload), SimpleNamespace(id="guardian-1"), db
            ).model_dump()
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(create, handles))
    assert outcomes.count(409) == 1  # nosec B101
    winner = next(row for row in outcomes if isinstance(row, dict))
    conflict = client.post(home.endpoint, json={**home.payload, "relationship_type": "institutional"})
    assert conflict.status_code == 409  # nosec B101
    check_link(home, winner)


def test_existing_incompatible_relationship_is_never_reassigned(home, client):
    prior = home.db.create_relationship("guardian-1", "child", relationship_type="institutional")
    response = client.post(home.endpoint, json=home.payload)
    assert response.status_code == 409  # nosec B101
    assert home.db.get_relationship(prior.id) == prior  # nosec B101
    assert home.db.list_relationship_drafts(home.draft) == [home.history]  # nosec B101


def test_validation_and_invite_first_branch_preserve_history(home, client):
    db = home.db
    role = db.add_household_member_draft(home.draft, "caregiver", "Helper", user_id="helper")
    wrong = db.add_household_member_draft(home.draft, "guardian", "Other", user_id="other")
    other = db.create_household_draft("other", "family", "Elsewhere")
    foreign = db.add_household_member_draft(other, "dependent", "Elsewhere", user_id="foreign")
    assert client.post(home.endpoint.replace(home.draft, other), json=home.payload).status_code == 403  # nosec B101
    for field, bad_id, code in (
        ("guardian_member_draft_id", role, 400),
        ("dependent_member_draft_id", role, 400),
        ("guardian_member_draft_id", wrong, 403),
        ("dependent_member_draft_id", foreign, 404),
    ):
        assert client.post(home.endpoint, json={**home.payload, field: bad_id}).status_code == code  # nosec B101
    invited = db.add_household_member_draft(home.draft, "dependent", "Invited", account_mode="invite_new")
    payload = {**home.payload, "dependent_member_draft_id": invited}
    response = client.post(home.endpoint, json=payload)
    assert response.status_code == 201  # nosec B101
    assert response.json()["status"] == "pending_provisioning"  # nosec B101
    assert response.json()["relationship_id"] is None  # nosec B101
    assert client.post(home.endpoint, json=payload).status_code == 409  # nosec B101
    assert db.get_relationships_for_guardian("guardian-1") == [home.runtime]  # nosec B101
    assert db.get_relationship_draft(home.history["id"]) == home.history  # nosec B101
