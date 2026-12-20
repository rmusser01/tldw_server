"""Exercise the household tracker and batch reminders against the real Guardian database."""

import sqlite3
from itertools import permutations

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management import Guardian_DB as guardian
from tldw_Server_API.tests.Guardian.test_family_wizard_endpoints import client as client

pytestmark = pytest.mark.integration


@pytest.fixture
def household(client: TestClient):
    db = client.app.state.guardian_db
    draft = db.create_household_draft("guardian-1", "family", "Home")
    return db, draft, f"/api/v1/guardian/wizard/drafts/{draft}"


def test_reminders_count_each_member_once_and_preserve_skipped_alias_order(client, household):
    db, draft, path = household

    def member(name, required=True):
        return db.add_household_member_draft(draft, "dependent", name, user_id=name, invite_required=required)

    first, second, third = member("first"), member("second"), member("third")
    email_only = db.add_household_member_draft(draft, "dependent", "Email", email="person@example.org")
    exempt = member("exempt", False)
    guardian_id = db.add_household_member_draft(draft, "guardian", "G", user_id="guardian-1")
    ready = db.create_household_member_invite(draft, first, "guardian_copy")
    terminal = {}
    for status in ("accepted", "expired", "revoked"):
        mid = member(status)
        terminal[status] = mid
        invitation = db.create_household_member_invite(draft, mid, "guardian_copy")
        db.update_household_member_invite_status(invitation, status=status)

    response = client.post(
        f"{path}/invites/resend",
        json={
            "dependent_user_ids": [
                " first ",
                "first",
                "unknown",
                "expired",
                "second",
                "exempt",
                "revoked",
                "accepted",
                " ",
            ],
            "member_draft_ids": [
                third,
                terminal["revoked"],
                third,
                first,
                "missing",
                exempt,
                email_only,
                terminal["expired"],
                f" {first} ",
                guardian_id,
                terminal["accepted"],
            ],
        },
    )
    assert response.status_code == 200  # nosec B101
    assert response.json() == {  # nosec B101
        "household_draft_id": draft,
        "resent_count": 4,
        "skipped_count": 11,
        "resent_user_ids": ["first", "second", "third"],
        "resent_member_draft_ids": [first, second, third, email_only],
        "skipped_user_ids": ["unknown", "expired", "exempt", "revoked", "accepted"],
        "skipped_member_draft_ids": [
            terminal["revoked"],
            "missing",
            exempt,
            terminal["expired"],
            guardian_id,
            terminal["accepted"],
        ],
    }
    rows = db.list_household_member_invites(draft)
    assert sum(row["resend_count"] for row in rows) == 4  # nosec B101
    assert db.get_household_member_invite(ready)["resend_count"] == 1  # nosec B101
    for mid in (first, second, third, email_only):
        invite = db.get_latest_household_member_invite_for_member(mid)
        assert (invite["status"], invite["resend_count"]) == ("sent", 1)  # nosec B101
    for status, mid in terminal.items():
        invite = db.get_latest_household_member_invite_for_member(mid)
        assert (invite["status"], invite["resend_count"]) == (status, 0)  # nosec B101
    assert db.get_latest_household_member_invite_for_member(exempt) is None  # nosec B101


def test_unsuccessful_reminder_is_not_retried_by_another_alias(client, household, monkeypatch):
    db, draft, path = household
    member = db.add_household_member_draft(draft, "dependent", "Child", user_id="child")
    db.create_household_member_invite(draft, member, "guardian_copy")
    attempted = []

    def declined(invite_id, **kwargs):
        attempted.append(invite_id)
        return False

    monkeypatch.setattr(db, "update_household_member_invite_status", declined)
    payload = client.post(
        f"{path}/invites/resend", json={"dependent_user_ids": ["child"], "member_draft_ids": [member]}
    ).json()
    assert len(attempted) == 1  # nosec B101
    assert payload["resent_count"] == 0  # nosec B101
    assert payload["skipped_user_ids"] == ["child"]  # nosec B101
    assert payload["skipped_member_draft_ids"] == [member]  # nosec B101
    assert db.get_household_draft(draft)["status"] == "draft"  # nosec B101


def test_tracker_projects_one_latest_row_per_dependent_without_decoding_history(client, household, monkeypatch):
    db, draft, path = household
    expected = {}
    for i in range(20):
        member = db.add_household_member_draft(draft, "dependent", f"Child {i}")
        invite = db.create_household_member_invite(draft, member, "guardian_copy")
        for _ in range(49):
            invite = db.reissue_household_member_invite(invite)
        status = ("ready", "expired", "failed", "accepted")[i % 4]
        db.update_household_member_invite_status(invite, status=status)
        expected[member] = (invite, status)

    assert len(db.list_household_member_invites(draft)) == 1000  # nosec B101
    columns = []
    queries = []
    connect = db._connect

    def observe(cursor, values):
        row = sqlite3.Row(cursor, values)
        fields = set(row.keys())
        if "delivery_channel" in fields:
            columns.append(fields)
        return row

    def tracked_connection():
        connection = connect()
        connection.row_factory = observe
        connection.set_trace_callback(queries.append)
        return connection

    monkeypatch.setattr(db, "_connect", tracked_connection)
    result = client.get(f"{path}/tracker").json()
    assert len(columns) == 20  # nosec B101
    assert sum("guardian_household_member_invites" in sql for sql in queries) == 1  # nosec B101
    assert all(  # nosec B101
        fields
        == {
            "id",
            "member_draft_id",
            "status",
            "delivery_channel",
            "delivery_target",
            "last_sent_at",
            "accepted_at",
            "expires_at",
        }
        for fields in columns
    )
    assert (result["active_count"], result["pending_count"], result["failed_count"]) == (0, 15, 5)  # nosec B101
    cues = {
        "ready": (["invite_pending_acceptance"], ["resend_invite"]),
        "expired": (["invite_expired"], ["reissue_invite"]),
        "failed": (["invite_failed"], ["reissue_invite"]),
        "accepted": ([], []),
    }
    for row in result["items"]:
        assert (row["invite_id"], row["invite_status"]) == expected[row["member_draft_id"]]  # nosec B101
        assert (row["blocker_codes"], row["available_actions"]) == cues[row["invite_status"]]  # nosec B101


@pytest.mark.parametrize("expires_at", ["2026-01-01T01:00:01+01:00", "invalid"])
def test_tracker_shows_reissue_when_sent_invite_is_no_longer_valid(client, household, monkeypatch, expires_at):
    db, draft, path = household
    member = db.add_household_member_draft(draft, "dependent", "One")
    monkeypatch.setattr(guardian, "_utcnow_iso", lambda: "2026-01-01T00:00:00+00:00")
    invite = db.create_household_member_invite(draft, member, "guardian_copy")
    db.update_household_member_invite_status(invite, status="sent", expires_at=expires_at)
    monkeypatch.setattr(guardian, "_utcnow_iso", lambda: "2026-01-01T00:00:01+00:00")
    row = client.get(f"{path}/tracker").json()["items"][0]
    assert row["invite_status"] == "expired"  # nosec B101
    assert row["available_actions"] == ["reissue_invite"]  # nosec B101


def test_tied_replacement_wins_and_unprovisioned_member_remains_visible(client, household, monkeypatch):
    db, draft, path = household
    member = db.add_household_member_draft(draft, "dependent", "One")
    missing = db.add_household_member_draft(draft, "dependent", "Two")
    monkeypatch.setattr(guardian, "_utcnow_iso", lambda: "2026-01-01T00:00:00+00:00")
    previous = db.create_household_member_invite(draft, member, "guardian_copy")
    replacement = db.reissue_household_member_invite(previous)
    rows = {row["member_draft_id"]: row for row in client.get(f"{path}/tracker").json()["items"]}
    assert rows[member]["invite_id"] == replacement  # nosec B101
    assert rows[member]["available_actions"] == ["resend_invite"]  # nosec B101
    assert rows[missing]["invite_id"] is None  # nosec B101
    assert rows[missing]["available_actions"] == ["provision_invite"]  # nosec B101
    assert db.get_household_member_invite(previous)["status"] == "revoked"  # nosec B101
    assert len(db.list_household_member_invites(draft, member)) == 2  # nosec B101


@pytest.mark.parametrize("order", list(permutations(["active", "queued", "failed"])))
def test_tracker_counts_members_across_repeated_templates_and_summary_counts_plans(client, household, order):
    db, draft, path = household
    parent = db.add_household_member_draft(draft, "guardian", "G", user_id="guardian-1")

    def plans(name, statuses):
        mid = db.add_household_member_draft(draft, "dependent", name, user_id=name, invite_required=False)
        relationship = db.create_relationship_draft(draft, parent, mid)
        ids = {}
        for status in statuses:
            plan = db.create_guardrail_plan_draft(draft, relationship, "same-template", mid, name)
            db.update_guardrail_plan_draft_status(plan, status)
            ids[status] = plan
        return ids

    mixed = plans("mixed", order)
    waiting = plans("waiting", ["queued", "active"])
    plans("active", ["active"])
    plans("none", [])
    plans("failed", ["failed"])
    tracker = client.get(f"{path}/tracker").json()
    rows = {row["display_name"]: row for row in tracker["items"]}
    assert rows["mixed"]["plan_status"] == "failed"  # nosec B101
    assert rows["mixed"]["plan_draft_id"] == mixed["failed"]  # nosec B101
    assert rows["mixed"]["blocker_codes"] == ["plan_waiting_for_acceptance"]  # nosec B101
    assert rows["mixed"]["available_actions"] == ["review_template"]  # nosec B101
    assert rows["waiting"]["plan_draft_id"] == waiting["queued"]  # nosec B101
    assert rows["none"]["plan_status"] is None  # nosec B101
    assert (tracker["active_count"], tracker["pending_count"], tracker["failed_count"]) == (1, 2, 2)  # nosec B101
    summary = client.get(f"{path}/activation-summary").json()
    assert (summary["active_count"], summary["pending_count"], summary["failed_count"]) == (3, 2, 2)  # nosec B101
