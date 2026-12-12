"""Expiry, admission, and lifecycle checks using the private admin JSON store."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_user
from tldw_Server_API.app.services import admin_system_ops_service as ops

NOW = datetime(2030, 3, 1, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def invitation_store(tmp_path, monkeypatch):
    """Use a frozen clock so no time elapses between a list and a transition."""

    class Clock(datetime):
        instant = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.instant.astimezone(tz)

    monkeypatch.setattr(ops, "datetime", Clock)
    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "system_ops.json")


def invitation(index, *, seconds=60, status="pending"):
    return {
        "id": str(index),
        "email": f"person{index}@example.com",
        "role": "user",
        "status": status,
        "token": f"test-{index}",
        "expires_at": (NOW + timedelta(seconds=seconds)).isoformat(),
    }


def seed(records):
    with ops._locked_store(write=True) as store:
        store["invitations"] = records


def test_two_hundred_elapsed_records_allow_replacement_without_prior_read():
    seed([invitation(i, seconds=-1) for i in range(200)])
    new = ops.create_invitation(email="person0@example.com")
    assert [row["id"] for row in ops.list_invitations(status="pending")] == [new["id"]]
    assert len(ops.list_invitations(status="expired")) == 200


@pytest.mark.parametrize("seconds", [-1, 0])
def test_elapsed_invitation_has_one_status_across_reads_and_writes(seconds):
    record = invitation(0, seconds=seconds)
    seed([record])
    assert ops.list_invitations(status="pending") == []
    assert ops.get_invitation_by_token(token=record["token"])["status"] == "expired"
    assert ops.update_invitation_email_status(invitation_id="0", email_sent=True)["status"] == "expired"
    for transition in (ops.resend_invitation, ops.accept_invitation, ops.revoke_invitation):
        with pytest.raises(ValueError, match="^not_pending$"):
            transition(invitation_id="0")
    assert ops.get_invitation_by_token(token=record["token"])["status"] == "expired"
    assert ops.create_invitation(email="person0@example.com")["status"] == "pending"


@pytest.mark.parametrize(
    ("deadline", "expected"),
    [
        ("2030-03-01T13:00:00+01:00", "expired"),
        ("2030-03-01T12:00:00.000001Z", "pending"),
        ("2030-03-01T12:00:00", "expired"),
        (None, "pending"),
        ("invalid", "expired"),
    ],
)
def test_deadline_interpretation_is_shared_by_listing_and_admission(deadline, expected):
    seed([{**invitation(0), "expires_at": deadline}])
    assert ops.list_invitations()[0]["status"] == expected
    if expected == "expired":
        assert ops.create_invitation(email="person0@example.com")["status"] == "pending"
    else:
        with pytest.raises(ValueError, match="^duplicate_pending_invitation$"):
            ops.create_invitation(email="PERSON0@example.com")


def test_missing_status_is_never_a_redeemable_invitation():
    malformed = invitation("broken")
    del malformed["status"]
    seed([invitation(i) for i in range(199)] + [malformed])
    assert len(ops.list_invitations(status="pending")) == 199
    assert ops.get_invitation_by_token(token=malformed["token"]) is None
    for transition in (ops.resend_invitation, ops.accept_invitation, ops.revoke_invitation):
        with pytest.raises(ValueError, match="^not_pending$"):
            transition(invitation_id=malformed["id"])
    assert ops.create_invitation(email=malformed["email"])["status"] == "pending"


def test_expiry_during_lock_wait_releases_both_capacity_and_email(monkeypatch):
    seed([invitation(i) for i in range(199)] + [invitation(199, seconds=1)])
    locked_store = ops._locked_store

    @contextmanager
    def advance_on_acquisition(*args, **kwargs):
        with locked_store(*args, **kwargs) as store:
            ops.datetime.instant = NOW + timedelta(seconds=1)
            yield store

    monkeypatch.setattr(ops, "_locked_store", advance_on_acquisition)
    result = ops.create_invitation(email="person199@example.com")
    assert result["created_at"] == (NOW + timedelta(seconds=1)).isoformat()


def test_mixed_store_allows_one_concurrent_admission_and_preserves_history():
    history = [invitation(status, seconds=-1, status=status) for status in ("accepted", "revoked", "expired")]
    seed([invitation(i) for i in range(199)] + [invitation(199, seconds=0), *history])
    start = Barrier(2)

    def admit(index):
        start.wait(timeout=10)
        try:
            return ops.create_invitation(email=f"new{index}@example.com")["status"]
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(admit, range(2))) == ["pending", "too_many_pending_invitations"]
    assert len(ops.list_invitations(status="pending")) == 200
    with ops._locked_store() as store:
        assert store["invitations"][200:203] == history


@pytest.mark.integration
def test_full_store_rejects_new_email_and_preserves_duplicate_precedence():
    seed([invitation(i) for i in range(200)])
    app = FastAPI()
    app.include_router(admin_user.router)
    app.dependency_overrides[admin_user.get_auth_principal] = lambda: object()
    with TestClient(app) as client:
        response = client.post("/users/invite", json={"email": "fresh@example.com"})
        assert (response.status_code, response.json()) == (
            429,
            {"detail": "Too many pending invitations. Please revoke some before creating new ones."},
        )
        response = client.post("/users/invite", json={"email": "PERSON199@example.com"})
        assert (response.status_code, response.json()) == (
            409,
            {"detail": "A pending invitation already exists for this email address."},
        )
    assert len(ops.list_invitations(status="pending")) == 200
