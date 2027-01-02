"""Household invitation races and recovery across Guardian connections."""

from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import family_wizard as wizard
from tldw_Server_API.app.api.v1.schemas.family_wizard_schemas import (
    HouseholdInviteAcceptClaimRequest,
    HouseholdInviteAcceptRegisterRequest,
    ResendPendingInvitesRequest,
)
from tldw_Server_API.app.core.AuthNZ.exceptions import DuplicateUserError
from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.DB_Management import Guardian_DB as guardian
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Prepare a pending plan and separate database handles on a fixed clock."""
    base = tmp_path / "user_databases"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    monkeypatch.setitem(app_settings, "USER_DB_BASE_DIR", str(base))
    path = str(DatabasePaths.get_guardian_db_path(73))
    db = GuardianDB(path)
    clock = ["2026-01-01T00:00:00+00:00"]
    monkeypatch.setattr(guardian, "_utcnow_iso", lambda: clock[0])
    draft = db.create_household_draft("73", mode="family", name="Home")
    owner = db.add_household_member_draft(draft, "guardian", "Parent", user_id="73")
    member = db.add_household_member_draft(draft, "dependent", "Alex", account_mode="invite_new")
    rel = db.create_relationship_draft(draft, owner, member, status="pending_provisioning")
    plan = db.create_guardrail_plan_draft(draft, rel, "default")
    invite = db.create_household_member_invite(draft, member, "guardian_copy")
    token = db.get_household_member_invite(invite)["invite_token"]
    return SimpleNamespace(
        db=db,
        credential=uuid4().hex,
        clock=clock,
        draft=draft,
        member=member,
        invite=invite,
        token=token,
        plan=plan,
        owner=SimpleNamespace(id="73"),
    )


def _race(home, *actions):
    dbs = [GuardianDB(home.db.db_path) for _ in actions]
    barrier = Barrier(len(actions))

    def attempt(pair):
        action, db = pair
        barrier.wait(timeout=10)
        try:
            return action(db)
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=len(actions)) as pool:
        return list(pool.map(attempt, zip(actions, dbs, strict=True)))


def _claim(home, user_id):
    return wizard.accept_household_invite_claim(
        HouseholdInviteAcceptClaimRequest(token=home.token), user=SimpleNamespace(id=user_id)
    )


def _register(home, service, username="alex"):
    return wizard.accept_household_invite_register(
        HouseholdInviteAcceptRegisterRequest(
            token=home.token,
            username=username,
            email="alex@example.com",
            password=home.credential,
        ),
        registration_service=service,
    )


def test_reissue_race_and_retry_have_one_successor_even_with_same_timestamp(home):
    def rotate(db):
        return wizard.reissue_household_member_invite(home.draft, home.invite, home.owner, db)

    results = _race(home, rotate, rotate)
    ready = [i for i in home.db.list_household_member_invites(home.draft) if i["status"] == "ready"]
    assert len(ready) == 1
    assert any(getattr(result, "id", None) == ready[0]["id"] for result in results)
    assert home.db.get_latest_household_member_invite_for_member(home.member)["id"] == ready[0]["id"]
    assert home.db.get_household_member_invite(home.invite)["status"] == "revoked"
    assert not home.db.update_household_member_invite_status(home.invite, status="sent")
    assert len(home.db.list_household_member_invites(home.draft)) == 2


def test_rotation_failure_leaves_original_redeemable(home):
    with closing(sqlite3.connect(home.db.db_path)) as conn:
        conn.execute("""CREATE TRIGGER reject_rotation BEFORE INSERT ON guardian_household_member_invites
                        BEGIN SELECT RAISE(ABORT, 'replacement failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="replacement failed"):
        home.db.reissue_household_member_invite(home.invite)
    assert _claim(home, "child").user_id == "child"


def test_each_successful_resend_counts_once(home):
    def resend(db):
        return wizard.resend_household_member_invite(home.draft, home.invite, home.owner, db)

    results = _race(home, *([resend] * 6))
    assert sorted(item.resend_count for item in results) == list(range(1, 7))
    assert home.db.get_household_member_invite(home.invite)["resend_count"] == 6


def test_batch_deduplicates_the_same_member_in_both_lists(home):
    member = home.db.add_household_member_draft(home.draft, "dependent", "Pat", user_id="pat")
    body = ResendPendingInvitesRequest(member_draft_ids=[member], dependent_user_ids=["pat"])
    result = wizard.resend_pending_invites(home.draft, body, home.owner, home.db)
    assert result.resent_count == 1
    assert home.db.get_latest_household_member_invite_for_member(member)["resend_count"] == 1


def test_claim_race_cannot_overwrite_terminal_state(home):
    results = _race(home, lambda db: _claim(home, "alex"), lambda db: _claim(home, "pat"))
    assert results.count(410) == 1
    winner = next(r for r in results if r != 410)
    assert home.db.get_household_member_draft(home.member)["user_id"] == winner.user_id
    assert home.db.get_guardrail_plan_draft(home.plan)["dependent_user_id"] == winner.user_id
    assert [r.dependent_user_id for r in home.db.get_relationships_for_guardian("73")] == [winner.user_id]
    assert not home.db.update_household_member_invite_status(home.invite, status="sent")
    with pytest.raises(HTTPException) as exc:
        wizard.reissue_household_member_invite(home.draft, home.invite, home.owner, home.db)
    assert exc.value.status_code == 409


@pytest.mark.parametrize("expiry", ["2026-01-01T01:00:01+01:00", "invalid"])
def test_expiry_prevents_resend_claim_and_registration(home, expiry):
    home.db.update_household_member_invite_status(home.invite, status="sent", expires_at=expiry)
    home.clock[0] = "2026-01-01T00:00:01+00:00"
    assert wizard.preview_household_invite(home.token).invite_status == "expired"
    service = _Registrations()
    for attempt, expected in [
        (lambda: _claim(home, "pat"), 410),
        (lambda: asyncio.run(_register(home, service)), 410),
        (lambda: wizard.resend_household_member_invite(home.draft, home.invite, home.owner, home.db), 409),
    ]:
        with pytest.raises(HTTPException) as exc:
            attempt()
        assert exc.value.status_code == expected
    assert service.calls == 0


class _Registrations:
    def __init__(self):
        self.calls = 0
        self.account = None

    async def register_user(self, **kwargs):
        self.calls += 1
        self.account = kwargs.get("reserved_user_uuid")
        return {"user_id": "new-child"}

    async def registered_user_id(self, reserved_user_uuid, **credentials):
        if reserved_user_uuid and self.account == reserved_user_uuid:
            return "new-child"
        return None


@pytest.mark.asyncio
async def test_invite_reserves_one_claimant_during_external_registration(home):
    started = asyncio.Event()
    release = asyncio.Event()

    class Delayed(_Registrations):
        async def register_user(self, **kwargs):
            started.set()
            await release.wait()
            return await super().register_user(**kwargs)

    service = Delayed()
    pending = asyncio.create_task(_register(home, service))
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        for attempt in [
            lambda: _claim(home, "other"),
            lambda: wizard.reissue_household_member_invite(home.draft, home.invite, home.owner, home.db),
            lambda: wizard.resend_household_member_invite(home.draft, home.invite, home.owner, home.db),
        ]:
            with pytest.raises(HTTPException) as exc:
                attempt()
            assert exc.value.status_code in (409, 410)
        competitor = _Registrations()
        with pytest.raises(HTTPException) as exc:
            await _register(home, competitor)
        assert exc.value.status_code == 409
        assert competitor.calls == 0
    finally:
        release.set()
        winner = await pending
    assert winner.user_id == "new-child"
    assert service.calls == 1


@pytest.mark.asyncio
async def test_registration_rejection_leaves_token_usable(home):
    class Reject(_Registrations):
        async def register_user(self, **kwargs):
            raise DuplicateUserError("username")

    with pytest.raises(HTTPException) as exc:
        await _register(home, Reject())
    assert (exc.value.status_code, exc.value.detail) == (409, "Username or email already exists.")
    assert _claim(home, "existing").user_id == "existing"


@pytest.mark.asyncio
async def test_lost_registration_response_recovers_only_reserved_uuid(home):
    class Lost(_Registrations):
        async def register_user(self, **kwargs):
            await super().register_user(**kwargs)
            raise TimeoutError("lost registration response")

    service = Lost()
    with pytest.raises(TimeoutError):
        await _register(home, service)
    with pytest.raises(HTTPException) as exc:
        await _register(home, service, "different")
    assert exc.value.status_code == 409
    assert (await _register(home, service)).user_id == "new-child"
    assert service.calls == 1


@pytest.mark.asyncio
async def test_failure_after_materialization_rolls_back_local_work_and_resumes(home, monkeypatch):
    service = _Registrations()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("late failure")

        patch.setattr(GuardianDB, "update_household_draft", fail)
        with pytest.raises(RuntimeError, match="late failure"):
            await _register(home, service)
    assert home.db.get_relationships_for_guardian("73") == []
    assert home.db.get_guardrail_plan_draft(home.plan)["status"] == "queued"
    assert home.db.get_household_member_draft(home.member)["user_id"] is None
    assert home.db.get_household_member_invite(home.invite)["status"] == "ready"
    result = await _register(home, service)
    assert result.materialized_plan_count == 1
    assert len(home.db.get_relationships_for_guardian("73")) == 1
    assert service.calls == 1


def test_cannot_accept_for_a_different_existing_member(home):
    member = home.db.add_household_member_draft(home.draft, "dependent", "Pat", user_id="pat")
    invite = home.db.create_household_member_invite(home.draft, member, "guardian_copy")
    home.token = home.db.get_household_member_invite(invite)["invite_token"]
    with pytest.raises(HTTPException) as exc:
        _claim(home, "other")
    assert exc.value.status_code == 409
    assert _claim(home, "pat").user_id == "pat"


def test_reprovision_cannot_reopen_an_accepted_member(home):
    _claim(home, "pat")
    with pytest.raises(HTTPException) as exc:
        wizard.provision_household_member_invite(home.draft, home.member, home.owner, home.db)
    assert exc.value.status_code == 409
    assert len(home.db.list_household_member_invites(home.draft)) == 1


def test_expired_interrupted_registration_rotates_with_same_binding(home):
    home.db.update_household_member_invite_status(
        home.invite,
        status="ready",
        expires_at="2026-01-01T00:00:01Z",
    )
    prior = home.db.reserve_invite_registration(home.invite, "alex", "alex@example.com")
    home.clock[0] = "2026-01-01T00:05:01Z"
    successor = home.db.reissue_household_member_invite(home.invite)
    current = home.db.reserve_invite_registration(successor, "alex", "alex@example.com")
    assert current.user_uuid == prior.user_uuid
    assert current.retry
    with pytest.raises(HTTPException) as exc:
        _claim(home, "other")
    assert exc.value.status_code == 410


def test_stale_registration_cannot_complete_or_release_newer_attempt(home):
    old = home.db.reserve_invite_registration(home.invite, "alex", "alex@example.com")
    home.clock[0] = "2026-01-01T00:05:00Z"
    new = home.db.reserve_invite_registration(home.invite, "alex", "alex@example.com")
    assert old.user_uuid == new.user_uuid
    home.db.release_invite_registration(old, rejected=True)
    with pytest.raises(guardian.InviteConflict):
        home.db.accept_household_member_invite(home.invite, "first", old)
    assert home.db.get_household_member_invite(home.invite)["status"] == "ready"
    home.db.accept_household_member_invite(home.invite, "second", new)
    assert home.db.get_household_member_invite(home.invite)["status"] == "accepted"


def test_materialization_error_does_not_publish_partial_policy_or_acceptance(home, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("audit write failure")

    with monkeypatch.context() as patch:
        patch.setattr(GuardianDB, "log_action", fail)
        with pytest.raises(HTTPException) as exc:
            _claim(home, "pat")
        assert exc.value.status_code == 500
    assert home.db.get_relationships_for_guardian("73") == []
    assert home.db.get_guardrail_plan_draft(home.plan)["status"] == "queued"
    assert _claim(home, "pat").materialized_plan_count == 1


def test_reissue_and_acceptance_exclude_each_other(home):
    result, rotation = _race(
        home,
        lambda db: _claim(home, "pat"),
        lambda db: wizard.reissue_household_member_invite(home.draft, home.invite, home.owner, db),
    )
    current = home.db.get_household_member_invite(home.invite)
    if current["status"] == "revoked":
        assert result == 410
        assert rotation.status == "ready"
        assert home.db.get_relationships_for_guardian("73") == []
    else:
        assert current["status"] == "accepted"
        assert result.user_id == "pat"
        assert rotation == 409
        assert len(home.db.list_household_member_invites(home.draft)) == 1


def test_legacy_duplicate_cannot_be_resent_after_current_invite_acceptance(home):
    """Old databases may contain two ready invitations issued before serialization."""
    successor = home.db.reissue_household_member_invite(home.invite)
    with closing(sqlite3.connect(home.db.db_path)) as conn, conn:
        conn.execute(
            "UPDATE guardian_household_member_invites SET status = 'ready', revoked_at = NULL WHERE id = ?",
            (home.invite,),
        )
    home.token = home.db.get_household_member_invite(successor)["invite_token"]
    assert _claim(home, "pat").user_id == "pat"
    with pytest.raises(HTTPException) as exc:
        wizard.resend_household_member_invite(home.draft, home.invite, home.owner, home.db)
    assert exc.value.status_code == 409


@pytest.mark.parametrize(
    "failed_write",
    [
        "link_relationship_draft",
        "resolve_household_member_draft_user",
        "update_household_draft",
    ],
)
def test_unapplied_writes_leave_the_token_usable(home, failed_write, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(GuardianDB, failed_write, lambda *args, **kwargs: False)
        with pytest.raises(HTTPException) as exc:
            _claim(home, "pat")
        assert exc.value.status_code == 409
    assert home.db.get_relationships_for_guardian("73") == []
    assert _claim(home, "pat").user_id == "pat"
