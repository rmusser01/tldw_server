"""Deterministic activity-clock coverage for Persona runtime capacity."""

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.Persona import session_manager

pytestmark = pytest.mark.unit


@pytest.fixture
def clock(monkeypatch):
    """Freeze only the manager's clock, without changing process time."""

    class Clock(datetime):
        current = datetime(2026, 12, 3, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

        @classmethod
        def advance(cls):
            cls.current += timedelta(seconds=1)

    monkeypatch.setattr(session_manager, "datetime", Clock)
    return Clock


@pytest.mark.parametrize("replacement_id", [None, "replacement"])
def test_same_tick_creation_retains_new_runtime_and_refuses_late_publication(clock, replacement_id):
    manager = session_manager.SessionManager(max_sessions_per_user=1)
    original = manager.create("owner", "persona", resume_session_id="original")

    replacement = manager.create("owner", "persona", resume_session_id=replacement_id)

    assert original.updated_at == replacement.updated_at == clock.current
    assert manager.get(replacement.session_id) is replacement
    assert manager.get(original.session_id) is None
    assert not manager.publish_transcript(
        user_id="owner",
        snapshot={
            "session_id": original.session_id,
            "persona_id": "persona",
            "revision": 1,
            "turns": [manager.prepare_turn(role="assistant", content="late")],
        },
    )
    assert manager.get(original.session_id) is None


def test_same_tick_capacity_keeps_newest_insertions(clock):
    manager = session_manager.SessionManager(max_sessions_per_user=2)
    first = manager.create("owner", "persona", resume_session_id="first")
    second = manager.create("owner", "persona", resume_session_id="second")

    third = manager.create("owner", "persona", resume_session_id="third")

    assert first.updated_at == second.updated_at == third.updated_at == clock.current
    assert manager.get(first.session_id) is None
    assert manager.get(second.session_id) is second
    assert manager.get(third.session_id) is third


def test_actual_activity_recency_precedes_insertion_order(clock):
    manager = session_manager.SessionManager(max_sessions_per_user=2)
    first = manager.create("owner", "persona", resume_session_id="first")
    clock.advance()
    second = manager.create("owner", "persona", resume_session_id="second")
    clock.advance()
    assert manager.create("owner", "persona", resume_session_id="first") is first
    clock.advance()

    third = manager.create("owner", "persona", resume_session_id="third")

    assert third.updated_at > first.updated_at > second.updated_at
    assert manager.get(first.session_id) is first
    assert manager.get(second.session_id) is None
    assert manager.get(third.session_id) is third


def test_capacity_never_evicts_another_owner(clock):
    manager = session_manager.SessionManager(max_sessions_per_user=1)
    original = manager.create("owner", "persona", resume_session_id="original")
    other = manager.create("other-owner", "persona", resume_session_id="other")
    clock.advance()

    replacement = manager.create("owner", "persona", resume_session_id="replacement")

    assert manager.get(original.session_id) is None
    assert manager.get(replacement.session_id) is replacement
    assert manager.get(other.session_id) is other


def test_resume_retains_owner_and_persona_checks_with_a_frozen_clock(clock):
    manager = session_manager.SessionManager(max_sessions_per_user=1)
    original = manager.create("owner", "persona", resume_session_id="original")

    with pytest.raises(ValueError, match="ownership mismatch"):
        manager.create("other-owner", "persona", resume_session_id="original")
    with pytest.raises(ValueError, match="persona mismatch"):
        manager.create("owner", "other-persona", resume_session_id="original")

    assert manager.create("owner", "persona", resume_session_id="original") is original
    assert manager.get(original.session_id) is original


def test_same_tick_retirement_cannot_be_reversed_by_stale_publication(clock):
    manager = session_manager.SessionManager(max_sessions_per_user=1)
    original = manager.create("owner", "persona", resume_session_id="original")
    snapshot = {"session_id": original.session_id, "persona_id": "persona", "revision": 1, "turns": []}
    assert manager.publish_transcript(user_id="owner", snapshot=snapshot)

    assert not manager.publish_transcript(
        user_id="owner",
        snapshot={**snapshot, "turns": [manager.prepare_turn(role="assistant", content="stale")]},
    )
    assert manager.get(original.session_id) is original
    assert original.transcript_retired
    assert manager.list_turns(session_id=original.session_id, user_id="owner") == []
