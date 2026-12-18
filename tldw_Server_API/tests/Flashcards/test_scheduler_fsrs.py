import json
from datetime import timedelta
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.Flashcards.scheduler_fsrs import (
    FsrsSettingsError,
    _load_fsrs_state,
    bootstrap_fsrs_state,
    build_fsrs_next_interval_previews,
    get_default_fsrs_settings,
    normalize_fsrs_settings,
    simulate_fsrs_review_transition,
)
from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import parse_iso_datetime


def test_default_fsrs_settings_are_stable():
    settings = get_default_fsrs_settings()

    assert settings["target_retention"] == pytest.approx(0.9)
    assert settings["maximum_interval_days"] == 36500
    assert settings["enable_fuzz"] is False


def test_normalize_fsrs_settings_fills_defaults_and_validates_ranges():
    settings = normalize_fsrs_settings({"target_retention": 0.85})

    assert settings["target_retention"] == pytest.approx(0.85)
    assert settings["maximum_interval_days"] == 36500
    assert settings["enable_fuzz"] is False

    with pytest.raises(ValueError):
        normalize_fsrs_settings({"target_retention": 1.2})


def test_normalize_fsrs_settings_wraps_invalid_json_as_domain_error():
    with pytest.raises(FsrsSettingsError):
        normalize_fsrs_settings("{not-valid-json")


def test_load_fsrs_state_logs_and_bootstraps_when_json_is_corrupt():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {
        "uuid": "fsrs-card-corrupt",
        "interval_days": 12,
        "repetitions": 7,
        "lapses": 1,
        "last_reviewed_at": "2026-03-01T00:00:00Z",
        "due_at": "2026-03-13T00:00:00Z",
        "queue_state": "review",
        "scheduler_state_json": "{bad-json",
    }

    with patch("tldw_Server_API.app.core.Flashcards.scheduler_fsrs.logger.warning") as warning:
        state = _load_fsrs_state(card, now)

    warning.assert_called_once()
    assert state["stability"] > 0
    assert state["last_reviewed_at"] == "2026-03-01T00:00:00Z"


def test_bootstrap_fsrs_state_from_existing_card_snapshot():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {
        "interval_days": 12,
        "repetitions": 7,
        "lapses": 1,
        "last_reviewed_at": "2026-03-01T00:00:00Z",
        "due_at": "2026-03-13T00:00:00Z",
        "queue_state": "review",
    }

    state = bootstrap_fsrs_state(card, now=now)

    assert state["stability"] > 0
    assert 1.0 <= state["difficulty"] <= 10.0
    assert 0.0 < state["retrievability"] <= 1.0
    assert state["last_reviewed_at"] == "2026-03-01T00:00:00Z"


def test_simulate_fsrs_review_transition_returns_shared_compatibility_fields():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {
        "uuid": "fsrs-card-1",
        "queue_state": "review",
        "interval_days": 10,
        "repetitions": 5,
        "lapses": 0,
        "ef": 2.5,
        "last_reviewed_at": "2026-03-03T00:00:00Z",
        "due_at": "2026-03-13T00:00:00Z",
        "scheduler_state_json": "{}",
    }

    result = simulate_fsrs_review_transition(card, None, 3, now=now)

    assert result["queue_state"] == "review"
    assert result["interval_days"] >= 10
    assert result["repetitions"] == 6
    assert result["due_at"] == "2026-04-16T00:00:00.000Z"

    state = json.loads(result["scheduler_state_json"])
    assert state["stability"] >= 10.0
    assert state["difficulty"] >= 1.0


def test_build_fsrs_next_interval_previews_returns_all_ratings():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {
        "uuid": "fsrs-card-2",
        "queue_state": "review",
        "interval_days": 7,
        "repetitions": 3,
        "lapses": 0,
        "ef": 2.5,
        "last_reviewed_at": "2026-03-06T00:00:00Z",
        "due_at": "2026-03-13T00:00:00Z",
        "scheduler_state_json": "{}",
    }

    previews = build_fsrs_next_interval_previews(card, None, now=now)

    assert set(previews.keys()) == {"again", "hard", "good", "easy"}
    assert previews["again"] == "1 day"
    assert previews["hard"] == "17 days"
    assert previews["good"] == "24 days"
    assert previews["easy"] == "1 mo"


@pytest.mark.parametrize(
    ("rating", "retention", "stability", "elapsed", "days", "next_s", "next_d"),
    [
        (0, 0.90, 10, 10, 1, 1.391986973, 8.341762369),
        (2, 0.90, 10, 10, 23, 23.246875110, 6.665995369),
        (3, 0.90, 10, 10, 32, 32.026729482, 4.990228369),
        # Existing API clients can also send 1 and 4, historically treated as Good.
        (1, 0.90, 10, 10, 32, 32.026729482, 4.990228369),
        (4, 0.90, 10, 10, 32, 32.026729482, 4.990228369),
        (5, 0.90, 10, 10, 51, 51.253861647, 3.314461369),
        (3, 0.80, 10, 10, 106, 32.026729482, 4.990228369),
        (3, 0.95, 10, 10, 13, 32.026729482, 4.990228369),
        (3, 0.90, 30, 10, 53, 52.942582196, 4.990228369),
        (3, 0.90, 10, 0, 10, 10.0, 4.990228369),
    ],
)
def test_review_vectors_from_py_fsrs_6_3_3(rating, retention, stability, elapsed, days, next_s, next_d):
    """Reference Card(state=Review), Scheduler(relearning_steps=(), enable_fuzzing=False)."""
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    previous_review = (now - timedelta(days=elapsed)).isoformat()
    card = {
        "uuid": "vector",
        "interval_days": 7,
        "last_reviewed_at": previous_review,
        "scheduler_state_json": json.dumps({"stability": stability, "difficulty": 5, "retrievability": 0.1}),
    }
    result = simulate_fsrs_review_transition(card, {"target_retention": retention}, rating, now=now)
    state = json.loads(result["scheduler_state_json"])
    assert result["next_due_dt"] == now + timedelta(days=days)
    assert state["fsrs_version"] == 6
    assert state["stability"] == pytest.approx(next_s)
    assert state["difficulty"] == pytest.approx(next_d)
    assert state["last_reviewed_at"] == result["last_reviewed_at"]


def test_fuzz_is_repeatable_bounded_and_distributes_identical_cards():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {"last_reviewed_at": "2026-03-03T00:00:00Z", "interval_days": 10}
    settings = {"enable_fuzz": True, "maximum_interval_days": 20}
    intervals = set()
    for index in range(32):
        card["uuid"] = f"fuzz-{index}"
        result = simulate_fsrs_review_transition(card, settings, 3, now=now)
        repeated = simulate_fsrs_review_transition(card, settings, 3, now=now + timedelta(seconds=1))
        assert result["interval_days"] == repeated["interval_days"]
        intervals.add(result["interval_days"])
    assert len(intervals) > 1
    assert 1 <= min(intervals) <= max(intervals) <= 20


def test_minuscule_retention_still_obeys_deck_cap():
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {"interval_days": 7, "last_reviewed_at": "2026-03-03T00:00:00Z"}
    result = simulate_fsrs_review_transition(
        card,
        {"target_retention": 1e-300, "maximum_interval_days": 15},
        3,
        now=now,
    )
    assert result["interval_days"] == 15


@pytest.mark.parametrize(
    "invalid_state",
    [
        {"difficulty": "bad"},
        {"difficulty": 0},
        {"stability": -1},
        {"stability": "NaN"},
    ],
)
def test_unusable_legacy_memory_values_fall_back_to_snapshot(invalid_state):
    now = parse_iso_datetime("2026-03-13T00:00:00Z")
    card = {"interval_days": 10, "repetitions": 5, "last_reviewed_at": "2026-03-03T00:00:00Z"}
    result = simulate_fsrs_review_transition({**card, "scheduler_state_json": invalid_state}, None, 3, now=now)
    assert result["interval_days"] == 34
