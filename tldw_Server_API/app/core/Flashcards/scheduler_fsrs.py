"""FSRS review-stage scheduling helpers for flashcards."""

import copy
import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from fsrs import Card, Rating, Scheduler, State
from loguru import logger

from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import (
    format_interval_label,
    fuzz_review_interval_days,
    parse_iso_datetime,
    to_iso_z,
)

SUPPORTED_FSRS_VERSIONS = frozenset({"v1_legacy", "fsrs_5"})

DEFAULT_FSRS_SETTINGS: dict[str, Any] = {
    "target_retention": 0.9,
    "maximum_interval_days": 36500,
    "leech_threshold": 8,
    "enable_fuzz": False,
    "fsrs_version": "v1_legacy",
}


class FsrsSettingsError(ValueError):
    """Raised when FSRS deck settings are invalid."""


def get_default_fsrs_settings() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_FSRS_SETTINGS)


def normalize_fsrs_settings(raw: Mapping[str, Any] | str | None) -> dict[str, Any]:
    if raw is None:
        source: dict[str, Any] = {}
    elif isinstance(raw, str):
        if not raw.strip():
            source = {}
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise FsrsSettingsError("fsrs settings must be valid JSON") from exc
            if not isinstance(parsed, dict):
                raise FsrsSettingsError("fsrs settings must be a JSON object")
            source = parsed
    elif isinstance(raw, Mapping):
        source = dict(raw)
    else:
        raise FsrsSettingsError("fsrs settings must be a mapping or JSON string")

    settings = get_default_fsrs_settings()
    for key in settings:
        if key in source and source[key] is not None:
            settings[key] = source[key]

    try:
        settings["target_retention"] = float(settings["target_retention"])
    except (TypeError, ValueError) as exc:
        raise FsrsSettingsError("target_retention must be numeric") from exc

    try:
        settings["maximum_interval_days"] = int(settings["maximum_interval_days"])
    except (TypeError, ValueError) as exc:
        raise FsrsSettingsError("maximum_interval_days must be an integer") from exc

    try:
        settings["leech_threshold"] = int(settings["leech_threshold"])
    except (TypeError, ValueError) as exc:
        raise FsrsSettingsError("leech_threshold must be an integer") from exc

    settings["enable_fuzz"] = bool(settings.get("enable_fuzz"))

    raw_version = str(settings.get("fsrs_version") or "v1_legacy").strip().lower()
    if raw_version not in SUPPORTED_FSRS_VERSIONS:
        raise FsrsSettingsError(
            f"fsrs_version must be one of {sorted(SUPPORTED_FSRS_VERSIONS)}"
        )
    settings["fsrs_version"] = raw_version

    if not 0 < settings["target_retention"] < 1:
        raise FsrsSettingsError("target_retention must be between 0 and 1")
    if settings["maximum_interval_days"] < 1:
        raise FsrsSettingsError("maximum_interval_days must be >= 1")
    if settings["leech_threshold"] < 1:
        raise FsrsSettingsError("leech_threshold must be >= 1")

    return settings


def bootstrap_fsrs_state(
    card: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    current_time = now or datetime.now(timezone.utc)
    interval_days = max(1, int(card.get("interval_days") or 1))
    repetitions = max(0, int(card.get("repetitions") or 0))
    lapses = max(0, int(card.get("lapses") or 0))
    due_at = parse_iso_datetime(str(card.get("due_at") or "")) if card.get("due_at") else None
    last_reviewed_at = str(card.get("last_reviewed_at") or "") or None

    if due_at is None:
        retrievability = 0.9
    elif current_time <= due_at:
        retrievability = 0.95
    else:
        overdue_days = max(0.0, (current_time - due_at).total_seconds() / 86400.0)
        retrievability = max(0.3, min(0.95, 1.0 - (overdue_days / max(interval_days, 1)) * 0.4))

    stability = max(1.0, float(interval_days) * max(0.75, 1.0 - lapses * 0.05))
    difficulty = min(10.0, max(1.0, 5.0 + lapses * 0.35 - min(repetitions, 10) * 0.1))

    return {
        "stability": round(stability, 4),
        "difficulty": round(difficulty, 4),
        "retrievability": round(retrievability, 4),
        "last_reviewed_at": last_reviewed_at,
    }


def _load_fsrs_state(card: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    raw = card.get("scheduler_state_json")
    if isinstance(raw, Mapping):
        parsed = dict(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Invalid FSRS scheduler_state_json for flashcard {}. Rebootstrapping state.",
                card.get("uuid") or "<unknown>",
            )
            loaded = {}
        parsed = dict(loaded) if isinstance(loaded, dict) else {}
    else:
        parsed = {}

    if not parsed:
        return bootstrap_fsrs_state(card, now=now)

    merged = bootstrap_fsrs_state(card, now=now)
    # Old state can be partial. Keep each usable field and bootstrap the rest.
    for key, minimum, maximum in (("stability", 0.001, timedelta.max.days), ("difficulty", 1, 10)):
        try:
            value = float(parsed[key])
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
        if minimum <= value <= maximum:
            merged[key] = value
    if parse_iso_datetime(parsed.get("last_reviewed_at")):
        merged["last_reviewed_at"] = parsed["last_reviewed_at"]
    return merged


def simulate_fsrs_review_transition(
    card: Mapping[str, Any],
    settings: Mapping[str, Any] | str | None,
    rating: int,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Apply the FSRS-6 review model to an existing review-queue card."""
    current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    settings = normalize_fsrs_settings(settings)
    state = _load_fsrs_state(card, current_time)
    last_review = parse_iso_datetime(state["last_reviewed_at"])
    if last_review is None:
        due = parse_iso_datetime(card.get("due_at")) or current_time
        previous_interval = max(1, int(card.get("interval_days") or 1))
        last_review = due - timedelta(days=min(previous_interval, due.toordinal() - 1))

    # At 1% retention even the model's minimum stability gives an interval
    # beyond the datetime range. Lower targets have the same capped due date.
    max_days = min(settings["maximum_interval_days"], datetime.max.toordinal() - current_time.toordinal())
    scheduler = Scheduler(
        desired_retention=max(0.01, settings["target_retention"]),
        maximum_interval=max_days,
        relearning_steps=(),
        enable_fuzzing=False,
    )
    memory = Card(
        card_id=0,  # The reference library's review log is discarded; the store owns identity and history.
        state=State.Review,
        stability=state["stability"],
        difficulty=state["difficulty"],
        last_review=last_review,
        due=current_time,
    )
    grade = {0: Rating.Again, 2: Rating.Hard, 5: Rating.Easy}.get(rating, Rating.Good)
    reviewed, _ = scheduler.review_card(memory, grade, review_datetime=current_time)
    interval = (reviewed.due - current_time).days
    if settings["enable_fuzz"] and interval >= 3:
        interval = min(max_days, max(1, round(fuzz_review_interval_days(interval, card.get("uuid")))))
    due_at = current_time + timedelta(days=interval)
    reviewed_at = to_iso_z(current_time)
    next_state = {
        "fsrs_version": 6,
        "stability": reviewed.stability,
        "difficulty": reviewed.difficulty,
        "retrievability": scheduler.get_card_retrievability(reviewed, current_datetime=due_at),
        "last_reviewed_at": reviewed_at,
    }
    repetitions = max(0, int(card.get("repetitions") or 0))
    was_lapse = grade == Rating.Again
    next_lapses = max(0, int(card.get("lapses") or 0)) + int(was_lapse)
    is_leech = was_lapse and next_lapses >= settings["leech_threshold"]
    queue_state = "suspended" if is_leech else "review"
    suspended_reason = "leech" if is_leech else None
    return {
        "queue_state": queue_state,
        "step_index": None,
        "suspended_reason": suspended_reason,
        "ef": float(card.get("ef") or 2.5),
        "interval_days": interval,
        "repetitions": max(0, repetitions - 1) if was_lapse else repetitions + 1,
        "lapses": next_lapses,
        "due_at": None if is_leech else to_iso_z(due_at),
        "last_reviewed_at": reviewed_at,
        "was_lapse": was_lapse,
        "next_due_dt": None if is_leech else due_at,
        "stability": next_state["stability"],
        "difficulty": next_state["difficulty"],
        "retrievability": next_state["retrievability"],
        "scheduler_state_json": json.dumps(next_state, sort_keys=True),
    }


def build_fsrs_next_interval_previews(
    card: Mapping[str, Any],
    settings: Mapping[str, Any] | str | None,
    *,
    now: datetime | None = None,
) -> dict[str, str]:
    current_time = now or datetime.now(timezone.utc)
    previews: dict[str, str] = {}
    for label, rating in (("again", 0), ("hard", 2), ("good", 3), ("easy", 5)):
        simulated = simulate_fsrs_review_transition(card, settings, rating, now=current_time)
        previews[label] = format_interval_label(
            next_due_at=simulated.get("next_due_dt"),
            now=current_time,
        )
    return previews
