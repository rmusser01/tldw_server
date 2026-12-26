"""Helpers for study-suggestion follow-up actions and duplicate-safe fingerprints."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict
from uuid import UUID, uuid4

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

from .topic_aliases import (
    NORMALIZATION_VERSION,
    UNICODE_NORMALIZATION_VERSION,
    legacy_topic_keys_for,
    resolve_topic_alias,
    topic_key_for,
)

DEFAULT_GENERATOR_VERSION = "v1"
LEGACY_NORMALIZATION_VERSION = "legacy"
SELECTION_FINGERPRINT_VERSION = "study-suggestions:v2"
PENDING_GENERATION_TARGET_PREFIX = "pending:"
_REVIEW_CARD_LIMIT = 25
FOLLOW_UP_ACTION_CONTRACTS = {
    "follow_up_quiz": {
        "target_service": "quiz",
        "target_type": "quiz",
    },
    "follow_up_flashcards": {
        "target_service": "flashcards",
        "target_type": "deck",
    },
}


def _normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().split()).lower()


def normalize_selected_topics(selected_topics: Iterable[object]) -> list[str]:
    """Return a stable, deduplicated, sorted list of canonical topic labels."""

    normalized: set[str] = set()
    for topic in selected_topics:
        text = _normalize_text(topic)
        if text:
            normalized.add(text)
    return sorted(normalized)


def _iter_snapshot_topics(snapshot_row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    payload = snapshot_row.get("payload_json") or {}
    topics = payload.get("topics") if isinstance(payload, Mapping) else []
    if not isinstance(topics, list):
        return []
    return [
        topic if topic.get("id") else {**topic, "id": f"topic-{index}"}
        for index, topic in enumerate(topics, start=1) if isinstance(topic, Mapping)
    ]


def _iter_selected_snapshot_topics(
    snapshot_row: Mapping[str, Any],
    *,
    selected_topic_ids: Iterable[object],
    has_explicit_selection: bool = False,
) -> list[Mapping[str, Any]]:
    topics = _iter_snapshot_topics(snapshot_row)
    selected_ids = {str(topic_id).strip() for topic_id in selected_topic_ids if str(topic_id).strip()}
    use_default_selected = not has_explicit_selection and not selected_ids

    selected_topics: list[Mapping[str, Any]] = []
    for topic in topics:
        topic_id = str(topic.get("id") or "").strip()
        if use_default_selected:
            if not bool(topic.get("selected")):
                continue
        elif topic_id not in selected_ids:
            continue
        selected_topics.append(topic)
    return selected_topics


def _resolve_topic_semantic_key(topic: Mapping[str, Any]) -> str:
    for field_name in ("topic_key", "canonical_label", "display_label"):
        value = str(topic.get(field_name) or "").strip()
        if value:
            return value
    return ""


def _topic_identity_tokens(topic: Mapping[str, Any]) -> frozenset[str]:
    labels = {
        unicodedata.normalize("NFC", normalized)
        for field_name in ("canonical_label", "display_label")
        if (normalized := _normalize_text(topic.get(field_name)))
    }
    key = _normalize_text(topic.get("topic_key"))
    if (
        key
        and topic.get("normalization_version") == NORMALIZATION_VERSION
        and any(not label.isascii() for label in labels)
    ):
        # The old ASCII slug could identify an unrelated topic on a refreshed snapshot.
        # Recover its identity from the frozen labels only when they agree.
        namespace = key.partition(":")[0]
        recovered = {topic_key_for(namespace, resolve_topic_alias(label)[1]) for label in labels}
        if len(recovered) != 1:
            return frozenset()
        key = recovered.pop()
    if key:
        labels.add(key)
    return frozenset(labels)


def ambiguous_legacy_topic_keys(snapshot_row: Mapping[str, Any]) -> set[str]:
    """Find v2 keys shared by distinct topics after a Unicode-aware refresh."""
    topics = _iter_snapshot_topics(snapshot_row)
    if not any(topic.get("normalization_version") == UNICODE_NORMALIZATION_VERSION for topic in topics):
        return set()
    current_keys: dict[str, set[str]] = {}
    for topic in topics:
        key = str(topic.get("topic_key") or "")
        namespace, separator, _ = key.partition(":")
        if not separator:
            continue
        for field in ("canonical_label", "display_label"):
            if label := topic.get(field):
                for old_key in legacy_topic_keys_for(namespace, str(label)):
                    current_keys.setdefault(old_key, set()).add(key)
    return {old_key for old_key, keys in current_keys.items() if len(keys) > 1}


def _resolve_normalization_version_values(values: Iterable[object]) -> str:
    normalized = normalize_selected_topics(values)
    return ",".join(normalized) if normalized else LEGACY_NORMALIZATION_VERSION


def _resolve_snapshot_normalization_version(snapshot_row: Mapping[str, Any]) -> str:
    versions = [
        str(topic.get("normalization_version") or "").strip()
        for topic in _iter_snapshot_topics(snapshot_row)
        if str(topic.get("normalization_version") or "").strip()
    ]
    return _resolve_normalization_version_values(versions)


def build_selection_fingerprint(
    *,
    snapshot_id: int,
    target_service: str,
    target_type: str,
    selected_topics: Iterable[object],
    action_kind: str,
    generator_version: str | None = None,
    normalization_version: str | None = None,
    include_normalization_version: bool = True,
) -> str:
    """Build a stable, bounded fingerprint for one follow-up action selection."""

    normalized_topics = normalize_selected_topics(selected_topics)
    resolved_generator_version = _normalize_text(generator_version or DEFAULT_GENERATOR_VERSION) or DEFAULT_GENERATOR_VERSION
    resolved_normalization_version = _resolve_normalization_version_values(
        [normalization_version] if normalization_version is not None else []
    )
    payload = {
        "action_kind": _normalize_text(action_kind),
        "generator_version": resolved_generator_version,
        "selected_topics": normalized_topics,
        "snapshot_id": int(snapshot_id),
        "target_service": _normalize_text(target_service),
        "target_type": _normalize_text(target_type),
    }
    if include_normalization_version:
        payload["normalization_version"] = resolved_normalization_version
    canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    return f"{SELECTION_FINGERPRINT_VERSION}:{digest}"


def build_legacy_selection_fingerprint(
    *,
    snapshot_id: int,
    target_service: str,
    target_type: str,
    selected_topics: Iterable[object],
    action_kind: str,
    generator_version: str | None = None,
    normalization_version: str | None = None,
    include_normalization_version: bool = True,
) -> str:
    """Build the pre-v2 readable fingerprint format for compatibility lookups."""

    normalized_topics = normalize_selected_topics(selected_topics)
    resolved_generator_version = _normalize_text(generator_version or DEFAULT_GENERATOR_VERSION) or DEFAULT_GENERATOR_VERSION
    resolved_normalization_version = _resolve_normalization_version_values(
        [normalization_version] if normalization_version is not None else []
    )
    components = [
        f"snapshot_id={int(snapshot_id)}",
        f"target_service={_normalize_text(target_service)}",
        f"target_type={_normalize_text(target_type)}",
        f"topics={','.join(normalized_topics)}",
        f"action_kind={_normalize_text(action_kind)}",
        f"generator_version={resolved_generator_version}",
    ]
    if include_normalization_version:
        components.append(f"normalization_version={resolved_normalization_version}")
    return "|".join(components)


def canonicalize_follow_up_action(
    *,
    target_service: str,
    target_type: str,
    action_kind: str,
) -> dict[str, str]:
    """Resolve one user request into the stable action contract used for dedupe."""

    normalized_action_kind = _normalize_text(action_kind)
    contract = FOLLOW_UP_ACTION_CONTRACTS.get(normalized_action_kind)
    if contract is None:
        raise ValueError("Unsupported study suggestion action kind")

    normalized_service = _normalize_text(target_service)
    normalized_type = _normalize_text(target_type)
    expected_service = str(contract["target_service"])
    expected_type = str(contract["target_type"])

    if normalized_service and normalized_service != expected_service:
        raise ValueError(f"Action {normalized_action_kind} must target {expected_service}/{expected_type}")
    if normalized_type and normalized_type != expected_type:
        raise ValueError(f"Action {normalized_action_kind} must target {expected_service}/{expected_type}")

    return {
        "action_kind": normalized_action_kind,
        "target_service": expected_service,
        "target_type": expected_type,
    }


def resolve_selected_topic_labels(
    snapshot_row: Mapping[str, Any],
    *,
    selected_topic_ids: Iterable[object],
    selected_topic_edits: Iterable[Mapping[str, object]] | None = None,
    manual_topic_labels: Iterable[object] | None = None,
    has_explicit_selection: bool = False,
) -> list[str]:
    """Resolve requested topic ids into display labels from the frozen snapshot payload."""

    edit_labels: dict[str, str] = {}
    for item in selected_topic_edits or []:
        if not isinstance(item, Mapping):
            continue
        topic_id = str(item.get("id") or "").strip()
        topic_label = str(item.get("label") or "").strip()
        if topic_id and topic_label:
            edit_labels[topic_id] = topic_label
    manual_labels = normalize_selected_topics(manual_topic_labels or [])
    labels: list[str] = []
    for topic in _iter_selected_snapshot_topics(
        snapshot_row,
        selected_topic_ids=selected_topic_ids,
        has_explicit_selection=has_explicit_selection,
    ):
        topic_id = str(topic.get("id") or "").strip()
        label = edit_labels.get(topic_id) or str(topic.get("display_label") or "").strip()
        if label:
            labels.append(label)
    labels.extend(manual_labels)
    return normalize_selected_topics(labels)


def resolve_selected_topic_semantic_keys(
    snapshot_row: Mapping[str, Any],
    *,
    selected_topic_ids: Iterable[object],
    manual_topic_labels: Iterable[object] | None = None,
    has_explicit_selection: bool = False,
) -> list[str]:
    """Resolve selected snapshot rows into semantic keys for fingerprinting."""

    manual_labels = normalize_selected_topics(manual_topic_labels or [])
    semantic_keys: list[str] = []
    for topic in _iter_selected_snapshot_topics(
        snapshot_row,
        selected_topic_ids=selected_topic_ids,
        has_explicit_selection=has_explicit_selection,
    ):
        semantic_key = _resolve_topic_semantic_key(topic)
        if semantic_key:
            semantic_keys.append(semantic_key)
    semantic_keys.extend(manual_labels)
    return normalize_selected_topics(semantic_keys)


def resolve_selected_topic_normalization_version(
    snapshot_row: Mapping[str, Any],
    *,
    selected_topic_ids: Iterable[object],
    has_explicit_selection: bool = False,
) -> str:
    """Resolve the deterministic normalization-version contract for one selection."""

    selected_versions = [
        str(topic.get("normalization_version") or "").strip()
        for topic in _iter_selected_snapshot_topics(
            snapshot_row,
            selected_topic_ids=selected_topic_ids,
            has_explicit_selection=has_explicit_selection,
        )
        if str(topic.get("normalization_version") or "").strip()
    ]
    if selected_versions:
        return _resolve_normalization_version_values(selected_versions)
    return _resolve_snapshot_normalization_version(snapshot_row)


def resolve_selected_topic_identity_groups(
    snapshot_row: Mapping[str, Any],
    *,
    selected_topic_ids: Iterable[object],
    has_explicit_selection: bool = False,
) -> list[frozenset[str]]:
    """Return comparable per-topic identity groups for refreshed-lineage matching."""

    identity_groups: list[frozenset[str]] = []
    for topic in _iter_selected_snapshot_topics(
        snapshot_row,
        selected_topic_ids=selected_topic_ids,
        has_explicit_selection=has_explicit_selection,
    ):
        identities = _topic_identity_tokens(topic)
        if not identities:
            return []
        identity_groups.append(identities)
    return identity_groups


def _ancestor_topic_identities(
    snapshot_row: Mapping[str, Any], ambiguous_v2_keys: set[str] | None,
) -> list[tuple[Mapping[str, Any], frozenset[str]]]:
    topics = _iter_snapshot_topics(snapshot_row)
    # A v3 ancestor already has separate rows for the formerly colliding topics.
    if any(topic.get("normalization_version") == UNICODE_NORMALIZATION_VERSION for topic in topics):
        ambiguous_v2_keys = None
    return [
        (topic, _topic_identity_tokens(topic))
        for topic in topics if not ambiguous_v2_keys or topic.get("topic_key") not in ambiguous_v2_keys
    ]


def _match_ancestor_topic(
    identities: frozenset[str], candidates: list[tuple[Mapping[str, Any], frozenset[str]]],
) -> Mapping[str, Any] | None:
    matches = [(row, identities & tokens) for row, tokens in candidates if identities & tokens]
    keyed = [row for row, overlap in matches if _normalize_text(row.get("topic_key")) in overlap]
    if keyed:
        return keyed[0] if len(keyed) == 1 else None
    return matches[0][0] if len(matches) == 1 else None


def remap_unicode_snapshot_selection(
    parent: Mapping[str, Any], child: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Translate stored topic IDs on Unicode refreshes; leave manual labels intact."""
    selection = parent.get("user_selection_json")
    if not isinstance(selection, dict):
        return None
    topics = _iter_snapshot_topics(child)
    if not any(
        topic.get("normalization_version") == UNICODE_NORMALIZATION_VERSION
        for topic in (*topics, *_iter_snapshot_topics(parent))
    ):
        return None
    candidates = _ancestor_topic_identities(parent, ambiguous_legacy_topic_keys(child))
    new_ids: dict[str, list[str]] = {}
    for topic in topics:
        matched = _match_ancestor_topic(_topic_identity_tokens(topic), candidates)
        if matched and matched.get("id") and topic.get("id"):
            new_ids.setdefault(str(matched["id"]), []).append(str(topic["id"]))
    mapping = {old_id: ids[0] for old_id, ids in new_ids.items() if len(ids) == 1}
    remapped = dict(selection)
    if isinstance(ids := selection.get("selected_topic_ids"), list):
        remapped["selected_topic_ids"] = [mapping[str(old_id)] for old_id in ids if str(old_id) in mapping]
    if isinstance(edits := selection.get("selected_topic_edits"), list):
        remapped["selected_topic_edits"] = [
            {**edit, "id": mapping[str(edit["id"])]}
            for edit in edits if isinstance(edit, dict) and str(edit.get("id")) in mapping
        ]
    return remapped


def resolve_lineage_equivalent_topic_selection(
    snapshot_row: Mapping[str, Any],
    *,
    requested_identity_groups: Iterable[Iterable[object]],
    ambiguous_v2_keys: set[str] | None = None,
) -> tuple[list[str], str] | None:
    """Map the current semantic selection onto one ancestor snapshot's native topic identity."""

    normalized_groups: list[frozenset[str]] = []
    for group in requested_identity_groups:
        normalized_group = normalize_selected_topics(group)
        if normalized_group:
            normalized_groups.append(frozenset(normalized_group))
    if not normalized_groups:
        return None

    candidates = _ancestor_topic_identities(snapshot_row, ambiguous_v2_keys)
    matched_semantic_keys: list[str] = []
    matched_versions: list[str] = []
    for identity_group in normalized_groups:
        matched_topic = _match_ancestor_topic(identity_group, candidates)
        if matched_topic is None:
            return None
        semantic_key = _resolve_topic_semantic_key(matched_topic)
        if semantic_key:
            matched_semantic_keys.append(semantic_key)
        normalization_version = str(matched_topic.get("normalization_version") or "").strip()
        if normalization_version:
            matched_versions.append(normalization_version)

    if len(set(matched_semantic_keys)) != len(normalized_groups):
        return None

    return (
        normalize_selected_topics(matched_semantic_keys),
        _resolve_normalization_version_values(matched_versions)
        if matched_versions
        else _resolve_snapshot_normalization_version(snapshot_row),
    )


def _titleize_label(value: object) -> str:
    words = [part for part in str(value or "").strip().split() if part]
    return " ".join(word.capitalize() for word in words)


def resolve_review_follow_up(
    note_db: CharactersRAGDB, session_id: int, *, for_quiz: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
    """Resolve the same bounded review evidence for both generation paths."""
    store = note_db.flashcard_store
    session = store.get_flashcard_review_session(session_id)
    if not session:
        raise NotFoundError("Flashcard review session not found")
    deck_id = session.get("deck_id")
    deck = store.get_deck(int(deck_id)) if deck_id is not None else None
    if deck_id is not None and (not deck or deck.get("deleted")):
        raise NotFoundError("Flashcard review deck not found")

    cards = store.get_flashcard_follow_up_cards(session_id, limit=_REVIEW_CARD_LIMIT)
    # Hard deletes cascade through the review rows but leave the session totals.
    if not cards and (session.get("cards_reviewed") or 0) > 0:
        raise NotFoundError("Reviewed cards are no longer available")
    tag = str(session.get("tag_filter") or "").strip() or None
    # Legacy untagged quizzes use a deck source. Other legacy actions
    # retain the original first page, restricted to the session tag if set.
    if not cards and deck_id is not None and (tag or not for_quiz):
        cards = store.list_flashcards(deck_id=int(deck_id), tag=tag, due_status="all", limit=_REVIEW_CARD_LIMIT)
    return session, deck, cards


def build_follow_up_flashcard_deck_name(
    note_db: CharactersRAGDB,
    *,
    snapshot_id: int,
    selected_topics: Iterable[object],
) -> str:
    """Return a unique deck name for one flashcard follow-up generation.

    Uses an optimistic approach: generate a candidate name, then verify it
    is not taken. If a concurrent worker claims the name between our check
    and the caller's insert, the caller should catch ``ConflictError`` from
    ``add_deck`` and retry with an incremented suffix.
    """

    normalized_topics = normalize_selected_topics(selected_topics)
    topic_fragment = ", ".join(_titleize_label(topic) for topic in normalized_topics[:2])
    base_name = f"Study Suggestions {int(snapshot_id)}"
    if topic_fragment:
        base_name = f"{base_name}: {topic_fragment}"

    candidate = base_name
    suffix = 2
    max_attempts = 20
    for _ in range(max_attempts):
        if note_db.flashcard_store.get_deck_by_name(candidate) is None:
            return candidate
        candidate = f"{base_name} ({suffix})"
        suffix += 1
    return candidate


def build_follow_up_flashcard_source_text(
    note_db: CharactersRAGDB,
    *,
    snapshot_row: Mapping[str, Any],
    selected_topics: Iterable[object],
) -> str:
    """Build source text for follow-up flashcard generation from the snapshot anchor."""

    normalized_topics = normalize_selected_topics(selected_topics)
    anchor_type = _normalize_text(snapshot_row.get("anchor_type"))
    anchor_id = int(snapshot_row.get("anchor_id") or 0)

    if anchor_type == "quiz_attempt":
        attempt = note_db.get_attempt(anchor_id, include_questions=True, include_answers=True)
        if not attempt:
            raise ConflictError("Quiz attempt not found", entity="quiz_attempts", identifier=anchor_id)  # noqa: TRY003
        quiz = note_db.get_quiz(int(attempt["quiz_id"])) if attempt.get("quiz_id") is not None else None
        lines = ["Create focused follow-up flashcards from this quiz material."]
        if quiz and quiz.get("name"):
            lines.append(f"Quiz: {str(quiz['name']).strip()}")
        if normalized_topics:
            lines.append(f"Focus topics: {', '.join(normalized_topics)}")
        for question in (attempt.get("questions") or [])[:12]:
            if not isinstance(question, Mapping):
                continue
            question_text = str(question.get("question_text") or "").strip()
            explanation = str(question.get("explanation") or "").strip()
            hint = str(question.get("hint") or "").strip()
            if question_text:
                lines.append(f"Question: {question_text}")
            if explanation:
                lines.append(f"Explanation: {explanation}")
            if hint:
                lines.append(f"Hint: {hint}")
        return "\n".join(line for line in lines if line).strip()[:8000]

    if anchor_type == "flashcard_review_session":
        session, deck, cards = resolve_review_follow_up(note_db, anchor_id, for_quiz=False)
        lines = ["Create focused follow-up flashcards from this review session."]
        if deck and deck.get("name"):
            lines.append(f"Deck: {str(deck['name']).strip()}")
        if session.get("tag_filter"):
            lines.append(f"Tag filter: {str(session['tag_filter']).strip()}")
        if normalized_topics:
            lines.append(f"Focus topics: {', '.join(normalized_topics)}")
        for card in cards:
            front = str(card.get("front") or "").strip()
            back = str(card.get("back") or "").strip()
            if front:
                lines.append(f"Front: {front}")
            if back:
                lines.append(f"Back: {back}")
        return "\n".join(line for line in lines if line).strip()[:8000]

    topic_text = ", ".join(normalized_topics) or "study suggestions"
    return f"Create focused follow-up flashcards about: {topic_text}"[:8000]


def build_flashcard_generation_payload(
    *,
    deck_id: int,
    selected_topics: Iterable[object],
    raw_flashcards: Iterable[object],
) -> list[dict[str, Any]]:
    """Normalize generated flashcards into DB insert payloads for a persisted deck."""

    normalized_topics = normalize_selected_topics(selected_topics)
    cards: list[dict[str, Any]] = []
    for raw_card in raw_flashcards:
        if not isinstance(raw_card, Mapping):
            continue
        front = str(raw_card.get("front") or "").strip()
        back = str(raw_card.get("back") or "").strip()
        if not front or not back:
            continue
        tags: list[str] = list(normalized_topics)
        raw_tags = raw_card.get("tags")
        if isinstance(raw_tags, list):
            tags.extend(str(tag).strip() for tag in raw_tags if str(tag).strip())
        elif isinstance(raw_tags, str):
            tags.extend(token for token in raw_tags.replace(",", " ").split() if token)
        model_type = str(raw_card.get("model_type") or "basic").strip().lower() or "basic"
        if model_type not in {"basic", "basic_reverse", "cloze"}:
            model_type = "basic"
        cards.append(
            {
                "deck_id": int(deck_id),
                "front": front,
                "back": back,
                "notes": str(raw_card.get("notes") or "").strip() or None,
                "extra": str(raw_card.get("extra") or "").strip() or None,
                "tags_json": json.dumps(normalize_selected_topics(tags)),
                "source_ref_type": "manual",
                "source_ref_id": None,
                "model_type": model_type,
                "reverse": model_type == "basic_reverse",
                "is_cloze": model_type == "cloze",
            }
        )
    return cards


def find_generation_link_by_fingerprint(
    note_db: CharactersRAGDB,
    *,
    snapshot_id: int,
    target_service: str,
    target_type: str,
    selection_fingerprint: str,
) -> dict[str, Any] | None:
    """Find an existing generation link by fingerprint without requiring the target id."""

    return note_db.flashcard_store.find_suggestion_generation_link_by_fingerprint(
        snapshot_id=int(snapshot_id),
        target_service=_normalize_text(target_service),
        target_type=_normalize_text(target_type),
        selection_fingerprint=selection_fingerprint,
    )


def build_pending_generation_target_id(selection_fingerprint: str) -> str:
    return f"{PENDING_GENERATION_TARGET_PREFIX}{selection_fingerprint}"


def is_pending_generation_target_id(target_id: object) -> bool:
    return str(target_id or "").startswith(PENDING_GENERATION_TARGET_PREFIX)


# A lost process cannot hold an action indefinitely. The store writes last_modified
# on every claim, including the historical pending:<fingerprint> format.
_GENERATION_LEASE = timedelta(minutes=10)
_ATTEMPT_PREFIX = f"{PENDING_GENERATION_TARGET_PREFIX}attempt-v1:"


def generation_reservation_is_live(link: Mapping[str, Any]) -> bool:
    started = parse_iso_utc(link.get("last_modified"))
    return started is not None and datetime.now(timezone.utc) - started < _GENERATION_LEASE


def previous_generation_target(marker: str, fingerprint: str) -> str | None:
    """Only a versioned attempt can carry a previously published local target."""
    if marker == build_pending_generation_target_id(fingerprint) or not marker.startswith(_ATTEMPT_PREFIX):
        return None
    attempt, _, previous = marker.removeprefix(_ATTEMPT_PREFIX).partition(":")
    try:
        owner = UUID(hex=attempt)
    except ValueError:
        return None
    if owner.version != 4 or owner.hex != attempt:
        return None
    if not (previous.isascii() and previous.isdecimal() and len(previous) <= 19):
        return None
    return previous if 0 < int(previous) < 2**63 else None


@dataclass(frozen=True)
class GenerationReservation:
    snapshot_id: int
    target_service: str
    target_type: str
    selection_fingerprint: str
    marker: str
    retired_fingerprints: tuple[str, ...]


def reserve_generation_link(
    note_db: CharactersRAGDB,
    *,
    snapshot_id: int,
    target_service: str,
    target_type: str,
    selection_fingerprint: str,
    previous_target_id: str | None,
    retired_fingerprints: tuple[str, ...],
) -> GenerationReservation:
    """Claim the locked fingerprint and retain its prior completed target for failure recovery."""
    marker = f"{_ATTEMPT_PREFIX}{uuid4().hex}:{previous_target_id or ''}"
    note_db.flashcard_store.replace_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service=target_service,
        target_type=target_type,
        target_id=marker,
        selection_fingerprint=selection_fingerprint,
    )
    return GenerationReservation(
        snapshot_id, target_service, target_type, selection_fingerprint, marker, retired_fingerprints
    )


def finalize_generation_link(
    note_db: CharactersRAGDB, reservation: GenerationReservation, final_target_id: str
) -> None:
    """Publish the target under the exact attempt that created it."""
    updated = note_db.flashcard_store.finalize_suggestion_generation_link(
        snapshot_id=reservation.snapshot_id,
        target_service=reservation.target_service,
        target_type=reservation.target_type,
        selection_fingerprint=reservation.selection_fingerprint,
        expected_target_id=reservation.marker,
        final_target_id=final_target_id,
    )
    if not updated:
        raise ConflictError(
            "Study action reservation changed",
            entity="suggestion_generation_links",
            identifier=reservation.selection_fingerprint,
        )
    for fingerprint in reservation.retired_fingerprints:
        note_db.flashcard_store.soft_delete_suggestion_generation_link(
            snapshot_id=reservation.snapshot_id,
            target_service=reservation.target_service,
            target_type=reservation.target_type,
            selection_fingerprint=fingerprint,
        )


class _GenerationReservationKey(TypedDict):
    snapshot_id: int
    target_service: str
    target_type: str
    selection_fingerprint: str
    expected_target_id: str


def release_generation_link_reservation(
    note_db: CharactersRAGDB,
    *,
    snapshot_id: int,
    target_service: str,
    target_type: str,
    selection_fingerprint: str,
    expected_target_id: str,
) -> None:
    """Restore the previous target or retire an empty claim if this attempt still owns it."""
    key: _GenerationReservationKey = {
        "snapshot_id": snapshot_id,
        "target_service": target_service,
        "target_type": target_type,
        "selection_fingerprint": selection_fingerprint,
        "expected_target_id": expected_target_id,
    }
    previous = previous_generation_target(expected_target_id, selection_fingerprint)
    if previous is not None:
        note_db.flashcard_store.finalize_suggestion_generation_link(**key, final_target_id=previous)
    else:
        note_db.flashcard_store.release_suggestion_generation_link_reservation(**key)


def soft_delete_deck(note_db: CharactersRAGDB, *, deck_id: int) -> None:
    """Best-effort cleanup for decks created during failed follow-up generation."""

    note_db.flashcard_store.soft_delete_deck_by_id(int(deck_id))


def cleanup_generated_action_target(
    note_db: CharactersRAGDB,
    *,
    generated: Mapping[str, object] | None,
) -> None:
    """Delete or soft-delete a generated follow-up target that could not be linked."""

    if not generated:
        return
    target_service = _normalize_text(generated.get("target_service"))
    target_type = _normalize_text(generated.get("target_type"))
    target_id = str(generated.get("target_id") or "").strip()
    if not target_id:
        return

    try:
        target_int = int(target_id)
    except (TypeError, ValueError):
        return

    if target_service == "flashcards" and target_type == "deck":
        soft_delete_deck(note_db, deck_id=target_int)
        return
    if target_service == "quiz" and target_type == "quiz":
        note_db.delete_quiz(target_int)


__all__ = [
    "DEFAULT_GENERATOR_VERSION",
    "FOLLOW_UP_ACTION_CONTRACTS",
    "LEGACY_NORMALIZATION_VERSION",
    "PENDING_GENERATION_TARGET_PREFIX",
    "SELECTION_FINGERPRINT_VERSION",
    "build_flashcard_generation_payload",
    "build_follow_up_flashcard_deck_name",
    "build_follow_up_flashcard_source_text",
    "build_legacy_selection_fingerprint",
    "build_pending_generation_target_id",
    "build_selection_fingerprint",
    "canonicalize_follow_up_action",
    "cleanup_generated_action_target",
    "finalize_generation_link",
    "GenerationReservation",
    "generation_reservation_is_live",
    "find_generation_link_by_fingerprint",
    "is_pending_generation_target_id",
    "normalize_selected_topics",
    "release_generation_link_reservation",
    "reserve_generation_link",
    "resolve_lineage_equivalent_topic_selection",
    "resolve_review_follow_up",
    "resolve_selected_topic_labels",
    "resolve_selected_topic_identity_groups",
    "resolve_selected_topic_normalization_version",
    "resolve_selected_topic_semantic_keys",
    "soft_delete_deck",
]
