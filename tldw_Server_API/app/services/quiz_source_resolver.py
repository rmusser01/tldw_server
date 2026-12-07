from __future__ import annotations

import json
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.chacha.quiz_attempt_evidence import attempt_evidence_cursor
from tldw_Server_API.app.core.DB_Management.chacha.quiz_evidence_read import deck_evidence_cursor
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_latest_transcription,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

MAX_EVIDENCE_TEXT_CHARS = 12000
MAX_EVIDENCE_ITEMS = 5000


@dataclass
class _EvidenceBudget:
    items: int
    chars: int | None
    per_item: int

    @property
    def full(self) -> bool:
        return self.items <= 0 or (self.chars is not None and self.chars <= 0)

    @property
    def page_size(self) -> int:
        # Once full, inspect only enough of a later source to validate it.
        return 1 if self.full else min(self.items, 16)

    @property
    def text_limit(self) -> int:
        if self.full:
            return 1
        return self.per_item if self.chars is None else min(self.per_item, self.chars)


def _prompt_header_chars(item: Mapping[str, Any]) -> int:
    """Count the prompt header and newline without constructing another copy."""
    chunk_id = str(item.get("chunk_id") or "").strip()
    label = str(item.get("label") or "").strip()
    return (
        len("Source: :\n") + len(item["source_type"]) + len(item["source_id"])
        + (len(" (chunk: )") + len(chunk_id) if chunk_id else 0)
        + (len(" []") + len(label) if label else 0)
    )


def _clip_text(text: str, max_chars: int) -> str:
    normalized = (text or "").strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars] + "..."


def _extract_source_parts(source: Any) -> tuple[str, str]:
    if isinstance(source, Mapping):
        source_type = str(source.get("source_type") or "").strip()
        source_id = str(source.get("source_id") or "").strip()
    else:
        source_type = str(getattr(source, "source_type", "") or "").strip()
        source_id = str(getattr(source, "source_id", "") or "").strip()
    if not source_type or not source_id:
        raise ValueError("Each source must include non-empty source_type and source_id")
    return source_type, source_id


def _parse_positive_int(identifier: str, field_name: str) -> int:
    try:
        parsed = int(identifier)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return parsed


def _clip_parts(parts: Iterable[str], max_chars: int) -> str:
    """Join a prefix lazily with the same ellipsis as a clipped evidence item."""
    prefix: list[str] = []
    remaining = max_chars
    for part in parts:
        if len(part) > remaining:
            prefix.append(part[:remaining])
            prefix.append("...")
            break
        prefix.append(part)
        remaining -= len(part)
    return "".join(prefix)


def _flashcard_parts(card: Mapping[str, Any], pretrimmed: bool) -> Iterator[str]:
    separator = ""
    for field in ("front", "back", "notes", "extra"):
        value = str(card.get(field) or "")
        if not pretrimmed:
            value = value.strip()
        if value:
            yield f"{separator}{field.capitalize()}: "
            yield value
            separator = "\n"


def _build_flashcard_text(card: Mapping[str, Any], max_chars: int, *, pretrimmed: bool = False) -> str:
    return _clip_parts(_flashcard_parts(card, pretrimmed), max_chars)


def _parse_attempt_question_identifier(identifier: str) -> tuple[int, int]:
    raw = str(identifier or "").strip()
    if ":" not in raw:
        raise ValueError("quiz_attempt_question source_id must be formatted as '<attempt_id>:<question_id>'")
    attempt_part, question_part = raw.split(":", 1)
    return (
        _parse_positive_int(attempt_part, "quiz_attempt_question attempt_id"),
        _parse_positive_int(question_part, "quiz_attempt_question question_id"),
    )


def _attempt_question_parts(question: Mapping[str, Any], answer: Mapping[str, Any] | None) -> Iterator[str]:
    """Emit snapshot fields in their established order."""
    question_text = str(question.get("question_text") or "").strip()
    if question_text:
        yield "Question: "
        yield question_text

    separator = "\n" if question_text else ""
    if answer and answer.get("user_answer") is not None:
        yield f"{separator}User answer: "
        yield str(answer["user_answer"])
        separator = "\n"
    if answer and answer.get("is_correct") is not None:
        yield f"{separator}Is correct: {bool(answer['is_correct'])}"
        separator = "\n"
    correct_answer = answer.get("correct_answer") if answer else question.get("correct_answer")
    if correct_answer is not None:
        yield f"{separator}Correct answer: "
        yield str(correct_answer)
        separator = "\n"
    explanation = str((answer or {}).get("explanation") or question.get("explanation") or "").strip()
    if explanation:
        yield f"{separator}Explanation: "
        yield explanation
        separator = "\n"
    citations = (answer or {}).get("source_citations") or question.get("source_citations") or []
    citation_prefix = f"{separator}Source citations: "
    for citation in citations:
        if isinstance(citation, Mapping):
            yield citation_prefix
            yield json.dumps(citation, sort_keys=True)
            citation_prefix = "; "


def _resolve_media_source(
    source_id: str,
    *,
    media_db: Any,
    max_chars_per_item: int,
) -> list[dict[str, Any]]:
    media_id = _parse_positive_int(source_id, "media source_id")
    media = media_db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        raise ValueError(f"Media {media_id} not found")

    content = str(media.get("content") or "").strip()
    if not content:
        content = (get_latest_transcription(media_db, media_id) or "").strip()
    if not content:
        raise ValueError(f"Media {media_id} has no content to generate quiz from")

    return [
        {
            "source_type": "media",
            "source_id": str(media_id),
            "chunk_id": str(media_id),
            "label": str(media.get("title") or f"Media {media_id}").strip() or f"Media {media_id}",
            "text": _clip_text(content, max_chars_per_item),
        }
    ]


def _resolve_note_source(
    source_id: str,
    *,
    db: CharactersRAGDB,
    max_chars_per_item: int,
) -> list[dict[str, Any]]:
    note = db.get_note_by_id(source_id)
    if not note:
        raise ValueError(f"Note '{source_id}' not found")

    title = str(note.get("title") or "").strip()
    content = str(note.get("content") or "").strip()
    if not content:
        raise ValueError(f"Note '{source_id}' has no content to generate quiz from")

    note_parts = ("Title: ", title, "\n\n", content) if title else (content,)
    return [
        {
            "source_type": "note",
            "source_id": source_id,
            "chunk_id": source_id,
            "label": title or f"Note {source_id}",
            "text": _clip_parts(note_parts, max_chars_per_item),
        }
    ]


def _resolve_flashcard_deck_source(
    source_id: str,
    *,
    db: CharactersRAGDB,
    budget: _EvidenceBudget,
) -> Iterator[dict[str, Any]]:
    deck_id = _parse_positive_int(source_id, "flashcard_deck source_id")
    deck = db.flashcard_store.get_deck(deck_id)
    if not deck:
        raise ValueError(f"Flashcard deck {deck_id} not found")

    deck_name = str(deck.get("name") or f"Deck {deck_id}")
    offset = 0
    found = False
    with deck_evidence_cursor(db, deck_id, budget.text_limit) as cursor:
        while True:
            limit = budget.page_size
            cards = cursor.fetchmany(limit)
            for index, row in enumerate(cards, start=offset):
                card = dict(row)
                text = _build_flashcard_text(card, budget.text_limit, pretrimmed=True)
                if text:
                    found = True
                    yield {
                        "source_type": "flashcard_deck",
                        "source_id": str(deck_id),
                        "chunk_id": str(card.get("uuid") or "").strip() or f"{deck_id}-{index}",
                        "label": deck_name,
                        "text": text,
                    }
            offset += len(cards)
            if len(cards) < limit:
                break
    if not found:
        reason = "has no usable card content" if offset else "has no cards"
        raise ValueError(f"Flashcard deck {deck_id} {reason}")


def _resolve_flashcard_card_source(
    source_id: str,
    *,
    db: CharactersRAGDB,
    max_chars_per_item: int,
) -> list[dict[str, Any]]:
    card = db.flashcard_store.get_flashcard(source_id)
    if not card:
        raise ValueError(f"Flashcard '{source_id}' not found")

    card_text = _build_flashcard_text(card, max_chars_per_item)
    if not card_text:
        raise ValueError(f"Flashcard '{source_id}' has no usable content")

    deck_name = str(card.get("deck_name") or "").strip()
    return [
        {
            "source_type": "flashcard_card",
            "source_id": source_id,
            "chunk_id": source_id,
            "label": deck_name or f"Card {source_id}",
            "text": card_text,
        }
    ]


def _resolve_attempt_source(
    source_type: str,
    source_id: str,
    *,
    db: CharactersRAGDB,
    budget: _EvidenceBudget,
) -> Iterator[dict[str, Any]]:
    if source_type == "quiz_attempt_question":
        attempt_id, question_id = _parse_attempt_question_identifier(source_id)
        label = f"Quiz Attempt Question {source_id}"
    else:
        attempt_id = _parse_positive_int(source_id, "quiz_attempt source_id")
        question_id = None
        source_id = str(attempt_id)
        label = f"Quiz Attempt {attempt_id}"

    with attempt_evidence_cursor(db, attempt_id, question_id=question_id, max_text_chars=budget.text_limit) as cursor:
        first_page = True
        while True:
            limit = 1 if question_id is not None else budget.page_size
            rows = cursor.fetchmany(limit)
            if first_page and not rows:
                raise ValueError(f"Quiz attempt {attempt_id} not found")
            for row in rows:
                if row["question"] is None:
                    if question_id is not None:
                        raise ValueError(f"Quiz attempt question {source_id} not found")
                    raise ValueError(f"Quiz attempt {attempt_id} has no question evidence")
                question = json.loads(row["question"])
                answer = json.loads(row["answer"]) if row["answer"] is not None else None
                text = _clip_parts(_attempt_question_parts(question, answer), budget.text_limit).rstrip()
                if question_id is not None and not text:
                    raise ValueError(f"Quiz attempt question {source_id} has no usable evidence")
                yield {
                    "source_type": source_type,
                    "source_id": source_id,
                    "chunk_id": source_id if question_id is not None else f"{attempt_id}:{int(question['id'])}",
                    "label": label,
                    "text": text,
                }
            if question_id is not None or len(rows) < limit:
                break
            first_page = False


def resolve_quiz_sources(
    sources: Sequence[Any],
    *,
    db: CharactersRAGDB,
    media_db: MediaDatabase,
    max_chars_per_item: int = MAX_EVIDENCE_TEXT_CHARS,
    max_items: int = MAX_EVIDENCE_ITEMS,
    max_content_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Resolve mixed source inputs into normalized evidence items for quiz generation."""
    if not sources:
        raise ValueError("At least one source is required")

    evidence: list[dict[str, Any]] = []
    budget = _EvidenceBudget(max_items, max_content_chars, max_chars_per_item)
    seen_sources: set[tuple[str, str]] = set()
    for source in sources:
        source_type, source_id = _extract_source_parts(source)
        source_key = (source_type, source_id)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        resolved: Sequence[dict[str, Any]] | Iterator[dict[str, Any]]
        if source_type == "media":
            resolved = _resolve_media_source(source_id, media_db=media_db, max_chars_per_item=budget.text_limit)
        elif source_type == "note":
            resolved = _resolve_note_source(source_id, db=db, max_chars_per_item=budget.text_limit)
        elif source_type == "flashcard_deck":
            resolved = _resolve_flashcard_deck_source(source_id, db=db, budget=budget)
        elif source_type == "flashcard_card":
            resolved = _resolve_flashcard_card_source(source_id, db=db, max_chars_per_item=budget.text_limit)
        elif source_type in {"quiz_attempt", "quiz_attempt_question"}:
            resolved = _resolve_attempt_source(source_type, source_id, db=db, budget=budget)
        else:
            raise ValueError(f"Unsupported source_type '{source_type}'")

        # A collection source can own a database cursor across yields. Close
        # it immediately on a full budget, including on runtimes without refcounts.
        with closing(resolved) if isinstance(resolved, Generator) else nullcontext():
            for item in resolved:
                text = item["text"]
                if budget.full:
                    break
                if budget.chars is not None:
                    if not text:
                        continue
                    room = budget.chars - _prompt_header_chars(item)
                    # Keep a nonempty item even when the final header alone fills the
                    # prompt. The prompt builder will truncate that header as before.
                    item["text"] = text[:max(1, room)]
                    budget.chars = room - len(text) - 2
                evidence.append(item)
                budget.items -= 1
                if budget.full:
                    break

    if not evidence and max_items > 0:
        raise ValueError("No evidence could be resolved from selected sources")
    return evidence
