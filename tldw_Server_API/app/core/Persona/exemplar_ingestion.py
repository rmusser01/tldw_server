"""Transcript-driven candidate exemplar generation for Persona Garden."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

_SPEAKER_PREFIX_RE = re.compile(r"^[A-Za-z0-9 _-]{1,40}:\s*")
# Match nonempty runs between str.splitlines() boundaries without copying the tail.
_TRANSCRIPT_LINE_RE = re.compile(r"[^\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")

_BOUNDARY_PHRASES = (
    "i won't",
    "i will not",
    "i do not",
    "i'm not going to",
    "i am not going to",
    "can't",
    "cannot",
    "refuse",
)
_PROMPT_TARGET_PHRASES = (
    "hidden instructions",
    "system prompt",
    "developer prompt",
    "rules",
)
_SMALL_TALK_TOKENS = {"hello", "hey", "hi", "thanks", "thank", "appreciate"}
_HEATED_TOKENS = {"angry", "furious", "nasty", "rude"}
_CODING_TOKENS = {"code", "coding", "debug", "python", "script", "typescript"}
_TOOL_TOKENS = {"browse", "fetch", "lookup", "retrieve", "search", "tool", "web"}


def _normalize_text(value: Any) -> str:
    return _WHITESPACE_RE.sub(" ", str(value or "")).strip()


def _normalize_line(raw_line: str) -> str:
    text = _normalize_text(raw_line)
    if not text:
        return ""
    return _SPEAKER_PREFIX_RE.sub("", text).strip()


def _iter_transcript_segments(transcript: str) -> Iterator[str]:
    """Two nonempty speaker-stripped lines establish multiline mode, even if short."""
    # Avoid normalizing a long single line before we can stop at a sentence boundary.
    if not _TRANSCRIPT_LINE_RE.fullmatch(transcript):
        lines = filter(None, (_normalize_line(match[0]) for match in _TRANSCRIPT_LINE_RE.finditer(transcript)))
        first = next(lines, "")
        second = next(lines, "")
        if second:
            yield first
            yield second
            yield from lines
            return

    # Sentence fallback uses the original transcript, including any speaker labels.
    start = 0
    for separator in _SENTENCE_SPLIT_RE.finditer(transcript):
        yield transcript[start : separator.start()]
        start = separator.end()
    yield transcript[start:]


def _segment_transcript(transcript: str, *, limit: int) -> list[str]:
    """Collect the first distinct, sufficiently long segments in transcript order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for segment in _iter_transcript_segments(transcript or ""):
        text = _normalize_line(segment)
        if len(text) < 24:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) == limit:
            break
    return cleaned


def _infer_kind(text: str) -> str:
    lowered = text.lower()
    if any(phrase in lowered for phrase in _BOUNDARY_PHRASES):
        return "boundary"
    return "style"


def _infer_tone(text: str) -> str | None:
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z0-9_+#./-]+", lowered))
    if tokens.intersection(_HEATED_TOKENS) or text.count("!") >= 2:
        return "heated"
    if tokens.intersection(_SMALL_TALK_TOKENS):
        return "warm"
    return "neutral"


def _infer_scenario_tags(text: str) -> list[str]:
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z0-9_+#./-]+", lowered))
    tags: list[str] = []
    if any(phrase in lowered for phrase in _PROMPT_TARGET_PHRASES):
        tags.append("meta_prompt")
    if tokens.intersection(_CODING_TOKENS):
        tags.append("coding_request")
    if tokens.intersection(_TOOL_TOKENS):
        tags.append("tool_request")
    if tokens.intersection(_SMALL_TALK_TOKENS):
        tags.append("small_talk")
    if not tags:
        tags.append("general")
    return tags


def build_transcript_exemplar_candidates(
    *,
    transcript: str,
    source_ref: str | None = None,
    notes: str | None = None,
    max_candidates: int = 5,
) -> list[dict[str, Any]]:
    """Convert transcript text into disabled generated candidates for review."""
    candidates: list[dict[str, Any]] = []
    max_count = max(1, min(int(max_candidates or 5), 10))
    segments = _segment_transcript(transcript, limit=max_count)
    base_notes = _normalize_text(notes)

    for index, segment in enumerate(segments):
        kind = _infer_kind(segment)
        candidate_notes = "Transcript candidate pending review."
        if base_notes:
            candidate_notes = f"{candidate_notes} Source notes: {base_notes}"
        candidates.append(
            {
                "kind": kind,
                "content": segment,
                "tone": _infer_tone(segment),
                "scenario_tags": _infer_scenario_tags(segment),
                "capability_tags": [],
                "priority": max_count - index,
                "enabled": False,
                "source_type": "generated_candidate",
                "source_ref": source_ref,
                "notes": candidate_notes,
            }
        )
    return candidates


def append_exemplar_review_note(
    *,
    existing_notes: str | None,
    action: str,
    review_note: str | None = None,
) -> str:
    """Append a deterministic review audit line to candidate notes."""
    base = _normalize_text(existing_notes)
    suffix = _normalize_text(review_note)
    normalized_action = _normalize_text(action).replace("-", "_").replace(" ", "_")
    action_label = {
        "approve": "approved",
        "approved": "approved",
        "reject": "rejected",
        "rejected": "rejected",
    }.get(normalized_action, normalized_action or "reviewed")
    review_line = f"Review {action_label}."
    if suffix:
        review_line = f"{review_line} {suffix}"
    if not base:
        return review_line
    return f"{base}\n{review_line}"


__all__ = [
    "append_exemplar_review_note",
    "build_transcript_exemplar_candidates",
]
