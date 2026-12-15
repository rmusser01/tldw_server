"""Rollout-gated speculative voice turn attempt coordinator (M10 / ADR-138).

Enforces three non-negotiable invariants:
1. Explicit cohort rollout gating via ``voice_speculative_turn_v1`` (default 0% / off).
2. Strict authority exclusion: speculative pre-generation is NEVER started when
   retrieval/RAG, citation grounding, or live executable tool authority is active
   (inert tool schemas without execution authority do not grant execution).
3. Atomic winner promotion & superseded retraction: only the single provisional
   ``attempt_id`` whose hypothesis matches the committed STT transcript promotes
   into canonical history/playback; superseded or cancelled attempts retract
   completely with zero leaked messages or duplicate audio.
"""

from __future__ import annotations

import re
import struct
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

SPECULATIVE_VOICE_FLAG_KEY = "voice_speculative_turn_v1"
DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT = 0
DEFAULT_ROLLOUT_BUCKET_COUNT = 100
DEFAULT_MAX_TRACKED_TURNS = 256

AttemptState = Literal["provisional", "promoted", "retracted"]


def _fnv1a_32_utf16(value: str) -> int:
    """Compute exact 32-bit FNV-1a over UTF-16 code units matching frontend JS charCodeAt."""
    encoded = value.encode("utf-16-le")
    code_units = struct.unpack(f"<{len(encoded) // 2}H", encoded)
    h = 2166136261
    for unit in code_units:
        h ^= unit
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _normalize_utterance(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def compute_speculative_voice_bucket(subject_id: str, bucket_count: int = DEFAULT_ROLLOUT_BUCKET_COUNT) -> int:
    """Return the deterministic rollout bucket matching frontend ``computeRolloutBucket``."""
    safe_buckets = max(1, int(bucket_count))
    return _fnv1a_32_utf16(f"{SPECULATIVE_VOICE_FLAG_KEY}:{subject_id}") % safe_buckets


def is_speculative_voice_rollout_enabled(
    *,
    subject_id: str,
    rollout_percentage: int = DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
    server_enabled: bool = False,
) -> bool:
    """Deterministic cohort check matching frontend FNV-1a 32-bit UTF-16 bucketing, defaulting to 0%."""
    if not server_enabled:
        return False
    pct = max(0, min(100, int(rollout_percentage)))
    if pct <= 0:
        return False
    if pct >= 100:
        return True
    return compute_speculative_voice_bucket(subject_id) < pct


def check_speculative_turn_eligibility(
    *,
    server_enabled: bool,
    rollout_percentage: int,
    subject_id: str,
    rag_enabled: bool = False,
    citation_grounding_required: bool = False,
    executable_tools_enabled: bool = False,
    inert_tool_schemas_only: bool = False,
) -> tuple[bool, str | None]:
    """Return ``(allowed, rejection_reason)`` for starting a speculative voice attempt."""
    if not is_speculative_voice_rollout_enabled(
        subject_id=subject_id,
        rollout_percentage=rollout_percentage,
        server_enabled=server_enabled,
    ):
        return False, "rollout_disabled"
    if rag_enabled or citation_grounding_required:
        return False, "retrieval_or_citation_authority_active"
    if executable_tools_enabled and not inert_tool_schemas_only:
        return False, "executable_tool_authority_active"
    return True, None


@dataclass
class SpeculativeVoiceAttempt:
    attempt_id: str
    turn_id: str
    hypothesis_text: str
    state: AttemptState = "provisional"
    buffered_text: list[str] = field(default_factory=list)
    buffered_audio_chunks: list[bytes] = field(default_factory=list)


@dataclass(frozen=True)
class SpeculativeCommitResult:
    turn_id: str
    promoted_attempt_id: str | None
    retracted_attempt_ids: tuple[str, ...]
    canonical_text: str | None
    canonical_audio_chunks: tuple[bytes, ...]


class SpeculativeVoiceTurnCoordinator:
    """Tracks provisional voice attempts per turn and enforces single-winner promotion."""

    def __init__(
        self,
        *,
        server_enabled: bool = False,
        rollout_percentage: int = DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
        max_tracked_turns: int = DEFAULT_MAX_TRACKED_TURNS,
    ) -> None:
        self.server_enabled = bool(server_enabled)
        self.rollout_percentage = max(0, min(100, int(rollout_percentage)))
        self.max_tracked_turns = max(1, int(max_tracked_turns))
        self._attempts_by_turn: OrderedDict[str, list[SpeculativeVoiceAttempt]] = OrderedDict()
        self._promoted_turns: OrderedDict[str, str] = OrderedDict()

    def _evict_overflow_turns(self) -> None:
        while len(self._attempts_by_turn) > self.max_tracked_turns:
            evicted_turn_id, evicted_attempts = self._attempts_by_turn.popitem(last=False)
            for attempt in evicted_attempts:
                attempt.buffered_text.clear()
                attempt.buffered_audio_chunks.clear()
            self._promoted_turns.pop(evicted_turn_id, None)
        while len(self._promoted_turns) > self.max_tracked_turns:
            self._promoted_turns.popitem(last=False)

    def start_attempt(
        self,
        *,
        turn_id: str,
        hypothesis_text: str,
        subject_id: str,
        rag_enabled: bool = False,
        citation_grounding_required: bool = False,
        executable_tools_enabled: bool = False,
        inert_tool_schemas_only: bool = False,
    ) -> tuple[SpeculativeVoiceAttempt | None, str | None]:
        """Start a provisional attempt if rollout and authority gates permit."""
        if turn_id in self._promoted_turns:
            return None, "turn_already_promoted"
        allowed, reason = check_speculative_turn_eligibility(
            server_enabled=self.server_enabled,
            rollout_percentage=self.rollout_percentage,
            subject_id=subject_id,
            rag_enabled=rag_enabled,
            citation_grounding_required=citation_grounding_required,
            executable_tools_enabled=executable_tools_enabled,
            inert_tool_schemas_only=inert_tool_schemas_only,
        )
        if not allowed:
            return None, reason
        attempt = SpeculativeVoiceAttempt(
            attempt_id=f"spec-{uuid.uuid4().hex[:12]}",
            turn_id=turn_id,
            hypothesis_text=hypothesis_text,
        )
        self._attempts_by_turn.setdefault(turn_id, []).append(attempt)
        self._attempts_by_turn.move_to_end(turn_id)
        self._evict_overflow_turns()
        return attempt, None

    def append_output(
        self,
        turn_id: str,
        attempt_id: str,
        *,
        text_delta: str | None = None,
        audio_chunk: bytes | None = None,
    ) -> bool:
        """Buffer provisional text/audio strictly on an active provisional attempt."""
        for attempt in self._attempts_by_turn.get(turn_id, ()):
            if attempt.attempt_id == attempt_id and attempt.state == "provisional":
                if text_delta:
                    attempt.buffered_text.append(text_delta)
                if audio_chunk:
                    attempt.buffered_audio_chunks.append(audio_chunk)
                return True
        return False

    def commit_transcript(self, turn_id: str, committed_text: str) -> SpeculativeCommitResult:
        """Promote at most one attempt matching ``committed_text`` and retract all others."""
        norm_committed = _normalize_utterance(committed_text)
        attempts = self._attempts_by_turn.get(turn_id, [])
        winner: SpeculativeVoiceAttempt | None = None
        for attempt in reversed(attempts):
            if (
                attempt.state == "provisional"
                and norm_committed
                and _normalize_utterance(attempt.hypothesis_text) == norm_committed
            ):
                winner = attempt
                break

        retracted_ids: list[str] = []
        for attempt in attempts:
            if winner is not None and attempt.attempt_id == winner.attempt_id:
                attempt.state = "promoted"
            else:
                if attempt.state != "retracted":
                    attempt.state = "retracted"
                    attempt.buffered_text.clear()
                    attempt.buffered_audio_chunks.clear()
                    retracted_ids.append(attempt.attempt_id)

        if winner is not None:
            self._promoted_turns[turn_id] = winner.attempt_id
            self._promoted_turns.move_to_end(turn_id)
            self._evict_overflow_turns()
            return SpeculativeCommitResult(
                turn_id=turn_id,
                promoted_attempt_id=winner.attempt_id,
                retracted_attempt_ids=tuple(retracted_ids),
                canonical_text="".join(winner.buffered_text),
                canonical_audio_chunks=tuple(winner.buffered_audio_chunks),
            )

        return SpeculativeCommitResult(
            turn_id=turn_id,
            promoted_attempt_id=None,
            retracted_attempt_ids=tuple(retracted_ids),
            canonical_text=None,
            canonical_audio_chunks=(),
        )

    def cancel_turn(self, turn_id: str) -> tuple[str, ...]:
        """Retract and wipe all provisional attempts for ``turn_id``."""
        retracted: list[str] = []
        for attempt in self._attempts_by_turn.get(turn_id, ()):
            if attempt.state == "provisional":
                attempt.state = "retracted"
                attempt.buffered_text.clear()
                attempt.buffered_audio_chunks.clear()
                retracted.append(attempt.attempt_id)
        return tuple(retracted)


__all__ = [
    "DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT",
    "SPECULATIVE_VOICE_FLAG_KEY",
    "SpeculativeCommitResult",
    "SpeculativeVoiceAttempt",
    "SpeculativeVoiceTurnCoordinator",
    "check_speculative_turn_eligibility",
    "is_speculative_voice_rollout_enabled",
]
