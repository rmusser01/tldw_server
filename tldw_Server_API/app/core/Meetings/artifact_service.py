"""Artifact-level domain logic for Meetings."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase

_DEFAULT_FINAL_KINDS: tuple[str, ...] = ("summary", "action_items", "decisions", "speaker_stats")
_FINALIZABLE_KINDS = set(_DEFAULT_FINAL_KINDS)
_LINE_BREAK = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_NONBLANK_LINE = re.compile(r"\S[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]*")


class MeetingArtifactService:
    """High-level operations for meeting artifacts."""

    def __init__(self, db: MeetingsDatabase) -> None:
        self._db = db

    def create_artifact(
        self,
        *,
        session_id: str,
        kind: str,
        format: str,
        payload_json: dict[str, Any],
        version: int = 1,
    ) -> dict[str, Any]:
        artifact_id = self._db.create_artifact(
            session_id=session_id,
            kind=kind,
            format=format,
            payload_json=payload_json,
            version=version,
        )
        return self.get_artifact(artifact_id=artifact_id)

    def get_artifact(self, *, artifact_id: str) -> dict[str, Any]:
        row = self._db.get_artifact(artifact_id=artifact_id)
        if row is None:
            raise KeyError(f"meeting artifact not found: {artifact_id}")
        return row

    def list_artifacts(self, *, session_id: str) -> list[dict[str, Any]]:
        return self._db.list_artifacts(session_id=session_id)

    def generate_final_artifacts(
        self,
        *,
        session_id: str,
        transcript_text: str,
        include: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Replace the requested artifacts without completing the session."""
        specs, replace_kinds = self._prepare_final_artifacts(session_id, transcript_text, include)
        artifact_ids = self._db.replace_artifacts(session_id=session_id, artifacts=specs, replace_kinds=replace_kinds)
        return [self.get_artifact(artifact_id=artifact_id) for artifact_id in artifact_ids]

    def finalize_session(
        self, *, session_id: str, transcript_text: str, include: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Prepare derived content outside the write transaction, then publish or replay the commit."""
        specs, replace_kinds = self._prepare_final_artifacts(session_id, transcript_text, include)
        # Artifact kinds are validated ASCII names. The NUL delimits the ordered selection from the transcript.
        fingerprint = hashlib.sha256((",".join(spec["kind"] for spec in specs) + "\0").encode("ascii"))
        for offset in range(0, len(transcript_text), 65536):
            fingerprint.update(transcript_text[offset:offset + 65536].encode("utf-8", errors="surrogatepass"))
        return self._db.commit_final_artifacts(
            session_id=session_id, request_digest=fingerprint.hexdigest(), artifacts=specs, replace_kinds=replace_kinds
        )

    def _prepare_final_artifacts(
        self, session_id: str, transcript_text: str, include: list[str] | None
    ) -> tuple[list[dict[str, Any]], list[str]]:
        if self._db.get_session(session_id=session_id) is None:
            raise KeyError(f"meeting session not found: {session_id}")
        if not re.search(r"\S", transcript_text):
            raise ValueError("transcript_text is required")
        requested_kinds = self._normalize_requested_kinds(include=include)
        unsupported = [kind for kind in requested_kinds if kind not in _FINALIZABLE_KINDS]
        if unsupported:
            raise ValueError(f"meeting artifact kinds are not finalizable: {', '.join(unsupported)}")

        specs = [
            {
                "kind": kind,
                "format": "json",
                "payload_json": self._final_payload(kind, transcript_text),
                "version": 1,
            }
            for kind in requested_kinds
        ]
        return specs, requested_kinds or list(_DEFAULT_FINAL_KINDS)

    @staticmethod
    def _normalize_requested_kinds(*, include: list[str] | None) -> list[str]:
        """Return ordered, lower-cased, de-duplicated final artifact kinds.

        `None` requests the default final artifact set. An explicit list,
        including an empty list, is preserved as the caller's requested scope
        after trimming blank values and dropping duplicates.
        """
        raw_kinds = list(_DEFAULT_FINAL_KINDS) if include is None else include
        requested_kinds: list[str] = []
        seen: set[str] = set()
        for kind in raw_kinds:
            normalized_kind = str(kind).strip().lower()
            if not normalized_kind or normalized_kind in seen:
                continue
            seen.add(normalized_kind)
            requested_kinds.append(normalized_kind)
        return requested_kinds

    @classmethod
    def _final_payload(cls, kind: str, text: str) -> dict[str, Any]:
        if kind == "summary":
            return {"text": cls._build_summary(text)}
        if kind == "action_items":
            return {"items": cls._extract_action_items(text)}
        if kind == "decisions":
            return {"items": cls._extract_decisions(text)}
        if kind == "speaker_stats":
            return cls._speaker_stats(text)
        raise ValueError(f"Unsupported final artifact kind: {kind}")

    @staticmethod
    def _speaker_stats(text: str) -> dict[str, int]:
        return {
            "word_count": sum(1 for _ in re.finditer(r"\S+", text)),
            "line_count": sum(1 for _ in _NONBLANK_LINE.finditer(text)),
        }

    @staticmethod
    def _build_summary(transcript_text: str) -> str:
        # Preserve spaces within a line and join nonblank lines with one space.
        summary = ""
        previous_end = 0
        for char in re.finditer(r"\S", transcript_text):
            if summary and char.start() > previous_end:
                if _LINE_BREAK.search(transcript_text, previous_end, char.start()):
                    summary += " "
                else:
                    stop = min(char.start(), previous_end + 241 - len(summary))
                    summary += transcript_text[previous_end:stop]
            summary += char[0]
            if len(summary) > 240:
                return summary[:237].rstrip() + "..."
            previous_end = char.end()
        return summary

    @staticmethod
    def _extract_action_items(transcript_text: str) -> list[str]:
        matches = re.findall(r"(?:^|\b)(?:TODO|ACTION)[:\-]\s*([^\.\n]+)", transcript_text, flags=re.IGNORECASE)
        items = [match.strip() for match in matches if match.strip()]
        if items:
            return items
        return []

    @staticmethod
    def _extract_decisions(transcript_text: str) -> list[str]:
        matches = re.findall(r"(?:^|\b)(?:DECISION|DECIDED)[:\-]\s*([^\.\n]+)", transcript_text, flags=re.IGNORECASE)
        decisions = [match.strip() for match in matches if match.strip()]
        if decisions:
            return decisions
        return []
