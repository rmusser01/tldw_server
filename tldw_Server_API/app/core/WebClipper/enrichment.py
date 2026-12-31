"""Merge Web Clipper evidence and replace only machine-authored Markdown."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from .schemas import WebClipperEnrichmentPayload

SECTION_START = "<!-- web-clipper-enrichment:start -->"
SECTION_END = "<!-- web-clipper-enrichment:end -->"
SUMMARY_LIMITS = {"ocr": 1500, "vlm": 1000}
MACHINE_LIMIT = 2500
_MISMATCH = "source_note_version_mismatch"


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _render_summaries(summaries: dict[str, str]) -> str:
    lines = []
    remaining = MACHINE_LIMIT
    for kind, limit in SUMMARY_LIMITS.items():
        summary = summaries.get(kind, "")[: min(remaining, limit)].strip()
        if summary:
            lines.extend([f"### {kind.upper()}", summary])
            remaining -= len(summary)
    if not lines:
        return ""
    body = "\n\n".join(["## Web Clipper Analysis", *lines])
    return f"{SECTION_START}\n{body}\n{SECTION_END}"


def _owned_section(content: str, analysis: dict[str, Any]) -> tuple[int, int, dict[str, str]] | None:
    """Find an actual rendered block backed by the sidecar, outside Markdown fences.

    Legacy rows also stored refused inline summaries. Only the matching subset
    of the two slots which is visible in this note is evidence for adoption.
    """
    known = {}
    for kind in SUMMARY_LIMITS:
        slot = analysis.get(kind)
        if isinstance(slot, dict):
            summary = slot.get("applied_inline_summary", slot.get("inline_summary"))
            if isinstance(summary, str) and summary.strip():
                known[kind] = summary
    if not known:
        return None
    candidates = []
    for size in range(len(known), 0, -1):
        for kinds in combinations(known, size):
            subset = {kind: known[kind] for kind in kinds}
            block = _render_summaries(subset)
            candidates.extend([(block, subset), (block.replace("\n", "\r\n"), subset)])
    matches: dict[int, tuple[int, int, dict[str, str]]] = {}
    fence = ""
    offset = 0
    for line in content.splitlines(keepends=True):
        visible = line.rstrip("\r\n")
        match = _FENCE.match(visible)
        if match:
            mark, rest = match.groups()
            if not fence and (mark[0] != "`" or "`" not in rest):
                fence = mark
            elif fence and mark.startswith(fence) and not rest.strip():
                fence = ""
        elif not fence and visible == SECTION_START:
            for block, subset in candidates:
                end = offset + len(block)
                if content.startswith(block, offset) and (end == len(content) or content[end] in "\r\n"):
                    matches[offset] = (offset, end, subset)
                    break
        offset += len(line)
    if len(matches) == 1:
        return next(iter(matches.values()))
    if not matches:
        return None

    # The same Markdown can occur verbatim in user text. Keep only an offset
    # verified against the exact note we wrote (also allowing later appends or
    # prepends). Ambiguous legacy blocks have no such receipt: leave them intact.
    receipts = [
        slot["section_receipt"]
        for kind in SUMMARY_LIMITS
        if isinstance(slot := analysis.get(kind), dict)
        and isinstance(slot.get("section_receipt"), dict)
        and isinstance(slot["section_receipt"].get("revision"), int)
    ]
    if not receipts:
        return None
    receipt = max(receipts, key=lambda row: row["revision"])
    size, start = receipt.get("size"), receipt.get("start")
    if not isinstance(size, int) or not isinstance(start, int) or not 0 <= start < size <= len(content):
        return None
    positions = {
        base + start
        for base in {0, len(content) - size}
        if base + start in matches and _digest(content[base : base + size]) == receipt.get("digest")
    }
    return matches[positions.pop()] if len(positions) == 1 else None


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def render_prior_section(analysis: dict[str, Any], content: str) -> str:
    owned = _owned_section(content, analysis)
    return _render_summaries(owned[2]) if owned else ""


@dataclass
class EnrichmentUpdate:
    analysis: dict[str, Any]
    content: str
    inline_applied: bool
    conflict_reason: str | None
    summary: str | None


def merge_delivery(
    current: dict[str, Any],
    content: str,
    version: int,
    payload: WebClipperEnrichmentPayload,
    *,
    competing_inline: bool = False,
) -> EnrichmentUpdate:
    """Choose the active slot, latest conflicting evidence and proposed inline contents."""
    kind = payload.enrichment_type
    prior = current.get(kind)
    prior = prior if isinstance(prior, dict) else {}
    analysis = dict(current)
    summary = (payload.inline_summary or "").strip()[: SUMMARY_LIMITS[kind]].strip() or None
    incoming = {
        "status": payload.status,
        "inline_summary": summary,
        "structured_payload": payload.structured_payload,
        "error": payload.error,
        "source_note_version": payload.source_note_version,
    }
    wants_inline = payload.status == "complete" and summary is not None
    prior_version = prior.get("source_note_version")
    same = all(prior.get(field) == value for field, value in incoming.items())
    replay = same and prior.get("applied_note_version") == version
    mismatch = version != payload.source_note_version or competing_inline
    conflict = _MISMATCH if wants_inline and mismatch and not replay else None
    if same and (replay or not wants_inline or mismatch):
        return EnrichmentUpdate(analysis, content, bool(replay), conflict, summary)

    owned = _owned_section(content, current)
    visible = owned[2].copy() if owned is not None else {}
    # A competing request can record refused evidence before the reserved
    # Sync winner recovers its failed projection. That evidence is not a write.
    recover_winner = (
        wants_inline
        and not mismatch
        and prior_version == payload.source_note_version
        and prior.get("status") == "complete"
        and prior.get("applied_note_version") is None
        and (kind not in visible or visible[kind] != prior.get("inline_summary"))
    )
    rank = {"pending": 0, "running": 1, "failed": 2, "complete": 3}
    prior_status = prior.get("status")
    prior_rank = rank.get(prior_status, -1) if isinstance(prior_status, str) else -1
    superseded = (
        not same
        and not recover_winner
        and isinstance(prior_version, int)
        and (
            payload.source_note_version < prior_version
            or (
                payload.source_note_version == prior_version
                and (prior_rank > rank[payload.status] or prior_status == "complete")
            )
        )
    )
    if superseded:
        # Keep one bounded conflict per kind. Retries and still older callbacks cannot erase newer evidence.
        last = prior.get("last_conflict")
        last_version = last.get("source_note_version") if isinstance(last, dict) else None
        if not isinstance(last_version, int) or payload.source_note_version >= last_version:
            analysis[kind] = {**prior, "last_conflict": incoming}
        return EnrichmentUpdate(analysis, content, False, conflict, summary)

    inline = wants_inline and not mismatch
    incoming["applied_inline_summary"] = summary if inline else visible.get(kind)
    if prior.get("last_conflict") is not None:
        incoming["last_conflict"] = prior["last_conflict"]
    if recover_winner and not same:
        incoming["last_conflict"] = {
            field: prior.get(field)
            for field in ("status", "inline_summary", "structured_payload", "error", "source_note_version")
        }
    if "section_receipt" in prior:
        incoming["section_receipt"] = prior["section_receipt"]
    analysis[kind] = incoming
    if inline and summary is not None:
        visible[kind] = summary
        section = _render_summaries(visible)
        if owned is None:
            prefix = content + ("\n\n" if content else "")
            start = len(prefix)
            new_content = prefix + section
        else:
            start, end, _ = owned
            new_content = content[:start] + section + content[end:]
        applied_version = version + int(new_content != content)
        incoming["applied_note_version"] = applied_version
        incoming["section_receipt"] = {
            "revision": applied_version,
            "start": start,
            "size": len(new_content),
            "digest": _digest(new_content),
        }
        content = new_content
    return EnrichmentUpdate(analysis, content, inline, conflict, summary)
