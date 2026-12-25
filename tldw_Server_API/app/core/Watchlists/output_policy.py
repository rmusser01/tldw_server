"""Watchlists output rules lifted out of the endpoint handlers (TASK-13950.26 PR C).

Two rules: the lazy purge of expired outputs that runs before outputs are read or created, and
the TTS-brief auto-enable decision made while an output is generated.
"""

from __future__ import annotations

from dataclasses import dataclass

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


@dataclass(frozen=True)
class TtsBriefDecision:
    """Whether to generate a TTS brief, whether the rule chose that, and the clamped threshold."""

    generate: bool
    auto: bool
    max_items: int


def resolve_tts_brief(
    *,
    enabled: bool,
    max_items: int,
    generate_tts: bool,
    generate_tts_explicit: bool,
    item_count: int,
) -> TtsBriefDecision:
    """Auto-enable the TTS brief for small runs unless the request chose explicitly."""
    max_items = max(max_items, 0)
    if not generate_tts_explicit and enabled and max_items > 0 and item_count <= max_items:
        return TtsBriefDecision(generate=True, auto=True, max_items=max_items)
    return TtsBriefDecision(generate=generate_tts, auto=False, max_items=max_items)


def purge_expired_outputs(collections_db: CollectionsDatabase) -> int:
    """Hard-delete expired outputs; call before outputs are read or created."""
    return collections_db.purge_expired_outputs()
