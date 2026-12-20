from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.RPG.adventure import visible_passages
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.rules.content_packs import RuleLookupItem


@dataclass(frozen=True, slots=True)
class SessionContext:
    text: str
    diagnostics: dict[str, object]


def _known_contacts(snapshot: RPGSnapshotState) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project only disclosed facts and edges for a player-facing GM response."""
    fields = ("name", "title", "status", "summary", "description", "reputation")

    def public(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            key: {k: row[k] for k in fields if isinstance(row.get(k), (str, int, float))}
            for key, row in rows.items() if row.get("discovered", True) is True
        }

    factions = public(snapshot.factions)
    contacts = public(snapshot.npcs)
    for key, view in contacts.items():
        npc = snapshot.npcs[key]
        intent = snapshot.npc_profiles.get(key, {}).get("last_intent")
        if intent:
            view["last_intent"] = intent
        faction = npc.get("faction_id")
        if isinstance(faction, str) and faction in factions:
            view["faction_id"] = faction
        ties = npc.get("ties")
        if isinstance(ties, list):
            view["ties"] = [
                {"kind": tie["kind"], "target": tie["target"]}
                for tie in ties if isinstance(tie, dict) and tie.get("known") is True
                and tie.get("kind") in ("Ally", "Rival", "Owes")
                and isinstance(tie.get("target"), str) and tie["target"] in contacts
            ]
    return contacts, factions


def _ranked_state(snapshot: RPGSnapshotState, query: str | None) -> list[tuple[int, int, int, str, str]]:
    """Rank matching entities first, interleaving sections and breaking ties by stable ID."""
    terms = set(re.findall(r"\w+", (query or "").casefold()))
    contacts, factions = _known_contacts(snapshot)
    groups = (
        ("actors", snapshot.actors),
        ("adventure", {str(i): row for i, row in enumerate(visible_passages(snapshot, "table"), 1)}),
        ("quests", snapshot.quests),
        ("objectives", snapshot.quest_plans),
        ("journal", snapshot.journal),
        ("inventory", snapshot.inventory),
        ("clocks", snapshot.clocks),
        ("locations", snapshot.locations),
        ("factions", factions),
        ("resources", snapshot.resources),
        ("npcs", contacts),
        ("rulings", snapshot.unresolved_rulings),
    )
    rows = []
    for priority, (section, records) in enumerate(groups):
        for index, key in enumerate(sorted(records)):
            content = json.dumps(records[key], ensure_ascii=False, sort_keys=True)
            line = f"{section.title()} [{key}]: {content}"
            score = len(terms.intersection(re.findall(r"\w+", line.casefold()))) if terms else 0
            rows.append((-score, index, priority, section, line))
    return sorted(rows)


class SessionContextBuilder:
    def __init__(self, max_chars: int) -> None:
        self.max_chars = max(1, int(max_chars))

    def build(
        self,
        adapter_key: str,
        session_title: str,
        snapshot: RPGSnapshotState,
        rules_results: list[RuleLookupItem],
        rules_diagnostics: dict[str, Any] | None = None,
        query: str | None = None,
    ) -> SessionContext:
        lines: list[str] = []
        omitted_sections: list[str] = []
        original_length = 0
        used = 0

        def append_line(line: str, section: str) -> bool:
            nonlocal original_length, used
            stripped = line.strip()
            if not stripped:
                return True
            original_length += len(stripped) + int(original_length > 0)
            candidate_length = used + len(stripped) + int(bool(lines))
            if candidate_length > self.max_chars:
                if section not in omitted_sections:
                    omitted_sections.append(section)
                return False
            used = candidate_length
            lines.append(stripped)
            return True

        append_line(f"RPG session: {session_title}", "header")
        if snapshot.custom_rules:
            append_line("Custom rules: " + json.dumps(snapshot.custom_rules, sort_keys=True), "header")
        else:
            append_line(f"Rules adapter: {adapter_key}", "header")

        scene_summary = str(snapshot.scene.get("summary") or snapshot.scene.get("title") or "").strip()
        if scene_summary:
            append_line(f"Scene: {scene_summary}", "scene")

        if snapshot.calendar:
            append_line(f"World day: {snapshot.calendar['day']}", "calendar")
            known = sorted(
                (row for row in snapshot.calendar["schedule"].values() if row["known"]),
                key=lambda item: (item["day"], item["schedule_id"]),
            )
            # Give the GM recent consequences and near-term obligations without
            # letting a long calendar crowd out the rest of the campaign.
            past = [row for row in known if "resolved_day" in row][-3:]
            upcoming = [row for row in known if "resolved_day" not in row][:5]
            for row in [*past, *upcoming]:
                phase = "Passed" if "resolved_day" in row else "Upcoming"
                append_line(f"{phase} day {row['day']}: {row['title']}", "calendar")

        if snapshot.encounter.get("active"):
            append_line("Encounter: " + json.dumps(snapshot.encounter, sort_keys=True, ensure_ascii=False), "encounter")

        ranked = _ranked_state(snapshot, query)
        for rank, _, _, section, line in ranked:
            if rank < 0:
                append_line(line, section)

        for message in snapshot.table_messages[-3:]:
            append_line(f"Table [{message['actor_id']}]: {message['text']}", "table_messages")

        for recap in reversed(snapshot.memory):
            label = f"Recap (session {recap['source_session_id']}, events {recap['start']}–{recap['end']})"
            append_line(f"{label}: {recap['text']}", "memory")

        if snapshot.notes:
            notes_open = append_line("Recent notes:", "notes")
            for note in snapshot.notes[-5:]:
                text = str(note.get("text") or note.get("summary") or "").strip()
                if text and (not notes_open or not append_line(f"- {text}", "notes")):
                    break

        if snapshot.unresolved_rulings:
            append_line(f"Open rulings: {len(snapshot.unresolved_rulings)}", "rulings")

        user_rules = [item for item in rules_results if item.origin == "user_provided" and item.text.strip()]
        bundled_rules = [item for item in rules_results if item.origin == "bundled_citation"]
        if user_rules:
            evidence_open = append_line("Rules evidence:", "rules")
            for item in user_rules:
                citation = item.citation
                snippet = item.text.strip()
                line = f"- {citation.source_title} [{citation.snippet_id}]: {snippet}"
                if not evidence_open or not append_line(line, "rules"):
                    break

        if bundled_rules:
            citations_open = append_line("Rules citations:", "rules")
            for item in bundled_rules:
                citation = item.citation
                if not citations_open or not append_line(f"- {citation.source_title}: {citation.source_url}", "rules"):
                    break

        for rank, _, _, section, line in ranked:
            if rank == 0:
                append_line(line, section)

        text = "\n".join(lines)
        truncated = bool(omitted_sections)

        return SessionContext(
            text=text,
            diagnostics={
                "truncated": truncated,
                "max_chars": self.max_chars,
                "original_chars": original_length,
                "returned_chars": len(text),
                "rules_result_count": len(rules_results),
                "rules_lookup": dict(rules_diagnostics or {}),
                "omitted_sections": omitted_sections,
            },
        )
