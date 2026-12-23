"""Canonical graded judgments shared by retrieval tuning admission and execution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

ID_FIELDS = {
    "relevant_media_ids": "media",
    "relevant_note_ids": "note",
    "relevant_chunk_ids": "chunk",
}
TARGET_FIELDS = {*ID_FIELDS, "relevant_spans"}


@dataclass(frozen=True)
class Target:
    """A distinct media, note, chunk, or source-scoped passage in one query."""

    kind: str
    record_id: str
    source: str | None = None
    start: int | None = None
    end: int | None = None


def _record_id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("must include a non-empty target id")
    return str(value).strip()


def _integer(value: Any, field: str) -> int:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"must provide a valid {field}")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"must provide a valid {field}") from exc


def _parse_target(field: str, item: Any) -> tuple[Target, int]:
    fields = item if isinstance(item, Mapping) else {}
    grade_value = fields.get("grade")
    grade = 1 if grade_value is None else _integer(grade_value, f"{field} integer grade")
    if not 0 <= grade <= 3:
        raise ValueError("target grades must be between 0 and 3")
    if field != "relevant_spans":
        value = item
        if isinstance(item, Mapping):
            value = fields.get("id")
            if value is None or value == "":
                value = fields.get("record_id")
        return Target(ID_FIELDS[field], _record_id(value)), grade
    source = fields.get("source")
    if source not in ("media_db", "notes"):
        raise ValueError("relevant_spans entries must use media_db or notes")
    record_id = _record_id(fields.get("record_id"))
    start = _integer(fields.get("start"), "relevant_spans integer start and end offsets")
    end = _integer(fields.get("end"), "relevant_spans integer start and end offsets")
    if end <= start:
        raise ValueError("relevant_spans entries must have end greater than start")
    return Target("span", record_id, source, start, end), grade


def parse_judgments(targets: Mapping[str, Any], errors: list[str]) -> dict[Target, int]:
    """Normalize scalar/object IDs and spans; repeated judgments use their maximum grade."""
    judgments: dict[Target, int] = {}
    for field, items in targets.items():
        if field not in TARGET_FIELDS:
            errors.append("contains unsupported target fields")
            continue
        if not isinstance(items, list) or not items:
            errors.append(f"must include a non-empty {field} list")
            continue
        for item in items:
            try:
                key, grade = _parse_target(field, item)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            judgments[key] = max(judgments.get(key, 0), grade)
    return judgments


class RetrievalJudgments:
    """Index one query's targets and retain stable references for its persisted ranking evidence."""

    def __init__(self, targets: Mapping[str, Any]) -> None:
        errors: list[str] = []
        parsed = parse_judgments(targets, errors)
        if errors:
            raise ValueError(", ".join(errors))
        self.grades = list(parsed.values())
        self.records = [{**asdict(target), "grade": grade} for target, grade in parsed.items()]
        self.ids: dict[tuple[str, str], int] = {}
        self.spans: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
        for index, target in enumerate(parsed):
            if target.source is not None and target.start is not None and target.end is not None:
                self.spans[(target.source, target.record_id)].append((target.start, target.end, index))
            else:
                self.ids[(target.kind, target.record_id)] = index

    def grade_hit(self, identity: dict[str, Any]) -> dict[str, Any]:
        matched = []
        for kind in ("media", "note", "chunk"):
            record_id = identity.get(f"{kind}_id")
            if record_id is None:
                continue
            index = self.ids.get((kind, record_id))
            if index is not None:
                matched.append(index)
        start, end = identity["start"], identity["end"]
        if start is not None and end is not None:
            for left, right, index in self.spans.get((identity["source"], identity["record_id"]), ()):
                if start < right and end > left:
                    matched.append(index)
        return {**identity, "target_indices": matched, "grade": max((self.grades[i] for i in matched), default=0)}
