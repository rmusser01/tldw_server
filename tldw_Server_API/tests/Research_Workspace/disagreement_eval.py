"""Offline Disagreement Explorer evaluation. Only inputs() may be shown to a candidate."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

_FIXTURE = Path(__file__).with_name("disagreement_pairs.json")
_LABELS = ("direct_conflict", "context_difference", "unresolved", "agreement")


def cases() -> list[dict]:
    """Read the labeled fixtures fresh so caller mutations cannot affect other runs."""
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def inputs() -> list[dict[str, str]]:
    """Expose question and source text only. IDs are opaque bookkeeping keys."""
    return [{k: row[k] for k in ("id", "question", "left", "right")} for row in cases()]


def evaluate(predictions: list[dict[str, str]]) -> dict:
    """Score one explicit prediction per pair. An abstention must be submitted as unresolved."""
    rows = cases()
    expected = {row["id"]: row["label"] for row in rows}
    if len(expected) != 30 or Counter(expected.values()) != dict.fromkeys(_LABELS[:3], 10):
        raise ValueError("Invalid evaluation set")
    counts = {label: dict.fromkeys(_LABELS, 0) for label in _LABELS[:3]}
    errors = []
    for result in predictions:
        key = result.get("id")
        label = result.get("label")
        if key not in expected or label not in _LABELS:
            raise ValueError("Unknown pair, duplicate prediction or invalid label")
        truth = expected.pop(key)
        counts[truth][label] += 1
        if truth != label:
            errors.append({"id": key, "expected": truth, "actual": label})
    if expected:
        raise ValueError("Missing predictions")
    false_conflicts = counts["context_difference"]["direct_conflict"] + counts["unresolved"]["direct_conflict"]
    return {
        "fixture_sha256": sha256(_FIXTURE.read_bytes()).hexdigest(),
        "confusion": counts,
        "errors": sorted(errors, key=lambda item: item["id"]),
        "meets_pair_target": counts["direct_conflict"]["direct_conflict"] >= 9 and false_conflicts == 0,
    }
