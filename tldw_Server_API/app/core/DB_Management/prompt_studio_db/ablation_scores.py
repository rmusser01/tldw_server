"""Compare saved Studio versions using only the same fully graded held-out rows."""

from math import fsum, isfinite
from typing import Any, TypeGuard

from tldw_Server_API.app.core.Utils.provider_stream_messages import PROVIDER_STREAM_ERROR_MESSAGES

VARIANTS = ("original", "rewrite", "original_examples", "rewrite_examples")
_REASONS = frozenset(PROVIDER_STREAM_ERROR_MESSAGES) | {
    "pending",
    "running",
    "cancelled",
    "failed",
    "source_changed",
    "access_revoked",
    "not_run",
    "case_failed",
    "timeout",
    "prompt_length_limit",
    "invalid_score",
    "execution_stopped",
    "credentials_unavailable",
    "incomplete_evidence",
    "grading_failed",
    "renderer_changed",
    "budget_exhausted",
}
_INVALID = "Invalid four-way evaluation evidence"


def _number(value: Any) -> TypeGuard[int | float]:
    """Keep booleans and non-finite values out of arithmetic."""
    return type(value) in (int, float) and 0 <= value <= 1e100 and isfinite(value)


def choose_variant(totals: dict[str, float], *, complete: bool) -> tuple[str, str]:
    """Keep the original unless a unique winner has complete supporting evidence."""
    if not complete:
        return "original", "incomplete_evidence"
    if set(totals) != set(VARIANTS) or not all(map(_number, totals.values())):
        raise ValueError(_INVALID)
    best = max(totals.values())
    leaders = [role for role in VARIANTS if totals[role] == best]
    if len(leaders) != 1:
        return "original", "tie"
    role = leaders[0]
    return role, "original_best" if role == "original" else "variant_improved"


def _usage(cells: list[dict]) -> dict:
    """Summarize only observed quantities, never treating absent measurements as zero."""
    usage = [cell["usage"] for cell in cells if isinstance(cell.get("usage"), dict)]
    result = {}
    for field in ("input_tokens", "latency_ms", "cost"):
        samples = [item for item in usage if _number(item.get(field))]
        count = len(samples)
        entry: dict[str, int | float | str | None] = {
            "observed": count,
            "mean": fsum(item[field] for item in samples) / count if count else None,
        }
        if field == "cost":
            currencies = {
                code
                if isinstance(code := item.get("currency"), str)
                and len(code) == 3
                and code.isascii()
                and code.isalpha()
                and code.isupper()
                else None
                for item in samples
            }
            currency = currencies.pop() if len(currencies) == 1 else None
            if not currency:
                entry["mean"] = None
            entry["currency"] = currency
        result[field] = entry
    return result


def _contrasts(variants: dict) -> dict:
    """Compute all differences on the same denominator before display rounding."""
    o, r, oe, re = (variants[key]["mean"] for key in VARIANTS)
    return {
        "rewrite_without_examples": r - o if o is not None else None,
        "rewrite_with_examples": re - oe if o is not None else None,
        "examples_on_original": oe - o if o is not None else None,
        "examples_on_rewrite": re - r if o is not None else None,
        "combined": re - o if o is not None else None,
        "interaction": fsum([re, -r, -oe, o]) if o is not None else None,
    }


def _cell(raw: dict, seen: set[int], reason: str | None) -> dict:
    """Reject invented grades, unknown outcomes and repeated run references."""
    if not isinstance(raw, dict):
        raise ValueError(_INVALID)
    code = raw.get("reason")
    if code is not None and (not isinstance(code, str) or code not in _REASONS):
        raise ValueError(_INVALID)
    outcome = raw.get("outcome")
    run = raw.get("run_id")
    score = raw.get("score")
    if run is not None:
        if type(run) is not int or run <= 0 or run in seen:
            raise ValueError(_INVALID)
        seen.add(run)
    if outcome == "graded":
        if code is not None or run is None or not _number(score) or score > 1:
            raise ValueError(_INVALID)
    elif outcome not in ("failed", "not_run") or score is not None:
        raise ValueError(_INVALID)
    if outcome == "not_run":
        if run is not None:
            raise ValueError(_INVALID)
        return {"outcome": outcome, "score": None, "run_id": None, "reason": code or reason or "not_run"}
    return {key: raw.get(key) for key in ("outcome", "score", "run_id", "reason")}


def ablation_report(snapshot: dict, sides: dict, variant_ids: dict, *, reason: str | None) -> dict:
    """Project durable evidence to authorized detail without changing the saved experiment."""
    if reason is not None and (not isinstance(reason, str) or reason not in _REASONS):
        raise ValueError(_INVALID)
    preview = snapshot["preview"]
    ids = preview["held_out_ids"]
    keys = {str(case) for case in ids}
    if len(keys) != len(ids) or set(sides) - keys or set(variant_ids) != set(VARIANTS):
        raise ValueError(_INVALID)
    available = [value for value in variant_ids.values() if value is not None]
    if len(set(available)) != len(available) or any(type(value) is not int or value <= 0 for value in available):
        raise ValueError(_INVALID)
    if any(
        not variant_ids[role] or variant_ids[role] != snapshot["sources"][role]["id"]
        for role in ("original", "rewrite")
    ):
        raise ValueError(_INVALID)
    seen: set[int] = set()
    rows = []
    complete = []
    for case in ids:
        key = str(case)
        source = sides.get(key, {})
        if not isinstance(source, dict) or set(source) - set(VARIANTS):
            raise ValueError(_INVALID)
        cells = {role: _cell(source.get(role, {"outcome": "not_run"}), seen, reason) for role in VARIANTS}
        if any(variant_ids[role] is None and cell["outcome"] != "not_run" for role, cell in cells.items()):
            raise ValueError(_INVALID)
        rows.append({"case_id": case, "grader": snapshot["graders"][key], "cells": cells})
        if all(cell["outcome"] == "graded" for cell in cells.values()):
            complete.append(source)
    variants = {}
    totals = {}
    count = len(complete)
    for role in VARIANTS:
        outcomes = [row["cells"][role]["outcome"] for row in rows]
        graded = [row[role] for row in complete]
        totals[role] = fsum(cell["score"] for cell in graded)
        deltas = [row[role]["score"] - row["original"]["score"] for row in complete]
        variants[role] = {
            "prompt_id": variant_ids[role],
            "source_prompt_id": variant_ids[role.removesuffix("_examples")],
            "graded": outcomes.count("graded"),
            "failed": outcomes.count("failed"),
            "not_run": outcomes.count("not_run"),
            "mean": totals[role] / count if count else None,
            "gained": sum(d > 0 for d in deltas),
            "regressed": sum(d < 0 for d in deltas),
            "unchanged": deltas.count(0),
            "usage": _usage(graded),
        }
    winner, decision = choose_variant(totals, complete=preview["ready"] and 2 <= count == len(ids))
    if reason is not None:
        winner, decision = "original", reason
    return {
        **preview,
        "rows": rows,
        "complete_count": count,
        "held_out_count": len(ids),
        "variants": variants,
        "contrasts": _contrasts(variants),
        "recommended_prompt_id": variant_ids[winner],
        "decision_reason": decision,
    }
