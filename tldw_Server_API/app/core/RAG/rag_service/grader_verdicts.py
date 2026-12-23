"""Decode the boolean verdicts and bounded scores returned by RAG judges."""

from math import isfinite
from typing import Any

from tldw_Server_API.app.core.LLM_Calls.structured_output import parse_first_json_container


def parse_grader_object(text: str) -> dict[str, Any]:
    """Accept one complete verdict object, optionally in a single-element list."""
    payload = parse_first_json_container(text)
    if isinstance(payload, list) and len(payload) == 1:
        payload = payload[0]
    if not isinstance(payload, dict):
        raise ValueError("Expected one grading verdict")
    return payload


def parse_grader_verdict(value: object) -> bool:
    """Accept JSON booleans and the textual yes/no and true/false verdicts."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "yes"}:
            return True
        if token in {"false", "no"}:
            return False
    raise ValueError("Unrecognized grader verdict")


def bounded_grader_score(value: object) -> float:
    """Clamp finite numeric scores and reject missing values, booleans and infinities."""
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError("Missing or invalid grader score")
    score = float(value)
    if not isfinite(score):
        raise ValueError("Nonfinite grader score")
    return max(0.0, min(1.0, score))
