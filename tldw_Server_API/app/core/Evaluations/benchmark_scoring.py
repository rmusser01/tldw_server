"""Parse benchmark judge output on the scale requested by its caller."""

import json
import re
from typing import Literal

from .scoring import normalize_judge_score

# Match the entire numeric token, including any supplied denominator. A prefix of
# a percentage, exponent or fraction on another scale is never a score.
_DECIMAL = r"(?>[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))"
_NUMBER = rf"(?P<value>{_DECIMAL})"
_SCALE = rf"[ \t]*(?:/|out[ \t]+of)[ \t]*(?P<denominator>{_DECIMAL})"
_VALUE = rf"{_NUMBER}(?:{_SCALE})?"
_END = r"(?![.,:][0-9]|[ \t]*(?:/|%|[+–-][ \t]*[0-9]|out\b))(?=$|\s|[.,:;!)])"
_LABEL = re.compile(
    rf"\b(?:score|rating)[*_\s]*(?::|=|\bis\b)[*_\s]*{_NUMBER}(?>[*_]*)(?:{_SCALE})?(?>[*_]*){_END}", re.I
)
_LINE = re.compile(rf"^[ \t]*{_VALUE}[ \t]*$", re.M | re.I)
_POINTS = re.compile(rf"(?<![\w./+-]){_NUMBER}{_SCALE}[ \t]+points?\b", re.I)
_GRADE = re.compile(r"GRADE[*_\s]*:[*_\s\[]*(correct|incorrect|not[_ ]attempted)\b(?!/)", re.I)


def parse_benchmark_reply(
    reply: str, *, scale_max: Literal[1, 10], asks_grade: bool = False
) -> tuple[float | None, str]:
    """Read a unit score or the declared 1–10 rubric, with SimpleQA grades when requested."""
    if not isinstance(reply, str):
        return None, ""
    explanation = reply
    denominator = None
    structured = None
    text = reply.lstrip()
    if text.startswith(("{", "[")):
        try:
            structured = json.loads(reply)
        except (ValueError, RecursionError):
            if text.startswith("{"):
                return None, ""
        else:
            if not isinstance(structured, dict):
                return None, ""
    if structured is not None:
        value = structured.get("score")
        explanation = str(structured.get("explanation", reply))
        if isinstance(value, str):
            match = re.fullmatch(_VALUE, value.strip(), re.I)
            if not match:
                return None, ""
            value = float(match["value"])
            denominator = match["denominator"]
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, ""
    else:
        if "\n" in reply:
            # Keep the established explanation, including component fractions on other scales.
            explanation = "\n".join(
                line for line in reply.split("\n") if not re.fullmatch(r"\s*\d+(?:\.\d+)?\s*(?:/\s*10)?\s*", line)
            )
        if asks_grade and (grade := _GRADE.search(reply)):
            return float(grade[1].lower() == "correct"), explanation.strip()
        match = _LABEL.search(reply) or _POINTS.search(reply) or _LINE.search(reply)
        if not match:
            return None, ""
        value = float(match["value"])
        denominator = match["denominator"]

    minimum = 0 if scale_max == 1 else 1
    if denominator is not None and (float(denominator) != scale_max or 0 < value < minimum):
        return None, ""
    if not 0 <= value <= scale_max:
        return None, ""
    return normalize_judge_score(value, scale_min=minimum, scale_max=scale_max), explanation.strip()
