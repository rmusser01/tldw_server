"""Kokoro voice-mix recipe grammar and style blending.

A recipe is ``voice[(weight)]`` terms joined by ``+``, e.g.
``af_nicole+af_aoede(0.2)``. A term without a weight has weight 1. The first
term is the base voice and decides language.

Idea and recipe format credit: soundglade/kokoro-voice-mixer (MIT).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, Self, TypeVar

from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError


class _Style(Protocol):
    def __rmul__(self, weight: float, /) -> Self: ...

    def __add__(self, other: Self, /) -> Self: ...

    def __truediv__(self, divisor: float, /) -> Self: ...


T = TypeVar("T", bound=_Style)

KOKORO_ENGLISH_VOICES: tuple[str, ...] = (
    *(f"af_{n}" for n in ("alloy", "aoede", "bella", "heart", "jessica", "kore",
                          "nicole", "nova", "river", "sarah", "sky")),
    *(f"am_{n}" for n in ("adam", "echo", "eric", "fenrir", "liam", "michael",
                          "onyx", "puck", "santa")),
    *(f"bf_{n}" for n in ("alice", "emma", "isabella", "lily")),
    *(f"bm_{n}" for n in ("daniel", "fable", "george", "lewis")),
)

MAX_MIX_VOICES = 5
_TERM = r"[a-z]{2}_[a-z]+(?:\(\d+(?:\.\d+)?\))?"
RECIPE_SYNTAX_RE = re.compile(rf"^{_TERM}(?:\+{_TERM}){{0,{MAX_MIX_VOICES - 1}}}$")
MIX_ID_RE = re.compile(r"^mix:[A-Za-z0-9_-]{1,100}$")
_TERM_RE = re.compile(r"^([a-z]{2}_[a-z]+)(?:\((\d+(?:\.\d+)?)\))?$")


@dataclass(frozen=True)
class MixTerm:
    voice_id: str
    weight: float


def is_recipe(voice: str) -> bool:
    """True when the voice string looks like a recipe rather than a plain voice ID."""
    return "+" in voice or "(" in voice


def parse_recipe(recipe: str, known_voice_ids: Collection[str] | None = None) -> list[MixTerm]:
    """Parse and validate a recipe; raises TTSInvalidInputError naming the offender."""
    parts = recipe.split("+")
    if len(parts) > MAX_MIX_VOICES:
        raise TTSInvalidInputError(f"Voice mix '{recipe}' has more than {MAX_MIX_VOICES} voices")
    terms: list[MixTerm] = []
    for part in parts:
        m = _TERM_RE.match(part)
        if not m:
            raise TTSInvalidInputError(f"Invalid voice mix term '{part}' in '{recipe}'")
        voice_id = m.group(1)
        weight = float(m.group(2)) if m.group(2) is not None else 1.0
        if not math.isfinite(weight) or weight <= 0:
            raise TTSInvalidInputError(f"Weight for voice '{voice_id}' must be a positive number")
        if known_voice_ids is not None and voice_id not in known_voice_ids:
            raise TTSInvalidInputError(f"Unknown voice '{voice_id}' in voice mix")
        if any(t.voice_id == voice_id for t in terms):
            raise TTSInvalidInputError(f"Duplicate voice '{voice_id}' in voice mix")
        terms.append(MixTerm(voice_id, weight))
    return terms


def format_recipe(terms: Sequence[MixTerm]) -> str:
    """Render terms back to recipe syntax, omitting weights equal to 1."""
    # Fixed decimal notation keeps the float's round-trip precision without
    # introducing exponents, which are outside the recipe grammar.
    return "+".join(
        t.voice_id if t.weight == 1 else f"{t.voice_id}({Decimal(str(t.weight)):f})"
        for t in terms
    )


def blend_styles(terms: Sequence[MixTerm], load_style: Callable[[str], T]) -> T:
    """Weighted mean of style arrays (numpy or torch); callers cast the result."""
    peak = max(t.weight for t in terms)  # normalize so huge weights can't overflow the sum
    weights = [t.weight / peak for t in terms]
    total = sum(weights)
    weighted = (w * load_style(t.voice_id) for w, t in zip(weights, terms))
    blended = next(weighted)
    for style in weighted:
        blended = blended + style
    return blended / total


def describe_kokoro_voice(voice_id: str) -> dict[str, str]:
    """Derive display metadata from a Kokoro voice ID such as ``bf_lily``."""
    prefix, _, name = voice_id.partition("_")
    british = prefix[:1] == "b"
    gender = "male" if prefix[1:2] == "m" else "female"
    accent = "British" if british else "American"
    return {
        "name": name.capitalize(),
        "gender": gender,
        "language": "en-gb" if british else "en-us",
        "description": f"{accent} {gender} voice",
    }


MIX_WEIGHT_MAX = 100.0
MIX_SPEED_MIN = 0.5
MIX_SPEED_MAX = 2.0


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def normalize_voice_mix_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a saved-mix preset config; returns only the known keys. Raises ValueError."""
    if not isinstance(config, dict):
        raise ValueError("voice_mix config must be an object")
    if config.get("provider", "kokoro") != "kokoro":
        raise ValueError("voice_mix provider must be 'kokoro'")
    raw = config.get("voices")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_MIX_VOICES:
        raise ValueError(f"voice_mix needs 1 to {MAX_MIX_VOICES} voices")
    voices: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each voice must be an object with id and weight")
        voice_id = item.get("id")
        if not isinstance(voice_id, str) or voice_id not in KOKORO_ENGLISH_VOICES:
            raise ValueError(f"Unknown voice '{voice_id}' in voice mix")
        weight = _finite_number(item.get("weight", 1), f"Weight for voice '{voice_id}'")
        if not 0 < weight <= MIX_WEIGHT_MAX:
            raise ValueError(f"Weight for voice '{voice_id}' must be above 0 and at most {MIX_WEIGHT_MAX:g}")
        voices.append({"id": voice_id, "weight": weight})
    try:  # reuse the recipe rules: known voice, no duplicates
        parse_recipe(
            format_recipe([MixTerm(v["id"], v["weight"]) for v in voices]), KOKORO_ENGLISH_VOICES
        )
    except TTSInvalidInputError as exc:
        raise ValueError(str(exc)) from exc
    speed = _finite_number(config.get("speed", 1.0), "speed")
    if not MIX_SPEED_MIN <= speed <= MIX_SPEED_MAX:
        raise ValueError(f"speed must be between {MIX_SPEED_MIN:g} and {MIX_SPEED_MAX:g}")
    return {"provider": "kokoro", "voices": voices, "speed": speed}
