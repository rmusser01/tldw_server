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
from typing import TypeVar

from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError

T = TypeVar("T")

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
    return "+".join(
        t.voice_id if t.weight == 1 else f"{t.voice_id}({t.weight:g})" for t in terms
    )


def blend_styles(terms: Sequence[MixTerm], load_style: Callable[[str], T]) -> T:
    """Weighted mean of style arrays (numpy or torch); callers cast the result."""
    total = sum(t.weight for t in terms)
    return sum(t.weight * load_style(t.voice_id) for t in terms) / total  # type: ignore[return-value]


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
