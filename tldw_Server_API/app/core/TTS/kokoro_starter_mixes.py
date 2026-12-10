"""Starter Kokoro voice mixes and ``mix:`` voice-ID resolution.

Starter mix data is ported from soundglade/kokoro-voice-mixer (MIT).

``mix:starter-<slug>`` names a built-in mix; ``mix:<preset_id>`` names a saved
``voice_mix`` row in the caller's own Media DB. Every failure to resolve raises
the same ``TTSVoiceNotFoundError`` so one user cannot probe for another's IDs.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, MediaDatabaseFileNotFound
from tldw_Server_API.app.core.TTS.kokoro_voice_mix import (
    MIX_ID_RE,
    MixTerm,
    describe_kokoro_voice,
    format_recipe,
    normalize_voice_mix_config,
    parse_recipe,
)
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSVoiceNotFoundError

_STARTER_PREFIX = "mix:starter-"


@dataclass(frozen=True)
class StarterMix:
    slug: str
    name: str
    recipe: str
    speed: float
    sample_text: str


STARTER_MIXES: tuple[StarterMix, ...] = (
    StarterMix(
        "grace", "Grace", "af_nicole+af_aoede(0.2)", 0.9,
        "Hi, I'm Grace. Today we're making pasta with fresh basil, oregano, and a very ripe tomato. "
        "Don't tell anyone, but I can't cook at all.",
    ),
    StarterMix(
        "kate", "Kate", "af_nicole+af_aoede", 0.85,
        "Hey, it's Kate. I took the long route past the zoo, and a zebra winked at me. "
        "Nobody believes me, but I know what I saw.",
    ),
    StarterMix(
        "emily", "Emily", "bf_lily+af_nicole(0.3)", 0.85,
        "Hello, Emily here. I've had a bath, a banana, and a cup of tea, and I'm rather proud of myself. "
        "That counts as a productive afternoon.",
    ),
    StarterMix(
        "james", "James", "bm_lewis+am_onyx(0.2)+af_aoede(0.2)", 0.85,
        "Good evening, this is James. Tonight's programme: a slow walk to the garage, a short laugh, "
        "and absolutely no work. You can thank me later.",
    ),
    StarterMix(
        "matthew", "Matthew", "am_michael+af_aoede(0.5)", 0.85,
        "Hey there, Matthew speaking. My doctor says I need more vitamins and fewer pizzas. "
        "We're still negotiating.",
    ),
    StarterMix(
        "ben", "Ben", "am_echo", 0.85,
        "This is Ben. I've read the whole schedule, and the only thing on it is a nap. Either way, I'm in.",
    ),
    StarterMix(
        "santa", "Santa", "am_santa", 0.9,
        "Ho, ho, ho! Santa here, and I've checked my list twice. Leave the cookies and a glass of water "
        "by the tree, and go to sleep. The reindeer can't land while you're watching.",
    ),
)


def _not_found(voice: str) -> TTSVoiceNotFoundError:
    return TTSVoiceNotFoundError(f"Voice mix not found: {voice}")


def _starter_by_id(voice: str) -> StarterMix | None:
    slug = voice.removeprefix(_STARTER_PREFIX)
    return next((s for s in STARTER_MIXES if s.slug == slug), None)


def _recipe_from_config(config: Any) -> tuple[str, dict[str, Any]] | None:
    """Return (recipe, normalized config), or None if the stored config no longer normalizes."""
    try:
        norm = normalize_voice_mix_config(config)
    except (ValueError, TypeError, AttributeError):
        logger.warning("Stored voice_mix preset no longer normalizes; treating as not found")
        return None
    terms = [MixTerm(v["id"], float(v["weight"])) for v in norm["voices"]]
    return format_recipe(terms), norm


def _explicit_weights(recipe: str) -> str:
    """Single-voice recipes get ``(w)`` so they never pass as a bare voice id for non-Kokoro providers."""
    terms = parse_recipe(recipe)
    if len(terms) == 1:
        return f"{terms[0].voice_id}({terms[0].weight:g})"
    return recipe


def _db_path(user_id: int) -> str:
    return str(DatabasePaths.get_media_db_path(user_id))


def _load_preset(user_id: int, preset_id: str) -> dict[str, Any] | None:
    try:
        with managed_media_database("tts_voice_mix", db_path=_db_path(user_id), existing_only=True) as db:
            return db.get_audio_preset(user_id=str(user_id), preset_id=preset_id, include_deleted=True)
    except MediaDatabaseFileNotFound:
        return None
    except (DatabaseError, sqlite3.Error):
        logger.warning("Voice mix lookup failed; treating as not found")
        return None


async def resolve_mix_voice(voice: str, user_id: int | None) -> str:
    """Resolve ``mix:<id>`` to a recipe string; every failure raises the same not-found error."""
    if not MIX_ID_RE.match(voice):
        raise _not_found(voice)
    if voice.startswith(_STARTER_PREFIX):
        starter = _starter_by_id(voice)
        if starter is None:
            raise _not_found(voice)
        return _explicit_weights(starter.recipe)
    if user_id is None:
        raise _not_found(voice)
    row = await asyncio.to_thread(_load_preset, user_id, voice.removeprefix("mix:"))
    if not row or row.get("kind") != "voice_mix":
        raise _not_found(voice)
    built = _recipe_from_config(row.get("config"))
    if built is None:
        raise _not_found(voice)
    return _explicit_weights(built[0])


def _entry(
    mix_id: str, name: str, recipe: str, speed: float, description: str | None, starter: bool
) -> dict[str, Any]:
    terms = parse_recipe(recipe)
    return {
        "id": mix_id,
        "name": name,
        "language": describe_kokoro_voice(terms[0].voice_id)["language"],
        "description": description
        or "Mix of " + ", ".join(describe_kokoro_voice(t.voice_id)["name"] for t in terms),
        "kind": "mix",
        "starter": starter,
        "recipe": recipe,
        "speed": speed,
    }


def _list_user_presets(user_id: int) -> list[dict[str, Any]]:
    try:
        with managed_media_database("tts_voice_mix", db_path=_db_path(user_id), existing_only=True) as db:
            # 200 is the per-user preset cap (and the list limit's ceiling).
            return db.list_audio_presets(user_id=str(user_id), kind="voice_mix", limit=200)
    except MediaDatabaseFileNotFound:
        return []


def mix_catalog_entries(user_id: int | None, available_voice_ids: Collection[str]) -> list[dict[str, Any]]:
    """Catalog entries for starter mixes (filtered by installed voices) plus the user's saved mixes."""
    entries = [
        _entry(f"{_STARTER_PREFIX}{s.slug}", f"{s.name} · starter", s.recipe, s.speed, None, True)
        for s in STARTER_MIXES
        if all(t.voice_id in available_voice_ids for t in parse_recipe(s.recipe))
    ]
    if user_id is None:
        return entries
    for row in _list_user_presets(user_id):
        built = _recipe_from_config(row.get("config"))
        if built is None:
            continue
        recipe, norm = built
        entries.append(_entry(f"mix:{row['id']}", row["name"], recipe, norm["speed"], None, False))
    return entries
