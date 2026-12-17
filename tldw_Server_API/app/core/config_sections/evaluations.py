from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve


def evaluations_persona_dialogue_max_work_env(env: Mapping[str, str] | None = None) -> str | None:
    """The live ``EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK`` text, blank kept, ``None`` when unset."""
    return resolve(("EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK",), env=env, blank_env=True).value
