"""Research Radar settings, and the provider keys its searches use, read from the environment (TASK-17733)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve

Env = Mapping[str, str] | None


def _text(name: str, env: Env, default: str = "") -> str:
    """Return a trimmed value. An explicit blank stays blank instead of falling back to the default."""
    return (resolve((name,), env=env, default=default, blank_env=True).value or "").strip()


def radar_on(env: Env = None) -> bool:
    """On unless an operator sets another value. A blank one turns Radar off."""
    return is_truthy(_text("RESEARCH_RADAR_ENABLED", env, "1"))


def citations_on(env: Env = None) -> bool:
    """Recurring citation requests need their own approval."""
    return is_truthy(_text("RESEARCH_RADAR_CITATIONS_ENABLED", env))


def ranking_on(env: Env = None) -> bool:
    """Experimental ranking needs its own approval."""
    return is_truthy(_text("RESEARCH_RADAR_RANKING_ENABLED", env))


def trends_on(env: Env = None) -> bool:
    """The experimental trend report needs its own approval."""
    return is_truthy(_text("RESEARCH_RADAR_TRENDS_ENABLED", env))


def firecrawl_search_on(env: Env = None) -> bool:
    """Exploring through Firecrawl needs its own approval."""
    return is_truthy(_text("RESEARCH_RADAR_FIRECRAWL_ENABLED", env))


def firecrawl_passages_on(env: Env = None) -> bool:
    """Reading passages through Firecrawl needs its own approval."""
    return is_truthy(_text("RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED", env))


def continuation_secret(env: Env = None) -> str:
    """Return the dedicated sealing key, or an empty string to derive one from the auth secret."""
    return _text("RESEARCH_RADAR_CONTINUATION_KEY", env)


def ranking_model(env: Env = None) -> str:
    """Return the local model name an operator chose. The caller validates it."""
    return _text("RESEARCH_RADAR_RANKING_MODEL", env)


def grace_minutes(env: Env = None) -> int:
    """Return how long a due check may stay unstarted before recovery begins, from 0 to 1320 minutes.

    Recovery has to finish before the next daily check, which can be 23 hours away when clocks go forward.
    """
    try:
        return max(0, min(1320, int(_text("RESEARCH_RADAR_GRACE_MINUTES", env, "30"))))
    except ValueError:
        return 30


def card_settings(env: Env = None) -> dict[str, Any]:
    """Expose bounded operator labels only. Invalid limits disable spend."""
    provider = _text("RESEARCH_RADAR_CARD_PROVIDER", env).lower()
    model = _text("RESEARCH_RADAR_CARD_MODEL", env)
    limit = _text("RESEARCH_RADAR_CARDS_PER_DAY", env, "20")
    return {
        "provider": provider if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", provider) else "",
        "model": model if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", model) and "://" not in model else "",
        "cards_per_day": min(100, int(limit)) if re.fullmatch(r"[0-9]{1,3}", limit) else 0,
    }


def openalex_api_key(env: Env = None) -> str | None:
    """Return the optional OpenAlex key, or None when unset or blank."""
    return resolve(("OPENALEX_API_KEY",), env=env).value


def firecrawl_api_key(env: Env = None) -> str | None:
    """Return None only when unset. A blank value refuses the web search key as a fallback."""
    return resolve(("FIRECRAWL_API_KEY",), env=env, blank_env=True).value
