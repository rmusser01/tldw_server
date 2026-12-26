"""Operator-approved public model identifiers and budget shared by storage and Jobs."""

import os
import re
from typing import Any

PROMPT_VERSION = "abstract-quotes-v1"


def settings() -> dict[str, Any]:
    """Expose bounded operator labels only. Invalid limits disable spend."""
    provider = os.getenv("RESEARCH_RADAR_CARD_PROVIDER", "").strip().lower()
    model = os.getenv("RESEARCH_RADAR_CARD_MODEL", "").strip()
    limit = os.getenv("RESEARCH_RADAR_CARDS_PER_DAY", "20")
    return {
        "provider": provider if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", provider) else "",
        "model": model if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", model) and "://" not in model else "",
        "cards_per_day": min(100, int(limit)) if re.fullmatch(r"[0-9]{1,3}", limit) else 0,
    }
