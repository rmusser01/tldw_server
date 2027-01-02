"""Helpers for safe startup logging."""

from __future__ import annotations

import configparser
import os
from pathlib import Path

from dotenv import load_dotenv

from tldw_Server_API.app.core.testing import is_production_like_env

from .config_paths import candidate_env_paths, resolve_config_file
from .config_sections.logging import (
    configured_log_level as configured_log_level,
)
from .config_sections.logging import (
    normalize_startup_log_level as normalize_startup_log_level,
)

_SHOW_KEY_TRUE_VALUES = {"true", "1", "yes"}


def startup_log_level() -> str:
    """Resolve the threshold before importing services or initializing application settings."""
    root = Path(__file__).resolve().parents[2]
    for path in candidate_env_paths(root, root.parent):
        if path.is_file():
            try:
                load_dotenv(path, override=False)
            except (OSError, UnicodeError):
                # The normal settings loader also ignores unreadable dotenv candidates.
                continue
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(resolve_config_file(), encoding="utf-8")
    except (OSError, UnicodeError, configparser.Error):
        # Leave malformed-file diagnostics to the normal config loader.
        parser.clear()
    return configured_log_level(parser)


def mask_api_key_for_startup_logs(api_key: str) -> str:
    """Return a short masked representation suitable for startup logs."""
    if not api_key or len(api_key) < 8:
        return "********"
    return f"{api_key[:4]}...{api_key[-4:]}"


def startup_api_key_log_value(api_key: str) -> str:
    """Allow explicit key display only in non-production environments."""
    show_key = os.getenv("SHOW_API_KEY_ON_STARTUP", "false").lower() in _SHOW_KEY_TRUE_VALUES
    return api_key if show_key and not is_production_like_env() else mask_api_key_for_startup_logs(api_key)
