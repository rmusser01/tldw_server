"""
Synonyms/Alias Registry per corpus/namespace.

Loads optional JSON files from Config_Files/Synonyms/<corpus>.json with a mapping of
term -> [aliases]. Used to enrich both FTS (where integrated) and query rewrites.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import open_safe_local_path


def _find_project_root(start: Path | None = None) -> Path:
    """Locate the project root by finding a parent that contains 'tldw_Server_API'."""
    p = (start or Path(__file__).resolve())
    for anc in p.parents:
        if (anc / "tldw_Server_API").exists():
            return anc
    return p.parents[-1]


def _get_config_root() -> Path:
    """Return the directory that holds the primary configuration files."""
    # Highest priority: explicit environment variables
    env_config_path = os.getenv("TLDW_CONFIG_PATH")
    if env_config_path:
        cfg_path = Path(env_config_path).expanduser()
        if cfg_path.is_file():
            root = cfg_path.parent
            logger.debug(f"Synonyms config root via TLDW_CONFIG_PATH file parent: {root}")
            return root
        if cfg_path.is_dir():
            logger.debug(f"Synonyms config root via TLDW_CONFIG_PATH dir: {cfg_path}")
            return cfg_path

    env_config_dir = os.getenv("TLDW_CONFIG_DIR")
    if env_config_dir:
        cfg_dir = Path(env_config_dir).expanduser()
        if cfg_dir.is_dir():
            logger.debug(f"Synonyms config root via TLDW_CONFIG_DIR: {cfg_dir}")
            return cfg_dir

    # Fallback to repo defaults
    base = _find_project_root()
    candidates = [
        base / "tldw_Server_API" / "Config_Files",
        base / "Config_Files",
    ]
    for candidate in candidates:
        if candidate.exists():
            logger.debug(f"Synonyms config root via repo candidate: {candidate}")
            return candidate

    # Return the first candidate even if it does not currently exist so callers
    # have a deterministic location to create.
    logger.debug(f"Synonyms config root default (non-existent): {candidates[0]}")
    return candidates[0]


def _dictionary_path(corpus: str) -> tuple[Path, Path] | None:
    """Resolve the configured and legacy locations without searching arbitrary ancestors."""
    config = _get_config_root()
    project = _find_project_root()
    locations = (
        (config, "Synonyms"),
        (config, ""),
        (project / "tldw_Server_API" / "Config_Files", "Synonyms"),
        (project / "Config_Files", "Synonyms"),
    )
    for root, folder in dict.fromkeys(locations):
        base = root.resolve()
        candidate = base / folder / f"{corpus}.json"
        target = candidate.resolve()
        if not target.is_relative_to(base) or target.suffix.lower() != ".json":
            return None
        if target.is_file():
            return base, target
    return None


def get_corpus_synonyms(corpus: str | None) -> dict[str, list[str]]:
    """Load an optional named dictionary for both search expansion and indexing."""
    if not isinstance(corpus, str) or not re.fullmatch(r"[\w-][\w .-]*", corpus):
        return {}
    try:
        selected = _dictionary_path(corpus)
        logger.debug("Synonyms file selection: exists={} corpus='{}'", selected is not None, corpus)
        if selected is None:
            return {}
        root, path = selected
        stream = open_safe_local_path(path, root)
        if stream is None:
            return {}
        with stream:
            data = json.load(stream)
        out: dict[str, list[str]] = {}
        if isinstance(data, dict):
            for term, values in data.items():
                if isinstance(values, list):
                    out[term.lower()] = [str(value).lower() for value in values]
                elif isinstance(values, str):
                    out[term.lower()] = [values.lower()]
        return out
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.warning("Failed to load synonyms for corpus '{}'", corpus)
        return {}
