"""Snapshot and restore the env keys tests leak most: TESTING and every ``*_API_KEY`` (TASK-13950.229)."""

from __future__ import annotations

import os


def _leak_prone(key: str) -> bool:
    return key == "TESTING" or key.endswith("_API_KEY")


def leak_prone_env() -> dict[str, str | None]:
    """Snapshot of ``TESTING`` and every ``*_API_KEY`` that is set."""
    return {k: v for k, v in os.environ.items() if _leak_prone(k)}


def restore_leak_prone_env(before: dict[str, str | None]) -> None:
    """Drop every leak-prone key not in ``before`` and write ``before`` back."""
    for key in [k for k in os.environ if _leak_prone(k) and k not in before]:
        os.environ.pop(key, None)
    for key, value in before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
