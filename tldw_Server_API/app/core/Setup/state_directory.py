"""Shared directory checks for setup state files."""

import tempfile
from pathlib import Path


def probe_state_directory(directory: Path) -> None:
    """Create the directory and test a write, leaving fallback decisions to callers."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=directory,
        prefix=".write_test.",
        delete=True,
    ) as probe:
        probe.write("ok")
        probe.flush()
