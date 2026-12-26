"""Shared directory checks for setup state files."""

import contextlib
import os
import tempfile
from pathlib import Path


def probe_state_directory(directory: Path) -> None:
    """Create the directory and test an unbuffered write with deterministic cleanup."""
    directory.mkdir(parents=True, exist_ok=True)
    raw_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            buffering=0,
            dir=directory,
            prefix=".write_test.",
            delete=False,
        ) as probe:
            raw_path = probe.name
            probe.write(b"ok")
            probe.flush()
    finally:
        if raw_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(raw_path)
