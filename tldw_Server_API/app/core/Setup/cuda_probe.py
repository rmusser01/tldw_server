"""Lightweight NVIDIA inventory shared by the wizard and setup installer."""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - fixed inventory command with no shell


def probe_cuda() -> bool | None:
    """Report an NVIDIA device listing, an empty inventory, or an unknown result.

    This is a setup hint. It does not load a CUDA runtime or start a model.
    """
    try:
        tool = shutil.which("nvidia-smi")
        if not tool:
            return None
        probe = subprocess.run(  # nosec B603 - resolved executable and fixed argument
            [tool, "-L"],
            capture_output=True,
            check=False,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None

    if probe.returncode != 0:
        return None
    output = (probe.stdout or "").strip()
    if not output or output.casefold().rstrip(".") in {"no devices were found", "no gpus found"}:
        return False
    if re.search(r"^GPU [0-9]+:[ \t]*\S", output, re.MULTILINE):
        return True
    return None
