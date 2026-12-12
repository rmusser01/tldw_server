from __future__ import annotations

import shutil

from tldw_Server_API.app.core.Setup.cuda_probe import probe_cuda


def has_ffmpeg() -> bool:
    """Detect whether ffmpeg is on PATH (scaffold)."""
    return shutil.which("ffmpeg") is not None


def has_cuda() -> bool | None:
    """Return the observed device inventory independently of install overrides."""
    return probe_cuda()
