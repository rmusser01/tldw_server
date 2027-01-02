"""Isolate wizard tests from host nvidia-smi binaries unless testing CUDA detection."""

from __future__ import annotations

import pytest

from tldw_Server_API.cli.wizard.utils import detect as detect_utils


@pytest.fixture(autouse=True)
def _isolate_host_cuda_probe(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.path.name == "test_cuda_detection.py":
        return
    monkeypatch.setattr(detect_utils, "has_cuda", lambda: None)
