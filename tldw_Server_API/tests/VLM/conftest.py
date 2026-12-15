"""Isolate test provider lifetimes between VLM tests."""

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.resource_cache import clear_resources


@pytest.fixture(autouse=True)
def isolate_vlm_resources():
    clear_resources()
    yield
    clear_resources()
