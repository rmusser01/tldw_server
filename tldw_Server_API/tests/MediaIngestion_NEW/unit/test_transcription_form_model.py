"""Exercise transcription model selection at each media form boundary."""

from unittest.mock import Mock

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.media_add_deps import get_add_media_form
from tldw_Server_API.app.api.v1.API_Deps.media_processing_deps import get_process_audios_form, get_process_videos_form
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("form_dependency", "whisper_default"),
    [
        (get_add_media_form, "whisper-large-v3"),
        (get_process_audios_form, "deepdml/faster-distil-whisper-large-v3.5"),
        (get_process_videos_form, "deepdml/faster-distil-whisper-large-v3.5"),
    ],
)
@pytest.mark.parametrize("selection", [" whisper-small ", None, "   ", "synthetic-private-model"])
def test_transcription_form_uses_registry_only_for_fallback(monkeypatch, form_dependency, whisper_default, selection):
    registry_lookup = Mock(wraps=stt_provider_adapter.get_stt_provider_registry)
    monkeypatch.setattr(stt_provider_adapter, "get_stt_provider_registry", registry_lookup)
    expected = whisper_default
    if selection == " whisper-small ":
        expected = "whisper-small"
    elif selection is None:
        expected = "provider/configured-model"

    def get_config():
        if selection == " whisper-small ":
            pytest.fail("An explicit selection read STT configuration")
        if selection is None:
            return {"default_batch_transcription_model": "provider/configured-model"}
        return {"default_transcriber": "faster-whisper"}

    monkeypatch.setattr(stt_provider_adapter, "get_stt_config", get_config)
    app = FastAPI()

    @app.post("/")
    def read_form(form=Depends(form_dependency)):
        return form.transcription_model

    data = {"media_type": "document"}
    if selection is not None:
        data["transcription_model"] = selection
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message} {extra} {exception}")
    try:
        with TestClient(app) as client:
            response = client.post("/", data=data)
    finally:
        logger.remove(sink)

    assert response.status_code == 200
    assert response.json() == expected
    assert registry_lookup.call_count == (0 if selection == " whisper-small " else 1)
    assert all("synthetic-private-model" not in warning for warning in warnings)
    assert any("Invalid transcription_model" in warning for warning in warnings) == (
        selection == "synthetic-private-model"
    )
