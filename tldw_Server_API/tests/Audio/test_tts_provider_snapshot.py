"""A provider response must describe one observation of each adapter."""

from collections import Counter
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.audio import audio_tts
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2


class ChangingRegistry:
    """Offline registry whose available voices change on each scan."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    async def get_all_capabilities(self) -> dict:
        snapshot = {}
        for name in ("second", "empty", "failed", "first"):
            self.calls[name] += 1
            if name == "failed":
                continue
            voices = [] if name == "empty" else [{"id": f"{name}-{self.calls[name]}"}]
            snapshot[name] = {"voices": voices}
        return snapshot


def test_http_providers_and_voices_share_the_same_scan():
    registry = ChangingRegistry()
    service = TTSServiceV2(factory=SimpleNamespace(registry=registry))
    app = FastAPI()
    app.include_router(audio_tts.router, prefix="/audio")
    app.dependency_overrides[audio_tts.get_tts_service] = lambda: service
    app.dependency_overrides[audio_tts.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[audio_tts.check_rate_limit] = lambda: None
    app.dependency_overrides[audio_tts._get_optional_tts_catalog_principal] = lambda: None
    with TestClient(app) as client:
        response = client.get("/audio/providers")
    assert response.status_code == 200
    result = response.json()
    assert registry.calls == {"second": 1, "empty": 1, "failed": 1, "first": 1}
    assert list(result["providers"]) == ["second", "empty", "first"]
    assert list(result["voices"]) == ["second", "first"]
    for name, voices in result["voices"].items():
        assert voices == result["providers"][name]["voices"]
    assert result["supports_explicit_backend"] is True
    assert result["timestamp"]


@pytest.mark.asyncio
async def test_standalone_voices_remain_fresh_and_exclude_empty_providers():
    registry = ChangingRegistry()
    service = TTSServiceV2(factory=SimpleNamespace(registry=registry))
    for scan in (1, 2):
        voices = await service.list_voices()
        assert voices == {name: [{"id": f"{name}-{scan}"}] for name in ("second", "first")}
