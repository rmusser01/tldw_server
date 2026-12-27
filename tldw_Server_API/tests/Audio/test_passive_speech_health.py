"""Exercise speech readiness against a real registry and circuit manager."""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio import audio_health
from tldw_Server_API.app.core.TTS import adapter_registry, tts_config, tts_service_v2
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSAdapter, TTSCapabilities
from tldw_Server_API.app.core.TTS.circuit_breaker import CircuitBreakerManager
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSAuthenticationError

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def service(monkeypatch, tmp_path):
    """Install only inert local test providers in the service used by setup."""
    config = {
        "adapter_failure_retry_seconds": 60,
        "providers": {
            "kokoro": {
                "enabled": True,
                "use_onnx": True,
                "device": "cpu",
                "model_path": str(tmp_path / "custom.onnx"),
            },
            "dia": {"enabled": True},
            "higgs": {"enabled": False},
            "kitten_tts": {"enabled": True},
            "mock": {"enabled": True},
        },
    }
    calls = []

    class CountingAdapter(TTSAdapter):
        def __init__(self, config):
            calls.append("construct")
            super().__init__(config)

        async def initialize(self):
            calls.append("initialize")
            return True

        async def generate(self, request):
            raise AssertionError("Health must never synthesize speech")

        async def get_capabilities(self):
            calls.append("contact")
            return TTSCapabilities(
                provider_name="local",
                supported_languages={"en"},
                supported_voices=[],
                supported_formats={AudioFormat.WAV},
                max_text_length=200,
                supports_streaming=False,
            )

    factory = adapter_registry.TTSAdapterFactory(config)
    registry = adapter_registry.TTSAdapterRegistry(config, include_defaults=False)
    factory.registry = registry
    for provider in config["providers"]:
        registry.register_adapter(provider, CountingAdapter)
    registry._base.mark_failure("mock")
    service = tts_service_v2.TTSServiceV2(factory, CircuitBreakerManager())
    monkeypatch.setattr(adapter_registry, "_factory_instance", factory)
    monkeypatch.setattr(tts_service_v2, "_service_instance", service)
    return service, calls, CountingAdapter


async def test_cold_setup_and_health_never_load_local_models(service):
    tts, calls, _ = service
    request = audio_health._build_internal_health_request("/api/v1/audio/health")
    results = await asyncio.gather(
        audio_health.get_tts_health(request, tts),
        audio_health.collect_setup_tts_health(),
        audio_health.collect_setup_tts_health(),
    )
    assert calls == []
    for health in results:
        providers = health["providers"]
        assert providers["total"] == 5
        assert providers["kokoro"]["backend"] == "onnx"
        assert providers["kokoro"]["model_path"] == "custom.onnx"
        assert providers["kokoro"]["device"] == "cpu"
        assert providers["details"]["kokoro"]["initialized"] is False
        entries = {entry["provider"]: entry for entry in health["capabilities_envelope"]}
        assert entries["higgs"]["availability"] == providers["details"]["higgs"]["status"] == "disabled"
        assert entries["mock"]["availability"] == providers["details"]["mock"]["status"] == "failed"
        assert entries["kitten_tts"]["availability"] == "unprepared"
        assert entries["kitten_tts"]["runtime_reason"] == "model_not_loaded"
        assert entries["dia"]["availability"] == "enabled"
        assert entries["dia"]["capabilities"] is None
        assert providers["available"] == sum(entry["availability"] == "enabled" for entry in entries.values())


async def test_health_reads_cached_capabilities_without_retrying_failed_providers(service):
    tts, calls, _ = service
    assert await tts.factory.registry.get_adapter("dia") is not None
    calls.clear()
    health = await audio_health.collect_setup_tts_health()
    assert calls == []
    assert health["providers"]["details"]["dia"]["initialized"] is True
    assert health["providers"]["details"]["mock"]["failed"] is True
    assert health["capabilities"]["dia"]["languages"] == ["en"]


@pytest.mark.parametrize("provider", ["openai", "elevenlabs"])
async def test_recovered_authentication_does_not_erase_telemetry(monkeypatch, provider):
    manager = CircuitBreakerManager()
    breaker = await manager.get_breaker(provider + ":default")
    cfg = SimpleNamespace(api_key="configured")
    monkeypatch.setattr(
        tts_config,
        "get_tts_config_manager",
        lambda: SimpleNamespace(get_provider_config=lambda name: cfg),
    )

    def current_health():
        details = {provider: {"availability": "enabled"}}
        entries = [{"provider": provider, "availability": "enabled"}]
        health = {"providers": {"available": 1}, "status": "healthy"}
        audio_health._enrich_external_provider_auth_health(
            health, details, entries, SimpleNamespace(circuit_manager=manager)
        )
        return health, details[provider], entries[0]

    await breaker.record_manual_failure(TTSAuthenticationError("rejected", provider=provider))
    health, detail, entry = current_health()
    assert health["status"] == "unhealthy"
    assert detail["auth_reason"] == entry["auth_reason"] == "authentication_failed"
    await breaker.record_manual_success()
    health, detail, entry = current_health()
    assert health["status"] == "healthy"
    assert detail["auth_ready"] is entry["auth_ready"] is True
    await breaker.record_manual_failure(TimeoutError("network"))
    health, detail, entry = current_health()
    assert health["status"] == "healthy"
    assert detail["auth_ready"] is entry["auth_ready"] is True
    assert breaker.get_detailed_status()["error_analysis"]["error_categories"]["authentication"] == 1
    cfg.api_key = None
    health, detail, entry = current_health()
    assert health["status"] == "unhealthy"
    assert detail["auth_reason"] == entry["auth_reason"] == "api_key_missing"


async def test_health_does_not_join_or_restart_an_inflight_load(service, monkeypatch):
    tts, calls, adapter = service
    starting = asyncio.Event()
    release = asyncio.Event()

    async def load(self):
        starting.set()
        await release.wait()
        return True

    monkeypatch.setattr(adapter, "initialize", load)
    loading = asyncio.create_task(tts.factory.registry.get_adapter("dia"))
    try:
        await asyncio.wait_for(starting.wait(), timeout=5)
        results = await asyncio.wait_for(
            asyncio.gather(*(audio_health.collect_setup_tts_health() for _ in range(3))),
            timeout=5,
        )
        assert calls == ["construct"]
        for health in results:
            detail = health["providers"]["details"]["dia"]
            assert detail["status"] == detail["availability"] == "initializing"
    finally:
        release.set()
        await loading
    assert calls == ["construct", "contact"]


async def test_cold_pytorch_dependency_check_does_not_import_backend(service, tmp_path, monkeypatch):
    import sys

    tts, calls, _ = service
    pkg = tmp_path / "kokoro"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise AssertionError('must not import backend')")
    (pkg / "pipeline.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "kokoro", raising=False)
    tts.factory.registry.config["providers"]["kokoro"]["use_onnx"] = False
    health = await audio_health.collect_setup_tts_health()
    assert health["providers"]["kokoro"]["runtime_ready"] is True
    assert calls == []
    assert "kokoro" not in sys.modules
