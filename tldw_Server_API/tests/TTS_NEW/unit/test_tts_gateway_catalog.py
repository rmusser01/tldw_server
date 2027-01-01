"""Tests for bounded, credential-scoped TTS gateway model discovery."""

from __future__ import annotations

import asyncio
import gc
from dataclasses import replace
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.core.http_client import (
    RetryPolicy,
    create_async_client,
)
from tldw_Server_API.app.core.http_client import (
    afetch_json as central_afetch_json,
)
from tldw_Server_API.app.core.TTS import gateway_catalog as catalog_module
from tldw_Server_API.app.core.TTS.gateway_catalog import (
    MAX_DISCOVERY_BYTES,
    MAX_DISCOVERY_MODEL_ID_LENGTH,
    MAX_DISCOVERY_MODELS,
    GatewayCatalog,
)
from tldw_Server_API.app.core.TTS.gateway_config import normalize_gateway_specs
from tldw_Server_API.app.core.TTS.gateway_preflight import preflight_gateway_speech

_CATALOG_SCOPE = "scope"


class FakeClock:
    """Small controllable wall clock for TTL tests."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _spec(
    slug: str = "company",
    *,
    discovery_enabled: bool = True,
    models_path: str | None = "models",
    ttl_seconds: int = 10,
    stale_ttl_seconds: int = 30,
    allowed_models: list[str] | None = None,
    allow_discovered_models: bool = True,
    default_model: str | None = "Configured/Default",
    model_overrides: dict[str, Any] | None = None,
    display_name: str | None = None,
):
    gateway: dict[str, Any] = {
        "enabled": True,
        "display_name": display_name or f"{slug} speech",
        "base_url": f"https://{slug}.example/v1/",
        "speech_path": "audio/speech",
        "headers": {"X-Route": f"{slug}-route"},
        "api_key": "admin-secret",
        "allow_user_api_key": True,
        "default_model": default_model,
        "default_voice": "Narrator",
        "allowed_models": allowed_models,
        "allow_discovered_models": allow_discovered_models,
        "model_overrides": model_overrides or {"Configured/Overlay": {"default_voice": "Guide"}},
        "discovery": {
            "enabled": discovery_enabled,
            "models_path": models_path,
            "query": {"output_modalities": "speech", "region": "west"},
            "ttl_seconds": ttl_seconds,
            "stale_ttl_seconds": stale_ttl_seconds,
            "timeout_seconds": 3.5,
        },
    }
    return normalize_gateway_specs({}, {slug: gateway})[f"gateway:{slug}"]


def _openrouter_spec(**overrides):
    raw = {
        "enabled": True,
        "api_key": "admin-secret",
        "default_model": "configured/default",
        "default_voice": "ConfiguredVoice",
        "allow_discovered_models": overrides.get("allowed_models") is None,
        "discovery": {"ttl_seconds": 10, "stale_ttl_seconds": 30},
        **overrides,
    }
    return normalize_gateway_specs({"openrouter": raw}, {})["openrouter"]


_VOXTRAL = "mistralai/voxtral-mini-tts-2603"
_SPEECH = {"output_modalities": ["speech"]}
_PROMPT_ONLY = {"prompt": "0.000016", "completion": "0"}


@pytest.mark.parametrize(
    ("pricing", "expected_status", "expected_reason", "expected_rate"),
    [
        (_PROMPT_ONLY, "comparable", None, "0.000016"),
        ({"prompt": "0", "completion": "0"}, "comparable", None, "0"),
        ({"prompt": "0.000001", "completion": "0.00002"}, "incomparable", "additional_charge", None),
        ({**_PROMPT_ONLY, "request": "0.01"}, "incomparable", "additional_charge", None),
        ({**_PROMPT_ONLY, "request": "-0.01"}, "incomparable", "additional_charge", None),
        ({**_PROMPT_ONLY, "tiers": [{"prompt": "0.001"}]}, "incomparable", "additional_charge", None),
        ({**_PROMPT_ONLY, "future_fee": "0"}, "incomparable", "additional_charge", None),
        ({"prompt": "0.000015"}, "unknown", "invalid_rate", None),
        *(({**_PROMPT_ONLY, "prompt": invalid}, "unknown", "invalid_rate", None)
          for invalid in ("NaN", "1e-6", "-0.01", True, 0.016, "0\n", "1001", "0." + "0" * 31 + "1")),
    ],
)
async def test_openrouter_catalog_classifies_speech_pricing(
    monkeypatch, pricing, expected_status, expected_reason, expected_rate,
):
    async def fetch(**_kwargs):
        return {"data": [{"id": _VOXTRAL, "architecture": _SPEECH, "pricing": pricing}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    result = await GatewayCatalog().get(
        _openrouter_spec(), credential_scope_token=_CATALOG_SCOPE, api_key="key",
    )

    quote = result.model_metadata[_VOXTRAL].pricing
    assert (quote.status, quote.reason) == (expected_status, expected_reason)
    if expected_rate is None:
        assert quote.tariff is None
    else:
        assert quote.tariff.model_dump() == {
            "currency": "USD", "basis": "input_character", "rate": expected_rate, "per": 1,
        }


async def test_openrouter_billing_units_require_confirmed_exact_id_and_speech_row(monkeypatch):
    undocumented = f"{_VOXTRAL}-suffix"

    async def fetch(**_kwargs):
        return {"data": [
            {"id": _VOXTRAL, "architecture": {"output_modalities": ["audio"]}, "pricing": _PROMPT_ONLY},
            {"id": undocumented, "architecture": _SPEECH, "pricing": _PROMPT_ONLY},
        ]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    result = await GatewayCatalog().get(
        _openrouter_spec(), credential_scope_token=_CATALOG_SCOPE, api_key="key",
    )

    assert _VOXTRAL in result.models
    assert _VOXTRAL not in result.model_metadata
    quote = result.model_metadata[undocumented].pricing
    assert (quote.status, quote.reason, quote.tariff) == ("unknown", "ambiguous_unit", None)


@pytest.mark.parametrize(
    ("pricing", "expected"),
    [
        ({"prompt": "0", "completion": "0.005"}, ("unknown", "ambiguous_unit")),
        ({"prompt": "0.000016", "completion": "0.005"}, ("incomparable", "additional_charge")),
        ({**_PROMPT_ONLY, "request": "0.01"}, ("incomparable", "additional_charge")),
    ],
)
async def test_unconfirmed_model_exposes_mixed_charges_without_assigning_a_unit(monkeypatch, pricing, expected):
    async def fetch(**_kwargs):
        return {"data": [{"id": "vendor/speech", "architecture": _SPEECH, "pricing": pricing}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    result = await GatewayCatalog().get(
        _openrouter_spec(), credential_scope_token=_CATALOG_SCOPE, api_key="key",
    )

    quote = result.model_metadata["vendor/speech"].pricing
    assert (quote.status, quote.reason) == expected
    assert quote.tariff is None


@pytest.mark.parametrize(
    ("allowed_models", "allow_discovered_models", "listed_upstream"),
    [(None, False, True), (["configured/default"], False, True), (None, True, False)],
)
@pytest.mark.parametrize("price", [None, {"currency": "USD", "basis": "input_character", "rate": "2", "per": 1000}])
async def test_price_entries_are_not_model_admission(
    monkeypatch, allowed_models, allow_discovered_models, listed_upstream, price,
):
    upstream = [{"id": "Vendor/Denied"}] if listed_upstream else []

    async def fetch(**_kwargs):
        return {"data": upstream}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    spec = _openrouter_spec(
        allowed_models=allowed_models, allow_discovered_models=allow_discovered_models,
        model_prices={"Vendor/Denied": price},
    )
    result = await GatewayCatalog().get(spec, credential_scope_token=_CATALOG_SCOPE, api_key="key")

    assert not spec.allows_model("Vendor/Denied", frozenset(row["id"] for row in upstream))
    assert "Vendor/Denied" not in spec.model_overrides
    assert result.models == ("configured/default",)
    with pytest.raises(ValueError, match="must be statically configured"):
        preflight_gateway_speech(
            backend="openrouter", model="Vendor/Denied", voice="Narrator", voice_supplied=True,
            response_format="mp3", allow_fallback=False, supplied_fields=(), gateway_specs={"openrouter": spec},
        )


async def test_openrouter_catalog_keeps_exact_suggestions_for_authorized_models_only(monkeypatch):
    async def fetch(**_kwargs):
        return {"data": [
            {"id": "vendor/tts", "supported_voices": ["Guide", "guide", "Guide", "Guide\u202fFR"]},
            {"id": "vendor/tts", "supported_voices": ["SecondRow"]},
            {"id": "vendor/denied", "supported_voices": ["Other"]},
        ]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    result = await GatewayCatalog().get(
        _openrouter_spec(allowed_models=["vendor/tts", "configured/default"]),
        credential_scope_token=_CATALOG_SCOPE,
        api_key="key",
    )

    assert result.models == ("vendor/tts", "configured/default")
    assert {key: item.voices for key, item in result.model_metadata.items()} == {
        "vendor/tts": ("Guide", "guide", "Guide\u202fFR"),
    }


@pytest.mark.parametrize("unknown", [None, "Guide", [4], [" "], ["Guide\n"], ["x" * 513], ["Guide"] * 1001])
async def test_unusable_voice_metadata_does_not_discard_an_admitted_model(monkeypatch, unknown):
    async def fetch(**_kwargs):
        return {"data": [{"id": "vendor/tts", "supported_voices": unknown}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    result = await GatewayCatalog().get(
        _openrouter_spec(), credential_scope_token=_CATALOG_SCOPE, api_key="key",
    )

    assert result.models == ("vendor/tts", "configured/default")
    assert "vendor/tts" not in result.model_metadata


@pytest.mark.parametrize("source", ["named", "alternate_origin", "alternate_path", "alternate_query"])
async def test_nonofficial_model_catalogs_keep_ids_without_openrouter_voice_metadata(monkeypatch, source):
    async def fetch(**_kwargs):
        return {"data": [{
            "id": _VOXTRAL, "supported_voices": ["Guide"], "architecture": _SPEECH, "pricing": _PROMPT_ONLY,
        }]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    spec = {
        "named": replace(_spec(), base_url="https://openrouter.ai/api/v1/",
                         discovery_query=(("output_modalities", "speech"),)),
        "alternate_origin": _openrouter_spec(base_url="https://private.example/v1/"),
        "alternate_path": _openrouter_spec(discovery={"models_path": "providers/models"}),
        "alternate_query": _openrouter_spec(discovery={"query": {"output_modalities": "audio"}}),
    }[source]
    result = await GatewayCatalog().get(spec, credential_scope_token=_CATALOG_SCOPE, api_key="key")

    assert _VOXTRAL in result.models
    assert not result.model_metadata


async def test_openrouter_suggestions_follow_stale_deadline_and_scope(monkeypatch):
    original_scope, rotated_scope = "old", "rotated"
    failing = False

    async def fetch(**kwargs):
        if failing:
            raise NetworkError("catalog unavailable")
        voice = "OldVoice" if kwargs["headers"]["Authorization"] == "Bearer first" else "NewVoice"
        return {"data": [{"id": "vendor/tts", "supported_voices": [voice]}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fetch)
    clock = FakeClock()
    catalog = GatewayCatalog(clock=clock)
    spec = _openrouter_spec()
    first = await catalog.get(spec, credential_scope_token=original_scope, api_key="first")
    rotated = await catalog.get(spec, credential_scope_token=rotated_scope, api_key="second")

    failing = True
    clock.advance(11)
    stale = await catalog.get(spec, credential_scope_token=original_scope, api_key="first")
    changed_config = await catalog.get(
        _openrouter_spec(display_name="Other configuration"),
        credential_scope_token=original_scope,
        api_key="first",
    )
    clock.advance(20)
    expired = await catalog.get(spec, credential_scope_token=original_scope, api_key="first")

    assert first.model_metadata["vendor/tts"].voices == ("OldVoice",)
    assert rotated.model_metadata["vendor/tts"].voices == ("NewVoice",)
    assert stale.discovery_status == "stale"
    assert stale.model_metadata == first.model_metadata
    assert not changed_config.model_metadata
    assert expired.discovery_status == "unavailable"
    assert not expired.model_metadata


@pytest.mark.asyncio
async def test_fresh_hit_uses_one_safe_bounded_discovery_request(monkeypatch):
    calls: list[dict[str, Any]] = []

    async def fake_fetch_json(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return {"data": [{"id": "Vendor/Exact-TTS"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=4, clock=clock)
    spec = _spec()

    first = await catalog.get(
        spec,
        credential_scope_token="credential-record:7:revision:1",
        api_key="user-secret",
    )
    second = await catalog.get(
        spec,
        credential_scope_token="credential-record:7:revision:1",
        api_key="user-secret",
    )

    assert first == second
    assert first.models == (
        "Vendor/Exact-TTS",
        "Configured/Default",
        "Configured/Overlay",
    )
    assert first.discovery_status == "fresh"
    assert first.source == "discovery"
    assert first.fetched_at == 1000.0
    assert first.fresh_until == 1010.0
    assert first.stale_until == 1030.0
    assert len(calls) == 1
    assert calls[0]["method"] == "GET"
    assert calls[0]["url"] == "https://company.example/v1/models"
    assert calls[0]["params"] == {"output_modalities": "speech", "region": "west"}
    assert calls[0]["headers"] == {
        "X-Route": "company-route",
        "Authorization": "Bearer user-secret",
    }
    assert calls[0]["timeout"] == 3.5
    assert isinstance(calls[0]["retry"], RetryPolicy)
    assert "GET" in calls[0]["retry"].retry_on_methods
    assert calls[0]["require_json_ct"] is True
    assert calls[0]["max_bytes"] == MAX_DISCOVERY_BYTES
    assert calls[0]["allow_redirects"] is False


@pytest.mark.asyncio
async def test_discovery_does_not_follow_cross_origin_redirects(monkeypatch):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "93.184.216.34":
            return httpx.Response(
                302,
                request=request,
                headers={"Location": "http://93.184.216.35/models"},
            )
        return httpx.Response(
            200,
            request=request,
            headers={"Content-Type": "application/json"},
            json={"data": [{"id": "Leaked/Redirect-Target"}]},
        )

    client = create_async_client(transport=httpx.MockTransport(handler))

    async def fetch_with_mock_transport(**kwargs: Any) -> Any:
        return await central_afetch_json(client=client, **kwargs)

    monkeypatch.setattr(catalog_module, "afetch_json", fetch_with_mock_transport)
    spec = replace(_spec(), base_url="http://93.184.216.34/v1/")
    try:
        result = await GatewayCatalog(max_entries=2, clock=FakeClock()).get(
            spec,
            credential_scope_token="scope",
            api_key="redirect-secret",
        )
    finally:
        await client.aclose()

    assert result.discovery_status == "unavailable"
    assert len(requests) == 1
    assert requests[0].url.host == "93.184.216.34"
    assert requests[0].headers["Authorization"] == "Bearer redirect-secret"
    assert requests[0].headers["X-Route"] == "company-route"


@pytest.mark.asyncio
async def test_expired_fresh_entry_refreshes_without_sleep(monkeypatch):
    responses = iter(
        [
            {"data": [{"id": "Vendor/First"}]},
            {"data": [{"id": "Vendor/Second"}]},
        ]
    )
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return next(responses)

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=2, clock=clock)
    spec = _spec()

    first = await catalog.get(spec, credential_scope_token="scope", api_key="key")
    clock.advance(11)
    second = await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert first.models[0] == "Vendor/First"
    assert second.models[0] == "Vendor/Second"
    assert second.fetched_at == 1011.0
    assert calls == 2


@pytest.mark.asyncio
async def test_zero_ttl_refreshes_sequential_calls_at_same_time(monkeypatch):
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return {"data": [{"id": f"Vendor/Call-{calls}"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec(ttl_seconds=0)

    first = await catalog.get(spec, credential_scope_token="scope", api_key="key")
    second = await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert first.models[0] == "Vendor/Call-1"
    assert second.models[0] == "Vendor/Call-2"
    assert calls == 2


@pytest.mark.asyncio
async def test_positive_ttl_refreshes_at_exact_fresh_boundary(monkeypatch):
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return {"data": [{"id": f"Vendor/Call-{calls}"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=2, clock=clock)
    spec = _spec(ttl_seconds=10)

    await catalog.get(spec, credential_scope_token="scope", api_key="key")
    clock.advance(10)
    result = await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert result.models[0] == "Vendor/Call-2"
    assert calls == 2


@pytest.mark.asyncio
async def test_discovery_error_uses_stale_entry_only_inside_stale_window(monkeypatch):
    failing = False

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        if failing:
            raise NetworkError("upstream body containing secret")
        return {"data": [{"id": "Vendor/Cached"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=2, clock=clock)
    spec = _spec()
    await catalog.get(spec, credential_scope_token="scope", api_key="key")

    failing = True
    clock.advance(11)
    stale = await catalog.get(spec, credential_scope_token="scope", api_key="key")
    clock.advance(19)
    stale_at_boundary = await catalog.get(
        spec,
        credential_scope_token="scope",
        api_key="key",
    )
    clock.advance(0.001)
    unavailable = await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert stale.models[0] == "Vendor/Cached"
    assert stale.discovery_status == "stale"
    assert stale.source == "stale_cache"
    assert stale.stale is True
    assert stale_at_boundary.models[0] == "Vendor/Cached"
    assert stale_at_boundary.discovery_status == "stale"
    assert unavailable.models == ("Configured/Default", "Configured/Overlay")
    assert unavailable.discovery_status == "unavailable"
    assert unavailable.source == "static"
    assert unavailable.fetched_at is None
    assert unavailable.fresh_until is None
    assert unavailable.stale_until is None


@pytest.mark.asyncio
async def test_lru_access_updates_recency_and_evicts_oldest(monkeypatch):
    calls: list[str] = []

    async def fake_fetch_json(**kwargs: Any) -> Any:
        calls.append(kwargs["url"])
        host = kwargs["url"].split("//", 1)[1].split(".", 1)[0]
        return {"data": [{"id": f"Vendor/{host}"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    one, two, three = _spec("one"), _spec("two"), _spec("three")

    await catalog.get(one, credential_scope_token="scope", api_key="key")
    await catalog.get(two, credential_scope_token="scope", api_key="key")
    await catalog.get(one, credential_scope_token="scope", api_key="key")
    await catalog.get(three, credential_scope_token="scope", api_key="key")
    await catalog.get(two, credential_scope_token="scope", api_key="key")

    assert len(calls) == 4
    assert calls[-1] == "https://two.example/v1/models"
    assert len(catalog._cache) == 2


@pytest.mark.asyncio
async def test_concurrent_expired_requests_coalesce_to_one_refresh(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"data": [{"id": "Vendor/Shared"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()

    tasks = [asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key")) for _ in range(3)]
    await started.wait()
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*tasks)

    assert calls == 1
    assert all(result == results[0] for result in results)
    assert catalog._inflight == {}


@pytest.mark.asyncio
async def test_shared_refresh_failure_is_sanitized_and_inflight_is_reusable(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    should_fail = True
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        if should_fail:
            raise NetworkError("secret upstream error")
        return {"data": [{"id": "Vendor/Recovered"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()
    tasks = [asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key")) for _ in range(2)]
    await started.wait()
    release.set()
    results = await asyncio.gather(*tasks)

    assert calls == 1
    assert all(result.discovery_status == "unavailable" for result in results)
    assert "secret upstream error" not in repr(results)
    assert catalog._inflight == {}

    should_fail = False
    release.clear()
    release.set()
    recovered = await catalog.get(spec, credential_scope_token="scope", api_key="key")
    assert recovered.models[0] == "Vendor/Recovered"
    assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, TypeError, ValueError])
async def test_programmer_errors_propagate_instead_of_using_stale_cache(
    monkeypatch,
    error_type: type[Exception],
):
    failing = False

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        if failing:
            raise error_type("programmer-secret")
        return {"data": [{"id": "Vendor/Cached"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=2, clock=clock)
    spec = _spec()
    await catalog.get(spec, credential_scope_token="scope", api_key="key")

    failing = True
    clock.advance(11)
    with pytest.raises(error_type, match="programmer-secret"):
        await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert catalog._inflight == {}


@pytest.mark.asyncio
async def test_programmer_error_reaches_all_active_waiters(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        started.set()
        await release.wait()
        raise RuntimeError("shared-programmer-error")

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()
    first = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    await started.wait()
    second = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    await asyncio.sleep(0)
    release.set()

    results = await asyncio.gather(first, second, return_exceptions=True)

    assert all(isinstance(result, RuntimeError) for result in results)
    assert all(str(result) == "shared-programmer-error" for result in results)
    assert catalog._inflight == {}


@pytest.mark.asyncio
async def test_cancelled_sole_waiter_does_not_leave_unretrieved_refresh_error(
    monkeypatch,
):
    started = asyncio.Event()
    release = asyncio.Event()
    refresh_finished = asyncio.Event()
    loop_contexts: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        started.set()
        await release.wait()
        try:
            raise RuntimeError("orphaned-secret-error")
        finally:
            refresh_finished.set()

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()
    loop.set_exception_handler(lambda _loop, context: loop_contexts.append(dict(context)))
    try:
        caller = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        release.set()
        await refresh_finished.wait()
        for _ in range(3):
            await asyncio.sleep(0)
            gc.collect()

        rendered = repr((catalog._cache, catalog._inflight, loop_contexts))
        assert catalog._inflight == {}
        assert not any(context.get("message") == "Task exception was never retrieved" for context in loop_contexts)
        assert "orphaned-secret-error" not in rendered
    finally:
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_cancelled_caller_does_not_cancel_shared_refresh_or_leave_waiters(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"data": [{"id": "Vendor/Survived"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()
    leader = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    await started.wait()
    waiter = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader
    release.set()

    result = await waiter
    assert result.models[0] == "Vendor/Survived"
    assert calls == 1
    assert catalog._inflight == {}


@pytest.mark.asyncio
async def test_cancelled_refresh_cleans_waiters_and_allows_retry(monkeypatch):
    cancel_refresh = True
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if cancel_refresh:
            started.set()
            await release.wait()
            raise asyncio.CancelledError
        return {"data": [{"id": "Vendor/Retry"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()

    first = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    await started.wait()
    second = asyncio.create_task(catalog.get(spec, credential_scope_token="scope", api_key="key"))
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(
        first,
        second,
        return_exceptions=True,
    )
    assert all(isinstance(result, asyncio.CancelledError) for result in results)
    assert catalog._inflight == {}

    cancel_refresh = False
    result = await catalog.get(spec, credential_scope_token="scope", api_key="key")
    assert result.models[0] == "Vendor/Retry"
    assert calls == 2


@pytest.mark.asyncio
async def test_credential_rotation_and_config_generation_partition_cache(monkeypatch):
    calls = 0

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return {"data": [{"id": f"Vendor/Call-{calls}"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=8, clock=FakeClock())
    spec = _spec()
    changed_spec = replace(spec, config_generation="changed-generation")

    first = await catalog.get(spec, credential_scope_token="revision-1", api_key="old-key")
    rotated = await catalog.get(spec, credential_scope_token="revision-2", api_key="new-key")
    changed = await catalog.get(
        changed_spec,
        credential_scope_token="revision-2",
        api_key="new-key",
    )

    assert first.models[0] == "Vendor/Call-1"
    assert rotated.models[0] == "Vendor/Call-2"
    assert changed.models[0] == "Vendor/Call-3"
    assert calls == 3


@pytest.mark.asyncio
async def test_cache_and_public_result_contain_no_raw_scope_key_user_or_error(monkeypatch):
    async def fake_fetch_json(**_kwargs: Any) -> Any:
        return {"data": [{"id": "Vendor/Safe"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec()
    scope = "user-id-alice:credential-record-99:revision-4"
    key = "super-secret-api-key"

    result = await catalog.get(spec, credential_scope_token=scope, api_key=key)
    rendered = repr((catalog._cache, catalog._inflight, result))

    assert scope not in rendered
    assert key not in rendered
    assert "user-id-alice" not in rendered
    assert "credential-record-99" not in rendered
    assert spec.base_url not in repr(result)
    assert spec.headers[0][0] not in repr(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("discovery_enabled", "models_path", "expected_status"),
    [(False, "models", "disabled"), (True, None, "unavailable")],
)
async def test_disabled_or_missing_endpoint_returns_static_without_network(
    monkeypatch,
    discovery_enabled: bool,
    models_path: str | None,
    expected_status: str,
):
    async def unexpected_fetch(**_kwargs: Any) -> Any:
        raise AssertionError("discovery must not run")

    monkeypatch.setattr(catalog_module, "afetch_json", unexpected_fetch)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    spec = _spec(discovery_enabled=discovery_enabled, models_path=models_path)

    result = await catalog.get(spec, credential_scope_token="scope", api_key=None)

    assert result.models == ("Configured/Default", "Configured/Overlay")
    assert result.discovery_status == expected_status
    assert result.source == "static"
    assert result.fetched_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"data": {}},
        {"data": ["Vendor/Bad"]},
        {"data": [{}]},
        {"data": [{"id": 42}]},
        {"data": [{"id": "   "}]},
        {"data": [{"id": "x" * (MAX_DISCOVERY_MODEL_ID_LENGTH + 1)}]},
        {"data": [{"id": f"Vendor/{index}"} for index in range(MAX_DISCOVERY_MODELS + 1)]},
    ],
)
async def test_malformed_or_oversized_payload_is_safe_unavailable(monkeypatch, payload: Any):
    async def fake_fetch_json(**_kwargs: Any) -> Any:
        return payload

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    result = await catalog.get(_spec(), credential_scope_token="scope", api_key="key")

    assert result.models == ("Configured/Default", "Configured/Overlay")
    assert result.discovery_status == "unavailable"
    assert result.discovered_model_count is None


@pytest.mark.asyncio
async def test_malformed_refresh_uses_stale_models(monkeypatch):
    malformed = False

    async def fake_fetch_json(**_kwargs: Any) -> Any:
        if malformed:
            return {"data": [{"id": 42}]}
        return {"data": [{"id": "Vendor/Cached"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    clock = FakeClock()
    catalog = GatewayCatalog(max_entries=2, clock=clock)
    spec = _spec()
    await catalog.get(spec, credential_scope_token="scope", api_key="key")

    malformed = True
    clock.advance(11)
    result = await catalog.get(spec, credential_scope_token="scope", api_key="key")

    assert result.models[0] == "Vendor/Cached"
    assert result.discovery_status == "stale"


def test_malformed_payload_raises_dedicated_discovery_error():
    with pytest.raises(catalog_module.GatewayDiscoveryPayloadError):
        catalog_module._parse_discovered_models({"data": [{"id": 42}]})


@pytest.mark.asyncio
async def test_discovery_dedupes_exact_ids_but_preserves_case_and_order(monkeypatch):
    async def fake_fetch_json(**_kwargs: Any) -> Any:
        return {
            "data": [
                {"id": "Vendor/Exact"},
                {"id": "Vendor/Exact"},
                {"id": "vendor/exact"},
                {"id": "Vendor/Other"},
            ]
        }

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    catalog = GatewayCatalog(max_entries=2, clock=FakeClock())
    result = await catalog.get(_spec(), credential_scope_token="scope", api_key="key")

    assert result.models == (
        "Vendor/Exact",
        "vendor/exact",
        "Vendor/Other",
        "Configured/Default",
        "Configured/Overlay",
    )
    assert result.discovered_model_count == 3


@pytest.mark.asyncio
async def test_authorization_is_exact_and_allowed_models_are_authoritative(monkeypatch):
    async def fake_fetch_json(**_kwargs: Any) -> Any:
        return {
            "data": [
                {"id": "Allowed/Discovered"},
                {"id": "allowed/discovered"},
                {"id": "Denied/Upstream"},
            ]
        }

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    spec = _spec(
        allowed_models=[
            "Allowed/Discovered",
            "Configured/Default",
            "Configured/Overlay",
            "Allowed/Static",
        ],
        allow_discovered_models=False,
    )
    result = await GatewayCatalog(max_entries=2, clock=FakeClock()).get(
        spec,
        credential_scope_token="scope",
        api_key="key",
    )

    assert result.models == (
        "Allowed/Discovered",
        "Configured/Default",
        "Configured/Overlay",
        "Allowed/Static",
    )
    assert result.discovered_model_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allow_discovered", "expected"),
    [
        (False, ("Configured/Default", "Configured/Overlay")),
        (
            True,
            ("Vendor/Dynamic", "Configured/Default", "Configured/Overlay"),
        ),
    ],
)
async def test_discovered_models_require_explicit_admission(
    monkeypatch,
    allow_discovered: bool,
    expected: tuple[str, ...],
):
    async def fake_fetch_json(**_kwargs: Any) -> Any:
        return {"data": [{"id": "Vendor/Dynamic"}]}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    spec = _spec(allow_discovered_models=allow_discovered)
    result = await GatewayCatalog(max_entries=2, clock=FakeClock()).get(
        spec,
        credential_scope_token="scope",
        api_key="key",
    )

    assert result.models == expected


@pytest.mark.asyncio
async def test_no_effective_key_sends_only_fixed_server_headers(monkeypatch):
    calls: list[dict[str, Any]] = []

    async def fake_fetch_json(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return {"data": []}

    monkeypatch.setattr(catalog_module, "afetch_json", fake_fetch_json)
    await GatewayCatalog(max_entries=2, clock=FakeClock()).get(
        _spec(),
        credential_scope_token="anonymous-admin-scope",
        api_key=None,
    )

    assert calls[0]["headers"] == {"X-Route": "company-route"}
    assert "Authorization" not in calls[0]["headers"]


def test_catalog_requires_a_positive_bound():
    with pytest.raises(ValueError, match="max_entries"):
        GatewayCatalog(max_entries=0)
