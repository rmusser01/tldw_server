"""Synchronous orchestration contracts independent of real transports."""

import inspect
import time
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit
URL = "https://93.184.216.34/resource"


@pytest.fixture
def harness(monkeypatch):
    events, calls, logs = [], [], []

    class Client:
        def __init__(self, name):
            self.name = name
            self.closes = 0

        def close(self):
            events.append("close:" + self.name)
            self.closes += 1

    borrowed, owned = Client("borrowed"), Client("owned")

    def policy(_url, **_kwargs):
        events.append("policy")

    def headers(value):
        events.append("headers")
        return dict(value or {})

    def pin(*_args, **_kwargs):
        events.append("pin")

    def io(**kwargs):
        events.append("io")
        calls.append(kwargs)
        return httpx.Response(200, request=httpx.Request(kwargs["method"], kwargs["url"]), content=b"safe")

    @contextmanager
    def span(*_args, **_kwargs):
        events.append("span.enter")
        try:
            yield
        finally:
            events.append("span.exit")

    @contextmanager
    def slot():
        events.append("slot.enter")
        try:
            yield
        finally:
            events.append("slot.exit")

    def log(**kwargs):
        events.append("log")
        logs.append(kwargs)

    def create(**kwargs):
        assert kwargs == {"proxies": None, "http2": False}
        events.append("create:h2off")
        return owned

    manager = SimpleNamespace(set_attributes=lambda _attrs: events.append("trace"))
    metrics = SimpleNamespace(
        increment=lambda *_args, **_kwargs: events.append("metric.increment"),
        observe=lambda *_args, **_kwargs: events.append("metric.observe"),
    )
    monkeypatch.setattr(hc, "_validate_egress_or_raise", policy)
    monkeypatch.setattr(hc, "_validate_proxies_or_raise", lambda _proxies: None)
    monkeypatch.setattr(hc, "_inject_trace_headers", headers)
    monkeypatch.setattr(hc, "_check_cert_pinning", pin)
    monkeypatch.setattr(hc, "_check_cert_pins_for_url", pin)
    monkeypatch.setattr(hc, "_get_client_cert_pins", lambda _client: None)
    monkeypatch.setattr(hc, "_get_httpx_client", lambda **_kwargs: borrowed)
    monkeypatch.setattr(hc, "create_client", create)
    monkeypatch.setattr(hc, "_httpx_request_io", io)
    monkeypatch.setattr(hc, "_httpx_request_with_deadline", io)
    monkeypatch.setattr(hc, "get_tracing_manager", lambda: manager)
    monkeypatch.setattr(hc, "get_metrics_registry", lambda: metrics)
    monkeypatch.setattr(hc, "_http_client_observability_span", span)
    monkeypatch.setattr(hc, "_log_outbound_request", log)
    return SimpleNamespace(events=events, calls=calls, logs=logs, borrowed=borrowed, owned=owned, slot=slot)


def test_sync_response_keyword_api_is_preserved():
    signature = inspect.signature(hc._fetch_httpx_response)
    names = [
        "method",
        "url",
        "client",
        "headers",
        "cookies",
        "params",
        "json",
        "data",
        "files",
        "timeout",
        "allow_redirects",
        "proxies",
        "retry",
        "cert_pinning",
        "configured_endpoint",
        "sensitive_observability",
        "max_response_bytes",
        "on_response_chunk",
        "deadline",
        "request_slot",
    ]
    assert list(signature.parameters) == names
    for name, parameter in signature.parameters.items():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        expected = {
            "method": inspect.Parameter.empty,
            "url": inspect.Parameter.empty,
            "allow_redirects": True,
            "sensitive_observability": False,
        }.get(name)
        assert parameter.default is expected


@pytest.mark.parametrize("sensitive", [False, True])
def test_sync_response_orders_policy_pin_slot_and_success_observation(harness, sensitive):
    payload = {"params": {}, "json": {}, "data": object(), "files": {"upload": b"x"}, "timeout": httpx.Timeout(2)}
    chunks = []
    response = hc._fetch_httpx_response(
        method="GET",
        url=URL,
        client=harness.borrowed,
        headers={"X-Test": "one"},
        cookies={"session": "synthetic"},
        retry=hc.RetryPolicy(attempts=1),
        cert_pinning={"93.184.216.34": {"0" * 64}},
        sensitive_observability=sensitive,
        max_response_bytes=23,
        on_response_chunk=chunks.append,
        request_slot=harness.slot,
        **payload,
    )
    assert response.content == b"safe"
    assert harness.events == [
        "policy",
        "span.enter",
        "policy",
        "headers",
        "pin",
        "slot.enter",
        "io",
        "slot.exit",
        "metric.increment",
        "metric.observe",
        "trace",
        "log",
        "span.exit",
    ]
    assert all(harness.calls[0][name] is value for name, value in payload.items())
    assert harness.calls[0]["on_response_chunk"] == chunks.append
    assert harness.calls[0]["max_response_bytes"] == 23
    assert harness.calls[0]["follow_redirects"] is False
    assert harness.logs[0]["url"] == (hc._SENSITIVE_OBSERVABILITY_URL if sensitive else URL)
    assert harness.borrowed.closes == 0


@pytest.mark.parametrize("bounded", [False, True])
def test_sync_response_preserves_optional_keyword_omission(harness, bounded):
    options = {"deadline": time.monotonic() + 5, "max_response_bytes": 4} if bounded else {}
    hc._fetch_httpx_response(method="GET", url=URL, retry=hc.RetryPolicy(attempts=1), **options)
    sent = harness.calls[0]
    assert "on_response_chunk" not in sent
    if bounded:
        assert sent["deadline"] == options["deadline"]
        assert sent["max_response_bytes"] == 4
        assert sent["proxies"] is None
    else:
        assert not {"deadline", "max_response_bytes", "proxies"} & sent.keys()
    assert harness.borrowed.closes == 0


@pytest.mark.parametrize("retry_after_range_failure", [False, True])
def test_sync_head_fallback_preserves_payload_and_owned_close(harness, monkeypatch, retry_after_range_failure):
    calls = []
    timeout = httpx.Timeout(2)
    payload = {"params": {}, "json": {}, "data": object(), "files": {"upload": b"x"}}
    original_headers = {"X-Test": "one"}

    def io(**kwargs):
        calls.append(kwargs)
        harness.events.append("io:" + kwargs["method"])
        if len(calls) <= 2:
            raise OSError("synthetic HEAD failure")
        if kwargs["method"] == "GET" and retry_after_range_failure:
            raise hc.NetworkError("synthetic range failure")
        return httpx.Response(200, request=httpx.Request(kwargs["method"], kwargs["url"]))

    monkeypatch.setenv("HTTP_HEAD_RANGE_FALLBACK_TIMEOUT", "7")
    monkeypatch.setattr(hc, "_httpx_request_io", io)
    monkeypatch.setattr(hc, "_decorrelated_jitter_sleep", lambda *_args: 0.0)
    response = hc._fetch_httpx_response(
        method="HEAD",
        url=URL,
        client=harness.borrowed,
        headers=original_headers,
        timeout=timeout,
        retry=hc.RetryPolicy(attempts=2),
        **payload,
    )
    assert response.status_code == 200
    assert [call["method"] for call in calls] == (
        ["HEAD", "HEAD", "GET", "HEAD"] if retry_after_range_failure else ["HEAD", "HEAD", "GET"]
    )
    assert calls[0]["client"] is harness.borrowed
    assert all(call["client"] is harness.owned for call in calls[1:])
    assert calls[2]["timeout"] == 7.0
    if retry_after_range_failure:
        assert calls[-1]["timeout"] is timeout
    else:
        assert calls[-1]["timeout"] == 7.0
    assert all(call[name] is value for call in calls for name, value in payload.items())
    assert calls[2]["headers"]["Range"] == "bytes=0-0"
    assert "Range" not in original_headers
    assert harness.events[-3:] == ["log", "span.exit", "close:owned"]
    assert harness.borrowed.closes == 0
    assert harness.owned.closes == 1


@pytest.mark.parametrize(
    "error",
    [hc.EgressPolicyError("synthetic policy denial", reason_code="address_forbidden"), hc.NetworkError("TimeoutError")],
)
def test_sync_pin_denial_preserves_identity_before_slot(harness, monkeypatch, error):
    def deny(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(hc, "_check_cert_pinning", deny)
    with pytest.raises(type(error)) as raised:
        hc._fetch_httpx_response(
            method="GET",
            url=URL,
            client=harness.borrowed,
            cert_pinning={"93.184.216.34": {"0" * 64}},
            request_slot=harness.slot,
        )
    assert raised.value is error
    assert "slot.enter" not in harness.events and "io" not in harness.events
    assert harness.events[-1] == "span.exit"
    assert harness.borrowed.closes == 0
