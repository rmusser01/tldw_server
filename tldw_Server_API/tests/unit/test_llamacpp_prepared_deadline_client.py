"""Check the actual deadline fixture's ownership without a loop or listener."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tldw_Server_API.tests.unit import test_llamacpp_strict_async_transport as subject


def _inline(coroutine):
    """Run only immediate controlled awaitables; refuse actual suspension."""
    try:
        coroutine.send(None)
    except StopIteration as result:
        return result.value
    finally:
        coroutine.close()
    raise AssertionError("Controlled fixture unexpectedly suspended")


@dataclass
class _Policy:
    maximum_timeout_seconds: float = 2


class _Client:
    def __init__(self, boundary):
        self.boundary = boundary
        self.is_closed = False
        self.entries = 0
        self.closes = []

    async def __aenter__(self):
        self.entries += 1
        self.boundary.events.append("client_enter")
        return self

    async def __aexit__(self, *_error):
        if self.boundary.mode != "open_client":
            await self.aclose()
        if self.boundary.payloads and self.boundary.mode != "withheld_eof":
            self.boundary.closed = True

    async def aclose(self):
        self.closes.append(self.boundary.request_active)
        self.boundary.events.append("client_close")
        if self.boundary.cleanup_error is not None:
            raise self.boundary.cleanup_error
        self.is_closed = True


class _Boundary:
    def __init__(self, mode="normal", *, constructor_error=None, cleanup_error=None):
        self.mode = mode
        self.constructor_error = constructor_error
        self.cleanup_error = cleanup_error
        self.events = []
        self.payloads = []
        self.closed = False
        self.request_active = False
        self.wait_limits = []
        self.constructor_calls = []
        self.constructor_snapshots = []
        self.upstream_holds = []
        self.request_urls = []
        self.request_limits = []
        self.returned_clients = []
        self.factory_restored = False
        self.client = _Client(self)
        self.original_factory = self.factory
        self.provider_error = RuntimeError("controlled provider deadline")
        self.unexpected_error = ValueError("controlled adapter failure")

    def factory(self, *args, **kwargs):
        self.constructor_calls.append((args, kwargs))
        self.constructor_snapshots.append((self.request_active, self.client.entries, self.client.is_closed))
        self.events.append("construct")
        if self.constructor_error is not None:
            raise self.constructor_error
        return self.client

    def upstream(self, *, hold):
        self.upstream_holds.append(hold)
        return self

    async def __aenter__(self):
        self.events.append("listener_enter")
        return "controlled-upstream", None, self, self.payloads

    async def __aexit__(self, *_error):
        self.events.append("listener_exit")

    def request_for(self, url):
        self.request_urls.append(url)
        return {"call_policy": _Policy()}

    async def wait(self):
        if not self.closed:
            raise TimeoutError("controlled inference EOF absent")

    async def wait_for(self, awaitable, timeout):
        self.wait_limits.append(timeout)
        return await awaitable

    async def achat(self, request):
        self.request_limits.append(request["call_policy"].maximum_timeout_seconds)
        self.events.append("request_enter")
        self.request_active = True
        try:
            if self.mode == "no_admission":
                # Make the old body verdicts pass so the new admission guard is tested.
                self.payloads.append({})
                self.closed = True
                raise self.provider_error
            factory = subject.local_adapters._hc_create_async_client
            if self.mode == "wrong_keyword":
                client = factory(timeout=0.2)
            elif self.mode == "wrong_positional":
                client = factory(0.15)
            else:
                client = factory(timeout=0.15)
            self.returned_clients.append(client)
            if self.mode == "duplicate":
                try:
                    factory(timeout=0.15)
                except AssertionError:
                    # An adapter may sanitize this error; the final guard must still fail.
                    pass
            async with client:
                if self.mode != "no_payload":
                    self.payloads.append({})
                if self.mode == "extra_payload":
                    self.payloads.append({})
                if self.mode == "unexpected_error":
                    raise self.unexpected_error
                raise self.provider_error
        finally:
            self.request_active = False

    def run(self, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(subject.local_adapters, "_hc_create_async_client", self.original_factory)
            patch.setattr(subject, "asyncio", SimpleNamespace(wait_for=self.wait_for))
            patch.setattr(subject, "upstream", self.upstream)
            patch.setattr(subject, "bind_endpoint", lambda *_args: None)
            patch.setattr(subject, "request_for", self.request_for)
            patch.setattr(subject, "LlamaCppAdapter", lambda: self)
            patch.setattr(subject, "ChatProviderError", RuntimeError)
            try:
                _inline(subject.test_strict_deadline_retires_socket_without_a_retry(patch))
            finally:
                self.factory_restored = subject.local_adapters._hc_create_async_client is self.original_factory


def test_actual_fixture_prepares_once_before_request_and_adapter_owns_close(monkeypatch):
    boundary = _Boundary()
    boundary.run(monkeypatch)
    assert boundary.constructor_calls == [((), {"timeout": 0.15})]
    assert boundary.constructor_snapshots == [(False, 0, False)]
    assert boundary.events.index("construct") < boundary.events.index("request_enter")
    assert boundary.returned_clients == [boundary.client]
    assert boundary.upstream_holds == [True] and boundary.request_urls == ["controlled-upstream"]
    assert boundary.request_limits == [0.15] and boundary.factory_restored
    assert boundary.client.entries == 1 and boundary.client.closes == [True]
    assert boundary.wait_limits == [2, 2] and len(boundary.payloads) == 1
    assert boundary.events[-1] == "listener_exit"


@pytest.mark.parametrize("mode", ["withheld_eof", "no_payload"])
def test_actual_socket_verdict_cannot_pass_without_inference_eof(monkeypatch, mode):
    boundary = _Boundary(mode)
    with pytest.raises(TimeoutError, match="controlled inference EOF absent"):
        boundary.run(monkeypatch)
    assert boundary.client.is_closed and boundary.client.closes == [True]
    assert boundary.wait_limits == [2, 2]
    assert boundary.factory_restored
    assert boundary.events[-1] == "listener_exit"


@pytest.mark.parametrize(
    "mode", ["duplicate", "no_admission", "open_client", "wrong_keyword", "wrong_positional", "extra_payload"]
)
def test_actual_fixture_refuses_broken_factory_or_client_ownership(monkeypatch, mode):
    boundary = _Boundary(mode)
    with pytest.raises(AssertionError):
        boundary.run(monkeypatch)
    assert boundary.client.is_closed
    assert boundary.constructor_calls == [((), {"timeout": 0.15})]
    assert boundary.client.closes == ([True] if mode in {"duplicate", "extra_payload"} else [False])
    assert boundary.factory_restored
    assert boundary.events[-1] == "listener_exit"


def test_actual_fixture_keeps_unexpected_adapter_error_identity(monkeypatch):
    boundary = _Boundary("unexpected_error")
    with pytest.raises(ValueError) as caught:
        boundary.run(monkeypatch)
    assert caught.value is boundary.unexpected_error
    assert boundary.client.closes == [True] and boundary.client.is_closed
    assert boundary.factory_restored


def test_actual_fixture_keeps_constructor_error_identity(monkeypatch):
    primary = ValueError("controlled constructor error")
    boundary = _Boundary(constructor_error=primary)
    with pytest.raises(ValueError) as caught:
        boundary.run(monkeypatch)
    assert caught.value is primary
    assert boundary.client.entries == 0 and boundary.client.closes == []
    assert "request_enter" not in boundary.events
    assert boundary.factory_restored


def test_unused_prepared_client_is_closed_after_body_error_and_factory_restores(monkeypatch):
    boundary = _Boundary()
    primary = RuntimeError("controlled fixture-body failure")
    owner = SimpleNamespace(_hc_create_async_client=boundary.original_factory)

    async def body():
        async with subject._prepared_deadline_client(monkeypatch, owner, timeout=0.15) as client:
            assert client is boundary.client and client.entries == 0
            raise primary

    with pytest.raises(RuntimeError) as caught:
        _inline(body())
    assert caught.value is primary
    assert boundary.client.is_closed and boundary.client.closes == [False]
    assert owner._hc_create_async_client is boundary.original_factory


def test_unused_client_cleanup_error_is_visible_with_body_error_context(monkeypatch):
    cleanup = OSError("controlled client cleanup error")
    boundary = _Boundary(cleanup_error=cleanup)
    primary = RuntimeError("controlled fixture-body failure")
    owner = SimpleNamespace(_hc_create_async_client=boundary.original_factory)

    async def body():
        async with subject._prepared_deadline_client(monkeypatch, owner, timeout=0.15):
            raise primary

    with pytest.raises(OSError) as caught:
        _inline(body())
    assert caught.value is cleanup and cleanup.__context__ is primary
    assert boundary.client.closes == [False] and not boundary.client.is_closed
    assert owner._hc_create_async_client is boundary.original_factory
