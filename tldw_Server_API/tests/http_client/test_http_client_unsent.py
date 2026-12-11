"""Retry provenance is typed transport evidence, never message matching."""

import httpx
import pytest

from tldw_Server_API.app.core import http_client

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def public_test_host(monkeypatch):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "provider.example")
    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))


async def stream_error(client):
    with pytest.raises(http_client.NetworkError) as error:
        async for _ in http_client.astream_bytes(
            method="POST",
            url="https://provider.example/search",
            client=client,
            retry=http_client.RetryPolicy(attempts=1),
            sensitive_observability=True,
        ):
            pass
    return error.value


@pytest.mark.parametrize(
    "kind,unsent",
    [
        (httpx.ConnectTimeout, True),
        (httpx.ConnectError, True),
        (httpx.PoolTimeout, True),
        (httpx.ReadTimeout, False),
        (httpx.WriteTimeout, False),
        (httpx.TimeoutException, False),
        (httpx.RemoteProtocolError, False),
    ],
)
async def test_typed_transport_error_provenance(kind, unsent):
    def transport(request):
        raise kind("secret")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(transport), event_hooks={"response": [http_client._capture_error_body_hook_async]}
    ) as client:
        error = await stream_error(client)
    assert getattr(error, "request_not_sent", None) is unsent
    assert "secret" not in str(error) and error.__cause__ is None


@pytest.mark.parametrize("mechanism", ["response_hook", "auth"])
async def test_post_send_typed_error_never_claims_unsent(mechanism):
    sent = []

    async def response_hook(response):
        raise httpx.ConnectError("after-send-secret")

    class Auth(httpx.Auth):
        async def async_auth_flow(self, request):
            yield request
            raise httpx.ConnectError("after-send-secret")

    def transport(request):
        sent.append(request)
        return httpx.Response(200, content=b"ok")

    options = {"auth": Auth()} if mechanism == "auth" else {"event_hooks": {"response": [response_hook]}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), **options) as client:
        error = await stream_error(client)
    assert len(sent) == 1
    assert getattr(error, "request_not_sent", None) is False


@pytest.mark.parametrize("value", [1, "true", None])
async def test_unsent_metadata_requires_literal_boolean(value):
    with pytest.raises(TypeError):
        http_client.NetworkError("safe", request_not_sent=value)


async def test_typed_body_error_after_headers_never_claims_unsent():
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ConnectError("after headers")
            yield b""  # pragma: no cover

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Body()))) as client:
        error = await stream_error(client)
    assert error.request_not_sent is False


async def test_final_connect_failure_cannot_certify_earlier_attempt():
    failures = iter((httpx.ReadTimeout, httpx.ConnectError))

    def transport(request):
        raise next(failures)("synthetic transport failure")

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(http_client.NetworkError) as error:
            async for _ in http_client.astream_bytes(
                method="GET",
                url="https://provider.example/search",
                client=client,
                retry=http_client.RetryPolicy(attempts=2, backoff_base_ms=0),
            ):
                pass

    assert str(error.value) == "ConnectError"
    assert error.value.request_not_sent is False
