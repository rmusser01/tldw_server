"""Offline contracts for the evaluation webhook registration and POST paths."""

import asyncio
import socket
import ssl
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent, WebhookManager
from tldw_Server_API.app.core.Evaluations.webhook_security import webhook_validator

pytestmark = pytest.mark.unit
URL = "https://hooks.example.com:443/notify?kind=done"
EVENT = WebhookEvent.EVALUATION_COMPLETED
PUBLIC = "93.184.216.34"


class _Body(httpx.AsyncByteStream):
    """Split UTF-8 codepoints and track how much the transport actually consumes."""

    def __init__(self, chunks, waiting):
        self.waiting = waiting
        self.chunks = chunks
        self.closed = False
        self.read = 0

    async def __aiter__(self):
        if self.waiting is not None:
            self.waiting.set()
            await asyncio.Event().wait()
        for chunk in self.chunks:
            self.read += len(chunk)
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.fixture
def receiver(monkeypatch):
    """Use real HTTPX response hooks but never open a socket."""
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "example.com")
    state = SimpleNamespace(
        requests=[],
        streams=[],
        lookups=[],
        addresses=[PUBLIC],
        status=200,
        chunks=[b"ok"],
        delay=0,
        tls_error=False,
        waiting=None,
    )

    def resolve(host, *_args, **_kwargs):
        state.lookups.append((host, threading.get_ident()))
        if state.delay:
            time.sleep(state.delay)
        return [(None, None, None, None, (address, 443)) for address in state.addresses]

    async def handle(request):
        state.requests.append(
            SimpleNamespace(
                method=request.method, url=request.url, headers=request.headers, extensions=request.extensions.copy()
            )
        )
        if state.tls_error:
            raise ssl.SSLCertVerificationError("certificate verify failed")
        body = _Body(state.chunks, state.waiting)
        state.streams.append(body)
        return httpx.Response(state.status, headers={"Location": "/next"}, stream=body)

    instantiate = http_client._instantiate_client

    def local_client(factory, kwargs):
        return instantiate(factory, {**kwargs, "transport": httpx.MockTransport(handle)})

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(http_client, "_instantiate_client", local_client)
    return state


@pytest.fixture
async def manager(tmp_path, receiver):
    service = WebhookManager(str(tmp_path / "webhooks.db"))
    await service.register_webhook("owner", URL, [EVENT], retry_count=1, skip_validation=True)
    return service


@pytest.mark.parametrize(
    ("host", "allow", "block", "status"),
    [
        ("Example.COM.", {".example.com"}, set(), "allowed"),
        ("a.example.com", {"EXAMPLE.com."}, set(), "allowed"),
        ("notexample.com", {"example.com"}, set(), "not_allowed"),
        ("notexample.com", set(), {"example.com"}, "neutral"),
        ("a.example.com", {"a.example.com"}, {"example.com."}, "blocked"),
        ("a.example.com", set(), set(), "neutral"),
    ],
)
def test_domain_status_uses_dns_labels(monkeypatch, host, allow, block, status):
    monkeypatch.setattr(webhook_validator, "allowed_domains", allow)
    monkeypatch.setattr(webhook_validator, "blocked_domains", block)
    result = webhook_validator._validate_domain(host)
    assert result["metadata"]["domain_status"] == status
    assert bool(result["errors"]) == (status in {"blocked", "not_allowed"})


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [PUBLIC, "2001:4860:4860::8888"])
async def test_checked_address_and_tls_identity_on_every_path(receiver, manager, address):
    receiver.addresses = [address]
    receiver.delay = 0.025
    thread = threading.get_ident()
    validation = await webhook_validator.validate_webhook_url(URL, "owner")
    result = await manager.test_webhook("owner", URL)
    await manager.send_webhook("owner", EVENT, "evaluation", {})

    assert validation.metadata["connectivity"]["reachable"] and result["success"]
    assert [request.method for request in receiver.requests] == ["HEAD", "POST", "POST"]
    assert len(receiver.lookups) == 3
    assert all(tid != thread for _, tid in receiver.lookups)
    for request in receiver.requests:
        assert request.url.host == address
        assert request.headers["host"] == "hooks.example.com:443"
        assert request.extensions["sni_hostname"] == "hooks.example.com"
        if request.method == "POST":
            assert request.headers["X-Webhook-Signature"].startswith("sha256=")
    assert all(body.closed for body in receiver.streams)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [202, 301, 307, 400, 503])
async def test_acknowledgement_and_bounded_preview_in_history(manager, receiver, status):
    receiver.status = status
    receiver.chunks = [b"\xe6", b"\x97\xa5"] + [b"a" * 256] * 8192
    result = await manager.test_webhook("owner", URL)
    await manager.send_webhook("owner", EVENT, "evaluation", {})
    (registration,) = await manager.get_webhook_status("owner")
    with manager.db_adapter.transaction():
        row = manager.db_adapter.fetch_one("SELECT * FROM webhook_deliveries")
    assert len(receiver.requests) == 2
    assert result["success"] is (status == 202)
    assert registration["statistics"]["successful_deliveries"] == int(status == 202)
    assert bool(row["delivered"]) is (status == 202)
    assert result["status_code"] == row["status_code"] == status
    assert result["response_body"] == "日" + "a" * 499
    assert row["response_body"] == "日" + "a" * 999
    assert all(body.closed and body.read <= 4096 for body in receiver.streams)


@pytest.mark.asyncio
async def test_dns_denial_is_consistent_and_never_posts(manager, receiver, monkeypatch):
    monkeypatch.setattr(webhook_validator, "blocked_domains", {"EXAMPLE.com."})
    validation = await webhook_validator.validate_webhook_url(URL, "owner")
    assert validation.metadata["domain_status"] == "blocked"
    assert not (await manager.test_webhook("owner", URL))["success"]
    await manager.send_webhook("owner", EVENT, "evaluation", {})
    assert receiver.requests == []


@pytest.mark.asyncio
async def test_mixed_answers_and_empty_dns_fail_before_transport(manager, receiver):
    for answers in ([PUBLIC, "::1"], ["10.0.0.5", PUBLIC], []):
        receiver.addresses = answers
        result = await manager.test_webhook("owner", URL)
        assert not result["success"]
        await manager.send_webhook("owner", EVENT, "evaluation", {})
    assert not receiver.requests


@pytest.mark.asyncio
async def test_certificate_error_is_a_probe_warning_and_a_delivery_failure(manager, receiver):
    receiver.tls_error = True
    validation = await webhook_validator.validate_webhook_url(URL, "owner")
    assert validation.valid and any(w.code == "CONNECTIVITY_FAILED" for w in validation.warnings)
    assert not validation.metadata["connectivity"]["reachable"]
    result = await manager.test_webhook("owner", URL)
    assert not result["success"] and "certificate" in result["error"].lower()


@pytest.mark.asyncio
async def test_empty_acknowledgement_closes_response(manager, receiver):
    receiver.status = 204
    receiver.chunks = []
    result = await manager.test_webhook("owner", URL)
    assert result["success"] and result["response_body"] == ""
    assert receiver.streams[0].closed


@pytest.mark.asyncio
async def test_fanout_yields_to_loop_and_dns_cancellation_stops_delivery(manager, receiver):
    await manager.register_webhook(
        "owner", "https://second.example.com/notify", [EVENT], retry_count=1, skip_validation=True
    )
    receiver.delay = 0.1
    send = asyncio.create_task(manager.send_webhook("owner", EVENT, "evaluation", {}))
    async with asyncio.timeout(3):
        while len(receiver.lookups) < 2:
            await asyncio.sleep(0.001)
    assert not receiver.requests
    await send
    assert len(receiver.requests) == 2
    pending = asyncio.create_task(manager.test_webhook("owner", URL))
    async with asyncio.timeout(3):
        while len(receiver.lookups) < 3:
            await asyncio.sleep(0.001)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(receiver.requests) == 2


@pytest.mark.asyncio
async def test_timeout_issues_a_registration_warning_without_starting_io(manager, receiver, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import webhook_security

    monkeypatch.setattr(webhook_security, "_DNS_TIMEOUT_SECONDS", 0.015)
    receiver.delay = 0.15
    registration = await webhook_validator.validate_webhook_url(URL, "owner")
    assert registration.valid and registration.target is None
    assert any(w.code == "DNS_RESOLUTION_FAILED" for w in registration.warnings)
    assert not (await manager.test_webhook("owner", URL))["success"]
    assert not receiver.requests


@pytest.mark.asyncio
async def test_redirect_retries_use_the_same_checked_target(manager, receiver):
    receiver.status = 307
    manager.retry_delays = []
    await manager.register_webhook("owner", URL, [EVENT], retry_count=2, skip_validation=True)
    await manager.send_webhook("owner", EVENT, "evaluation", {})
    assert len(receiver.lookups) == 1
    assert [request.url.path for request in receiver.requests] == ["/notify", "/notify"]
    assert len({request.headers["X-Webhook-Delivery"] for request in receiver.requests}) == 1
    (record,) = await manager.get_webhook_status("owner")
    assert record["statistics"]["failed_deliveries"] == 1


@pytest.fixture
def certificate(tmp_path):
    """Issue a temporary DNS-only certificate and trust it only for this test."""
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "hooks.example.com")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("hooks.example.com")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    pem = cert.public_bytes(serialization.Encoding.PEM)
    chain = tmp_path / "test-cert.pem"
    chain.write_bytes(
        pem
        + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(chain)
    client = ssl.create_default_context(cadata=pem.decode("ascii"))
    return client, server


def _handshake(certificate, hostname):
    """Verify the HTTP transport's SNI against a real certificate entirely in memory."""
    client, server = certificate
    read, write = ssl.MemoryBIO(), ssl.MemoryBIO()
    inbound, outbound = ssl.MemoryBIO(), ssl.MemoryBIO()
    caller = client.wrap_bio(read, write, server_hostname=hostname)
    peer = server.wrap_bio(inbound, outbound, server_side=True)
    for _ in range(10):
        try:
            caller.do_handshake()
            return caller.getpeercert()
        except ssl.SSLWantReadError:
            inbound.write(write.read())
        try:
            peer.do_handshake()
        except ssl.SSLWantReadError:
            pass
        read.write(outbound.read())
    raise AssertionError("TLS handshake failed to converge")


@pytest.mark.asyncio
async def test_checked_address_keeps_a_verifiable_tls_name(manager, receiver, certificate):
    result = await manager.test_webhook("owner", URL)
    assert result["success"]
    request = receiver.requests[0]
    peer = _handshake(certificate, request.extensions["sni_hostname"])
    assert peer["subjectAltName"] == (("DNS", "hooks.example.com"),)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(certificate, request.url.host)


@pytest.mark.asyncio
async def test_cancellation_during_preview_releases_transport(manager, receiver):
    receiver.waiting = asyncio.Event()
    sending = asyncio.create_task(manager.test_webhook("owner", URL))
    await asyncio.wait_for(receiver.waiting.wait(), timeout=3)
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending
    assert receiver.streams[0].closed
