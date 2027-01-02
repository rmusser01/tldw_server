"""ADR-030 for the configured local embedding server, on real loopback sockets and the default egress policy."""

from __future__ import annotations

import asyncio
import json
import threading
import traceback
from collections.abc import Iterator
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as engine
from tldw_Server_API.app.core.exceptions import EgressPolicyError
from tldw_Server_API.app.core.Utils import egress

pytestmark = pytest.mark.unit

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
KEY = "fixture-embedding-key"
VECTORS = [[1.0] * 384]


async def _pinned(endpoint: str) -> list[list[float]]:
    return await provider_runtime.embed_pinned_local_batch(
        ["sample"], model=MODEL, dimensions=384, endpoint=endpoint, api_key=KEY, timeout=5
    )


async def _explicit(endpoint: str) -> list[list[float]]:
    return await asyncio.to_thread(
        engine._get_explicit_local_api_embeddings_batch, ["sample"], model=MODEL, api_key=KEY, endpoint=endpoint
    )


both_calls = pytest.mark.parametrize("call", [_pinned, _explicit])


@pytest.fixture
def servers() -> Iterator[tuple[SimpleNamespace, SimpleNamespace]]:
    """Two loopback embedding servers. Each counts its arrivals and may redirect."""
    running = []
    for _ in range(2):
        state = SimpleNamespace(arrivals=[], location=None)

        class Handler(BaseHTTPRequestHandler):
            seen = state

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.seen.arrivals.append(self.headers.get("Authorization"))
                body = json.dumps({"embeddings": VECTORS}).encode()
                self.send_response(307 if self.seen.location else 200)
                if self.seen.location:
                    self.send_header("Location", self.seen.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args: object) -> None:
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        state.port = server.server_address[1]
        state.url = f"http://127.0.0.1:{state.port}/private-embed-path"
        running.append((server, thread, state))
    try:
        yield running[0][2], running[1][2]
    finally:
        for server, thread, _ in running:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch, servers) -> dict[str, str]:
    """The operator configures the first server; the process keeps the shipped egress defaults."""
    for name in (egress.ALLOWLIST_ENV, egress.DENYLIST_ENV, egress.GLOBAL_ALLOWLIST_ENV, egress.GLOBAL_DENYLIST_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(egress.PROFILENAME, "permissive")
    monkeypatch.setenv(egress.BLOCK_PRIVATE_ENV, "true")
    monkeypatch.setenv(egress.ALLOWED_PORTS_ENV, egress.DEFAULT_ALLOWED_PORTS_ENV_VALUE)
    settings = {
        "embedding_provider": "local_api",
        "embedding_model": MODEL,
        "embedding_api_url": servers[0].url,
        "embedding_api_key": KEY,
    }
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", settings)
    return settings


@both_calls
async def test_exact_configured_endpoint_is_reached_until_the_setting_changes(call, servers, deployment):
    configured, _ = servers
    assert await call(configured.url) == VECTORS
    assert configured.arrivals == [f"Bearer {KEY}"]

    deployment["embedding_api_url"] = "https://moved.invalid/embed"
    with pytest.raises(EgressPolicyError):
        await call(configured.url)
    assert len(configured.arrivals) == 1


@both_calls
@pytest.mark.parametrize("variant", ["port", "host", "scheme", "path"])
async def test_any_other_endpoint_is_denied(call, variant, servers, deployment):
    configured, other = servers
    endpoint = {
        "port": other.url,
        "host": configured.url.replace("127.0.0.1", "localhost"),
        "scheme": configured.url.replace("http:", "https:"),
        "path": f"{configured.url}/other",
    }[variant]
    with pytest.raises(EgressPolicyError):
        await call(endpoint)
    assert not configured.arrivals
    assert not other.arrivals


@both_calls
async def test_the_shipped_url_grants_nothing_to_another_provider(call, servers, deployment):
    """Every deployment has an embedding_api_url, including one that uses no local server."""
    deployment["embedding_provider"] = "huggingface"
    with pytest.raises(EgressPolicyError):
        await call(servers[0].url)
    assert not servers[0].arrivals


async def test_caller_app_config_grants_nothing(servers, deployment, monkeypatch, tmp_path):
    """A caller config that names its own deployment does not become the operator's."""
    _, other = servers
    monkeypatch.setattr(engine, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path.resolve())
    qualified = f"local_api:{MODEL}"
    spec = engine.LocalAPICfg(provider="local_api", model_name_or_path=MODEL, api_url=other.url)
    caller = {
        "embedding_config": {
            "default_model_id": qualified,
            "models": {qualified: spec},
            "model_storage_base_dir": str(tmp_path.resolve()),
        },
        "EMBEDDING_CONFIG": {**deployment, "embedding_api_url": other.url},
    }
    with pytest.raises(EgressPolicyError):
        await asyncio.to_thread(
            engine.create_embeddings_batch, ["sample"], caller, base_url_override=other.url, credentials_resolved=True
        )
    assert not other.arrivals


@both_calls
@pytest.mark.parametrize(
    "endpoint",
    ["http://169.254.169.254/embed", "http://169.254.10.20:9000/embed", "http://100.100.100.200/embed"],
)
async def test_metadata_and_link_local_stay_denied_when_configured(call, endpoint, deployment):
    deployment["embedding_api_url"] = endpoint
    with pytest.raises(EgressPolicyError) as denied:
        await call(endpoint)
    assert denied.value.reason_code == "address_forbidden"


@both_calls
async def test_global_denylist_wins(call, servers, deployment, monkeypatch):
    monkeypatch.setenv(egress.GLOBAL_DENYLIST_ENV, "127.0.0.1")
    with pytest.raises(EgressPolicyError) as denied:
        await call(servers[0].url)
    assert denied.value.reason_code == "host_denied"
    assert not servers[0].arrivals


@both_calls
async def test_redirect_to_another_origin_is_not_followed(call, servers, deployment):
    configured, other = servers
    configured.location = other.url
    with pytest.raises((EgressPolicyError, ValueError)) as refused:
        await call(configured.url)
    if call is _explicit:
        assert refused.value.reason_code == "origin_mismatch"
    assert len(configured.arrivals) == 1
    assert not other.arrivals


@both_calls
@pytest.mark.parametrize("redirected", [False, True])
async def test_denial_does_not_leak_the_endpoint_or_key(call, redirected, servers, deployment, caplog):
    configured, other = servers
    configured.location = other.url
    records: list[str] = []
    sink = logger.add(lambda message: records.append(f"{message} {message.record['extra']}"), level=0)
    caplog.set_level(0)
    try:
        with pytest.raises((EgressPolicyError, ValueError)) as denied:
            await call(configured.url if redirected else other.url)
    finally:
        with suppress(ValueError):
            logger.remove(sink)
    assert len(configured.arrivals) == int(redirected)
    error = "".join(traceback.format_exception(denied.value))
    # httpx's own INFO line names every URL it sends to; only the denied one must stay out of the logs.
    hidden = (KEY, f":{other.port}") if redirected else (KEY, "private-embed-path", f":{other.port}")
    for value in hidden:
        assert value not in "".join(records)
        assert value not in caplog.text
    for value in (KEY, "private-embed-path", f":{configured.port}", f":{other.port}"):
        assert value not in error
        assert value not in repr(denied.value)
