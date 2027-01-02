"""ADR-030 for ordinary media embedding with ``local_api``: real loopback sockets, shipped egress defaults."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library, media_embeddings, provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as engine
from tldw_Server_API.app.core.Embeddings.provider_resolution import configured_local_embedding_scope
from tldw_Server_API.app.core.exceptions import EgressPolicyError
from tldw_Server_API.app.core.Utils import egress

pytestmark = pytest.mark.unit

MODEL = "fixture-model"
KEY = "fixture-embedding-key"
VECTOR = [1.0, 0.0, 0.0]


@pytest.fixture
def servers() -> Iterator[tuple[SimpleNamespace, SimpleNamespace]]:
    """Two loopback embedding servers. Each records its arrivals and may redirect."""
    running = []
    for _ in range(2):
        state = SimpleNamespace(arrivals=[], location=None, redirect=307)

        class Handler(BaseHTTPRequestHandler):
            seen = state

            def do_POST(self) -> None:
                texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["texts"]
                self.seen.arrivals.append(self.headers.get("Authorization"))
                body = json.dumps({"embeddings": [VECTOR] * len(texts)}).encode()
                self.send_response(self.seen.redirect if self.seen.location else 200)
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
        state.url = f"http://127.0.0.1:{state.port}/embed"
        running.append((server, thread, state))
    try:
        yield running[0][2], running[1][2]
    finally:
        for server, thread, _ in running:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch, servers, tmp_path) -> dict[str, str]:
    """The operator configures the first server; no egress variable is set, so the shipped defaults apply."""
    for name in (
        egress.ALLOWLIST_ENV,
        egress.DENYLIST_ENV,
        egress.GLOBAL_ALLOWLIST_ENV,
        egress.GLOBAL_DENYLIST_ENV,
        egress.PROFILENAME,
        egress.BLOCK_PRIVATE_ENV,
        egress.ALLOWED_PORTS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    settings = {
        "embedding_provider": "local_api",
        "embedding_model": MODEL,
        "embedding_api_url": servers[0].url,
        "embedding_api_key": KEY,
    }
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", settings)
    monkeypatch.setitem(config.settings, "USER_DB_BASE_DIR", str(tmp_path))
    # Without a second model to try, a refusal of the configured server is the result.
    monkeypatch.setattr(media_embeddings, "FALLBACK_EMBEDDING_MODEL", MODEL)
    return settings


async def _embed(text: str = "sample", api_url: str | None = None, private: bool = False) -> list[list[float]]:
    """The runtime call every ordinary embedding path makes; ``api_url`` is an endpoint the caller supplies."""
    vectors: list[list[float]] = await provider_runtime.create_embeddings_batch_async(
        [text], "local_api", MODEL, api_url=api_url, cache_scope_sensitive=private
    )
    return vectors


either_branch = pytest.mark.parametrize("private", [False, True], ids=["shared", "explicit-credentials"])


async def test_media_item_is_embedded_through_the_configured_server(servers, deployment, monkeypatch):
    stored = {}

    class Manager:
        def __init__(self, **_kwargs: object) -> None:
            return None

        def publish_media_vectors(self, media_id, _generation, *, texts, embeddings, **_kwargs: object) -> None:
            stored.update(media_id=media_id, texts=texts, embeddings=embeddings)

        def close(self) -> None:
            return None

    monkeypatch.setattr(media_embeddings, "ChromaDBManager", Manager)
    result = await media_embeddings.generate_embeddings_for_media(
        7, {"media_item": {"title": "Doc"}, "content": "media item text"}, MODEL, "local_api", 200, 20,
        media_generation=1,
    )
    assert result["status"] == "success", result
    assert stored == {"media_id": 7, "texts": ["media item text"], "embeddings": [VECTOR]}
    assert servers[0].arrivals == [f"Bearer {KEY}"]


async def test_chroma_library_embeds_through_the_configured_server(servers, deployment):
    vectors = await asyncio.to_thread(
        ChromaDB_Library.create_embeddings_batch, ["chroma text"], engine.get_embedding_config(), None
    )
    assert vectors == [VECTOR]
    assert len(servers[0].arrivals) == 1


@either_branch
async def test_only_the_current_setting_is_trusted(private, servers, deployment):
    """A URL that stops being the configured one is refused again, without a restart."""
    configured, _ = servers
    assert await _embed("before", api_url=configured.url, private=private) == [VECTOR]
    deployment["embedding_api_url"] = "https://moved.invalid/embed"
    with pytest.raises(EgressPolicyError):
        await _embed("after", api_url=configured.url, private=private)
    assert len(configured.arrivals) == 1


@either_branch
@pytest.mark.parametrize("variant", ["port", "host", "scheme", "path"])
async def test_a_caller_supplied_url_is_refused(private, variant, servers, deployment):
    configured, other = servers
    endpoint = {
        "port": other.url,
        "host": configured.url.replace("127.0.0.1", "localhost"),
        "scheme": configured.url.replace("http:", "https:"),
        "path": f"{configured.url}/other",
    }[variant]
    with pytest.raises(EgressPolicyError):
        await _embed(f"caller {variant}", api_url=endpoint, private=private)
    assert not configured.arrivals
    assert not other.arrivals


@pytest.mark.parametrize("spelling", ["LOCAL_API", " Local_Api "])
async def test_the_provider_is_matched_as_the_runtime_matches_it(spelling, servers, deployment):
    deployment["embedding_provider"] = spelling
    assert await _embed(f"provider {spelling}") == [VECTOR]
    assert len(servers[0].arrivals) == 1


@either_branch
@pytest.mark.parametrize("url", ["http://10.1.2.3/embed", "http://192.168.1.9:8080/embed", "http://[fd00::9]/embed"])
async def test_another_private_address_is_refused(private, url, deployment):
    with pytest.raises(EgressPolicyError) as denied:
        await _embed(f"private {url}", api_url=url, private=private)
    assert denied.value.reason_code != "origin_mismatch"  # refused by the ordinary policy: it never got a scope


async def test_a_caller_config_does_not_become_the_operators(servers, deployment):
    """A per-user config copy that names its own server gets no scope."""
    _, other = servers
    caller = engine.get_embedding_config()
    caller["embedding_config"]["models"][f"local_api:{MODEL}"].api_url = other.url
    caller["EMBEDDING_CONFIG"] = {**deployment, "embedding_api_url": other.url}
    with pytest.raises(EgressPolicyError):
        await asyncio.to_thread(engine.create_embeddings_batch, ["caller config"], caller)
    assert not other.arrivals


@either_branch
async def test_the_shipped_url_grants_nothing_to_another_provider(private, servers, deployment):
    """Every deployment has an embedding_api_url, including one that uses no local server."""
    deployment["embedding_provider"] = "huggingface"
    with pytest.raises(EgressPolicyError):
        await _embed("unused server", api_url=servers[0].url, private=private)
    assert not servers[0].arrivals


@either_branch
@pytest.mark.parametrize("status", [302, 307])
async def test_a_redirect_to_another_origin_is_refused(private, status, servers, deployment):
    """302 turns the POST into a GET, so only the scope's check of each hop gives ``origin_mismatch`` there."""
    configured, other = servers
    configured.location, configured.redirect = other.url, status
    with pytest.raises(EgressPolicyError) as denied:
        await _embed(f"redirected {status}", api_url=configured.url, private=private)
    assert denied.value.reason_code == "origin_mismatch"
    assert len(configured.arrivals) == 1
    assert not other.arrivals


@either_branch
async def test_metadata_addresses_and_the_denylist_win_over_the_setting(private, servers, deployment, monkeypatch):
    monkeypatch.setenv(egress.GLOBAL_DENYLIST_ENV, "127.0.0.1")
    with pytest.raises(EgressPolicyError) as denied:
        await _embed("denylisted", api_url=servers[0].url, private=private)
    assert denied.value.reason_code == "host_denied"
    assert not servers[0].arrivals

    # Without a scope this port would be refused first, as port_not_allowed.
    deployment["embedding_api_url"] = "http://169.254.169.254:8081/embed"
    with pytest.raises(EgressPolicyError) as denied:
        await _embed("metadata", api_url=deployment["embedding_api_url"], private=private)
    assert denied.value.reason_code == "address_forbidden"


@pytest.mark.parametrize("url", ["http://user:secret-word@127.0.0.1:9/embed", "ftp://127.0.0.1/secret-word"])
def test_an_unusable_configured_url_gets_no_scope_and_a_warning_without_the_url(url, deployment):
    deployment["embedding_api_url"] = url
    records: list[str] = []
    sink = logger.add(lambda message: records.append(str(message)), level="WARNING")
    try:
        assert configured_local_embedding_scope(url) is None
    finally:
        logger.remove(sink)
    assert [record for record in records if "embedding_api_url" in record]
    assert "secret-word" not in "".join(records)
