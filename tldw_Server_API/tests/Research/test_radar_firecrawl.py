"""Offline contract tests for Research Radar's opt-in Firecrawl transport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from tldw_Server_API.app.core import config, http_client
from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.core.Third_Party import firecrawl_research as adapter

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_REQUEST: dict[str, Any] = {"seed_id": "arxiv:2401.12345", "mode": "similar", "intent": "reader question", "limit": 5}
_SUCCESS = {
    "success": True,
    "results": [{"paperId": "11", "primaryId": "pmid:12", "title": "A trial"}],
    "poolSize": 42,
    "truncated": True,
}


@pytest.fixture(autouse=True)
def configure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use only fixture credentials, independent of the local installation."""
    monkeypatch.setenv("RESEARCH_RADAR_FIRECRAWL_ENABLED", "true")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fixture-key")
    monkeypatch.setattr(config, "loaded_config_data", {})


def provider(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: int = 200,
    body: bytes = json.dumps(_SUCCESS).encode(),
    media_type: str = "application/json",
    error: Exception | None = None,
) -> list[dict[str, Any]]:
    """Replace network I/O while exercising the shared bounded JSON decoder."""
    requests: list[dict[str, Any]] = []

    async def stream(**kwargs: Any) -> AsyncIterator[bytes]:
        requests.append(kwargs)
        if error:
            raise error
        headers = {"content-type": media_type, "location": "https://other.invalid/path"}
        if status != 200:
            # HTTPX invokes the callback while handling an HTTPStatusError
            # that retains the request URL and headers.
            try:
                raise NetworkError("private request")
            except NetworkError:
                await kwargs["on_response"](status, headers)
        else:
            await kwargs["on_response"](status, headers)
        yield body

    monkeypatch.setattr(http_client, "astream_bytes", stream)
    return requests


@pytest.mark.parametrize("flag,key", [(None, "key"), ("false", "key"), ("typo", "key"), ("true", " ")])
async def test_disabled_never_sends(monkeypatch: pytest.MonkeyPatch, flag: str | None, key: str) -> None:
    """Opt-in and a server credential are both required before egress."""
    if flag is None:
        monkeypatch.delenv("RESEARCH_RADAR_FIRECRAWL_ENABLED")
    else:
        monkeypatch.setenv("RESEARCH_RADAR_FIRECRAWL_ENABLED", flag)
    monkeypatch.setenv("FIRECRAWL_API_KEY", key)
    requests = provider(monkeypatch)
    assert not adapter.enabled()
    with pytest.raises(adapter.FirecrawlError) as exc:
        await adapter.related_papers(**_REQUEST)
    assert exc.value.status_code == 503
    assert requests == []


async def test_web_search_key_is_scoped_to_official_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key for a custom web search host must never be forwarded to Firecrawl."""
    monkeypatch.delenv("FIRECRAWL_API_KEY")
    search = {"firecrawl_api_key": "search-key", "firecrawl_search_api_url": "https://other.invalid"}
    monkeypatch.setattr(config, "loaded_config_data", {"search_engines": search})
    requests = provider(monkeypatch)
    assert not adapter.enabled()
    search["firecrawl_search_api_url"] = "https://api.firecrawl.dev/v2/search"
    assert adapter.enabled()
    await adapter.related_papers(**_REQUEST)
    assert requests[0]["headers"]["Authorization"] == "Bearer search-key"


@pytest.mark.parametrize(
    "seed,encoded,mode,limit",
    [
        ("doi:10.1234/study?x#y", "doi%3A10.1234%2Fstudy%3Fx%23y", "references", 20),
        ("arxiv:2401.12345", "arxiv%3A2401.12345", "similar", 1),
        ("pmid:123", "pmid%3A123", "citers", 4),
        ("pmcid:PMC123", "pmcid%3APMC123", "references", 5),
    ],
)
async def test_one_bounded_request(
    monkeypatch: pytest.MonkeyPatch, seed: str, encoded: str, mode: str, limit: int
) -> None:
    """Only send the selected seed, direction, manual intent and cap to the official endpoint."""
    search = {"firecrawl_api_key": "other-key", "firecrawl_search_api_url": "https://other.invalid"}
    monkeypatch.setattr(config, "loaded_config_data", {"search_engines": search})
    requests = provider(monkeypatch)
    intent = "reader question & k=50"
    assert await adapter.related_papers(seed_id=seed, mode=mode, intent=intent, limit=limit) == _SUCCESS
    (request,) = requests
    assert request["method"] == "GET"
    assert request["url"] == f"https://api.firecrawl.dev/v2/search/research/papers/{encoded}/similar"
    assert request["params"] == {"intent": intent, "mode": mode, "k": limit}
    assert request["headers"]["Authorization"] == "Bearer fixture-key"
    assert request["sensitive_observability"]
    assert request["retry"].attempts == 1
    assert 0 < request["timeout"] <= 10


@pytest.mark.parametrize("status,want", [(404, 404), (429, 429), (302, 502), (401, 502), (500, 502), (504, 504)])
async def test_error_status_precedes_decoding(monkeypatch: pytest.MonkeyPatch, status: int, want: int) -> None:
    """Ignore error bodies, never follow redirects, and preserve useful failure statuses."""
    requests = provider(monkeypatch, status=status, body=b"private", media_type="text/html")
    with pytest.raises(adapter.FirecrawlError) as exc:
        await adapter.related_papers(**_REQUEST)
    assert exc.value.status_code == want
    assert "private" not in str(exc.value)
    assert exc.value.__context__ is None
    assert len(requests) == 1


@pytest.mark.parametrize(
    "body,media_type",
    [
        (b"invalid", "application/json"),
        (b"[]", "application/json"),
        (b'{"success":false,"results":[]}', "application/json"),
        (b'{"success":true,"results":{}}', "application/json"),
        (json.dumps(_SUCCESS).encode(), "text/plain"),
        (json.dumps(_SUCCESS).encode() + b" " * 1048576, "application/json"),
    ],
    ids=["invalid-json", "array", "provider-error", "wrong-results", "non-json", "over-budget"],
)
async def test_invalid_response(monkeypatch: pytest.MonkeyPatch, body: bytes, media_type: str) -> None:
    """Bad payloads cannot masquerade as successful empty results."""
    provider(monkeypatch, body=body, media_type=media_type)
    with pytest.raises(adapter.FirecrawlError) as exc:
        await adapter.related_papers(**_REQUEST)
    assert exc.value.status_code == 502


@pytest.mark.parametrize(
    "error,want",
    [
        (asyncio.TimeoutError(), 504),
        (NetworkError("private", classification="timeout"), 504),
        (NetworkError("private"), 502),
    ],
)
async def test_transport_errors(monkeypatch: pytest.MonkeyPatch, error: Exception, want: int) -> None:
    """Surface timeout separately without exposing transport details."""
    provider(monkeypatch, error=error)
    with pytest.raises(adapter.FirecrawlError) as exc:
        await adapter.related_papers(**_REQUEST)
    assert exc.value.status_code == want
    assert "private" not in str(exc.value)
    assert exc.value.__context__ is None


async def test_egress_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shared policy can prevent Firecrawl access before any network I/O."""
    monkeypatch.setenv("EGRESS_DENYLIST", "api.firecrawl.dev")
    with pytest.raises(adapter.FirecrawlError) as exc:
        await adapter.related_papers(**_REQUEST)
    assert exc.value.status_code == 503


@pytest.mark.parametrize(
    "changes", [{"limit": 0}, {"limit": 21}, {"mode": "forward"}, {"intent": " "}, {"seed_id": ".."}]
)
async def test_out_of_contract_never_sends(monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]) -> None:
    """An invalid invocation cannot spend credits or change the request path."""
    requests = provider(monkeypatch)
    with pytest.raises(adapter.FirecrawlError):
        await adapter.related_papers(**(_REQUEST | changes))
    assert requests == []
