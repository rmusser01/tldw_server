"""Direct TinEye wire and score/crawl-date semantics."""

from copy import copy

import httpx
import pytest

from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, ResolvedImage
from tldw_Server_API.tests.Image_Search.test_serpapi import fixture, run_search
from tldw_Server_API.tests.Image_Search.test_serpapi import isolated_provider as isolated_provider

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("method", ["public_url", "direct"])
async def test_documented_tineye_auth_and_request(method):
    calls = []

    def transport(request):
        # The HTTP client restores the logical URL after a pinned send. Save the wire query now.
        calls.append(copy(request))
        return httpx.Response(200, json=fixture("tineye_matches"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await run_search(client, provider="tineye", method=method)
    assert len(calls) == 1 and calls[0].url.path == "/rest/search/"
    assert calls[0].headers["x-api-key"] == "synthetic-provider-key"
    assert dict(calls[0].url.params).get("limit") == "10"
    if method == "direct":
        assert calls[0].method == "POST" and b'name="image_upload"' in calls[0].content
        assert "image_url" not in calls[0].url.params
    else:
        assert calls[0].method == "GET"
        assert calls[0].url.params["image_url"] == "https://source.example/image.png"
    entry = result.results[0]
    assert entry.title == "example.com" and entry.page_url == "https://example.com/desk"
    assert entry.score.value == 87.5 and entry.score.scale == "TinEye match score (0-100)"
    assert entry.first_seen_at is None and entry.first_seen_raw == "2020-01-02"
    assert entry.match_type == "unknown"


@pytest.mark.parametrize("score", [float("inf"), float("nan"), True, "90", -1, 101, 10**400])
async def test_bad_tineye_score_is_not_silently_converted(score):
    import json

    payload = fixture("tineye_matches")
    payload["results"]["matches"][0]["score"] = score
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=json.dumps(payload)))
    ) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider="tineye")
    assert error.value.reason_code == "provider_response_invalid"


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"code": 200, "results": {}},
        {"code": 200, "results": {"matches": [None, {}]}},
        {"code": 500, "error": "secret"},
    ],
)
async def test_tineye_invalid_top_level_or_all_malformed(payload):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        with pytest.raises(ImageSearchError):
            await run_search(client, provider="tineye")


async def test_tineye_partial_invalid_empty_and_precise_date():
    payload = fixture("tineye_matches")
    payload["results"]["matches"][0]["backlinks"][0]["crawl_date"] = "2020-01-02T03:04:05Z"
    payload["results"]["matches"].append({})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        result = await run_search(client, provider="tineye")
        assert result.result_count == 1 and result.truncated
        assert result.results[0].first_seen_at == "2020-01-02T03:04:05Z"
        payload["results"]["matches"] = []
        assert (await run_search(client, provider="tineye")).result_count == 0


async def test_tineye_conservative_direct_cap_prevents_submission():
    calls = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r))) as client:
        with pytest.raises(ImageSearchError):
            await run_search(
                client, provider="tineye", method="direct", image=ResolvedImage(b"x" * 1000001, "image/png", 2, 3, None)
            )
    assert calls == []
