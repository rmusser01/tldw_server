"""Rate-limit metadata is bounded and does not change logical retry behavior."""

import httpx
import pytest

from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError
from tldw_Server_API.tests.Image_Search.test_serpapi import isolated_provider as isolated_provider
from tldw_Server_API.tests.Image_Search.test_serpapi import run_search


@pytest.mark.parametrize(
    "raw,expected",
    [
        (3, 3),
        (0.5, 0.5),
        (True, None),
        (-1, None),
        (float("nan"), None),
        (float("inf"), None),
        (3601, None),
        (10**400, None),
        ("3", None),
    ],
)
def test_error_retry_metadata_is_finite_nonnegative_bounded_numeric(raw, expected):
    assert ImageSearchError("rate_limited", "Limited", retry_after_seconds=raw).retry_after_seconds == expected


@pytest.mark.parametrize(
    "header,expected",
    [("12", 12), ("bad", None), ("nan", None), ("inf", None), ("-1", None), ("3601", None), ("9" * 200, None)],
)
async def test_provider_429_has_safe_delay_and_never_reads_body_or_retries(header, expected):
    calls = []

    class ForbiddenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("429 response body was consumed")
            yield b""

    async def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"retry-after": header}, stream=ForbiddenBody())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client)
    assert error.value.reason_code == "rate_limited"
    assert error.value.retry_after_seconds == expected
    assert len(calls) == 1
