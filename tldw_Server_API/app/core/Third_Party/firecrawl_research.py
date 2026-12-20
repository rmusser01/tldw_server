"""Opt-in, read-only Firecrawl Research Index transport for Research Radar."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from tldw_Server_API.app.core import config, http_client
from tldw_Server_API.app.core.exceptions import EgressPolicyError, JSONDecodeError, NetworkError, raise_detached_error
from tldw_Server_API.app.core.Utils.coercion import env_bool

_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
_EXPLORATION_FLAG = "RESEARCH_RADAR_FIRECRAWL_ENABLED"
_INSPECTION_FLAG = "RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED"
_TIMEOUT_SECONDS = 10.0
_MAX_BYTES = 1024 * 1024


class FirecrawlError(Exception):
    """A failure safe to expose without the request, credential or provider body."""

    def __init__(self, status_code: int) -> None:
        """Map unrecognized provider statuses to a generic gateway failure."""
        self.status_code = status_code if status_code in (404, 429, 502, 503, 504) else 502
        super().__init__("Firecrawl Research Index request failed")


def _api_key(flag: str) -> str:
    """Require explicit opt-in and never reuse a key for a custom web search host."""
    if not env_bool(flag, default=False):
        return ""
    key = os.getenv("FIRECRAWL_API_KEY")
    if key is None:
        search = config.loaded_config_data.get("search_engines") or {}
        if search.get("firecrawl_search_api_url") not in (None, "", _SEARCH_URL):
            return ""
        key = search.get("firecrawl_api_key")
    return key.strip() if isinstance(key, str) else ""


def enabled() -> bool:
    """Report local configuration without contacting the provider."""
    return bool(_api_key(_EXPLORATION_FLAG))


def inspection_enabled() -> bool:
    """Report the independent passage reader opt-in without provider I/O."""
    return bool(_api_key(_INSPECTION_FLAG))


def _check_status(status: int, _headers: Mapping[str, str]) -> None:
    """Reject redirects and error responses before reading their bodies."""
    if status != 200:
        raise NetworkError("Unexpected Firecrawl response status", status_code=status)


async def related_papers(*, seed_id: str, mode: str, intent: str, limit: int) -> dict[str, Any]:
    """Fetch one bounded raw result for a seed validated by Research Discovery."""
    key = _api_key(_EXPLORATION_FLAG)
    if not key:
        raise FirecrawlError(503)
    if (
        mode not in ("similar", "citers", "references")
        or not intent.strip()
        or type(limit) is not int
        or not 1 <= limit <= 20
    ):
        raise FirecrawlError(502)

    return await _fetch_paper(
        key=key,
        seed_id=seed_id,
        suffix="/similar",
        params={"intent": intent, "mode": mode, "k": limit},
        collection="results",
    )


async def read_paper(*, seed_id: str, question: str, limit: int) -> dict[str, Any]:
    """Fetch raw passage candidates for one retained paper and explicit question."""
    key = _api_key(_INSPECTION_FLAG)
    if not key:
        raise FirecrawlError(503)
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > 256
        or type(limit) is not int
        or not 1 <= limit <= 4
    ):
        raise FirecrawlError(502)
    return await _fetch_paper(
        key=key,
        seed_id=seed_id,
        suffix="",
        params={"query": question, "k": limit},
        collection="passages",
    )


async def _fetch_paper(
    *, key: str, seed_id: str, suffix: str, params: dict[str, str | int], collection: str
) -> dict[str, Any]:
    """Make one checked request and require the operation's result array."""
    if not isinstance(seed_id, str) or not seed_id.startswith(("doi:", "arxiv:", "pmid:", "pmcid:")):
        raise FirecrawlError(502)
    url = f"{_SEARCH_URL}/research/papers/{quote(seed_id, safe='')}{suffix}"
    try:
        # The shared client enforces egress policy. Bound the whole operation,
        # including DNS and the full stream, in addition to per-read timeouts.
        payload = await asyncio.wait_for(
            http_client.afetch_json(
                method="GET",
                url=url,
                headers={"Authorization": f"Bearer {key}"},
                params=params,
                allow_redirects=False,
                on_response=_check_status,
                sensitive_observability=True,
                retry=http_client.RetryPolicy(attempts=1),
                timeout=_TIMEOUT_SECONDS,
                max_bytes=_MAX_BYTES,
            ),
            timeout=_TIMEOUT_SECONDS,
        )
    except EgressPolicyError:
        raise_detached_error(FirecrawlError(503))
    except asyncio.TimeoutError:
        raise_detached_error(FirecrawlError(504))
    except NetworkError as error:
        timed_out = error.classification == "timeout" or isinstance(error.__cause__, asyncio.TimeoutError)
        raise_detached_error(FirecrawlError(504 if timed_out else error.status_code or 502))
    except (JSONDecodeError, ValueError, RecursionError):
        raise_detached_error(FirecrawlError(502))

    if (
        not isinstance(payload, dict)
        or payload.get("success") is not True
        or not isinstance(payload.get(collection), list)
    ):
        raise FirecrawlError(502)
    return payload
