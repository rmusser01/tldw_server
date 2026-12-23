"""OpenAlex client for venue-constrained searches (ACM/Wiley/etc.).

Implements basic search and DOI lookup with retries and
standardized return signatures expected by the API layer.
"""

from __future__ import annotations

import math
import os
from typing import Any

from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.Third_Party._http_helpers import fetch_json_checked

BASE_URL = "https://api.openalex.org"


def _norm_authors(authorships: Any) -> str | None:
    try:
        names = []
        for a in authorships or []:
            author = (a or {}).get("author") or {}
            name = author.get("display_name")
            if name:
                names.append(name)
        return ", ".join(names) if names else None
    except Exception:
        return None


def _norm_venue(result: dict[str, Any]) -> str | None:
    hv = result.get("host_venue") or {}
    name = hv.get("display_name")
    if name:
        return name
    pl = result.get("primary_location") or {}
    src = pl.get("source") or {}
    name = src.get("display_name")
    return name or None


def _norm_pdf_url(result: dict[str, Any]) -> str | None:
    # OpenAlex has open_access.oa_url or best_oa_location.url
    oa = result.get("open_access") or {}
    if oa.get("oa_url"):
        return oa.get("oa_url")
    bol = result.get("best_oa_location") or {}
    url = bol.get("url_for_pdf") or bol.get("url")
    return url or None


def _norm_url(result: dict[str, Any]) -> str | None:
    # Prefer DOI link; fallback landing page
    doi = result.get("doi")
    if isinstance(doi, str) and doi:
        return f"https://doi.org/{doi.split('doi.org/')[-1] if 'doi.org' in doi else doi}"
    pl = result.get("primary_location") or {}
    return pl.get("landing_page_url") or None


_MAX_ABSTRACT_WORDS = 10_000
_MAX_ABSTRACT_CHARS = 64_000
_ABSTRACT_LICENSES = ("cc0", "cc-by", "cc-by-sa", "public-domain")


def _abstract(result: dict[str, Any]) -> tuple[str | None, str]:
    """Recover contiguous token positions only for supported primary licenses."""
    index = result.get("abstract_inverted_index")
    if index is None or index == {}:
        return None, "missing"
    location = result.get("primary_location")
    if not isinstance(location, dict) or location.get("license") not in _ABSTRACT_LICENSES:
        return None, "restricted"
    if not isinstance(index, dict) or len(index) > _MAX_ABSTRACT_WORDS:
        return None, "invalid"

    count = 0
    length = 0
    for token, positions in index.items():
        if not isinstance(token, str) or not token.strip() or not isinstance(positions, list) or not positions:
            return None, "invalid"
        count += len(positions)
        length += len(positions) * (len(token) + 1)
        if count > _MAX_ABSTRACT_WORDS or length - 1 > _MAX_ABSTRACT_CHARS:
            return None, "invalid"

    # Allocate by the bounded count, never by the largest provider offset.
    words = [""] * count
    for token, positions in index.items():
        for offset in positions:
            if type(offset) is not int or not 0 <= offset < count or words[offset]:
                return None, "invalid"
            words[offset] = token
    return " ".join(words), "available"


def _normalize_openalex_work(result: dict[str, Any]) -> dict[str, Any]:
    """Normalize one work while retaining the source of its abstract."""
    abstract, status = _abstract(result)
    return {
        "id": result.get("id"),
        "title": result.get("title") or "",
        "authors": _norm_authors(result.get("authorships")),
        "journal": _norm_venue(result),
        "pub_date": result.get("publication_date") or str(result.get("publication_year") or ""),
        "abstract": abstract,
        "abstract_status": status,
        "abstract_locator": "abstract_inverted_index" if abstract else None,
        "updated_at": result.get("updated_date"),
        "doi": (result.get("doi") or "").replace("https://doi.org/", ""),
        "url": _norm_url(result),
        "pdf_url": _norm_pdf_url(result),
        "provider": "openalex",
    }


def search_openalex(
    q: str | None,
    offset: int,
    limit: int,
    filter_venue: str | None = None,
    from_year: int | None = None,
    to_year: int | None = None,
) -> tuple[list[dict] | None, int, str | None]:
    try:
        url = f"{BASE_URL}/works"
        page = math.floor(offset / max(1, limit)) + 1
        filters = []
        if from_year:
            filters.append(f"from_publication_date:{from_year}-01-01")
        if to_year:
            filters.append(f"to_publication_date:{to_year}-12-31")
        if filter_venue:
            filters.append(f"host_venue.display_name.search:{filter_venue}")

        params: dict[str, Any] = {"per-page": limit, "page": page}
        if q:
            params["search"] = q
        if filters:
            params["filter"] = ",".join(filters)
        # Add mailto param if provided via env (improves reliability and rate limits)
        mailto = os.getenv("OPENALEX_MAILTO")
        if mailto:
            params["mailto"] = mailto

        headers = {
            "Accept": "application/json",
            "User-Agent": "tldw_server/0.1 (+https://github.com/openai/tldw_server)",
        }
        data = fetch_json_checked(method="GET", url=url, params=params, headers=headers, timeout=20)
        results = data.get("results") or []
        total = (data.get("meta") or {}).get("count") or 0
        items = [_normalize_openalex_work(it) for it in results]
        return items, int(total), None
    except ThirdPartyHTTPStatusError as exc:
        return None, 0, f"OpenAlex HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, 0, "OpenAlex request timed out."
    except Exception:
        return None, 0, "OpenAlex request failed."


def get_openalex_by_doi(doi: str) -> tuple[dict | None, str | None]:
    try:
        doi_clean = doi.strip()
        url = f"{BASE_URL}/works/doi:{doi_clean}"
        data = fetch_json_checked(
            method="GET",
            url=url,
            timeout=20,
            require_json_ct=False,
            headers={
                "Accept": "application/json",
                "User-Agent": "tldw_server/0.1 (+https://github.com/openai/tldw_server)",
            },
        )
        return _normalize_openalex_work(data), None
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None, None
        return None, f"OpenAlex HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, "OpenAlex request timed out."
    except Exception:
        return None, "OpenAlex request failed."


# Remove duplicate stubs (implementation above)


def fetch_monitoring_works(text: str, filters: list[str], page: int, size: int) -> tuple[list[dict[str, Any]], int]:
    """Fetch one counted page for the discovery router, preserving HTTP failures."""
    params: dict[str, Any] = {
        **({"search": text} if text else {}),
        "filter": ",".join(filters),
        "sort": "publication_date:desc",
        "page": page,
        "per_page": size,
    }
    data = _read_works(f"{BASE_URL}/works", params)
    total = data["meta"]["count"]
    works = data["results"]
    if type(total) is not int or total < 0 or not isinstance(works, list) or len(works) > size:
        raise ValueError("invalid_openalex_page")
    if data["meta"].get("page", page) != page:
        raise ValueError("unexpected_openalex_page")
    return works, total


def fetch_radar_work(identifier: str) -> dict[str, Any] | None:
    """Refresh one OpenAlex work by its exact provider ID under monitoring limits."""
    import re

    if not re.fullmatch(r"W[0-9]+", identifier):
        raise ValueError("invalid_openalex_id")
    try:
        return _read_works(f"{BASE_URL}/works/{identifier}", {})
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None
        raise


def _read_works(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """Use identical outbound policy for searches and selected-work refreshes."""
    from tldw_Server_API.app.core.config_sections.research_radar import openalex_api_key
    from tldw_Server_API.app.core.http_client import RetryPolicy

    if api_key := openalex_api_key():
        params["api_key"] = api_key
    data = fetch_json_checked(
        method="GET",
        url=url,
        params=params,
        headers={"Accept-Encoding": "identity"},
        timeout=10,
        allow_redirects=False,
        max_response_bytes=2_097_152,
        retry=RetryPolicy(attempts=1),
        sensitive_observability=True,
    )
    if not isinstance(data, dict):
        raise ValueError("invalid_openalex_response")
    return data
