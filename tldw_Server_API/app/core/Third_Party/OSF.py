"""OSF (Open Science Framework) Preprints API adapter.

Docs: https://developer.osf.io/
Base: https://api.osf.io/v2/preprints/

Supports:
- Search preprints across all providers or a specific provider via filter[provider]
- Lookup by OSF preprint ID or by DOI (best-effort)
- Raw passthrough helpers where needed
- Primary file download URL resolution for ingestion

Notes:
- We avoid per-item subrequests during search for performance; PDF URL is
  resolved on-demand by ingest via primary_file relationship.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from typing import Any

from tldw_Server_API.app.core.exceptions import (
    DownloadError,
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    RetryExhaustedError,
    StreamingProtocolError,
    ThirdPartyHTTPStatusError,
)
from tldw_Server_API.app.core.http_client import fetch, fetch_json
from tldw_Server_API.app.core.Research.discovery.identity import normalize_doi
from tldw_Server_API.app.core.Third_Party._http_helpers import fetch_json_checked

BASE_URL = "https://api.osf.io/v2/preprints/"


def iter_preprint_dois(record: dict[str, Any]) -> Iterator[str]:
    """Yield existing DOI attributes, then identifiers from OSF's named DOI links."""
    attrs = record.get("attributes") or {}
    if not isinstance(attrs, dict):
        return
    for field in ("doi", "preprint_doi", "article_doi"):
        value = attrs.get(field)
        if isinstance(value, str) and value.strip():
            yield value
    links = record.get("links")
    if isinstance(links, dict):
        for field in ("preprint_doi", "doi"):
            value = links.get(field)
            if isinstance(value, str) and (doi := normalize_doi(value)):
                yield doi


def _normalize_item(item: dict[str, Any]) -> dict[str, Any]:
    osf_id = item.get("id") or ""
    attrs = item.get("attributes") or {}
    links = item.get("links") or {}
    title = attrs.get("title") or ""
    abstract = attrs.get("description") or None
    pub_date = attrs.get("date_published") or attrs.get("date_created")
    doi = next(iter_preprint_dois(item), None)
    url = links.get("html") or (f"https://osf.io/preprints/{osf_id}")
    return {
        "id": osf_id,
        "title": title,
        "authors": None,  # author expansion requires includes; omitted to avoid N+1
        "journal": None,
        "pub_date": pub_date,
        "abstract": abstract,
        "doi": doi,
        "url": url,
        "pdf_url": None,  # resolve via primary file at ingest time
        "provider": "osf",
    }


def search_preprints(
    term: str | None,
    page: int,
    results_per_page: int,
    provider: str | None = None,
    from_date: str | None = None,
) -> tuple[list[dict[str, Any]] | None, int, str | None]:
    """Search OSF preprints, optionally narrowing to a specific provider.

    - `term` maps to OSF's `q` parameter
    - `provider` maps to `filter[provider]`
    - `from_date` maps to `filter[date_created][gte]`
    """
    try:
        params: dict[str, Any] = {
            "page[size]": max(1, min(results_per_page, 100)),
            "page[number]": max(1, page),
        }
        if term:
            params["q"] = term
        if provider:
            params["filter[provider]"] = provider
        if from_date:
            params["filter[date_created][gte]"] = from_date

        data = fetch_json(method="GET", url=BASE_URL, params=params, headers={"Accept": "application/json"}, timeout=20)
        items = [
            _normalize_item(it)
            for it in (data.get("data") or [])
            if isinstance(it, dict)
        ]
        # Total may be present under links.meta.total; otherwise approximate
        meta = (data.get("links") or {}).get("meta") or {}
        total = int(meta.get("total") or 0)
        if total == 0:
            total = len(items)
        return items, total, None
    except TimeoutError:
        return None, 0, "OSF request timed out."
    except Exception:
        return None, 0, "OSF request failed."


def get_preprint_by_id(osf_id: str) -> tuple[dict[str, Any] | None, str | None]:
    r = None
    try:
        url = f"{BASE_URL}{osf_id}"
        r = fetch(method="GET", url=url, headers={"Accept": "application/json"}, timeout=20)
        if r.status_code == 404:
            return None, None
        if r.status_code >= 400:
            return None, f"OSF HTTP error: {r.status_code}"
        data = r.json() or {}
        if isinstance(data.get("data"), dict):
            return _normalize_item(data["data"]), None
        return None, None
    except TimeoutError:
        return None, "OSF preprint request timed out."
    except Exception:
        return None, "OSF preprint request failed."
    finally:
        try:
            if r is not None:
                r.close()
        except Exception as close_error:
            _ = close_error  # best-effort response close


def lookup_preprint_record_by_doi(
    doi: str, request: Callable[..., Any], *, provider: str | None = None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Return an OSF record only when a DOI field identifies the requested work."""
    target = normalize_doi(doi)
    if not target:
        return None, None

    fields = ("doi",) if provider else ("doi", "article_doi")
    queries = [{f"filter[{field}]": target, "page[size]": 1} for field in fields]
    queries.append({"q": target, "page[size]": 25})
    for params in queries:
        if provider:
            params["filter[provider]"] = provider
        with closing(request(method="GET", url=BASE_URL, params=params,
                             headers={"Accept": "application/json"}, timeout=20)) as response:
            if response.status_code != 200:
                if response.status_code == 404 or ("q" not in params and response.status_code in (400, 422)):
                    continue
                return None, response.status_code
            for record in response.json().get("data") or []:
                if isinstance(record, dict) and any(
                    normalize_doi(value) == target for value in iter_preprint_dois(record)
                ):
                    return record, None
    return None, None


def get_preprint_by_doi(doi: str) -> tuple[dict[str, Any] | None, str | None]:
    """Lookup a generic OSF preprint by its canonical DOI or a documented alias."""
    try:
        if not doi or not doi.strip():
            return None, "DOI cannot be empty"
        record, status = lookup_preprint_record_by_doi(doi, fetch)
        if status is not None:
            return None, f"OSF HTTP error: {status}"
        return _normalize_item(record) if record else None, None
    except TimeoutError:
        return None, "OSF DOI request timed out."
    except Exception:
        return None, "OSF DOI request failed."


_PRIMARY_FILE_ERRORS = (
    AttributeError,
    DownloadError,
    EgressPolicyError,
    JSONDecodeError,
    KeyError,
    NetworkError,
    OSError,
    RetryExhaustedError,
    RuntimeError,
    StreamingProtocolError,
    TypeError,
    ValueError,
)


def _primary_download(data: dict[str, Any]) -> str | None:
    """Use the included primary file first, following its relationship only when needed."""
    parent = data.get("data") or {}
    relation = (parent.get("relationships") or {}).get("primary_file") or {}
    # An explicit null means no primary file. A link-only relationship omits data.
    if "data" in relation and relation["data"] is None:
        return None
    primary_id = (relation.get("data") or {}).get("id")
    candidates = [
        record
        for record in data.get("included") or []
        if isinstance(record, dict)
        and record.get("type") == "files"
        and record.get("id")
        and (not primary_id or record["id"] == primary_id)
    ]
    if len(candidates) == 1:
        links = candidates[0].get("links") or {}
        url = links.get("download") or (links.get("meta") or {}).get("download")
        if url:
            return str(url)
    related = (relation.get("links") or {}).get("related")
    href = related.get("href") if isinstance(related, dict) else related
    if not href:
        return None
    try:
        response = fetch_json_checked(method="GET", url=href, headers={"Accept": "application/json"}, timeout=20)
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None
        raise
    file_record = response.get("data") or {}
    if primary_id and file_record and file_record.get("id") != primary_id:
        raise ValueError("OSF primary file changed during lookup")
    links = file_record.get("links") or {}
    url = links.get("download") or (links.get("meta") or {}).get("download")
    return str(url) if url else None


def get_preprint_for_ingest(osf_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve metadata and the primary PDF from one parent response."""
    try:
        data = fetch_json_checked(
            method="GET",
            url=f"{BASE_URL}{osf_id}",
            params={"include": "primary_file"},
            headers={"Accept": "application/json"},
            timeout=20,
        )
        if not data.get("data"):
            return None, None
        item = _normalize_item(data["data"])
        item["pdf_url"] = _primary_download(data)
        return item, None
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None, None
        return None, f"OSF HTTP error: {exc.status_code}"
    except TimeoutError:
        return None, "OSF primary file request timed out."
    except _PRIMARY_FILE_ERRORS:
        return None, "OSF primary file request failed."


def get_primary_file_download_url(osf_id: str) -> tuple[str | None, str | None]:
    """Resolve a standalone download without requiring normalized preprint metadata."""
    try:
        data = fetch_json(
            method="GET",
            url=f"{BASE_URL}{osf_id}",
            params={"include": "primary_file"},
            headers={"Accept": "application/json"},
            timeout=20,
        )
        return _primary_download(data), None
    except TimeoutError:
        return None, "OSF primary file request timed out."
    except _PRIMARY_FILE_ERRORS:
        return None, "OSF primary file request failed."


def raw_preprints(params: dict[str, Any]) -> tuple[bytes | None, str | None, str | None]:
    """Raw passthrough for OSF preprints list endpoint.

    Accepts a dict of query parameters (e.g., q, filter[provider], page[size], page[number], filter[date_created][gte]).
    Returns (content, media_type, error).
    """
    try:
        r = fetch(method="GET", url=BASE_URL, params=params, headers={"Accept": "application/json"}, timeout=25)
        if r.status_code >= 400:
            return None, None, f"OSF HTTP error: {r.status_code}"
        ct = r.headers.get("content-type") or "application/json"
        return r.content, ct.split(";")[0], None
    except TimeoutError:
        return None, None, "OSF raw preprints request timed out."
    except Exception:
        return None, None, "OSF raw preprints request failed."


def raw_by_id(osf_id: str) -> tuple[bytes | None, str | None, str | None]:
    """Raw passthrough for a single OSF preprint by id."""
    try:
        r = fetch(method="GET", url=f"{BASE_URL}{osf_id}", headers={"Accept": "application/json"}, timeout=25)
        if r.status_code == 404:
            return None, "application/json", None
        if r.status_code >= 400:
            return None, None, f"OSF HTTP error: {r.status_code}"
        ct = r.headers.get("content-type") or "application/json"
        return r.content, ct.split(";")[0], None
    except TimeoutError:
        return None, None, "OSF raw preprint request timed out."
    except Exception:
        return None, None, "OSF raw preprint request failed."
