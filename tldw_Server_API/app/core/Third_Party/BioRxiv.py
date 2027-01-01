# BioRxiv.py
# Description: Functions to search BioRxiv/MedRxiv APIs with retries, timeouts, and
#              a normalized response shape used by paper-search endpoints.

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote as urlquote

from tldw_Server_API.app.core.exceptions import (
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    RetryExhaustedError,
)
from tldw_Server_API.app.core.http_client import fetch, fetch_json

BIO_RXIV_API_BASE = "https://api.biorxiv.org"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_BIORXIV_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    EgressPolicyError,
    FileNotFoundError,
    ImportError,
    IndexError,
    JSONDecodeError,
    KeyError,
    LookupError,
    NetworkError,
    OSError,
    PermissionError,
    RetryExhaustedError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _validate_date(d: str | None) -> str | None:
    if d and _DATE_RE.match(d):
        return d
    return None


def _default_date_range() -> tuple[str, str]:
    # Default to last 30 days if user did not specify
    end = datetime.utcnow().date()
    start = end - timedelta(days=30)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

def _get_json(url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> dict[str, Any]:
    return fetch_json(method="GET", url=url, params=params, headers={"Accept": "application/json"}, timeout=timeout)


def _media_type_for_format(fmt: str) -> str:
    f = (fmt or "json").lower()
    if f == "json":
        return "application/json"
    if f in ("xml", "oai"):
        return "application/xml"
    if f == "html":
        return "text/html"
    if f == "csv":
        return "text/csv"
    return "application/octet-stream"


def _request_failure_message(operation: str, exc: BaseException) -> str:
    outcome = "timed out" if isinstance(exc, TimeoutError) else "failed"
    return f"{operation} request {outcome}."


def _raw_get(path: str, fmt: str | None = None, params: dict[str, Any] | None = None) -> tuple[bytes | None, str | None, str | None]:
    """Low-level fetch for passthrough endpoints. Returns (content, media_type, error)."""
    try:
        url = f"{BIO_RXIV_API_BASE}{path}{('/' + fmt) if fmt else ''}"
        r = fetch(method="GET", url=url, params=params, headers={"Accept": _media_type_for_format(fmt or 'json')}, timeout=20)
        if r.status_code >= 400:
            return None, None, f"BioRxiv HTTP error: {r.status_code}"
        media_type = _media_type_for_format(fmt or "json")
        return r.content, media_type, None
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, None, _request_failure_message("BioRxiv raw", e)


def _normalize_item(raw: dict[str, Any]) -> dict[str, Any]:
    # Expected fields from BioRxiv API (best-effort):
    # doi, title, authors, category, date, abstract, server, version
    doi = raw.get("doi") or ""
    server = (raw.get("server") or "biorxiv").lower()
    version = raw.get("version")
    # Build canonical content and PDF URLs when possible
    base_host = "biorxiv.org" if server == "biorxiv" else "medrxiv.org"
    content_url = None
    pdf_url = None
    if doi:
        # BioRxiv uses content/{doi}v{version}
        try:
            v_suffix = f"v{int(version)}" if str(version).isdigit() else ""
        except (TypeError, ValueError):
            v_suffix = ""
        content_url = f"https://www.{base_host}/content/{doi}{v_suffix}" if v_suffix else f"https://www.{base_host}/content/{doi}"
        pdf_url = f"{content_url}.full.pdf" if content_url else None

    return {
        "doi": doi,
        "title": raw.get("title") or "N/A",
        "authors": raw.get("authors") or "",
        "category": raw.get("category"),
        "date": raw.get("date"),
        "abstract": raw.get("abstract"),
        "server": server,
        "version": version if isinstance(version, int) or (isinstance(version, str) and version.isdigit()) else None,
        "url": content_url,
        "pdf_url": pdf_url,
    }


def _normalize_published_item(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize /pubs record to a consistent shape for the API layer."""
    return {
        "biorxiv_doi": raw.get("biorxiv_doi") or raw.get("preprint_doi") or "",
        "published_doi": raw.get("published_doi"),
        "published_journal": raw.get("published_journal"),
        "preprint_platform": raw.get("preprint_platform"),
        "preprint_title": raw.get("preprint_title"),
        "preprint_authors": raw.get("preprint_authors"),
        "preprint_category": raw.get("preprint_category"),
        "preprint_date": raw.get("preprint_date"),
        "published_date": raw.get("published_date"),
        "preprint_abstract": raw.get("preprint_abstract"),
        "preprint_author_corresponding": raw.get("preprint_author_corresponding"),
        "preprint_author_corresponding_institution": raw.get("preprint_author_corresponding_institution"),
    }


def _interval(from_date: str | None, to_date: str | None, days: int | None, count: int | None) -> str:
    if days and days > 0:
        return f"{days}d"
    if count and count > 0:
        return str(count)
    start, end = _validate_date(from_date), _validate_date(to_date)
    if not (start and end):
        start, end = _default_date_range()
    return f"{start}/{end}"


def _server_name(server: str) -> str:
    return "medrxiv" if (server or "").strip().lower() == "medrxiv" else "biorxiv"


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number >= 0 else None


def _message_total(data: dict[str, Any], cursor: int, batch_count: int, previous: int | None) -> int | None:
    """Prefer explicit interval totals, including zero, over ambiguous batch counts."""
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return previous
    total = _nonnegative_int(messages[0].get("total"))
    if total is not None:
        return total
    if previous is not None:
        return previous
    # Some legacy responses supplied only an overall count. A count equal to
    # this batch's length could just be its size, especially on a distant page.
    count = _nonnegative_int(messages[0].get("count"))
    if count is not None and count != batch_count and (not batch_count or count >= cursor + batch_count):
        return count
    return None


def _listing(
    path: str,
    normalize: Callable[[dict[str, Any]], dict[str, Any]],
    offset: int,
    limit: int,
    *,
    batch_size: int = 100,
    params: dict[str, str] | None = None,
    matches: Callable[[dict[str, Any]], bool] | None = None,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]], int | None, None]:
    """Slice matches in source order within five requests (at most 500 raw records).

    With lookahead, include one extra observed row when the total is unknown so
    the HTTP caller can set has_more without guessing. Other callers get at most limit.
    """
    cursor = 0 if matches is not None else offset
    skip = offset if matches is not None else 0
    collected: list[dict[str, Any]] = []
    total = None
    scanned = 0
    for _ in range(5):
        data = _get_json(f"{BIO_RXIV_API_BASE}/{path}/{cursor}", params=params, timeout=15)
        time.sleep(0.2)
        raw = data.get("collection")
        if not isinstance(raw, list):
            total = _message_total(data, cursor, 0, total)
            break
        total = _message_total(data, cursor, len(raw), total)
        batch = raw[: 500 - scanned]
        normalized = (normalize(item) for item in batch)
        collected.extend(item for item in normalized if matches is None or matches(item))
        cursor += len(batch)
        scanned += len(batch)
        # Details currently serves 30 per call; older envelopes served 100.
        batch_size = max(batch_size, len(raw))
        if total is not None:
            exhausted = cursor >= total
        else:
            exhausted = len(batch) == len(raw) and len(raw) < batch_size
        if exhausted:
            if matches is not None:
                total = len(collected)
            elif total is None and (offset == 0 or scanned):
                # A blank first response at a distant offset proves only an upper bound.
                total = cursor
            return collected[skip : skip + limit], total, None
        needed = skip + limit + int(lookahead and (matches is not None or total is None))
        if len(collected) >= needed or not batch or scanned >= 500:
            break
    if matches is not None:
        total = None
    end = skip + limit + int(lookahead and total is None)
    return collected[skip:end], total, None


def search_biorxiv(
    query: str | None,
    server: str = "biorxiv",
    from_date: str | None = None,
    to_date: str | None = None,
    category: str | None = None,
    offset: int = 0,
    limit: int = 10,
    recent_days: int | None = None,
    recent_count: int | None = None,
    *,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    """Search /details with optional local keyword and category matching."""
    try:
        interval = _interval(from_date, to_date, recent_days, recent_count)
        cat = (category or "").strip().replace(" ", "_")
        term = (query or "").strip().lower()

        def matches(item: dict[str, Any]) -> bool:
            return (not cat or (item.get("category") or "").lower().replace(" ", "_") == cat.lower()) and (
                not term or any(term in (item.get(key) or "").lower() for key in ("title", "abstract", "authors"))
            )

        return _listing(
            f"details/{_server_name(server)}/{interval}",
            _normalize_item,
            offset,
            limit,
            batch_size=30,
            params={"category": cat} if cat else None,
            matches=matches if cat or term else None,
            lookahead=lookahead,
        )
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, 0, _request_failure_message("BioRxiv", e)


def get_biorxiv_by_doi(
    doi: str,
    server: str = "biorxiv",
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch a single manuscript by DOI via /details/{server}/{DOI}/na.

    Returns (item_dict, error_message). item_dict is normalized to BioRxivPaper shape.
    """
    try:
        if not doi or not doi.strip():
            return None, "DOI cannot be empty"
        server_norm = server.lower().strip() if server else "biorxiv"
        if server_norm not in {"biorxiv", "medrxiv"}:
            server_norm = "biorxiv"
        doi_enc = urlquote(doi.strip(), safe="/")  # keep slashes within DOI
        url = f"{BIO_RXIV_API_BASE}/details/{server_norm}/{doi_enc}/na"
        data = _get_json(url, timeout=15)
        coll = data.get("collection") or []
        if not coll:
            return None, None
        # Take the first item
        item = _normalize_item(coll[0])
        return item, None
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, _request_failure_message("BioRxiv DOI", e)



# End of BioRxiv.py

def search_biorxiv_pubs(
    server: str = "biorxiv",
    from_date: str | None = None,
    to_date: str | None = None,
    offset: int = 0,
    limit: int = 10,
    recent_days: int | None = None,
    recent_count: int | None = None,
    q: str | None = None,
    *,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    """Search published article metadata for bioRxiv or medRxiv."""
    try:
        interval = _interval(from_date, to_date, recent_days, recent_count)
        term = (q or "").strip().lower()

        def matches(item: dict[str, Any]) -> bool:
            return any(
                term in (item.get(key) or "").lower()
                for key in ("preprint_title", "preprint_abstract", "preprint_authors")
            )

        return _listing(
            f"pubs/{_server_name(server)}/{interval}",
            _normalize_published_item,
            offset,
            limit,
            matches=matches if term else None,
            lookahead=lookahead,
        )
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, 0, _request_failure_message("BioRxiv published metadata", e)


def get_biorxiv_published_by_doi(
    doi: str,
    server: str = "biorxiv",
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch published metadata by DOI via /pubs/{server}/{DOI}/na."""
    try:
        if not doi or not doi.strip():
            return None, "DOI cannot be empty"
        server_norm = server.lower().strip() if server else "biorxiv"
        if server_norm not in {"biorxiv", "medrxiv"}:
            server_norm = "biorxiv"
        doi_enc = urlquote(doi.strip(), safe="/")
        url = f"{BIO_RXIV_API_BASE}/pubs/{server_norm}/{doi_enc}/na"
        data = _get_json(url, timeout=15)
        coll = data.get("collection") or []
        if not coll:
            return None, None
        return _normalize_published_item(coll[0]), None
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, _request_failure_message("BioRxiv published DOI", e)


# ---------------- Additional Reports Endpoints ----------------

def search_biorxiv_publisher(
    publisher_prefix: str,
    from_date: str | None = None,
    to_date: str | None = None,
    offset: int = 0,
    limit: int = 10,
    recent_days: int | None = None,
    recent_count: int | None = None,
    *,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    """List published articles for a bioRxiv publisher prefix."""
    try:
        if not publisher_prefix or not publisher_prefix.strip():
            return None, 0, "publisher_prefix is required"
        interval = _interval(from_date, to_date, recent_days, recent_count)
        return _listing(
            f"publisher/{publisher_prefix}/{interval}",
            _normalize_published_item,
            offset,
            limit,
            lookahead=lookahead,
        )
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, 0, _request_failure_message("BioRxiv publisher", e)


def search_biorxiv_pub(
    from_date: str | None = None,
    to_date: str | None = None,
    offset: int = 0,
    limit: int = 10,
    recent_days: int | None = None,
    recent_count: int | None = None,
    *,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    """List published article details for bioRxiv."""
    try:
        interval = _interval(from_date, to_date, recent_days, recent_count)
        return _listing(f"pub/{interval}", _normalize_published_item, offset, limit, lookahead=lookahead)
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, 0, _request_failure_message("BioRxiv published article", e)


def _normalize_funder_item(raw: dict[str, Any]) -> dict[str, Any]:
    base = _normalize_item(raw)
    # Attach funder info best-effort
    base["funder"] = raw.get("funder")
    return base


def search_biorxiv_funder(
    server: str,
    ror_id: str,
    from_date: str | None = None,
    to_date: str | None = None,
    offset: int = 0,
    limit: int = 10,
    recent_days: int | None = None,
    recent_count: int | None = None,
    category: str | None = None,
    *,
    lookahead: bool = False,
) -> tuple[list[dict[str, Any]] | None, int | None, str | None]:
    """List papers for a funder, with an optional upstream category filter."""
    try:
        if not ror_id or not ror_id.strip():
            return None, 0, "ror_id is required"
        interval = _interval(from_date, to_date, recent_days, recent_count)
        cat = (category or "").strip().replace(" ", "_")
        return _listing(
            f"funder/{_server_name(server)}/{interval}/{ror_id}",
            _normalize_funder_item,
            offset,
            limit,
            params={"category": cat} if cat else None,
            lookahead=lookahead,
        )
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, 0, _request_failure_message("BioRxiv funder", e)


def get_biorxiv_summary(interval: str = "m") -> tuple[list[dict[str, Any]] | None, str | None]:
    """Content summary statistics via /sum/{interval}. interval: 'm' or 'y'."""
    try:
        iv = interval.lower().strip()
        if iv not in {"m", "y"}:
            iv = "m"
        url = f"{BIO_RXIV_API_BASE}/sum/{iv}"
        data = _get_json(url, timeout=15) or {}
        # Response contains keys like 'month', 'new_papers', etc. Usually wrapped inside 'summary' or direct list.
        # Standardize to list under 'items'
        if isinstance(data, dict) and "summary" in data:
            items = data.get("summary") or []
        else:
            items = data if isinstance(data, list) else []
        return items, None
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, _request_failure_message("BioRxiv summary", e)


def get_biorxiv_usage(interval: str = "m") -> tuple[list[dict[str, Any]] | None, str | None]:
    """Usage statistics via /usage/{interval}. interval: 'm' or 'y'."""
    try:
        iv = interval.lower().strip()
        if iv not in {"m", "y"}:
            iv = "m"
        url = f"{BIO_RXIV_API_BASE}/usage/{iv}"
        data = _get_json(url, timeout=15) or {}
        if isinstance(data, dict) and "usage" in data:
            items = data.get("usage") or []
        else:
            items = data if isinstance(data, list) else []
        return items, None
    except _BIORXIV_NONCRITICAL_EXCEPTIONS as e:
        return None, _request_failure_message("BioRxiv usage", e)


# ---------------- Raw passthrough helpers ----------------

def raw_details(
    server: str,
    from_date: str | None,
    to_date: str | None,
    recent_days: int | None,
    recent_count: int | None,
    doi: str | None,
    cursor: int = 0,
    category: str | None = None,
    fmt: str | None = None,
) -> tuple[bytes | None, str | None, str | None]:
    server_norm = (server or "biorxiv").lower()
    if doi and doi.strip():
        doi_enc = urlquote(doi.strip(), safe="/")
        path = f"/details/{server_norm}/{doi_enc}/na"
        return _raw_get(path, fmt)
    f = _validate_date(from_date)
    t = _validate_date(to_date)
    if not (f and t):
        f, t = _default_date_range()
    if recent_days and recent_days > 0:
        interval = f"{recent_days}d"
    elif recent_count and recent_count > 0:
        interval = str(recent_count)
    else:
        interval = f"{f}/{t}"
    path = f"/details/{server_norm}/{interval}/{cursor}"
    params = None
    if category and category.strip():
        params = {"category": category.strip().replace(" ", "_")}
    return _raw_get(path, fmt, params)


def raw_pubs(
    server: str,
    from_date: str | None,
    to_date: str | None,
    recent_days: int | None,
    recent_count: int | None,
    doi: str | None,
    cursor: int = 0,
    fmt: str | None = None,
) -> tuple[bytes | None, str | None, str | None]:
    server_norm = (server or "biorxiv").lower()
    if doi and doi.strip():
        doi_enc = urlquote(doi.strip(), safe="/")
        path = f"/pubs/{server_norm}/{doi_enc}/na"
        return _raw_get(path, fmt)
    f = _validate_date(from_date)
    t = _validate_date(to_date)
    if not (f and t) and not (recent_days or recent_count):
        f, t = _default_date_range()
    if recent_days and recent_days > 0:
        interval = f"{recent_days}d"
    elif recent_count and recent_count > 0:
        interval = str(recent_count)
    else:
        interval = f"{f}/{t}"
    path = f"/pubs/{server_norm}/{interval}/{cursor}"
    return _raw_get(path, fmt)


def raw_pub(
    from_date: str | None,
    to_date: str | None,
    recent_days: int | None,
    recent_count: int | None,
    cursor: int = 0,
    fmt: str | None = None,
) -> tuple[bytes | None, str | None, str | None]:
    f = _validate_date(from_date)
    t = _validate_date(to_date)
    if not (f and t) and not (recent_days or recent_count):
        f, t = _default_date_range()
    if recent_days and recent_days > 0:
        interval = f"{recent_days}d"
    elif recent_count and recent_count > 0:
        interval = str(recent_count)
    else:
        interval = f"{f}/{t}"
    path = f"/pub/{interval}/{cursor}"
    return _raw_get(path, fmt)


def raw_funder(
    server: str,
    ror_id: str,
    from_date: str | None,
    to_date: str | None,
    recent_days: int | None,
    recent_count: int | None,
    cursor: int = 0,
    category: str | None = None,
    fmt: str | None = None,
) -> tuple[bytes | None, str | None, str | None]:
    server_norm = (server or "biorxiv").lower()
    f = _validate_date(from_date)
    t = _validate_date(to_date)
    if not (f and t) and not (recent_days or recent_count):
        f, t = _default_date_range()
    if recent_days and recent_days > 0:
        interval = f"{recent_days}d"
    elif recent_count and recent_count > 0:
        interval = str(recent_count)
    else:
        interval = f"{f}/{t}"
    path = f"/funder/{server_norm}/{interval}/{ror_id}/{cursor}"
    params = None
    if category and category.strip():
        params = {"category": category.strip().replace(" ", "_")}
    return _raw_get(path, fmt, params)


def raw_sum(interval: str = "m", fmt: str | None = None) -> tuple[bytes | None, str | None, str | None]:
    iv = (interval or "m").lower()
    path = f"/sum/{iv}"
    return _raw_get(path, fmt)


def raw_usage(interval: str = "m", fmt: str | None = None) -> tuple[bytes | None, str | None, str | None]:
    iv = (interval or "m").lower()
    path = f"/usage/{iv}"
    return _raw_get(path, fmt)
