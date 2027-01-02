"""Crossref client for DOI lookups and venue-constrained searches.

No API key required. Implements basic search and DOI lookup with retries and
standardized return signatures expected by the API layer.
"""
from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.http_client import RetryPolicy
from tldw_Server_API.app.core.Third_Party._http_helpers import ProviderHTTPError, fetch_json_checked

BASE_URL = "https://api.crossref.org"


def _join_authors(authors: Any) -> str | None:
    try:
        names = []
        for a in authors or []:
            given = (a or {}).get("given")
            family = (a or {}).get("family")
            if family and given:
                names.append(f"{given} {family}")
            elif family:
                names.append(family)
            elif given:
                names.append(given)
        return ", ".join(names) if names else None
    except Exception:
        return None


def _first(lst: Any) -> str | None:
    if isinstance(lst, list) and lst:
        return str(lst[0])
    return None


def _date_from_message(msg: dict[str, Any]) -> str | None:
    for key in ("published-online", "published-print", "issued"):
        date_obj = msg.get(key)
        if not isinstance(date_obj, dict):
            continue
        parts = date_obj.get("date-parts")
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            int_parts: list[int] = []
            for part in parts[0][:3]:
                if isinstance(part, int) and not isinstance(part, bool):
                    int_parts.append(part)
                else:
                    break
            # YYYY[-MM[-DD]]
            if len(int_parts) >= 3:
                return f"{int_parts[0]:04d}-{int_parts[1]:02d}-{int_parts[2]:02d}"
            if len(int_parts) == 2:
                return f"{int_parts[0]:04d}-{int_parts[1]:02d}"
            if len(int_parts) == 1:
                return f"{int_parts[0]:04d}"
    return None


def _pdf_link(msg: dict[str, Any]) -> str | None:
    for lk in (msg.get("link") or []):
        if (lk.get("content-type") or "").lower() == "application/pdf" and lk.get("URL"):
            return lk.get("URL")
    return None


def _normalize_item(msg: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": msg.get("DOI"),
        "title": _first(msg.get("title")) or "",
        "authors": _join_authors(msg.get("author")),
        "journal": _first(msg.get("container-title")),
        "pub_date": _date_from_message(msg),
        "abstract": None,  # Crossref sometimes includes JATS abstracts; skip for now
        "doi": msg.get("DOI"),
        "url": msg.get("URL"),
        "pdf_url": _pdf_link(msg),
        "provider": "crossref",
    }


def search_crossref(
    q: str | None,
    offset: int,
    limit: int,
    filter_venue: str | None = None,
    from_year: int | None = None,
    to_year: int | None = None,
) -> tuple[list[dict] | None, int, str | None]:
    try:
        url = f"{BASE_URL}/works"
        params: dict[str, Any] = {
            "rows": limit,
            "offset": offset,
        }
        if q:
            params["query"] = q
        # Use filter for dates; use query.container-title for venue
        filters = []
        if from_year:
            filters.append(f"from-pub-date:{from_year}-01-01")
        if to_year:
            filters.append(f"to-pub-date:{to_year}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        if filter_venue:
            params["query.container-title"] = filter_venue

        data = fetch_json_checked(method="GET", url=url, params=params, timeout=20)
        message = data.get("message") or {}
        items_raw = message.get("items") or []
        total = int(message.get("total-results") or 0)
        items = [_normalize_item(it) for it in items_raw]
        return items, total, None
    except ThirdPartyHTTPStatusError as exc:
        return None, 0, f"Crossref HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, 0, "Crossref request timed out."
    except Exception:
        return None, 0, "Crossref request failed."


def get_crossref_by_doi(doi: str, *, retry: RetryPolicy | None = None) -> tuple[dict | None, str | None]:
    try:
        doi_clean = doi.strip()
        url = f"{BASE_URL}/works/{doi_clean}"
        data = fetch_json_checked(method="GET", url=url, timeout=20, require_json_ct=False, retry=retry) or {}
        msg = (data.get("message") or {})
        return _normalize_item(msg), None
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None, None
        return None, ProviderHTTPError("Crossref", exc)
    except TimeoutError:
        return None, "Crossref request timed out."
    except Exception:
        return None, "Crossref request failed."
