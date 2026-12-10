"""Zenodo API adapter (Records + OAI-PMH passthrough).

Search published records via https://zenodo.org/api/records and normalize to
GenericPaper-like objects. Also provides by-id and by-doi helpers and an
OAI-PMH raw passthrough for XML.
"""
from __future__ import annotations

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

RECORDS_URL = "https://zenodo.org/api/records"
OAI_BASE = "https://zenodo.org/oai2d"

_ZENODO_PARSE_EXCEPTIONS = (AttributeError, KeyError, TypeError, ValueError)
_ZENODO_REQUEST_EXCEPTIONS = (
    ConnectionError,
    DownloadError,
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    OSError,
    RetryExhaustedError,
    RuntimeError,
    StreamingProtocolError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _join_authors(meta: dict[str, Any]) -> str | None:
    try:
        creators = meta.get("creators") or []
        names = []
        for c in creators:
            nm = (c or {}).get("name") or ""
            if nm:
                names.append(nm)
        return ", ".join(names) if names else None
    except _ZENODO_PARSE_EXCEPTIONS:
        return None


def _pick_pdf_url(rec: dict[str, Any]) -> str | None:
    try:
        files = rec.get("files") or []
        # New API variants may nest under rec["files"][i]["links"]["self"]
        for f in files:
            key = (f or {}).get("key") or (f or {}).get("filename") or ""
            mimetype = (f or {}).get("mimetype") or (f or {}).get("type") or ""
            links = (f or {}).get("links") or {}
            href = links.get("self") or links.get("download")
            if (key and key.lower().endswith(".pdf")) or (mimetype and "pdf" in mimetype.lower()):
                return href or None
        return None
    except _ZENODO_PARSE_EXCEPTIONS:
        return None


def _record_dois(record: dict[str, Any]) -> list[str]:
    """Collect version and concept identifiers from the supported Zenodo envelopes."""
    meta = record.get("metadata") or {}
    values = [meta.get("doi"), record.get("doi")]
    for node in (record, record.get("parent")):
        pids = node.get("pids") if isinstance(node, dict) else None
        pid = pids.get("doi") if isinstance(pids, dict) else None
        if isinstance(pid, dict):
            values.append(pid.get("identifier"))
    values.extend((record.get("conceptdoi"), meta.get("conceptdoi")))
    return [value for value in values if isinstance(value, str) and value.strip()]


def _normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata") or {}
    doi = next(iter(_record_dois(rec)), None)
    title = meta.get("title") or rec.get("title") or ""
    url = (rec.get("links") or {}).get("html") or (f"https://doi.org/{doi}" if doi else None)
    pdf_url = _pick_pdf_url(rec)
    return {
        "id": str(rec.get("id") or rec.get("record_id") or ""),
        "title": title,
        "authors": _join_authors(meta),
        "journal": meta.get("journal_title") or None,
        "pub_date": meta.get("publication_date") or None,
        "abstract": meta.get("description") or None,
        "doi": doi,
        "url": url,
        "pdf_url": pdf_url,
        "provider": "zenodo",
    }


def _unpack_hits(data: Any) -> tuple[list[dict[str, Any]], int]:
    """Read an Elasticsearch hits envelope or the older list of records."""
    hits = data.get("hits") if isinstance(data, dict) else data
    total = None
    if isinstance(hits, dict):
        if "total" in hits:
            total = hits["total"]
            if isinstance(total, dict):
                total = total.get("value")
            if type(total) is not int or total < 0:
                raise ValueError("Invalid Zenodo hit count")
        hits = hits.get("hits")
    if not isinstance(hits, list) or any(not isinstance(hit, dict) for hit in hits):
        raise ValueError("Invalid Zenodo hits")
    return hits, len(hits) if total is None else total


def search_records(
    q: str | None,
    page: int,
    size: int,
    type_: str | None = None,
    subtype: str | None = None,
    communities: str | None = None,
) -> tuple[list[dict[str, Any]] | None, int, str | None]:
    try:
        params: dict[str, Any] = {
            "page": max(1, page),
            "size": max(1, min(size, 100)),
        }
        if q:
            params["q"] = q
        if type_:
            params["type"] = type_
        if subtype:
            params["subtype"] = subtype
        if communities:
            params["communities"] = communities
        data = fetch_json_checked(method="GET", url=RECORDS_URL, params=params, timeout=20)
        hits, total = _unpack_hits(data)
        return [_normalize_record(hit) for hit in hits], total, None
    except ThirdPartyHTTPStatusError as exc:
        return None, 0, f"Zenodo HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, 0, "Zenodo request timed out."
    except _ZENODO_REQUEST_EXCEPTIONS:
        return None, 0, "Zenodo request failed."


def get_record_by_id(record_id: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = fetch_json_checked(method="GET", url=f"{RECORDS_URL}/{record_id}", timeout=20)
        return _normalize_record(data), None
    except ThirdPartyHTTPStatusError as exc:
        if exc.status_code == 404:
            return None, None
        return None, f"Zenodo HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, "Zenodo record request timed out."
    except _ZENODO_REQUEST_EXCEPTIONS:
        return None, "Zenodo record request failed."


def get_record_by_doi(doi: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        target = normalize_doi(doi)
        if not target:
            return None, None
        data = fetch_json_checked(method="GET", url=RECORDS_URL, params={"q": target, "size": 25}, timeout=20)
        items, _ = _unpack_hits(data)
        for record in items:
            if any(normalize_doi(value) == target for value in _record_dois(record)):
                return _normalize_record(record), None
        return None, None
    except ThirdPartyHTTPStatusError as exc:
        return None, f"Zenodo HTTP Error: {exc.status_code}"
    except TimeoutError:
        return None, "Zenodo DOI request timed out."
    except _ZENODO_REQUEST_EXCEPTIONS:
        return None, "Zenodo DOI request failed."


def oai_raw(params: dict[str, Any]) -> tuple[bytes | None, str | None, str | None]:
    try:
        r = fetch(method="GET", url=OAI_BASE, params=params, headers={"Accept": "application/xml"}, timeout=20)
        if r.status_code >= 400:
            return None, None, f"Zenodo OAI-PMH HTTP error: {r.status_code}"
        ct = r.headers.get("content-type") or "application/xml"
        return r.content, ct.split(";")[0], None
    except TimeoutError:
        return None, None, "Zenodo OAI-PMH request timed out."
    except _ZENODO_REQUEST_EXCEPTIONS:
        return None, None, "Zenodo OAI-PMH request failed."


def get_record_raw(record_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Return the raw Zenodo record JSON for advanced inspection (e.g., files)."""
    try:
        data = fetch_json(method="GET", url=f"{RECORDS_URL}/{record_id}", timeout=20)
        return data or {}, None
    except TimeoutError:
        return None, "Zenodo raw record request timed out."
    except _ZENODO_REQUEST_EXCEPTIONS:
        return None, "Zenodo raw record request failed."


def extract_pdf_from_raw(rec: dict[str, Any]) -> str | None:
    """Find a PDF download link from raw record JSON if present."""
    try:
        files = rec.get("files") or []
        for f in files:
            links = (f or {}).get("links") or {}
            href = links.get("self") or links.get("download")
            mimetype = (f or {}).get("mimetype") or (f or {}).get("type") or ""
            key = (f or {}).get("key") or (f or {}).get("filename") or ""
            if ((key and key.lower().endswith('.pdf')) or (mimetype and 'pdf' in mimetype.lower())) and href:
                return href
        return None
    except _ZENODO_PARSE_EXCEPTIONS:
        return None
