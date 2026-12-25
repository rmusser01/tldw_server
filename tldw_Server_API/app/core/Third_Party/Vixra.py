"""viXra search and paper metadata lookup with bounded PDF verification."""
from __future__ import annotations

import contextlib
import re
from typing import Any
from urllib.parse import SplitResult, unquote, urljoin, urlsplit
from urllib.parse import quote as urlquote

import httpx
from bs4 import BeautifulSoup

from tldw_Server_API.app.core.exceptions import (
    EgressPolicyError,
    NetworkError,
    RetryExhaustedError,
    ThirdPartyHTTPStatusError,
)
from tldw_Server_API.app.core.http_client import DEFAULT_MAX_REDIRECTS, fetch, stream_response

ABS_URL = "https://vixra.org/abs/{vid}"
PDF_BASE = "https://vixra.org/pdf/{suffix}"
_VIXRA_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    re.error,
)

_PDF_SIGNATURE = b"%PDF-"
_VIXRA_HOSTS = {"vixra.org", "www.vixra.org"}


def _matches_pdf_id(parsed: SplitResult, vid: str) -> bool | None:
    """Return None for URLs that do not name a viXra paper."""
    path = unquote(parsed.path).lower()
    if (parsed.hostname or "").rstrip(".") not in _VIXRA_HOSTS or not path.startswith("/pdf/"):
        return None
    paper = re.fullmatch(r"(\d{4}\.\d{4,5})(?:v(\d+))?\.pdf", path.rsplit("/", 1)[-1])
    if paper is None:
        return None
    own_id, _, version = vid.lower().partition("v")
    return paper[1] == own_id and (not version or version == paper[2])


def _try_pdf(url: str, vid: str) -> str | None:
    """Check the file signature and close the response even if Range is ignored."""
    current = url
    headers = {"Range": f"bytes=0-{len(_PDF_SIGNATURE) - 1}", "Accept-Encoding": "identity"}
    for _ in range(DEFAULT_MAX_REDIRECTS + 1):
        with stream_response(method="GET", url=current, headers=headers, timeout=15) as response:
            if response.is_redirect and response.headers.get("location"):
                current = urljoin(current, response.headers["location"])
                if _matches_pdf_id(urlsplit(current), vid) is False:
                    return None
                continue
            if response.status_code in (404, 410, 416):
                return None
            if response.status_code not in (200, 206):
                raise ThirdPartyHTTPStatusError(response.status_code)
            prefix = bytearray()
            for chunk in response.iter_raw():
                prefix.extend(memoryview(chunk)[:len(_PDF_SIGNATURE) - len(prefix)])
                if len(prefix) == len(_PDF_SIGNATURE):
                    return url if prefix == _PDF_SIGNATURE else None
            return None
    raise NetworkError("viXra PDF redirect limit exceeded")


def _declared_pdfs(page: BeautifulSoup, abs_url: str, vid: str) -> list[str]:
    """Select the citation metadata, the requested paper's link, and its download button."""
    meta = page.find("meta", attrs={"name": re.compile("^citation_pdf_url$", re.I)})
    selected: dict[str, str] = {}
    for tag in page.find_all(["meta", "a"]):
        if tag.name == "meta" and tag is not meta:
            continue
        href = tag.get("content" if tag is meta else "href")
        if not isinstance(href, str) or not href.strip():
            continue
        url = urljoin(abs_url, href.strip())
        parsed = urlsplit(url)
        path = parsed.path.lower()
        if (parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in _VIXRA_HOSTS
                or not path.startswith("/pdf/") or not path.endswith(".pdf")):
            continue
        matches = _matches_pdf_id(parsed, vid)
        if matches is False:
            continue
        if tag is meta:
            selected["meta"] = url
        elif matches:
            selected.setdefault("own", url)
        elif tag.has_attr("download") or re.fullmatch(
            r"download(?:\s+(?:pdf|paper|article|full\s+text))?", tag.get_text(" ", strip=True), re.I
        ):
            selected.setdefault("download", url)
    return [selected[kind] for kind in ("meta", "own", "download") if kind in selected]


def get_vixra_by_id(vid: str) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve metadata once and publish only a PDF with a verified signature."""
    try:
        vid = (vid or "").strip()
        if not vid:
            return None, "Invalid viXra ID"
        abs_url = ABS_URL.format(vid=vid)
        with contextlib.closing(fetch(method="GET", url=abs_url, timeout=20)) as response:
            if response.status_code == 200:
                html = response.text
            elif response.status_code in (404, 410):
                html = ""
            else:
                raise ThirdPartyHTTPStatusError(response.status_code)

        page = BeautifulSoup(html, "html.parser")
        title, authors, pub_date = _parse_abs_details(page)
        declared = _declared_pdfs(page, abs_url, vid)
        candidates = [*declared, PDF_BASE.format(suffix=f"{vid}.pdf")]
        candidates.extend(PDF_BASE.format(suffix=f"{vid}v{n}.pdf") for n in range(1, 6))
        pdf_url = None
        for candidate in dict.fromkeys(candidates):
            pdf_url = _try_pdf(candidate, vid)
            if pdf_url:
                break
        if not any((title, authors, pub_date, declared, pdf_url)):
            return None, None
        return {
            "id": vid,
            "title": title or f"viXra:{vid}",
            "authors": authors,
            "journal": None,
            "pub_date": pub_date,
            "abstract": None,
            "doi": None,
            "url": abs_url,
            "pdf_url": pdf_url,
            "provider": "vixra",
        }, None
    except (TimeoutError, httpx.TimeoutException):
        return None, "viXra request timed out."
    except ThirdPartyHTTPStatusError as exc:
        return None, f"viXra HTTP error: {exc.status_code}"
    except NetworkError as exc:
        if exc.classification == "timeout":
            return None, "viXra request timed out."
        return None, "viXra request failed."
    except (httpx.HTTPError, EgressPolicyError, RetryExhaustedError, *_VIXRA_NONCRITICAL_EXCEPTIONS):
        return None, "viXra request failed."


def search(term: str, page: int = 1, results_per_page: int = 10) -> tuple[list[dict[str, Any]] | None, int, str | None]:
    """Best-effort viXra search by term, scraping HTML for /abs/ links.

    Returns (items, total_estimate, error). We do not attempt strong pagination.
    """
    try:
        if not term or not term.strip():
            return [], 0, None
        q = term.strip()
        # Candidate search endpoints observed historically
        candidates = [
            f"https://vixra.org/find/?search={urlquote(q)}",
            f"https://vixra.org/?search={urlquote(q)}",
            f"https://vixra.org/?find={urlquote(q)}",
        ]
        html = None
        for url in candidates:
            try:
                r = fetch(method="GET", url=url, timeout=20)
                try:
                    if r.status_code == 200 and r.text:
                        html = r.text
                        break
                finally:
                    with contextlib.suppress(Exception):
                        r.close()
            except _VIXRA_NONCRITICAL_EXCEPTIONS:
                continue
        if not html:
            return [], 0, "viXra search failed to fetch results"

        safe_page = max(1, int(page or 1))
        safe_page_size = max(1, int(results_per_page or 10))
        start_index = (safe_page - 1) * safe_page_size
        end_index = start_index + safe_page_size

        # Parse /abs/ links with titles before slicing, so pagination applies
        # to the result set rather than to enriched first-page items.
        candidates: list[tuple[str, str]] = []
        seen: set[str] = set()
        for m in re.finditer(r"<a[^>]+href=\"(/abs/[A-Za-z0-9\.v/_-]+)\"[^>]*>(.*?)</a>", html, re.IGNORECASE | re.DOTALL):
            href = m.group(1)
            raw_title = m.group(2) or ""
            # Clean title (strip tags & whitespace)
            title = re.sub(r"<[^>]+>", " ", raw_title)
            title = re.sub(r"\s+", " ", title).strip()
            vid = href.split('/abs/')[-1]
            if not vid or vid in seen:
                continue
            seen.add(vid)
            candidates.append((vid, title))

        items: list[dict[str, Any]] = []
        for vid, title in candidates[start_index:end_index]:
            # Enrich from abstract page for authors (and better title if available)
            abs_url = f"https://vixra.org/abs/{vid}"
            authors = None
            better_title = None
            pub_date = None
            try:
                r_abs = fetch(method="GET", url=abs_url, timeout=12)
                try:
                    if r_abs.status_code == 200 and r_abs.text:
                        better_title, authors, pub_date = _parse_abs_details(BeautifulSoup(r_abs.text, "html.parser"))
                finally:
                    with contextlib.suppress(Exception):
                        r_abs.close()
            except _VIXRA_NONCRITICAL_EXCEPTIONS:
                pass
            item = {
                "id": vid,
                "title": (better_title or title or None),
                "authors": authors,
                "journal": None,
                "pub_date": pub_date,
                "abstract": None,
                "doi": None,
                "url": abs_url,
                "pdf_url": None,  # leave null; ingest will resolve
                "provider": "vixra",
            }
            items.append(item)
        total = len(candidates)
        return items, total, None
    except TimeoutError:
        return None, 0, "viXra search request timed out."
    except _VIXRA_NONCRITICAL_EXCEPTIONS:
        return None, 0, "viXra search request failed."


def _parse_abs_details(page: BeautifulSoup) -> tuple[str | None, str | None, str | None]:
    """Read citation metadata, falling back to the heading and author byline."""
    metadata: dict[str, list[str]] = {}
    for meta in page.find_all("meta", attrs={"name": True, "content": True}):
        name = str(meta["name"]).lower()
        value = str(meta["content"]).strip()
        if value and name in {"citation_title", "citation_author", "citation_date"}:
            metadata.setdefault(name, []).append(value)

    title = next(iter(metadata.get("citation_title", ())), None)
    if not title:
        heading = page.find("h1") or page.find("h2")
        title = heading.get_text(" ", strip=True) if heading else None
    authors = metadata.get("citation_author", [])
    if not authors:
        text = page.get_text("\n", strip=True)
        byline = re.search(r"\bauthors?\s*:\s*([^\n]+)", text, re.I) or re.search(r"^by\s+([^\n]+)", text, re.I | re.M)
        if byline:
            authors = [part.strip() for part in re.split(r",|\band\b", byline.group(1)) if part.strip()]
    return title or None, ", ".join(authors) or None, next(iter(metadata.get("citation_date", ())), None)
