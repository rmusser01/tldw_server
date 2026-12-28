"""Bounded discovery from the already-acquired document, never a second fetch."""

from __future__ import annotations

from string import printable
from urllib.parse import quote, unquote_plus, urljoin, urlsplit, urlunsplit, uses_relative

from bs4 import BeautifulSoup, Tag
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from .. import url_utils
from ..contracts.execution import DiscoveredLink, DiscoveryResult
from ..runtime.controls import Counter, ParentControls, ParentStop
from .models import CrawlHooks, CrawlLimits, CrawlPlan


def url_bytes(value: str, plan: CrawlPlan | CrawlLimits) -> int:
    """Check codepoint length before bounded UTF-8 allocation, then exact bytes."""
    limits = plan.limits if isinstance(plan, CrawlPlan) else plan
    if len(value) > limits.max_url_bytes:
        raise ParentStop("budget_exhausted")
    size = len(value.encode("utf-8"))
    if size > limits.max_url_bytes:
        raise ParentStop("budget_exhausted")
    return size


def charge(controls: ParentControls, counter: Counter, amount: int = 1) -> None:
    """Charge admitted cumulative work, without a pre-start refund."""
    if not amount:
        controls.check()
        return
    reservation = controls.reserve(counter, amount)
    try:
        reservation.commit()
    finally:
        reservation.close()


def resolve_reference(base: str, reference: str, plan: CrawlPlan | CrawlLimits) -> str:
    """Pre-admit the derived shape before urllib allocates the resolved URL.

    Splitting bounded inputs only creates bounded components. Account the joined
    path segments without building the amplified path; urllib remains the actual
    resolver, including its scheme, query and dot-segment semantics.
    """
    url_bytes(base, plan)
    url_bytes(reference, plan)
    source, target = urlsplit(base), urlsplit(reference)
    scheme = target.scheme or source.scheme
    if (target.scheme and target.scheme != source.scheme) or scheme not in uses_relative:
        return reference
    host = target.netloc or source.netloc
    query = target.query
    if target.netloc:
        segments = [target.path]
    elif not target.path:
        segments = [source.path]
        query = target.query or source.query
    else:
        if target.path.startswith("/"):
            parts = target.path.split("/")
        else:
            parts = source.path.split("/")[:-1] + target.path.split("/")
            parts[1:-1] = [part for part in parts[1:-1] if part]
        segments = []
        for part in parts:
            if part == "..":
                if segments:
                    segments.pop()
            elif part != ".":
                segments.append(part)
        if parts[-1] in {".", ".."}:
            segments.append("")
        if not segments or segments == [""]:
            segments = ["/"]
    path_size = sum(url_bytes(part, plan) for part in segments) + max(0, len(segments) - 1)
    size = len(scheme) + 1 + (2 + url_bytes(host, plan) if host else 0) + path_size
    size += (1 + url_bytes(query, plan) if query else 0) + (
        1 + url_bytes(target.fragment, plan) if target.fragment else 0
    )
    limits = plan.limits if isinstance(plan, CrawlPlan) else plan
    if size > limits.max_url_bytes:
        raise ParentStop("budget_exhausted")
    resolved = urljoin(base, reference)
    url_bytes(resolved, plan)
    return resolved


def normalize_reference(value: str, base: str, plan: CrawlPlan) -> str:
    """Build a bounded dedupe key without rewriting the request or evidence URL.

    Retain path parameters, slash distinctions and the raw query fields in order.
    Decode only parameter names to apply the existing tracking exclusion policy.
    """
    if not value:
        return ""
    resolved = resolve_reference(base, value, plan)
    parsed = urlsplit(resolved)
    if parsed.scheme not in {"http", "https"}:
        return resolved
    authority = url_utils.without_default_port(parsed.scheme, parsed.netloc)
    userinfo, separator, host = authority.rpartition("@")
    path = parsed.path or "/"
    query = "&".join(
        field
        for field in parsed.query.split("&")
        if not url_utils.is_tracking_parameter(unquote_plus(field.partition("=")[0]))
    )

    # Bound case folding and UTF-8 percent expansion before allocating either.
    host_size = sum(len(character.lower().encode("utf-8")) for character in host)
    query_size = sum(1 if char in printable else 3 * len(char.encode("utf-8")) for char in query)
    size = len(parsed.scheme) + 3 + url_bytes(userinfo, plan) + len(separator) + host_size + url_bytes(path, plan)
    if size + (1 + query_size if query else 0) > plan.limits.max_url_bytes:
        raise ParentStop("budget_exhausted")
    netloc = userinfo + separator + host.lower()
    identity = urlunsplit((parsed.scheme, netloc, path, quote(query, safe=printable), ""))
    # Share storage with the retained request when no transformation was needed.
    return value if identity == value else identity


def discover(
    document: str,
    *,
    request_url: str,
    final_url: str,
    plan: CrawlPlan,
    controls: ParentControls,
    hooks: CrawlHooks | None = None,
) -> DiscoveryResult:
    """Inspect each encounter before filtering or growing the retained collection."""
    controls.check()
    charge(controls, "discovered_url_bytes", url_bytes(request_url, plan) + url_bytes(final_url, plan))
    sitemap = plan.profile.endswith("sitemap")
    legacy_sitemap = plan.profile == "legacy_sitemap"
    if legacy_sitemap:
        try:
            root = ElementTree.fromstring(document)
        except (ElementTree.ParseError, DefusedXmlException):
            return DiscoveryResult(request_url, final_url, ())
        references = (node.text or "" for node in root.iter("{http://www.sitemaps.org/schemas/sitemap/0.9}loc"))
        base = request_url
    else:
        soup = BeautifulSoup(document, "xml" if sitemap else "html.parser")
        base = plan.request.base_url if plan.profile == "legacy_url_level" else request_url
        if not sitemap and (element := soup.find("base", href=True)) is not None:
            reference = str(element["href"])
            url_bytes(reference, plan)
            if plan.profile == "legacy_recursive":
                base = resolve_reference(request_url, reference, plan)
                url_bytes(base, plan)
        references = (
            (node.get_text().strip() for node in soup.descendants if getattr(node, "name", None) == "loc")
            if sitemap
            else (
                str(node["href"])
                for node in soup.descendants
                if isinstance(node, Tag) and node.name == "a" and node.has_attr("href")
            )
        )
    links = []
    for reference in references:
        controls.check()
        charge(controls, "discovered_candidates")
        url_bytes(reference, plan)
        try:
            if sitemap:
                target = reference if legacy_sitemap else reference.strip()
            else:
                target = resolve_reference(base, reference, plan)
            url_bytes(target, plan)
            parsed = urlsplit(target)
            if not parsed.hostname or parsed.scheme not in {"http", "https"}:
                continue
        except (ValueError, UnicodeError):
            continue
        charge(controls, "discovered_url_bytes", url_bytes(target, plan) + url_bytes(request_url, plan))
        if sitemap and hooks and hooks.url_filter and not hooks.url_filter(target):
            continue
        if not sitemap and plan.profile.startswith("enhanced_") and (not reference or reference.startswith("#")):
            continue
        links.append(DiscoveredLink(target, request_url))
        maximum = plan.options.get("max_urls")
        if sitemap and maximum and len(links) >= maximum:
            break
    return DiscoveryResult(request_url, final_url, tuple(links))
