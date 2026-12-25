from collections.abc import Iterable
from posixpath import splitext
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

_TRACKING_PARAMS: set[str] = {
    # Common analytics params
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "igshid", "mc_cid", "mc_eid",
    # Misc
    "ref", "ref_src",
}


def url_path_extension(url: str) -> str:
    """Return the alphanumeric extension of the final URL path segment."""
    try:
        leaf = urlparse(url).path.rpartition("/")[2]
        suffix = splitext(leaf)[1][1:]
    except (TypeError, ValueError):
        return ""
    for index, character in enumerate(suffix):
        if not character.isalnum():
            return suffix[:index].lower()
    return suffix.lower()


def without_default_port(scheme: str, netloc: str) -> str:
    """Compare HTTP(S) authorities without empty or optional default ports."""
    scheme_lower = (scheme or "").lower()
    if not netloc:
        return netloc
    userinfo, sep, hostport = netloc.rpartition("@")
    if hostport.startswith("["):
        bracket_end = hostport.find("]")
        if bracket_end == -1:
            return netloc
        host = hostport[: bracket_end + 1]
        rest = hostport[bracket_end + 1 :]
        if not rest.startswith(":"):
            return netloc
        port = rest[1:]
    else:
        host, colon, port = hostport.rpartition(":")
        if not colon:
            return netloc
    if port == "":
        return f"{userinfo}{sep}{host}"
    if port.isascii() and port.isdigit():
        port_num = int(port)
        if (scheme_lower == "http" and port_num == 80) or (scheme_lower == "https" and port_num == 443):
            return f"{userinfo}{sep}{host}"
    return netloc


def is_tracking_parameter(key: str) -> bool:
    """Apply the existing tracking exclusion policy to a decoded parameter name."""
    return key in _TRACKING_PARAMS or key.startswith("utm_")


def _strip_tracking_params(query_items: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Remove common tracking parameters and return a sorted, stable list."""
    filtered = [(k, v) for (k, v) in query_items if not is_tracking_parameter(k)]
    # Sort for stability to avoid duplicates caused by param ordering
    filtered.sort(key=lambda kv: (kv[0], kv[1]))
    return filtered


def _normalize_path(path: str) -> str:
    """Normalize path by collapsing duplicate slashes and stripping trailing slash (except root)."""
    if not path:
        return "/"
    # Collapse duplicate slashes
    while "//" in path:
        path = path.replace("//", "/")
    # Ensure leading slash
    if not path.startswith('/'):
        path = '/' + path
    # Strip trailing slash (except root)
    if len(path) > 1 and path.endswith('/'):
        path = path[:-1]
    return path


def normalize_for_crawl(url: str, source: str) -> str:
    """Return the legacy canonical URL for collection and media dedupe.

    Recursive crawling keeps resolved URLs and computes a separate frontier key.

    - Resolve relative URLs against `source`.
    - Lowercase scheme/host; strip fragments.
    - Remove default ports (80, 443) and collapse duplicate slashes.
    - Remove trivial tracking params (utm_*, gclid, fbclid, etc.).
    - Normalize trailing slash (no trailing slash for non-root).
    """
    if not url:
        return ""

    # Resolve relativity
    abs_url = urljoin(source or "", url)

    p = urlparse(abs_url)

    # Only support http/https targets for crawl
    scheme = (p.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return abs_url  # return as-is; caller may further decide

    netloc = p.netloc.lower()
    # Strip default ports
    if (scheme == "http" and netloc.endswith(":80")):
        netloc = netloc[:-3]
    elif (scheme == "https" and netloc.endswith(":443")):
        netloc = netloc[:-4]

    # Clean query params
    q_items = parse_qsl(p.query, keep_blank_values=True)
    q_items = _strip_tracking_params(q_items)
    query = urlencode(q_items, doseq=True)

    # Normalize path and strip fragments
    path = _normalize_path(p.path)
    fragment = ""  # always strip

    normalized = urlunparse((scheme, netloc, path, "", query, fragment))
    return normalized
