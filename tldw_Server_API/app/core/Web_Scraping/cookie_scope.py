"""Scope cookies before reducing them to the HTTP or browser transport shape."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Iterator, Mapping
from http.cookiejar import DefaultCookiePolicy
from typing import Any
from urllib.parse import SplitResult, urlsplit
from urllib.request import Request

Cookie = Mapping[str, Any]
_POLICY = DefaultCookiePolicy()


def cookie_items(records: Iterable[Cookie]) -> Iterator[dict[str, Any]]:
    """Accept named cookies and legacy flat dictionaries without dropping attributes."""
    for record in records:
        if not isinstance(record, Mapping):
            continue
        if "name" in record and "value" in record:
            if record["name"]:
                yield {**record, "name": str(record["name"]), "value": str(record["value"])}
        else:
            for name, value in record.items():
                yield {"name": str(name), "value": str(value)}


def _applicable(
    cookie: dict[str, Any], request: Request, target: SplitResult, registered: str | None, now: float
) -> bool:
    """Constrain explicit scope to the registered host and port, even for domain cookies."""
    host = target.hostname
    domain = str(cookie.get("domain", "")).lower().removeprefix(".")
    host_only = cookie.get("hostOnly", cookie.get("host_only", not domain))
    try:
        if registered is not None:
            scope = urlsplit("//" + registered)
            if (
                scope.netloc != registered
                or scope.username is not None
                or scope.port != target.port
                or not scope.hostname
            ):
                return False
            if domain and domain != scope.hostname:
                return False
            if not domain and scope.hostname != host:
                return False
        if domain and domain != host:
            if host_only is not False or "." not in domain or not host or not host.endswith("." + domain):
                return False
        if "url" in cookie:
            origin = urlsplit(str(cookie["url"]))
            if origin.scheme != target.scheme or origin.hostname != host or origin.port != target.port:
                return False
            if origin.scheme == "https":
                cookie["secure"] = True
            cookie.setdefault("path", origin.path.rpartition("/")[0] or "/")
        expires = float(cookie.get("expires", cookie.get("expirationDate", -1)))
    except (ValueError, TypeError, OverflowError):
        return False
    if not math.isfinite(expires) or (expires != -1 and expires <= now):
        return False
    if cookie.get("secure") and target.scheme != "https":
        return False
    path = cookie.get("path", "/")
    return isinstance(path, str) and path.startswith("/") and _POLICY.path_return_ok(path, request)


def select_cookies(
    url: str,
    explicit: Iterable[Cookie],
    stored: Mapping[str, Iterable[Cookie]] | None = None,
    *,
    base_url: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Choose one applicable value per name for transports that accept only a map."""
    if not explicit and not stored:
        return ()
    try:
        target = urlsplit(url)
        if not target.hostname or target.scheme not in {"http", "https"}:
            return ()
        request = Request(url)
    except ValueError:
        return ()
    now = time.time()
    selected: dict[str, dict[str, Any]] = {}
    # Flat caller cookies belong to the seed origin, not arbitrary discovered links.
    same_origin = not base_url or urlsplit(base_url)[:2] == target[:2]
    # Less-specific registrations yield to exact ones, then caller-provided values.
    jar = stored or {}
    for registered in [*sorted(jar, key=lambda key: (len(key), key)), None]:
        records = explicit if registered is None else jar[registered]
        candidates = []
        for item in cookie_items(records):
            if registered is None and not same_origin and not item.get("domain") and not item.get("url"):
                continue
            if _applicable(item, request, target, registered, now):
                candidates.append(item)
        for item in sorted(candidates, key=lambda item: len(item.get("path", "/"))):
            selected[item["name"]] = item
    return tuple(selected.values())


def with_route_cookies(cookies: Iterable[Cookie], route: Mapping[str, str]) -> list[dict[str, Any]]:
    """The route overrides conflicting names without flattening unrelated records."""
    merged = [dict(item) for item in cookies if item["name"] not in route]
    merged.extend({"name": str(key), "value": str(value)} for key, value in route.items())
    return merged


def cookie_map(cookies: Iterable[Cookie]) -> dict[str, str]:
    """Reduce only cookies already checked for the target URI."""
    return {item["name"]: item["value"] for item in cookies}


def browser_cookies(url: str, cookies: Iterable[Cookie]) -> list[dict[str, Any]]:
    """Express host-only cookies and paths in Playwright's mutually exclusive input shapes."""
    parsed = urlsplit(url)
    result = []
    for item in cookies:
        cookie = {key: item[key] for key in ("name", "value", "secure", "httpOnly", "sameSite") if key in item}
        if "expires" in item or "expirationDate" in item:
            cookie["expires"] = float(item.get("expires", item.get("expirationDate", -1)))
        if item.get("domain") or "path" in item:
            domain = str(item.get("domain") or parsed.hostname)
            if item.get("hostOnly", item.get("host_only", False)):
                domain = domain.removeprefix(".")
            elif domain != parsed.hostname and not domain.startswith("."):
                domain = "." + domain
            cookie.update(domain=domain, path=item.get("path", "/"))
        else:
            cookie["url"] = f"{parsed.scheme}://{parsed.netloc}/"
        result.append(cookie)
    return result
