"""
Security-related utilities for redacting secrets in logs.
"""

from __future__ import annotations

import re

from tldw_Server_API.app.core.exceptions import InvalidSecretRedactionParametersError


def redact_secret(value: str | None, head: int = 4, tail: int = 4) -> str:
    """Redact a secret string for logs.

    Returns "" for falsy input; masks short strings; keeps head/tail for long values
    while ensuring at least one-third remains redacted.
    Example: redact_secret("abcdefghijkl", 4, 4) -> "abcd...ijkl".
    """
    if head < 0 or tail < 0:
        raise InvalidSecretRedactionParametersError()
    if not value:
        return ""
    text = str(value)
    min_masked = max(len(text) // 3, 1)
    if len(text) <= head + tail or len(text) - head - tail < min_masked:
        return "*" * len(text)
    return f"{text[:head]}...{text[-tail:]}"


def redact_connection_url(url: str | None) -> str:
    """Return a database or Redis URL that is safe to log: scheme, host, port and path only.

    The userinfo and the whole query are masked, since either can hold the password. The URL is split by hand
    because urlsplit misreads a password with an unescaped special character. When the password cannot be told
    from the rest, everything after the scheme is masked.
    """
    text = str(url or "")
    scheme, separator, rest = text.partition("://")
    if not separator or not re.fullmatch(r"[\w+.-]+", scheme):
        # Not a URL: a file path, a libpq "key=value" string or a mistyped URL.
        return "***" if re.search("[=@:]", text) and text != ":memory:" else text
    # "sqlite:////path" has no userinfo, so an "@" there belongs to the path.
    is_sqlite = scheme.startswith("sqlite")
    userinfo, at, location = ("", "", rest) if is_sqlite else rest.rpartition("@")
    shown = re.split(r"[?#&;]", location, maxsplit=1)[0]
    hosts = shown.partition("/")[0]
    # Options after the wrong separator, or "user:password" where the path belongs.
    misplaced = not is_sqlite and re.search(r"=|password|/.*:", shown, re.IGNORECASE)
    # Without an "@", "user:password" would sit where "host:port" belongs.
    mistyped = not at and not all(re.fullmatch(r"(\[.*\]|[^:]*)(:\d*)?", host) for host in hosts.split(","))
    if mistyped or misplaced or re.search(r"[?#]", userinfo):
        return f"{scheme}://***"
    credentials = "***:***@" if ":" in userinfo else "***@"
    masked = re.sub(r"([?#]).*" if is_sqlite else r"([?#&;]).*", r"\1***", location, flags=re.DOTALL)
    return f"{scheme}://{credentials if at else ''}{masked}"


def check_pg_conninfo(dsn: str) -> None:
    """Raise a ValueError, without any part of the DSN, when libpq cannot read it or misreads the password.

    An unescaped "@" or "/" ends the password early. libpq then takes the rest for the host, the port or the
    database name, and quotes it in its error text. Call this before connecting, so that errors about a valid DSN
    can keep their text.

    One shape cannot be told apart and is accepted: "user:one@two/three@host", without a port or a database name,
    reads the same as a valid URL for a database named "three@host".
    """
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(dsn)
        hosts = str(info.get("host") or "").split(",")
        dbname = str(info.get("dbname") or "")
        if (
            # Several hosts without a port give a port of ",".
            re.search(r"[^\d,]", str(info.get("port") or ""))
            # A leading "@" is an abstract socket name, and a socket directory can contain one.
            or any("@" in host[1:] and not host.startswith("/") for host in hosts)
            # "two@host:5432/app" in the path of a URL. An escaped or separately given name does not match.
            or (re.search(r"@.*[:/]", dbname) and f"/{dbname}" in dsn)
        ):
            raise ValueError
    except (psycopg.ProgrammingError, ValueError):
        raise ValueError(
            "the database URL is malformed or not supported; percent-encode special characters in the password"
        ) from None
