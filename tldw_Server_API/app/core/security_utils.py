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

    Some URLs read the same either way:
    - Without a port or a database name, "user:one@two/three@host" is accepted, because a database can be named
      "three@host".
    - A database name such as "a@b:c" or "a@b/c", an "@" in a database name after a port but no user, an "@" in a
      socket directory and an abstract socket after a comma are refused unless they are percent-encoded or given in
      the query.
    """
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = conninfo_to_dict(dsn)
        # Split the raw text where libpq does. A decoded value could not be told from a misread one. In a
        # "key=value" DSN every value is already separate.
        url = re.match(r"postgres(?:ql)?://([^@/]*@)?([^/?]*)/?([^?]*)", dsn)
        if url and (
            "@" in url[2][1:]  # a leading "@" is an abstract socket
            or re.search(r"@.*[:/]", url[3], re.DOTALL)  # "three@host:5432/app"
            # "user:12/three@host" has no user for libpq, only the host "user" and port 12. "[::1]" is no port.
            or (not url[1] and "user" not in info and "@" in url[3] and ":" in re.sub(r"\[.*?\]", "", url[2]))
            # libpq allows spaces and a sign. Several hosts without a port give a port of ",".
            or re.search(r"[^\d,\s+-]", str(info.get("port") or ""))
        ):
            raise ValueError
    except (psycopg.ProgrammingError, ValueError):
        if not re.match(r"\s*[\w+.-]+:", dsn):  # "postgresql:/app" is a mistyped URL
            raise ValueError(
                "the database connection string is malformed; put values that contain spaces in single quotes"
            ) from None
        raise ValueError(
            "the database URL is malformed or not supported; percent-encode special characters in the password"
        ) from None
