from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import MutableMapping
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

from cachetools import LRUCache  # type: ignore[import-untyped]  # CI has no cachetools stubs.

from tldw_Server_API.app.core.security_utils import check_pg_conninfo

# Only remember which candidate succeeded, never the DSN, password or caller options.
_NEGOTIATED_OPTIONS_CACHE: MutableMapping[bytes, int] = LRUCache(maxsize=256)
_OPTIONS_CACHE_LOCK = threading.Lock()


def normalize_pg_dsn(
    dsn: str,
    *,
    connect_timeout_s: int = 3,
    statement_timeout_ms: int = 5000,
    lock_timeout_ms: int = 2000,
    idle_in_xact_timeout_ms: int = 5000,
) -> str:
    """Ensure a Postgres DSN includes fast-fail connection and query timeouts.

    - Adds connect_timeout if absent
    - Adds options with statement/lock/idle_in_xact timeouts if absent
    """
    if not dsn or not dsn.strip().lower().startswith("postgres"):
        return dsn
    try:
        p = urlparse(dsn.replace("#", "%23"))  # libpq has no fragments
    except ValueError:
        # The text can quote the password.
        raise ValueError("the database URL is malformed; percent-encode special characters in the password") from None
    # A "+" is literal for libpq. "options" keeps "+" as a space, because existing URLs can depend on it here.
    query = re.sub(r"(?:^|(?<=&))(?!options=)[^&]+", lambda pair: pair[0].replace("+", "%2B"), p.query)
    q = dict(parse_qsl(query, keep_blank_values=True))

    if "connect_timeout" not in q:
        q["connect_timeout"] = str(int(max(1, connect_timeout_s)))

    if "options" not in q:
        # Compose options string (newest first). Use RFC3986 encoding (spaces as %20).
        opts = (
            f"-c statement_timeout={int(max(1, statement_timeout_ms))} "
            f"-c lock_timeout={int(max(1, lock_timeout_ms))} "
            f"-c idle_in_transaction_session_timeout={int(max(1, idle_in_xact_timeout_ms))}"
        )
        q["options"] = opts

    # Use RFC3986 percent-encoding (spaces as %20, not '+') for libpq compatibility
    new_query = urlencode(q, doseq=True, quote_via=quote)
    new_p = p._replace(query=new_query)
    return urlunparse(new_p)


def _replace_options(dsn: str, options: str | None) -> str:
    """Return DSN with provided libpq options string (or remove it if None)."""
    p = urlparse(dsn)
    q = dict(parse_qsl(p.query, keep_blank_values=True))
    if options is None:
        q.pop("options", None)
    else:
        q["options"] = options
    new_query = urlencode(q, doseq=True, quote_via=quote)
    return urlunparse(p._replace(query=new_query))


def _dsn_signature(dsn: str, fallbacks: tuple[str | None, ...]) -> bytes:
    """Distinguish connection targets and fallback policies, ignoring query order."""
    parts = urlparse(dsn)
    query = sorted(parse_qsl(parts.query, keep_blank_values=True))
    canonical = urlunparse(parts._replace(query=urlencode(query)))
    return hashlib.sha256(repr((canonical, fallbacks)).encode()).digest()


def negotiate_pg_dsn(
    dsn: str,
    *,
    connect_timeout_s: int = 3,
    statement_timeout_ms: int = 5000,
    lock_timeout_ms: int = 2000,
    idle_in_xact_timeout_ms: int = 5000,
) -> str:
    """Normalize a Postgres DSN and, if necessary, downgrade libpq options.

    Strategy:
    - Start with normalize_pg_dsn() including statement/lock/idle_in_xact timeouts.
    - Attempt a short connection. If server rejects unknown GUCs (older versions),
      try progressively simpler options sets:
        1) statement + lock + idle_in_transaction_session_timeout
        2) statement + lock
        3) statement only
        4) no options
    - Cache the successful candidate for each normalized connection request.
    - If psycopg is unavailable, return the normalized DSN.
    - Raise a ValueError when libpq would misread the password in the DSN.
    """
    if not dsn or not dsn.strip().lower().startswith("postgres"):
        return dsn

    base = normalize_pg_dsn(
        dsn,
        connect_timeout_s=connect_timeout_s,
        statement_timeout_ms=statement_timeout_ms,
        lock_timeout_ms=lock_timeout_ms,
        idle_in_xact_timeout_ms=idle_in_xact_timeout_ms,
    )

    statement = f"-c statement_timeout={int(max(1, statement_timeout_ms))}"
    fallbacks = (f"{statement} -c lock_timeout={int(max(1, lock_timeout_ms))}", statement, None)
    sig = _dsn_signature(base, fallbacks)
    with _OPTIONS_CACHE_LOCK:
        cached = _NEGOTIATED_OPTIONS_CACHE.get(sig)
    if cached is not None:
        return base if cached == 0 else _replace_options(base, fallbacks[cached - 1])

    try:
        import psycopg  # type: ignore
    except Exception:
        return base

    # The probe below would look up part of a misread password as a host name.
    check_pg_conninfo(base)

    def _try_connect(test_dsn: str) -> tuple[bool, str]:
        try:
            with psycopg.connect(test_dsn) as _c:  # type: ignore
                return True, ""
        except Exception as e:  # pragma: no cover - specific to env
            return False, str(e)

    # Probe outside the lock so a slow server cannot stall other callers.
    trial = base
    for index in range(len(fallbacks) + 1):
        if index:
            trial = _replace_options(base, fallbacks[index - 1])
        ok, error = _try_connect(trial)
        if ok:
            with _OPTIONS_CACHE_LOCK:
                _NEGOTIATED_OPTIONS_CACHE[sig] = index
            return trial
        message = error.lower()
        if "unrecognized configuration parameter" not in message and "invalid value for parameter" not in message:
            break

    # A failed probe tells us nothing reusable about server capabilities.
    return base
