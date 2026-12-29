"""Display-only labels for database configuration and lifecycle messages."""

from urllib.parse import urlsplit


def database_url_backend_label(database_url: object) -> str:
    """Return a fixed label, never any part of a supplied connection string."""
    if not isinstance(database_url, str):
        return "unknown"
    if database_url == ":memory:":
        return "memory"
    try:
        scheme = urlsplit(database_url).scheme.lower()
    except ValueError:
        return "unknown"
    if scheme.startswith("postgres"):
        return "postgresql"
    if scheme.startswith("sqlite") or scheme == "file":
        return "sqlite"
    if scheme == "memory":
        return "memory"
    return "unknown"
