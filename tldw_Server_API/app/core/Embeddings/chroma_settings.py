"""Keep directory-scoped Chroma clients on the embedded SDK backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chromadb.config import Settings

_EMBEDDED_APIS = frozenset({"chromadb.api.rust.RustBindingsAPI", "chromadb.api.segment.SegmentAPI"})


def embedded_chroma_settings(**options: Any) -> Settings:
    """Check resolved settings before an environment override can redirect local data."""
    # Keep Chroma optional for callers that only use non-vector functionality.
    try:
        from chromadb.config import Settings
    except ImportError:  # Older SDKs also export Settings at package level.
        from chromadb import Settings

    settings = Settings(**options)
    if settings.chroma_api_impl not in _EMBEDDED_APIS:
        raise ValueError("Local vector storage requires an embedded Chroma backend. Check CHROMA_API_IMPL.")
    return settings
