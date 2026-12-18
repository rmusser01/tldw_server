"""Shared PDF and EPUB processor metadata for ingestion source snapshots."""

from __future__ import annotations

from typing import Any


def project_document_metadata(
    result: dict[str, Any],
    *,
    source_format: str,
) -> dict[str, Any]:
    """Keep explicit provider fields, filling absent aliases and preferring a nonempty parser result."""
    raw_metadata: dict[str, Any] = {"source_format": source_format}
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        raw_metadata.update(metadata)
        title = metadata.get("title")
        author = metadata.get("author")
        if title and "extracted_title" not in raw_metadata:
            raw_metadata["extracted_title"] = title
        if author and "extracted_author" not in raw_metadata:
            raw_metadata["extracted_author"] = author
    parser_used = result.get("parser_used")
    if parser_used:
        raw_metadata["parser_used"] = parser_used
    return raw_metadata
