"""Shared Media navigation source selection and stable node identities."""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, BinaryIO, Protocol

from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_document_version,
    get_last_chunk_end,
    get_latest_transcript_row,
    get_latest_transcription,
    get_navigation_source_revision,
    list_chunk_metadata,
    list_document_structure_headings,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    DocumentVersionsRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.DB_Management.media_db.section_paths import (
    chunk_section_path,
    section_runs,
)
from tldw_Server_API.app.core.DB_Management.media_db.section_paths import (
    normalize_section_path as _normalize_section_path,
)
from tldw_Server_API.app.core.Media.document_outline import (
    MAX_OUTLINE_FILE_SIZE as MAX_OUTLINE_FILE_SIZE,
)
from tldw_Server_API.app.core.Media.document_outline import (
    _check_pymupdf_available,
    _extract_pdf_outline,
)
from tldw_Server_API.app.core.Media.navigation_schemas import (
    MediaNavigationContentQueryParams,
    MediaNavigationNode,
    MediaNavigationQueryParams,
)
from tldw_Server_API.app.core.Media.page_provenance import page_map_for_content, resolve_navigation_span
from tldw_Server_API.app.core.Media.pdf_original import OriginalLookupError, OriginalTooLarge, load_pdf_original
from tldw_Server_API.app.core.Storage.storage_interface import StorageError

NAVIGATION_SOURCE_PRIORITY = (
    "pdf_outline",
    "generated_toc",
    "document_structure_index",
    "transcript_segment",
    "chunk_metadata",
)
NAVIGATION_CACHE_VERSION = 6
_WS_RE = re.compile(r"\s+")
_MD_HEADING_LINE_RE = re.compile(
    r"(?m)^(?P<prefix>\s{0,3})(?P<marks>#{1,6})\s+(?P<title>[^\n#].*?)\s*$",
)
_NOISY_TITLE_REPEAT_SYMBOL_RE = re.compile(r"([^\w\s])\1{3,}")
_URL_PREFIX_RE = re.compile(r"^(?:https?://|www\.)", flags=re.IGNORECASE)
_HEADING_STYLE_TITLE_RE = re.compile(
    r"^(?:[IVXLCDM]{1,8}\.|[A-Z]\.|[0-9]{1,3}\.|chapter\s+\d+|letter\s+\w+|introduction\b|conclusions?\b|appendix\b|acknowledg)",
    flags=re.IGNORECASE,
)
_TOC_MARKER_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s+)?(?:\*\*)?\s*(?:table\s+of\s+contents|contents)\s*(?:\*\*)?\s*$",
)
_TOC_ENTRY_RE = re.compile(r"^(?P<title>.+?)\s+(?P<page>\d{1,4})$")
_TOC_PRIMARY_LEVEL_RE = re.compile(
    r"^(?:[IVXLCDM]{1,8}\.|chapter\s+\d+|letter\s+\w+|introduction\b|conclusions?\b|appendix\b|acknowledg)",
    flags=re.IGNORECASE,
)
_TOC_SECONDARY_LEVEL_RE = re.compile(r"^[A-Z]\.\s+")
_TOC_TERTIARY_LEVEL_RE = re.compile(r"^\d+\.\s+")
_TOC_UNNUMBERED_TOP_LEVEL_RE = re.compile(
    r"^(?:acknowledg(?:ment|ement)s?|references?)\b",
    flags=re.IGNORECASE,
)
_ITALIC_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "we",
}


def _strip_html_tags_linear(text: str) -> str:
    """Remove simple HTML tags from navigation display text without regex backtracking."""
    output: list[str] = []
    tag_buffer: list[str] = []
    in_tag = False
    tag_started = False
    for char in text:
        if not in_tag and char == "<":
            in_tag = True
            tag_started = False
            tag_buffer = ["<"]
            continue
        if in_tag:
            tag_buffer.append(char)
            if not tag_started and char == "/":
                tag_started = True
                continue
            if not tag_started:
                if char.isalpha():
                    tag_started = True
                    continue
                output.extend(tag_buffer)
                tag_buffer = []
                in_tag = False
                continue
            if char == ">":
                output.append(" ")
                tag_buffer = []
                in_tag = False
            continue
        output.append(char)
    if in_tag:
        output.extend(tag_buffer)
    return "".join(output)


def _contains_html_tag_linear(text: str) -> bool:
    """Return True when text contains a simple bounded HTML tag pattern."""
    for index, char in enumerate(text):
        if char != "<":
            continue
        next_index = index + 1
        if next_index < len(text) and text[next_index] == "/":
            next_index += 1
        if next_index < len(text) and text[next_index].isalpha() and ">" in text[next_index + 1 : next_index + 256]:
            return True
    return False


def _contains_markdown_hint(text: str) -> bool:
    """Return True when text contains common Markdown structure markers."""
    if "```" in text:
        return True
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            marks = len(stripped) - len(stripped.lstrip("#"))
            if 1 <= marks <= 6 and len(stripped) > marks and stripped[marks].isspace():
                return True
        if len(stripped) >= 2 and stripped[0] in "-*+" and stripped[1].isspace():
            return True
        dot = stripped.find(".")
        if 0 < dot <= 3 and stripped[:dot].isdigit() and dot + 1 < len(stripped) and stripped[dot + 1].isspace():
            return True
    return "[" in text and "](" in text and ")" in text


def _strip_asterisk_emphasis(text: str) -> str:
    """Remove simple asterisk emphasis from titles without regex backtracking."""
    output: list[str] = []
    index = 0
    while index < len(text):
        if text.startswith("**", index):
            end = text.find("**", index + 2)
            if end == -1:
                output.append("**")
                index += 2
                continue
            if end == index + 2 or text[index + 2].isspace() or text[end - 1].isspace():
                output.append("**")
                index += 2
                continue
            output.append(text[index + 2 : end])
            index = end + 2
            continue
        if text[index] == "*":
            if index + 1 >= len(text) or text[index + 1].isspace():
                output.append("*")
                index += 1
                continue
            end = index + 1
            while True:
                end = text.find("*", end)
                if end == -1:
                    break
                if text.startswith("**", end) or text[end - 1].isspace():
                    end += 1
                    continue
                break
            if end == -1:
                output.append("*")
                index += 1
                continue
            output.append(text[index + 1 : end])
            index = end + 1
            continue
        output.append(text[index])
        index += 1
    return "".join(output)


def _strip_underscore_emphasis(text: str) -> str:
    """Remove simple underscore emphasis while preserving word-internal underscores."""
    output: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "_" or (index > 0 and text[index - 1].isalnum()):
            output.append(text[index])
            index += 1
            continue
        end = text.find("_", index + 1)
        if end == -1 or (end + 1 < len(text) and text[end + 1].isalnum()):
            output.append(text[index])
            index += 1
            continue
        inner = text[index + 1 : end].strip()
        if not inner:
            index = end + 1
            continue
        lowered = inner.lower()
        if lowered.isalpha() and 2 <= len(lowered) <= 3 and lowered not in _ITALIC_STOPWORDS:
            output.append(f"{lowered[0]}_{lowered[1:]}")
        else:
            output.append(inner)
            next_index = end + 1
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
            if len(inner) == 1 and next_index < len(text) and text[next_index].isalnum():
                output.append("_")
                index = next_index
                continue
        index = end + 1
    return "".join(output)


def _tighten_navigation_punctuation(text: str) -> str:
    """Collapse spacing around punctuation that commonly appears in navigation titles."""
    while "_ " in text:
        text = text.replace("_ ", "_")
    while " _" in text:
        text = text.replace(" _", " ")
    while " - " in text:
        text = text.replace(" - ", "-")
    while " -" in text:
        text = text.replace(" -", "-")
    while "( " in text:
        text = text.replace("( ", "(")
    while " )" in text:
        text = text.replace(" )", ")")
    return text


def _looks_like_multi_entry_start(token: str, next_token: str | None) -> bool:
    """Return True when tokens look like the start of a second TOC entry."""
    stripped = token.strip()
    lowered = stripped.lower()
    if stripped.endswith("."):
        stem = stripped[:-1]
        if stem.isdigit() and 1 <= len(stem) <= 3:
            return True
        if len(stem) == 1 and stem.isalpha() and stem.isupper():
            return True
        if 1 <= len(stem) <= 8 and all(char in "IVXLCDM" for char in stem.upper()):
            return True
    if lowered == "chapter" and next_token and next_token.isdigit():
        return True
    return bool(lowered == "letter" and next_token and next_token.isalpha())


def _truncate_multi_entry_title(text: str) -> str:
    """Trim generated TOC titles that accidentally merge multiple entries."""
    tokens = text.split()
    for index, token in enumerate(tokens[1:], start=1):
        if not token.isdigit() or len(token) > 4:
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None
        following = tokens[index + 2] if index + 2 < len(tokens) else None
        if next_token and _looks_like_multi_entry_start(next_token, following):
            return " ".join(tokens[:index]).strip() or text
    return text


class MediaNavigationDb(MediaDbLike, Protocol):
    """Structural contract for DB sessions used by navigation helpers."""

    backend_type: Any

    def get_media_by_id(
        self,
        media_id: int,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a media record by id."""

    def get_media_file(self, media_id: int, file_type: str) -> dict[str, Any] | None:
        """Fetch a stored media file record."""


def _to_int(value: Any) -> int | None:
    """Coerce storage values to int, returning None for invalid values."""
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    """Coerce storage values to float, returning None for invalid values."""
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_navigation_title(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    text = html_lib.unescape(text)
    text = text.replace("\u00a0", " ")
    text = _strip_html_tags_linear(text)
    text = text.replace("`", "").replace("~", "")
    text = _strip_asterisk_emphasis(text)
    text = _strip_underscore_emphasis(text)
    text = _tighten_navigation_punctuation(text)
    text = _WS_RE.sub(" ", text).strip()
    text = _tighten_navigation_punctuation(text)
    if ">" in text:
        parts = [part.strip() for part in text.split(">") if part.strip()]
        if parts:
            text = parts[-1]
    text = _truncate_multi_entry_title(text)
    cleaned = text.strip("•*|-_~:;,. ")
    return cleaned.strip()


def _is_noisy_navigation_title(title: str) -> bool:
    cleaned = _clean_navigation_title(title)
    if not cleaned:
        return True

    compact = "".join(ch for ch in cleaned if not ch.isspace())
    if len(compact) < 2 or len(compact) > 180:
        return True
    if _URL_PREFIX_RE.match(compact):
        return True
    if _NOISY_TITLE_REPEAT_SYMBOL_RE.search(compact):
        return True
    if cleaned.count("|") >= 2:
        return True

    letters = sum(ch.isalpha() for ch in compact)
    digits = sum(ch.isdigit() for ch in compact)
    symbols = sum(not ch.isalnum() for ch in compact)

    if letters == 0:
        return True
    if symbols / max(1, len(compact)) > 0.42:
        return True
    if letters > 0 and (letters / max(1, len(compact))) < 0.12 and digits > letters:
        return True
    words = [part for part in cleaned.split(" ") if part]
    return bool(len(words) > 16 and not _HEADING_STYLE_TITLE_RE.match(cleaned))


def _infer_generated_toc_level(title: str) -> int:
    normalized = _clean_navigation_title(title)
    if not normalized:
        return 1
    if _TOC_TERTIARY_LEVEL_RE.match(normalized):
        return 3
    if _TOC_SECONDARY_LEVEL_RE.match(normalized):
        return 2
    if _TOC_PRIMARY_LEVEL_RE.match(normalized):
        return 1
    return 1


def _is_plausible_generated_toc_title(title: str) -> bool:
    cleaned = _clean_navigation_title(title)
    if not cleaned:
        return False
    if _is_noisy_navigation_title(cleaned):
        return False

    alpha_chars = sum(ch.isalpha() for ch in cleaned)
    if alpha_chars < 3 and not _HEADING_STYLE_TITLE_RE.match(cleaned):
        return False

    words = [w for w in cleaned.split(" ") if w]
    if (
        len(words) <= 2
        and all(sum(1 for char in w if char.isalpha()) <= 1 for w in words)
        and not _TOC_SECONDARY_LEVEL_RE.match(cleaned)
    ):
        return False

    return not any(char in cleaned for char in "=<>±∑∫")


def _sanitize_navigation_path_parts(path_parts: list[str]) -> list[str]:
    sanitized: list[str] = []
    for part in path_parts:
        cleaned = _clean_navigation_title(part)
        if not cleaned or _is_noisy_navigation_title(cleaned):
            continue
        if sanitized and sanitized[-1].lower() == cleaned.lower():
            continue
        sanitized.append(cleaned)
    return sanitized


def _is_sparse_pdf_outline(nodes: list[dict[str, Any]]) -> bool:
    if not nodes:
        return True
    node_count = len(nodes)
    max_level = max((_to_int(node.get("level")) or 1 for node in nodes), default=1)
    root_count = sum(1 for node in nodes if node.get("parent_id") is None)
    unique_pages = len(
        {_to_int(node.get("target_start")) for node in nodes if _to_int(node.get("target_start")) is not None}
    )
    if node_count <= 2 and max_level <= 1:
        return True
    return bool(node_count <= 3 and root_count == node_count and unique_pages <= 2)


def _parse_chunk_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    raw = value.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _node_sort_key(node: dict[str, Any]) -> tuple[int, str, str]:
    order = _to_int(node.get("order"))
    safe_order = order if order is not None and order >= 0 else 2_147_483_647
    title = str(node.get("title") or "").strip().lower()
    node_id = str(node.get("id") or "")
    return safe_order, title, node_id


def _preorder_with_path_labels(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not nodes:
        return []

    by_id = {str(node["id"]): node for node in nodes if node.get("id")}
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        parent_id = node.get("parent_id")
        parent_key = str(parent_id) if parent_id is not None and str(parent_id) in by_id else None
        children[parent_key].append(node)

    for key in list(children.keys()):
        children[key] = sorted(children[key], key=_node_sort_key)

    ordered: list[dict[str, Any]] = []
    visited: set[str] = set()

    def _visit(parent_id: str | None, prefix: str) -> None:
        siblings = children.get(parent_id, [])
        for idx, node in enumerate(siblings, start=1):
            node_id = str(node.get("id") or "")
            if not node_id or node_id in visited:
                continue
            visited.add(node_id)
            path_label = f"{prefix}.{idx}" if prefix else str(idx)
            node["path_label"] = path_label
            node["level"] = len(path_label.split("."))
            ordered.append(node)
            _visit(node_id, path_label)

    _visit(None, "")

    if len(visited) != len(by_id):
        leftovers = sorted(
            [node for node in nodes if str(node.get("id") or "") not in visited],
            key=_node_sort_key,
        )
        for node in leftovers:
            node_id = str(node.get("id") or "")
            if not node_id:
                continue
            next_index = len(ordered) + 1
            node["path_label"] = str(next_index)
            node["level"] = 1
            ordered.append(node)
            visited.add(node_id)

    return ordered


def _materialize_navigation_nodes(raw_nodes: Iterable[dict[str, Any] | MediaNavigationNode]) -> list[MediaNavigationNode]:
    nodes: list[MediaNavigationNode] = []
    for raw in raw_nodes:
        try:
            nodes.append(MediaNavigationNode.model_validate(raw))
        except (TypeError, ValueError):
            logger.debug("Skipping invalid navigation node payload")
    return nodes


def _build_navigation_cache_key(
    media_id: int,
    media: dict[str, Any],
    params: MediaNavigationQueryParams,
) -> str:
    params_payload = {
        "include_generated_fallback": bool(params.include_generated_fallback),
        "max_depth": int(params.max_depth),
        "max_nodes": int(params.max_nodes),
        "parent_id": params.parent_id,
    }
    params_sig = hashlib.md5(
        json.dumps(params_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    media_version = _to_int(media.get("version")) or 0
    media_last_modified = str(media.get("last_modified") or "")
    return (
        f"cache:/api/v1/media/{media_id}/navigation:"
        f"cv:{NAVIGATION_CACHE_VERSION}:"
        f"mv:{media_version}:"
        f"lm:{media_last_modified}:"
        f"doc:{_navigation_document_revision(media)}:"
        f"q:{params_sig}"
    )


def _serialize_nodes_for_version(nodes: list[MediaNavigationNode]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for node in nodes:
        serialized.append(
            {
                "id": node.id,
                "parent_id": node.parent_id,
                "level": node.level,
                "title": node.title,
                "order": node.order,
                "path_label": node.path_label,
                "target_type": node.target_type,
                "target_start": node.target_start,
                "target_end": node.target_end,
                "target_href": node.target_href,
                "source": node.source,
            }
        )
    return serialized


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def navigation_source_revision(db: MediaNavigationDb, media_id: int, media: dict[str, Any]) -> str | None:
    """Identify the source generation shared by reader and background outputs."""
    try:
        children = get_navigation_source_revision(db, media_id)
        if len(children) != 5:
            return None
    except (DatabaseError, KeyError, TypeError, ValueError, AttributeError, OSError):
        logger.debug("Navigation revision unavailable; reading sources directly")
        return None
    return _digest([media.get(key) for key in (
        "uuid", "version", "last_modified", "type", "content_hash", "source_hash", "duration", "latest_transcription_run_id",
    )] + [children, _navigation_document_revision(media)])


def _compute_navigation_version(
    media_id: int,
    media: dict[str, Any],
    source_order_used: list[str],
    nodes: list[MediaNavigationNode],
    source_revision: str | None = None,
) -> str:
    media_version = _to_int(media.get("version")) or 0
    payload = {
        "media_id": media_id,
        "media_version": media_version,
        "last_modified": str(media.get("last_modified") or ""),
        "source_revision": source_revision,
        "document_revision": _navigation_document_revision(media),
        "source_order_used": source_order_used,
        "nodes": _serialize_nodes_for_version(nodes),
    }
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()[:10]
    return f"media_{media_id}:v{media_version}:{digest}"


def _filter_navigation_nodes(
    nodes: list[MediaNavigationNode],
    params: MediaNavigationQueryParams,
) -> tuple[list[MediaNavigationNode], int, bool, int]:
    filtered = [node for node in nodes if node.level <= params.max_depth]

    if params.parent_id:
        filtered = [node for node in filtered if node.parent_id == params.parent_id]
        filtered.sort(key=lambda node: (node.order, node.title.lower(), node.id))

    max_depth_seen = max((node.level for node in filtered), default=0)
    node_count = len(filtered)
    truncated = node_count > params.max_nodes
    if truncated:
        filtered = filtered[: params.max_nodes]
    return filtered, node_count, truncated, max_depth_seen


async def _extract_pdf_outline_nodes(
    media_id: int,
    db: MediaNavigationDb,
    media: dict[str, Any],
) -> list[dict[str, Any]]:
    media_type = str(media.get("type") or "").strip().lower()
    if media_type not in {"pdf", "document"}:
        return []
    if not _check_pymupdf_available():
        logger.debug("Navigation source pdf_outline skipped: PyMuPDF unavailable")
        return []

    # After a rollback, the stored file can be another edition than the one that the text came from.
    metadata = _navigation_metadata(media)
    source_hash = metadata.get("page_map_source_hash")
    if metadata.get("page_map") and not source_hash:
        # Older versions do not name their file. Trust the stored one only if no other text came after them.
        try:
            if DocumentVersionsRepository.from_legacy_db(db).has_other_text_since(
                media_id, _get_media_text(media_id, media, db),
            ):
                return []
        except DatabaseError:
            logger.warning("Navigation source pdf_outline failed to check the document versions")
            return []
        source_hash = media.get("source_hash")

    def read_outline(pdf_file: BinaryIO) -> list[Any]:
        data = pdf_file.read()
        if source_hash and hashlib.sha256(data).hexdigest() != source_hash:
            logger.debug("Navigation source pdf_outline skipped: the original is not the file of this text")
            return []
        return _extract_pdf_outline(data)[0]

    try:
        pdf_file = await load_pdf_original(db, media_id, media)
    except OriginalLookupError:
        logger.warning("Navigation source pdf_outline failed to fetch file record")
        return []
    except OriginalTooLarge:
        logger.debug("Navigation source pdf_outline skipped due to file size")
        return []
    except StorageError:
        logger.warning("Navigation source pdf_outline storage access failed")
        return []

    if pdf_file is None:
        return []

    try:
        with pdf_file:
            entries = await asyncio.to_thread(read_outline, pdf_file)
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.warning("Navigation source pdf_outline extraction failed")
        return []

    if not entries:
        return []

    nodes: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    sibling_counts: dict[str | None, int] = defaultdict(int)

    for idx, entry in enumerate(entries):
        title = _clean_navigation_title(getattr(entry, "title", ""))
        level = _to_int(getattr(entry, "level", None)) or 1
        level = max(1, min(8, level))
        page = _to_int(getattr(entry, "page", None))
        if not title or _is_noisy_navigation_title(title) or page is None or page < 1:
            continue

        while stack and stack[-1][0] >= level:
            stack.pop()

        parent_id = stack[-1][1] if stack else None
        order = sibling_counts[parent_id]
        sibling_counts[parent_id] += 1
        node_id = f"pdf_outline:{idx}"
        nodes.append(
            {
                "id": node_id,
                "parent_id": parent_id,
                "level": level,
                "title": title,
                "order": order,
                "path_label": None,
                "target_type": "page",
                "target_start": page,
                "target_end": None,
                "target_href": None,
                "source": "pdf_outline",
                "confidence": 1.0,
            }
        )
        stack.append((level, node_id))

    return _preorder_with_path_labels(nodes)


def _extract_document_structure_nodes(
    media_id: int,
    db: MediaNavigationDb,
) -> list[dict[str, Any]]:
    try:
        rows = list_document_structure_headings(db, media_id)
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.warning("Navigation source document_structure_index query failed")
        return []

    if not rows:
        return []

    prepared_rows: list[dict[str, Any]] = []
    row_ids: set[int] = set()
    for row in rows:
        row_dict = dict(row) if not isinstance(row, dict) else row
        row_id = _to_int(row_dict.get("id"))
        if row_id is None:
            continue
        row_ids.add(row_id)
        prepared_rows.append(row_dict)

    if not prepared_rows:
        return []

    nodes: list[dict[str, Any]] = []
    sibling_counts: dict[str | None, int] = defaultdict(int)

    for idx, row in enumerate(prepared_rows):
        row_id = _to_int(row.get("id"))
        start_char = _to_int(row.get("start_char"))
        end_char = _to_int(row.get("end_char"))
        if row_id is None or start_char is None or end_char is None or end_char <= start_char:
            continue

        path_parts = _sanitize_navigation_path_parts(_normalize_section_path(row.get("path")))
        title = str(row.get("title") or "").strip()
        if not title:
            title = path_parts[-1] if path_parts else f"Section {idx + 1}"
        title = _clean_navigation_title(title)
        if (not title or _is_noisy_navigation_title(title)) and path_parts:
            title = _clean_navigation_title(path_parts[-1])
        if not title or _is_noisy_navigation_title(title):
            continue

        parent_raw = _to_int(row.get("parent_id"))
        parent_id = f"dsi:{parent_raw}" if parent_raw is not None and parent_raw in row_ids else None

        order_raw = _to_int(row.get("order_index"))
        if order_raw is None or order_raw < 0:
            order = sibling_counts[parent_id]
        else:
            order = order_raw
        sibling_counts[parent_id] = max(sibling_counts[parent_id], order + 1)

        level = _to_int(row.get("level")) or 1
        level = max(1, min(8, level))
        nodes.append(
            {
                "id": f"dsi:{row_id}",
                "parent_id": parent_id,
                "level": level,
                "title": title,
                "order": order,
                "path_label": None,
                "target_type": "char_range",
                "target_start": start_char,
                "target_end": end_char,
                "target_href": None,
                "source": "document_structure_index",
                "confidence": 0.95,
            }
        )

    return _preorder_with_path_labels(nodes)


def _parse_colon_time_to_seconds(value: str) -> float | None:
    parts = [p.strip() for p in value.split(":")]
    if len(parts) not in {2, 3}:
        return None
    try:
        if len(parts) == 2:
            minutes = int(parts[0] or "0")
            seconds = float(parts[1] or "0")
            return max(0.0, (minutes * 60) + seconds)
        hours = int(parts[0] or "0")
        minutes = int(parts[1] or "0")
        seconds = float(parts[2] or "0")
        return max(0.0, (hours * 3600) + (minutes * 60) + seconds)
    except (TypeError, ValueError):
        return None


def _coerce_segment_seconds(value: Any, *, is_millis_hint: bool = False) -> float | None:
    if value is None:
        return None

    parsed: float | None = None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if ":" in raw:
            parsed = _parse_colon_time_to_seconds(raw)
        if parsed is None:
            try:
                parsed = float(raw)
            except (TypeError, ValueError):
                return None
    else:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None

    if parsed is None:
        return None
    if is_millis_hint:
        parsed = parsed / 1000.0
    if parsed < 0:
        return 0.0
    return parsed


def _normalize_transcript_segments(segments: Any) -> list[dict[str, Any]]:
    if not isinstance(segments, list):
        return []

    normalized: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue

        text_value = (
            seg.get("text")
            or seg.get("Text")
            or seg.get("transcription")
            or seg.get("transcript")
            or seg.get("composite")
            or ""
        )
        text = _WS_RE.sub(" ", str(text_value or "")).strip()

        start_any = seg.get("start")
        end_any = seg.get("end")
        if start_any is None:
            start_any = seg.get("start_seconds")
        if end_any is None:
            end_any = seg.get("end_seconds")
        if start_any is None:
            start_any = seg.get("start_time")
        if end_any is None:
            end_any = seg.get("end_time")
        if start_any is None:
            start_any = seg.get("Time_Start")
        if end_any is None:
            end_any = seg.get("Time_End")
        if start_any is None:
            start_any = seg.get("start_ms")
        if end_any is None:
            end_any = seg.get("end_ms")

        is_millis_hint = ("start_ms" in seg) or ("end_ms" in seg)
        start_seconds = _coerce_segment_seconds(start_any, is_millis_hint=is_millis_hint)
        end_seconds = _coerce_segment_seconds(end_any, is_millis_hint=is_millis_hint)
        if start_seconds is None:
            continue
        if end_seconds is not None and end_seconds <= start_seconds:
            end_seconds = None

        speaker_raw = seg.get("speaker")
        speaker = str(speaker_raw).strip() if speaker_raw is not None else None
        confidence = _to_float(seg.get("confidence"))
        normalized.append(
            {
                "index": idx,
                "text": text,
                "start": start_seconds,
                "end": end_seconds,
                "speaker": speaker,
                "confidence": confidence,
            }
        )

    return normalized


def _coerce_transcript_payload(raw_payload: Any) -> tuple[str, list[dict[str, Any]]]:
    if raw_payload is None:
        return "", []

    if isinstance(raw_payload, str):
        stripped = raw_payload.strip()
        if stripped and stripped[0] in "[{":
            try:
                parsed = json.loads(stripped)
                return _coerce_transcript_payload(parsed)
            except (TypeError, ValueError):
                return raw_payload, []
        return raw_payload, []

    if isinstance(raw_payload, dict):
        text_val = raw_payload.get("text") or raw_payload.get("transcription") or raw_payload.get("transcript") or ""
        segments_any = raw_payload.get("segments") or raw_payload.get("Segments") or raw_payload.get("entries") or []
        segments = _normalize_transcript_segments(segments_any)
        text = str(text_val or "")
        if not text and segments:
            text = " ".join(seg.get("text", "") for seg in segments if seg.get("text"))
        return text, segments

    if isinstance(raw_payload, list):
        segments = _normalize_transcript_segments(raw_payload)
        text = " ".join(seg.get("text", "") for seg in segments if seg.get("text"))
        return text, segments

    return str(raw_payload), []


def _build_transcript_node_title(segment: dict[str, Any], ordinal: int) -> str:
    text = _WS_RE.sub(" ", str(segment.get("text") or "")).strip()
    if text:
        snippet = text[:84].rstrip()
        if len(text) > 84:
            snippet = f"{snippet}..."
    else:
        snippet = f"Segment {ordinal}"

    speaker = str(segment.get("speaker") or "").strip()
    if speaker:
        return f"{speaker}: {snippet}"
    return snippet


def _extract_transcript_segment_nodes(
    media_id: int,
    db: MediaNavigationDb,
    media: dict[str, Any],
) -> list[dict[str, Any]]:
    media_type = str(media.get("type") or "").strip().lower()
    if media_type not in {"audio", "video"}:
        return []

    try:
        latest = get_latest_transcript_row(db, media_id)
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.warning("Navigation source transcript_segment query failed")
        return []
    if not latest:
        return []

    _text, segments = _coerce_transcript_payload(latest.get("transcription"))
    if not segments:
        return []

    nodes: list[dict[str, Any]] = []
    for idx, segment in enumerate(segments):
        start_seconds = _to_float(segment.get("start"))
        if start_seconds is None:
            continue
        end_seconds = _to_float(segment.get("end"))
        if end_seconds is not None and end_seconds <= start_seconds:
            end_seconds = None

        confidence = _to_float(segment.get("confidence"))
        if confidence is None:
            confidence = 0.8

        nodes.append(
            {
                "id": f"transcript_segment:{idx}",
                "parent_id": None,
                "level": 1,
                "title": _build_transcript_node_title(segment, idx + 1),
                "order": idx,
                "path_label": None,
                "target_type": "time_range",
                "target_start": start_seconds,
                "target_end": end_seconds,
                "target_href": None,
                "source": "transcript_segment",
                "confidence": max(0.0, min(1.0, float(confidence))),
            }
        )

    return _preorder_with_path_labels(nodes)


def _chunk_path_to_node_id(path_parts: tuple[str, ...]) -> str:
    joined = " > ".join(path_parts)
    digest = hashlib.sha1(joined.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return f"chunk_meta:{digest}"


def _extract_chunk_metadata_nodes(
    media_id: int,
    db: MediaNavigationDb,
) -> list[dict[str, Any]]:
    try:
        rows = list_chunk_metadata(db, media_id)
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.warning("Navigation source chunk_metadata query failed")
        return []

    if not rows:
        return []

    chunk_paths: list[tuple[list[str], int, int]] = []

    for row in rows:
        row_dict = dict(row) if not isinstance(row, dict) else row
        start_char = _to_int(row_dict.get("start_char"))
        end_char = _to_int(row_dict.get("end_char"))
        if start_char is None or end_char is None or end_char <= start_char:
            continue

        metadata = _parse_chunk_metadata(row_dict.get("metadata"))
        path_parts = _sanitize_navigation_path_parts(chunk_section_path(metadata, compact_arrow=True))
        chunk_paths.append((path_parts, start_char, end_char))

    nodes: list[dict[str, Any]] = []
    repeats: dict[str, int] = defaultdict(int)
    for rec in sorted(section_runs(chunk_paths), key=lambda item: (item["level"], item["order_index"])):
        node_id = _chunk_path_to_node_id(rec["parts"])
        repeats[node_id] += 1
        # The first section of a path keeps the id that saved selections use.
        rec["id"] = node_id if repeats[node_id] == 1 else f"{node_id}:{repeats[node_id]}"
        nodes.append(
            {
                "id": rec["id"],
                "parent_id": rec["parent"]["id"] if rec["parent"] else None,
                "level": rec["level"],
                "title": str(rec["title"]),
                "order": int(rec["order_index"]),
                "path_label": None,
                "target_type": "char_range",
                "target_start": int(rec["start_char"]),
                "target_end": int(rec["end_char"]),
                "target_href": None,
                "source": "chunk_metadata",
                "confidence": 0.7,
            }
        )

    return _preorder_with_path_labels(nodes)


def _extract_generated_heading_nodes(content: str) -> list[dict[str, Any]]:
    # lgtm[py/polynomial-redos]: heading extraction uses bounded line parsing before node creation.
    matches = list(_MD_HEADING_LINE_RE.finditer(content))
    if not matches:
        return []

    base_heading_level = min(len(m.group("marks")) for m in matches)
    nodes: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    sibling_counts: dict[str | None, int] = defaultdict(int)

    for idx, match in enumerate(matches):
        title = _clean_navigation_title(match.group("title"))
        if not title or _is_noisy_navigation_title(title):
            continue
        heading_level = len(match.group("marks"))
        level = max(1, min(8, (heading_level - base_heading_level) + 1))

        start = match.start()
        end = next(
            (following.start() for following in matches[idx + 1 :] if len(following.group("marks")) <= heading_level),
            len(content),
        )
        if end <= start:
            continue

        while stack and stack[-1][0] >= level:
            stack.pop()

        parent_id = stack[-1][1] if stack else None
        order = sibling_counts[parent_id]
        sibling_counts[parent_id] += 1
        node_id = f"generated:heading:{idx}"
        nodes.append(
            {
                "id": node_id,
                "parent_id": parent_id,
                "level": level,
                "title": title,
                "order": order,
                "path_label": None,
                "target_type": "char_range",
                "target_start": start,
                "target_end": end,
                "target_href": None,
                "source": "generated",
                "confidence": 0.45,
            }
        )
        stack.append((level, node_id))

    return _preorder_with_path_labels(nodes)


def _toc_row_text(line: str) -> str:
    """Reassemble PDF Markdown table cells without appending bylines to page labels."""
    row = line.strip()
    if not (row.startswith("|") and row.endswith("|")):
        return line
    parts = []
    for fragment in re.split(r"<br\s*/?>", row.strip("|"), flags=re.I):
        parts.append(fragment)
        _, leader, page = fragment.rpartition("..")
        if leader and re.fullmatch(r"\d{1,4}", page.strip()):
            break
    text = " ".join(parts).replace("**", "")
    # Layout extraction sometimes places a column break inside a heading word.
    prefix, separator, rest = text.partition("|")
    if separator and (prefix + rest.split(" ", 1)[0]).casefold() in {"part", "section", "chapter"}:
        text = prefix + rest
    text = text.replace("|", " ")
    return re.sub(r"^(\d{1,3}[.)])(?=[^\W\d_])", r"\1 ", text)


def _extract_generated_toc_nodes(
    media_id: int,
    db: MediaNavigationDb,
    media: dict[str, Any],
) -> list[dict[str, Any]]:
    media_type = str(media.get("type") or "").strip().lower()
    if media_type in {"audio", "video"}:
        return []

    content = _get_media_text(media_id=media_id, media=media, db=db)
    if not content.strip():
        return []

    # lgtm[py/polynomial-redos]: TOC parsing is bounded to a fixed window before matching.
    marker = _TOC_MARKER_RE.search(content[: min(len(content), 50_000)])
    if not marker:
        return []

    toc_window_end = min(len(content), marker.end() + 35_000)
    toc_segment = content[marker.end() : toc_window_end]

    # lgtm[py/polynomial-redos]: raw_entries is populated from bounded splitlines, not repeated regex over full content.
    raw_entries: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    last_page: int | None = None
    non_monotonic_count = 0

    pending_title = ""
    table_entries = 0
    for raw_line in toc_segment.splitlines():
        if table_entries >= 3 and re.match(r"^#{1,6}\s+", raw_line.strip()):
            break
        line = _clean_navigation_title(re.sub(r"\.{2,}", " ", _toc_row_text(raw_line)))
        if not line:
            continue

        # lgtm[py/polynomial-redos]: TOC entries are matched one cleaned line at a time from a bounded window.
        line_match = _TOC_ENTRY_RE.match(line)
        if not line_match:
            if re.match(r"^\d{1,3}[.)]\s+", line):
                pending_title = line
                continue
            if pending_title and len(pending_title) + len(line) < 240:
                pending_title += " " + line
                continue
            if len(raw_entries) >= 6 and _HEADING_STYLE_TITLE_RE.match(line):
                # We likely crossed from the TOC block into body headings.
                break
            continue

        title = _clean_navigation_title((pending_title + " " if pending_title else "") + line_match.group("title"))
        pending_title = ""
        page = _to_int(line_match.group("page"))
        if not title or page is None or page < 1:
            continue
        if title.lower() in {"contents", "table of contents"}:
            continue
        if not _is_plausible_generated_toc_title(title):
            continue

        dedupe_key = (title.lower(), page)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        if last_page is not None and page < last_page:
            non_monotonic_count += 1
        last_page = page
        raw_entries.append((title, page))
        if raw_line.strip().startswith("|"):
            table_entries += 1
        if len(raw_entries) >= 800:
            break

    if len(raw_entries) < 3:
        return []

    if non_monotonic_count > max(2, len(raw_entries) // 3):
        logger.debug(
            "Generated TOC parse rejected for media_id={} due to page-order quality (entries={}, non_monotonic={})",
            media_id,
            len(raw_entries),
            non_monotonic_count,
        )
        return []

    entries: list[tuple[str, int, int]] = []
    grouped_chapters = any(
        re.match(r"^(?:section|part)\s+(?:\d+|[IVXLCDM]+)\b", title, re.I) for title, _page in raw_entries
    )
    for title, page in raw_entries:
        level = _infer_generated_toc_level(title)
        if grouped_chapters:
            level = (
                1
                if re.match(r"^(?:section|part)\s+", title, re.I)
                else (
                    2
                    if re.match(r"^(?:chapter\s+)?\d+[.)]?\s+", title, re.I)
                    else 3 if entries and entries[-1][2] >= 2 else 1
                )
            )
        if level == 2 and _TOC_SECONDARY_LEVEL_RE.match(title):
            prior_top_title = next(
                (entry_title for entry_title, _entry_page, entry_level in reversed(entries) if entry_level == 1),
                None,
            )
            if prior_top_title and _TOC_UNNUMBERED_TOP_LEVEL_RE.match(prior_top_title):
                # Appendix-style "A. ..." entries often follow unnumbered top-level items.
                level = 1
        entries.append((title, page, level))

    nodes: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    sibling_counts: dict[str | None, int] = defaultdict(int)

    for idx, (title, page, raw_level) in enumerate(entries):
        level = max(1, min(8, raw_level))
        while stack and stack[-1][0] >= level:
            stack.pop()

        parent_id = stack[-1][1] if stack else None
        order = sibling_counts[parent_id]
        sibling_counts[parent_id] += 1
        node_id = f"generated_toc:{idx}"
        nodes.append(
            {
                "id": node_id,
                "parent_id": parent_id,
                "level": level,
                "title": title,
                "order": order,
                "path_label": None,
                "target_type": "page",
                "target_start": page,
                "target_end": None,
                "target_href": None,
                "source": "generated_toc",
                "confidence": 0.85,
            }
        )
        stack.append((level, node_id))

    return _preorder_with_path_labels(nodes)


def _extract_generated_chunk_nodes(content: str) -> list[dict[str, Any]]:
    if not content.strip():
        return []

    nodes: list[dict[str, Any]] = []
    content_len = len(content)
    cursor = 0
    order = 0

    while cursor < content_len:
        while cursor < content_len and content[cursor].isspace():
            cursor += 1
        if cursor >= content_len:
            break

        start = cursor
        upper_bound = min(content_len, start + 2200)
        split_at = content.rfind("\n\n", start + 350, upper_bound)
        if split_at == -1:
            split_at = content.rfind(". ", start + 350, upper_bound)
            if split_at != -1:
                split_at += 1
        if split_at == -1 or split_at <= start:
            split_at = upper_bound

        end = max(start + 1, split_at)
        excerpt = _WS_RE.sub(" ", content[start:end]).strip()
        if not excerpt:
            cursor = end
            continue

        title = _clean_navigation_title(excerpt[:112].rstrip())
        if len(title) > 96:
            title = f"{title[:96].rstrip()}..."
        if not title or _is_noisy_navigation_title(title):
            title = f"Generated Section {order + 1}"

        nodes.append(
            {
                "id": f"generated:chunk:{order}",
                "parent_id": None,
                "level": 1,
                "title": title or f"Generated Section {order + 1}",
                "order": order,
                "path_label": None,
                "target_type": "char_range",
                "target_start": start,
                "target_end": end,
                "target_href": None,
                "source": "generated",
                "confidence": 0.3,
            }
        )
        order += 1
        cursor = end

    return _preorder_with_path_labels(nodes)


def _extract_generated_fallback_nodes(
    media_id: int,
    db: MediaNavigationDb,
    media: dict[str, Any],
) -> list[dict[str, Any]]:
    content = _get_media_text(media_id=media_id, media=media, db=db)
    if not content.strip():
        return []

    heading_nodes = _extract_generated_heading_nodes(content)
    if heading_nodes:
        return heading_nodes
    return _extract_generated_chunk_nodes(content)


def _stored_offsets_fit_text(media_id: int, db: MediaNavigationDb, media: dict[str, Any]) -> bool:
    """Stored sections belong to the text they were cut from, never to a later edit of it."""
    text = _get_media_text(media_id, media, db)
    # Chunks are always cut from the item's own text. An edited version differs from it.
    content_hash = media.get("content_hash")
    if content_hash and hashlib.sha256(text.encode("utf-8")).hexdigest() != content_hash:
        return False
    try:
        last_end = get_last_chunk_end(db, media_id)
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.debug("Failed to read the end of the stored chunks")
        return True
    # Editing or rolling back an item replaces its text and keeps the old chunks until they are rebuilt.
    # ponytail: an edit that keeps the exact length passes; store the text's hash with the chunks to catch it.
    return last_end is None or (last_end <= len(text) and not text[last_end:].strip())


async def _select_source_nodes(
    media_id: int,
    db: MediaNavigationDb,
    media: dict[str, Any],
    include_generated_fallback: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    source_order_used: list[str] = []
    sparse_pdf_candidate: list[dict[str, Any]] | None = None
    for source in NAVIGATION_SOURCE_PRIORITY:
        source_order_used.append(source)
        if source == "pdf_outline":
            nodes = await _extract_pdf_outline_nodes(media_id, db, media)
            if nodes and _is_sparse_pdf_outline(nodes):
                sparse_pdf_candidate = nodes
                logger.debug("Navigation source pdf_outline produced sparse structure; trying fallback sources")
                continue
        elif source == "generated_toc":
            nodes = _extract_generated_toc_nodes(media_id, db, media)
        elif source == "document_structure_index":
            nodes = _extract_document_structure_nodes(media_id, db)
        elif source == "transcript_segment":
            nodes = _extract_transcript_segment_nodes(media_id, db, media)
        else:
            nodes = _extract_chunk_metadata_nodes(media_id, db)
        if nodes and nodes[0]["target_type"] == "char_range" and not _stored_offsets_fit_text(media_id, db, media):
            continue
        if nodes:
            return nodes, source_order_used

    if include_generated_fallback:
        source_order_used.append("generated")
        generated_nodes = _extract_generated_fallback_nodes(media_id, db, media)
        if generated_nodes:
            return generated_nodes, source_order_used
        logger.debug("Generated fallback requested but produced no nodes")
    if sparse_pdf_candidate:
        return sparse_pdf_candidate, source_order_used
    return [], source_order_used


def _find_navigation_node(nodes: list[MediaNavigationNode], node_id: str) -> MediaNavigationNode | None:
    for node in nodes:
        if node.id == node_id:
            return node
    return None


def load_navigation_document(media_id: int, media: dict[str, Any], db: MediaNavigationDb) -> dict[str, Any]:
    """Bind each request's content, metadata and cache identity to one version."""
    try:
        latest_doc = get_document_version(
            db,
            media_id=media_id,
            version_number=None,
            include_content=True,
        )
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        logger.debug("Failed to fetch latest document version")
        latest_doc = None

    return {**media, "_navigation_document": latest_doc if isinstance(latest_doc, dict) else None}


def _navigation_document_revision(media: dict[str, Any]) -> str:
    document = media.get("_navigation_document") or {}
    revision = {key: document.get(key) for key in (
        "id", "uuid", "version_number", "version", "last_modified", "safe_metadata",
    )}
    revision["content_hash"] = hashlib.sha256(str(document.get("content") or "").encode("utf-8")).hexdigest()
    return hashlib.sha256(json.dumps(revision, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _get_media_text(media_id: int, media: dict[str, Any], db: MediaNavigationDb) -> str:
    if "_navigation_document" not in media:
        media = load_navigation_document(media_id, media, db)
    latest_doc = media.get("_navigation_document")
    if latest_doc:
        content = latest_doc.get("content")
        if isinstance(content, str) and content:
            return content

    media_type = str(media.get("type") or "").strip().lower()
    if media_type in {"audio", "video"}:
        try:
            transcript = get_latest_transcription(db, media_id)
        except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
            logger.debug("Failed to fetch latest transcript")
            transcript = None
        if isinstance(transcript, str) and transcript:
            return transcript

    media_content = media.get("content")
    return media_content if isinstance(media_content, str) else ""


def _slice_text(content: str, start: int | None, end: int | None) -> str:
    if not content:
        return ""
    text_len = len(content)
    safe_start = 0 if start is None else max(0, min(text_len, int(start)))
    safe_end = text_len if end is None else max(0, min(text_len, int(end)))
    if safe_end <= safe_start:
        return ""
    return content[safe_start:safe_end]


def _derive_content_span(
    node: MediaNavigationNode,
    all_nodes: list[MediaNavigationNode],
    media: dict[str, Any],
    db: MediaNavigationDb,
    media_id: int,
    content_length: int,
    content: str | None = None,
) -> tuple[int, int] | None:
    if content is None and node.target_type == "page":
        content = _get_media_text(media_id, media, db)
    return resolve_navigation_span(
        node.model_dump(),
        [item.model_dump() for item in all_nodes],
        get_media_page_map(media, content or "", db) if node.target_type == "page" else [],
        content_length,
        content=content,
    )


def _detect_intrinsic_format(text: str) -> str:
    if not text:
        return "plain"
    if _contains_html_tag_linear(text):
        return "html"
    if _contains_markdown_hint(text):
        return "markdown"
    return "plain"


def _html_to_plain(html_text: str) -> str:
    no_tags = _strip_html_tags_linear(html_text or "")
    return html_lib.unescape(no_tags)


def _plain_to_html(plain_text: str) -> str:
    escaped = html_lib.escape(plain_text or "")
    if not escaped:
        return "<p></p>"
    paragraphs = [p.replace("\n", "<br/>") for p in escaped.split("\n\n")]
    return "".join(f"<p>{p}</p>" for p in paragraphs)


def _markdown_to_html(markdown_text: str) -> str:
    if not markdown_text:
        return "<p></p>"
    try:
        from importlib import import_module

        markdown_lib = import_module("markdown")

        rendered = markdown_lib.markdown(markdown_text, extensions=["extra", "sane_lists"])
    except Exception:  # noqa: BLE001 - preserve optional source fallback on parser/backend failures
        rendered = _plain_to_html(markdown_text)
    return rendered or "<p></p>"


def _build_content_variants(selected_text: str) -> tuple[dict[str, str], list[str]]:
    source_format = _detect_intrinsic_format(selected_text)
    variants: dict[str, str] = {}
    intrinsic: list[str] = ["plain"]

    if source_format == "html":
        variants["html"] = selected_text
        variants["plain"] = _html_to_plain(selected_text)
        intrinsic = ["plain", "html"]
    elif source_format == "markdown":
        variants["markdown"] = selected_text
        variants["plain"] = selected_text
        intrinsic = ["plain", "markdown"]
    else:
        variants["plain"] = selected_text
        intrinsic = ["plain"]

    if "plain" not in variants:
        variants["plain"] = selected_text
    return variants, intrinsic


def _resolve_requested_content(
    requested_format: str,
    variants: dict[str, str],
    intrinsic_formats: list[str],
) -> tuple[str, str]:
    if requested_format == "auto":
        for candidate in ("html", "markdown", "plain"):
            if candidate in intrinsic_formats:
                return candidate, variants.get(candidate, variants.get("plain", ""))
        return "plain", variants.get("plain", "")

    if requested_format in intrinsic_formats and requested_format in variants:
        return requested_format, variants.get(requested_format, "")

    if requested_format == "html":
        if "html" not in variants:
            if "markdown" in variants:
                variants["html"] = _markdown_to_html(variants.get("markdown", ""))
            else:
                variants["html"] = _plain_to_html(variants.get("plain", ""))
        return "html", variants.get("html", "")

    if requested_format == "markdown":
        if "markdown" not in variants:
            if "html" in variants and "plain" not in variants:
                variants["plain"] = _html_to_plain(variants.get("html", ""))
            variants["markdown"] = variants.get("plain", "")
        return "markdown", variants.get("markdown", "")

    return "plain", variants.get("plain", "")


def _build_navigation_content_cache_key(
    media_id: int,
    media: dict[str, Any],
    node_id: str,
    navigation_version: str,
    params: MediaNavigationContentQueryParams,
) -> str:
    media_version = _to_int(media.get("version")) or 0
    return (
        f"cache:/api/v1/media/{media_id}/navigation/{node_id}/content:"
        f"cv:{NAVIGATION_CACHE_VERSION}:"
        f"mv:{media_version}:"
        f"nav:{navigation_version}:"
        f"fmt:{params.format}:"
        f"alts:{int(bool(params.include_alternates))}"
    )


def _navigation_metadata(media: dict[str, Any]) -> dict[str, Any]:
    document = media.get("_navigation_document")
    metadata = document.get("safe_metadata") if document else media.get("safe_metadata") or media.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (TypeError, ValueError):
            return {}
    return metadata if isinstance(metadata, dict) else {}


def get_media_page_map(
    media: dict[str, Any],
    content: str,
    db: MediaNavigationDb | None = None,
) -> list[dict[str, Any]]:
    """Read optional safe metadata without accepting malformed page locations."""
    if "_navigation_document" not in media and db is not None and media.get("id") is not None:
        media = load_navigation_document(media["id"], media, db)
    return page_map_for_content(_navigation_metadata(media), content)


async def load_navigation_sections(media_id: int, db: MediaNavigationDb) -> dict[str, Any]:
    """Load the same navigation snapshot used by the reader for an owned Media DB."""
    media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        raise ValueError("media_not_found")
    media = load_navigation_document(media_id, media, db)
    raw_nodes, sources = await _select_source_nodes(media_id, db, media, include_generated_fallback=False)
    nodes = _materialize_navigation_nodes(raw_nodes)
    content = _get_media_text(media_id, media, db)
    return {
        "nodes": [node.model_dump() for node in nodes],
        "navigation_version": _compute_navigation_version(
            media_id=media_id, media=media, source_order_used=sources, nodes=nodes,
            source_revision=navigation_source_revision(db, media_id, media),
        ),
        "content": content,
        "page_map": get_media_page_map(media, content, db),
    }
