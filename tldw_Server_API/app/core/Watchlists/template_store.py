"""Versioned file storage for Watchlist output templates.

A compact <name>.meta.json index publishes immutable revision bodies together.
Raw Markdown/HTML and older sidecars remain readable until their next save.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_mode
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.exceptions import (
    InvalidTemplateFormatError,
    InvalidTemplateNameError,
    InvalidTemplatePathError,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

_SLUG_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_SUPPORTED_SUFFIXES = {".md", ".html"}
_BODY_DIGEST = re.compile(r"[0-9a-f]{64}")
_TEMPLATE_PATH_ERROR = "Template path must stay within the watchlist template directory"
_INVALID_TEMPLATE_NAME_ERROR = "Template name must match ^[A-Za-z0-9_\\-]{1,64}$"
_INVALID_TEMPLATE_FORMAT_ERROR = "Template format must be 'md' or 'html'"


@dataclass
class TemplateRecord:
    name: str
    format: str
    content: str
    description: str | None
    updated_at: str
    version: int = 1
    history_count: int = 0
    available_versions: list[int] | None = None
    composer_ast: dict[str, Any] | None = None
    composer_schema_version: str | None = None
    composer_sync_hash: str | None = None
    composer_sync_status: str | None = None
    is_published: bool = False
    read_only: bool = False


@dataclass
class TemplateVersionRecord:
    version: int
    format: str
    description: str | None
    updated_at: str
    is_current: bool


class TemplateNotFoundError(FileNotFoundError):
    """Raised when a requested template does not exist."""


class TemplateExistsError(FileExistsError):
    """Raised when creating a template that already exists and overwrite=False."""


class TemplateVersionNotFoundError(LookupError):
    """Raised when a requested template version does not exist."""


class PublishedTemplateError(PermissionError):
    """Published templates may only change with a deployment."""


def _resolved_dir(owner_id: int | None = None) -> Path:
    """Keep every file involved in a publication inside the same owner directory."""
    configured = os.getenv("WATCHLIST_TEMPLATE_DIR") or settings.get("WATCHLIST_TEMPLATE_DIR")
    if configured:
        base = Path(configured)
    else:
        base = (
            Path(__file__).resolve().parent.parent.parent.parent / "Config_Files" / "templates" / "watchlists"
        )
    if not is_single_user_mode():
        if type(owner_id) is not int or owner_id <= 0:
            raise InvalidTemplatePathError("A positive template owner ID is required")
        owners = base.resolve() / ".owners"
        base = owners / str(owner_id)
        if owners.is_symlink() or base.is_symlink():
            raise InvalidTemplatePathError(_TEMPLATE_PATH_ERROR)
    try:
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
    except Exception as exc:
        logger.error(f"Failed to ensure watchlist template directory {base}: {exc}")
        raise
    return base


def _assert_within_base(path: Path, base: Path) -> None:
    """Validate that a path stays within the base directory.

    Args:
        path: The path to validate (may be relative or absolute).
        base: The base directory that must contain the path.

    Raises:
        InvalidTemplatePathError: If the resolved path escapes the base directory.
    """
    # Ensure that any path derived from user input stays within the base directory.
    # Using only `path.name` prevents directory traversal via subdirectories.
    resolved_base = base.resolve()
    candidate = path.resolve()
    try:
        # Ensure the candidate path is within the resolved base directory
        candidate.relative_to(resolved_base)
    except ValueError as err:
        raise InvalidTemplatePathError(_TEMPLATE_PATH_ERROR) from err


def _template_path(name: str, fmt: str, base: Path) -> Path:
    """Construct and validate a template file path.

    Args:
        name: Template name (sanitized).
        base: Resolved template directory.
        fmt: Format ("md" or "html").

    Returns:
        Validated path within the template directory.

    Raises:
        InvalidTemplateNameError: If the name is invalid.
        InvalidTemplatePathError: If the path escapes the base directory.
    """
    name = _sanitize_name(name)
    fmt = fmt.lower()
    suffix = ".md" if fmt == "md" else ".html"
    path = base / f"{name}{suffix}"
    _assert_within_base(path, base)
    return path


def _meta_path(name: str, base: Path) -> Path:
    """Construct and validate a metadata file path.

    Args:
        name: Template name (sanitized).
        base: Resolved template directory.

    Returns:
        Validated path to the .meta.json file within the template directory.

    Raises:
        InvalidTemplateNameError: If the name is invalid.
        InvalidTemplatePathError: If the path escapes the base directory.
    """
    name = _sanitize_name(name)
    path = base / f"{name}.meta.json"
    _assert_within_base(path, base)
    return path


def _load_metadata(meta_file: Path) -> dict[str, Any]:
    try:
        raw = json.loads(meta_file.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid Watchlist template metadata in {meta_file.name}")
    if "current" in raw:
        history = raw.get("history")
        if not isinstance(history, list) or not all(
            isinstance(entry, dict)
            and type(entry.get("version")) is int
            and entry["version"] > 0
            and entry.get("format") in ("md", "html")
            and isinstance(entry.get("updated_at"), str)
            and isinstance(entry.get("body"), str)
            and _BODY_DIGEST.fullmatch(entry["body"])
            for entry in [raw["current"], *history]
        ):
            raise ValueError(f"Invalid Watchlist revision index in {meta_file.name}")
    return raw


def _safe_int(value: Any, default: int = 1) -> int:
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def _load_history(meta: dict[str, Any]) -> list[dict[str, Any]]:
    raw = meta.get("history")
    if not isinstance(raw, list):
        return []
    if "current" in meta:
        return raw
    history: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        version = _safe_int(entry.get("version"), default=0)
        fmt = str(entry.get("format") or "").lower()
        content = entry.get("content")
        if version <= 0 or fmt not in {"md", "html"} or not isinstance(content, str):
            continue
        history.append(
            {
                "version": version,
                "format": fmt,
                "content": content,
                "description": (
                    str(entry.get("description"))
                    if entry.get("description") is not None
                    else None
                ),
                "updated_at": (
                    str(entry.get("updated_at"))
                    if entry.get("updated_at") is not None
                    else datetime.now(timezone.utc).isoformat()
                ),
            }
        )
    history.sort(key=lambda item: item["version"])
    return history


def _atomic_write(path: Path, data: bytes) -> None:
    """Flush the staged bytes and directory entry in publication order."""
    fd, temporary_name = tempfile.mkstemp(dir=path.parent)
    staging = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        staging.unlink(missing_ok=True)


def _save_metadata(path: Path, metadata: dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(metadata, ensure_ascii=False).encode("utf-8"))


def _revision_path(name: str, digest: str, base: Path) -> Path:
    path = base / f".{name}.{digest}.rev"
    _assert_within_base(path, base)
    return path


def _stage_body(name: str, data: bytes, base: Path) -> str:
    """Readers holding an obsolete index can never open different bytes."""
    digest = hashlib.sha256(data).hexdigest()
    path = _revision_path(name, digest, base)
    if not path.is_file():
        _atomic_write(path, data)
    return digest


def _template_lock(name: str, base: Path, *, timeout: float = 60) -> FileLock:
    # Lazy: core.Infrastructure eagerly loads DB_Management code at import.
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

    path = base / f".{name}.lock"
    _assert_within_base(path, base)
    return FileLock(path, timeout=timeout)


def _sanitize_name(name: str) -> str:
    if not _SLUG_RE.fullmatch(name):
        raise InvalidTemplateNameError(_INVALID_TEMPLATE_NAME_ERROR)
    return name


_VALID_COMPOSER_SYNC_STATUSES = {"in_sync", "needs_repair", "recovered_from_code"}


def _load_composer_metadata(meta: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, str | None, str | None]:
    composer_ast_raw = meta.get("composer_ast")
    composer_ast = composer_ast_raw if isinstance(composer_ast_raw, dict) else None

    composer_schema_version_raw = meta.get("composer_schema_version")
    composer_schema_version = (
        str(composer_schema_version_raw)
        if composer_schema_version_raw is not None
        else None
    )

    composer_sync_hash_raw = meta.get("composer_sync_hash")
    composer_sync_hash = (
        str(composer_sync_hash_raw)
        if composer_sync_hash_raw is not None
        else None
    )

    composer_sync_status_raw = meta.get("composer_sync_status")
    composer_sync_status = (
        str(composer_sync_status_raw)
        if str(composer_sync_status_raw) in _VALID_COMPOSER_SYNC_STATUSES
        else None
    )

    return composer_ast, composer_schema_version, composer_sync_hash, composer_sync_status


_BUILTIN_BRIEFING_MARKDOWN = """\
# {{ title }}

**Generated:** {{ generated_at }}
**Job:** {{ job_name }} | **Run:** {{ run_id }}

---

{% for item in items %}
## {{ item.title or 'Untitled' }}

{% if item.llm_summary %}{{ item.llm_summary }}{% elif item.summary %}{{ item.summary }}{% endif %}

{% if item.url %}[Read more]({{ item.url }}){% endif %}
{% if item.published_at %}*Published: {{ item.published_at }}*{% endif %}

---

{% endfor %}

*{{ items | length }} item(s) in this briefing.*
"""

_BUILTIN_NEWSLETTER_MARKDOWN = """\
# {{ title }}

> Curated newsletter — {{ generated_at }}

{% for item in items %}
### {{ loop.index }}. {{ item.title or 'Untitled' }}

{% if item.llm_summary %}{{ item.llm_summary }}{% elif item.summary %}{{ item.summary }}{% endif %}

{% if item.url %}[Link]({{ item.url }}){% endif %}

{% endfor %}
"""

_BUILTIN_MECE_MARKDOWN = """\
# {{ title }} — MECE Categorized

**Generated:** {{ generated_at }}

{% set categorized = {} %}
{% for item in items %}
{% set cat = item.tags[0] if item.tags else 'Uncategorized' %}
{% if cat not in categorized %}{% set _ = categorized.update({cat: []}) %}{% endif %}
{% set _ = categorized[cat].append(item) %}
{% endfor %}

{% for category, cat_items in categorized.items() %}
## {{ category }}

{% for item in cat_items %}
- **{{ item.title or 'Untitled' }}** {% if item.url %}([link]({{ item.url }})){% endif %}
  {% if item.llm_summary %}{{ item.llm_summary }}{% elif item.summary %}{{ item.summary }}{% endif %}
{% endfor %}

{% endfor %}
"""

_BUILTIN_NEWSLETTER_HTML = """\
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>{{ title }}</title></head>
<body>
<h1>{{ title }}</h1>
<p><em>Generated: {{ generated_at }}</em></p>
<hr>
{% for item in items %}
<h2>{{ item.title or 'Untitled' }}</h2>
{% if item.llm_summary %}<p>{{ item.llm_summary }}</p>{% elif item.summary %}<p>{{ item.summary }}</p>{% endif %}
{% if item.url %}<p><a href="{{ item.url }}">Read more</a></p>{% endif %}
{% if item.published_at %}<p><small>Published: {{ item.published_at }}</small></p>{% endif %}
<hr>
{% endfor %}
<p><em>{{ items | length }} item(s)</em></p>
</body>
</html>
"""

_BUILTIN_CTI_OSINT_REPORT_MARKDOWN = """\
# {{ title }}

**Generated:** {{ generated_at }}
**Job:** {{ job_name }} | **Run:** {{ run_id }}
{% set report_data = report | default({}) %}
{% set readiness = report_data.readiness | default({}) %}
{% set source_summary = report_data.source_summary | default({}) %}
{% set evidence_items = report_data.included_items | default(items) %}
{% set excluded_items = report_data.excluded_items | default([]) %}

## Executive summary

Report readiness: {{ readiness.state | default('unknown') }}{% if readiness.score is defined %} ({{ readiness.score }}/100){% endif %}

- Included evidence: {{ report_data.included_count | default(evidence_items | length) }}
- Alert matches: {{ report_data.alert_count | default(0) }}
- Unique sources: {{ source_summary.unique_source_count | default(0) }}
- Missing provenance: {{ source_summary.missing_source_count | default(0) }}

{% if readiness.warnings | default([]) %}
## Evidence caveats

{% for warning in readiness.warnings %}
- {{ warning.message | default(warning.code | default('Evidence warning')) }}
{% endfor %}
{% endif %}

## Key findings

{% for item in evidence_items %}
### {{ loop.index }}. {{ item.title or 'Untitled' }}

{% if item.summary %}{{ item.summary }}{% elif item.llm_summary %}{{ item.llm_summary }}{% endif %}

- Source: {{ item.source_name | default('Unknown source') }}
{% if item.published_at %}- Published: {{ item.published_at }}{% endif %}
{% if item.url %}- Link: {{ item.url }}{% endif %}

{% if item.alerts | default([]) %}
Alert evidence:
{% for alert in item.alerts %}
- {{ alert.rule_name | default('Alert') }} ({{ alert.severity | default('unknown') }}){% if alert.matched_text %}: {{ alert.matched_text }}{% endif %}
{% endfor %}
{% else %}
Alert evidence: none captured.
{% endif %}

{% endfor %}

## Evidence table

| Update | Source | Published | Alerts | Link |
| --- | --- | --- | --- | --- |
{% for item in evidence_items %}
| {{ item.title or 'Untitled' }} | {{ item.source_name | default('Unknown source') }} | {{ item.published_at | default('-') }} | {{ item.alerts | default([]) | length }} | {{ item.url | default('-') }} |
{% endfor %}

## Excluded trail

{% if excluded_items %}
{% for item in excluded_items %}
- {{ item.title or ('Update #' ~ item.id) }} - {{ item.reason | default('excluded') }}
{% endfor %}
{% else %}
No excluded updates captured.
{% endif %}
"""

_BUILTIN_NEWS_BRIEFING_MARKDOWN = """\
# {{ title }}

**Generated:** {{ generated_at }}
{% set report_data = report | default({}) %}
{% set readiness = report_data.readiness | default({}) %}
{% set source_summary = report_data.source_summary | default({}) %}
{% set evidence_items = report_data.included_items | default(items) %}
{% set excluded_items = report_data.excluded_items | default([]) %}

## What changed

{% for item in evidence_items %}
### {{ loop.index }}. {{ item.title or 'Untitled' }}

{% if item.summary %}{{ item.summary }}{% elif item.llm_summary %}{{ item.llm_summary }}{% endif %}

{% if item.published_at %}Published: {{ item.published_at }}{% endif %}
{% if item.url %}[Follow up]({{ item.url }}){% endif %}

{% endfor %}

## Timeline and recency

- Report readiness: {{ readiness.state | default('unknown') }}{% if readiness.score is defined %} ({{ readiness.score }}/100){% endif %}
- Included updates: {{ report_data.included_count | default(evidence_items | length) }}
- Generated at: {{ generated_at }}

{% if readiness.warnings | default([]) %}
## Evidence caveats

{% for warning in readiness.warnings %}
- {{ warning.message | default(warning.code | default('Evidence warning')) }}
{% endfor %}
{% endif %}

## Source diversity

- Unique sources: {{ source_summary.unique_source_count | default(0) }}
- Missing provenance: {{ source_summary.missing_source_count | default(0) }}

## Follow-up links

{% for item in evidence_items %}
{% if item.url %}- [{{ item.title or 'Untitled' }}]({{ item.url }}){% endif %}
{% endfor %}

## Excluded trail

{% if excluded_items %}
{% for item in excluded_items %}
- {{ item.title or ('Update #' ~ item.id) }} - {{ item.reason | default('excluded') }}
{% endfor %}
{% else %}
No excluded updates captured.
{% endif %}
"""

_BUILTIN_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "briefing_markdown": ("md", _BUILTIN_BRIEFING_MARKDOWN, "Default markdown briefing template"),
    "newsletter_markdown": ("md", _BUILTIN_NEWSLETTER_MARKDOWN, "Default markdown newsletter template"),
    "mece_markdown": ("md", _BUILTIN_MECE_MARKDOWN, "Default MECE categorized briefing template"),
    "newsletter_html": ("html", _BUILTIN_NEWSLETTER_HTML, "Default HTML newsletter template"),
    "cti_osint_report_markdown": (
        "md",
        _BUILTIN_CTI_OSINT_REPORT_MARKDOWN,
        "CTI/OSINT report template with readiness, alert evidence, provenance, and excluded trail",
    ),
    "news_briefing_markdown": (
        "md",
        _BUILTIN_NEWS_BRIEFING_MARKDOWN,
        "News briefing template with recency, source diversity, follow-up links, and evidence caveats",
    ),
}

_defaults_seeded = False


# These additional packaged templates historically lived in the same writable
# directory as custom files. Never publish the contents of that directory.
_PUBLISHED_TEMPLATES = {
    **_BUILTIN_TEMPLATES,
    "daily_md": ("md", """# {{ title }}

{% for item in items %}
{{ loop.index }}. {{ item.title }}
{% endfor %}
""", None),
    "grouped_briefing_markdown": ("md", """---
name: grouped_briefing_markdown
format: md
description: Grouped briefing with optional LLM summaries
---

# {{ title }}

Generated: {{ generated_at }}
Items: {{ item_count }}{% if has_groups %} | Groups: {{ group_count }}{% endif %}

{% if has_briefing_summary %}

## Executive Summary

{{ briefing_summary }}

---

{% endif %}

{% if has_groups %}
{% for group in groups %}

## {{ group.name }} ({{ group.item_count }} items)

{% if group.summary %}
> {{ group.summary }}

{% endif %}
{% for item in group.items %}

### {{ item.title }}

{{ item.url }}

{% if item.llm_summary is defined and item.llm_summary %}
{{ item.llm_summary }}
{% elif item.summary %}
{{ item.summary }}
{% endif %}

{% if item.published_at %}- Published: {{ item.published_at }}{% endif %}
{% if item.tags %}- Tags: {{ item.tags | join(", ") }}{% endif %}

{% endfor %}

---

{% endfor %}
{% else %}
{% for item in items %}

## {{ item.title }}

{{ item.url }}

{% if item.llm_summary is defined and item.llm_summary %}
{{ item.llm_summary }}
{% elif item.summary %}
{{ item.summary }}
{% endif %}

{% if item.published_at %}- Published: {{ item.published_at }}{% endif %}
{% if item.tags %}- Tags: {{ item.tags | join(", ") }}{% endif %}

---

{% endfor %}
{% endif %}
""", None),
    "reading_digest_suggestions": ("html", """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>{{ title }}</title>
  </head>
  <body>
    <h1>{{ title }}</h1>
    <p>Generated at: {{ generated_at }}</p>
    <h2>Digest items</h2>
    <ol>
      {% for item in items %}
      <li>
        <a href="{{ item.url }}">{{ item.title }}</a>{% if item.summary %} - {{ item.summary }}{% endif %}
      </li>
      {% endfor %}
    </ol>
    {% if suggestions %}
    <h2>Suggested reads</h2>
    <ol>
      {% for item in suggestions %}
      <li>
        <a href="{{ item.url }}">{{ item.title }}</a>{% if item.summary %} - {{ item.summary }}{% endif %}
      </li>
      {% endfor %}
    </ol>
    {% endif %}
  </body>
</html>
""", None),
}


def collections_seed_source() -> str:
    """Identify which catalogue may seed Collections or expose earlier imports."""
    return "watchlists_templates" if is_single_user_mode() else "watchlists_builtins"


def published_templates() -> list[TemplateRecord]:
    """Build fresh records exclusively from the release catalogue."""
    return [_published_record(name) for name in sorted(_PUBLISHED_TEMPLATES)]


def _published_record(name: str) -> TemplateRecord:
    fmt, content, description = _PUBLISHED_TEMPLATES[name]
    return TemplateRecord(
        name,
        fmt,
        content,
        description,
        "2026-12-12T00:00:00+00:00",
        available_versions=[1],
        is_published=True,
        read_only=not is_single_user_mode(),
    )


def _seed_defaults() -> None:
    global _defaults_seeded
    if not is_single_user_mode() or _defaults_seeded:
        return
    _defaults_seeded = True
    base = _resolved_dir()
    if not os.access(base, os.W_OK):
        return
    for name, (fmt, content, description) in _BUILTIN_TEMPLATES.items():
        if _meta_path(name, base).is_file() or _legacy_variants(name, base):
            continue
        try:
            save_template(name, fmt, content, description=description)
        except TemplateExistsError:
            continue
        except OSError as exc:
            logger.warning(f"Failed to seed built-in template {name}: {exc}")


def _legacy_variants(name: str, base: Path) -> list[Path]:
    variants = [_template_path(name, suffix[1:], base) for suffix in sorted(_SUPPORTED_SUFFIXES)]
    return [path for path in variants if path.is_file()]


def _current_header(meta: dict[str, Any], legacy: Path | None) -> dict[str, Any]:
    if "current" in meta:
        current: dict[str, Any] = meta["current"]
        return current
    if legacy is None:
        raise ValueError("Missing legacy template body")
    return {
        "version": _safe_int(meta.get("current_version")),
        "format": legacy.suffix[1:],
        "updated_at": datetime.fromtimestamp(legacy.stat().st_mtime, timezone.utc).isoformat(),
        "description": str(meta["description"]) if meta.get("description") is not None else None,
    }


def _archive_legacy(name: str, meta: dict[str, Any], legacy: Path) -> dict[str, Any]:
    """Stage independent, byte-preserving bodies before exposing their headers."""
    current = _current_header(meta, legacy)
    history = _load_history(meta)
    for entry in history:
        data = entry.pop("content").encode("utf-8")
        entry["body"] = _stage_body(name, data, legacy.parent)
    current["body"] = _stage_body(name, legacy.read_bytes(), legacy.parent)
    return {**meta, "current": current, "history": history}


def _read_state(name: str, base: Path) -> tuple[dict[str, Any], list[Path]]:
    index = _meta_path(name, base)
    try:
        meta = _load_metadata(index)
    except (OSError, ValueError):
        # Legacy readers could still open the raw template when a sidecar was damaged.
        # The presence of revision bodies makes inferring the committed version unsafe.
        variants = _legacy_variants(name, base)
        if variants and not any(index.parent.glob(f".{name}.*.rev")):
            return {}, variants
        raise
    variants = [] if "current" in meta else _legacy_variants(name, base)
    if "current" not in meta and not variants:
        raise TemplateNotFoundError(name)
    if len(variants) == 1 and meta.get("history") and os.access(index.parent, os.W_OK):
        # Inline history is expensive even for reads. Convert it once where possible.
        # Freshly installed read-only templates and a legacy reader racing a writer
        # can continue using the old snapshot.
        from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError

        try:
            with _template_lock(name, base, timeout=0):
                locked_meta = _load_metadata(index)
                if "current" in locked_meta:
                    return locked_meta, []
                locked_variants = _legacy_variants(name, base)
                if not locked_variants:
                    raise TemplateNotFoundError(name)
                if len(locked_variants) == 1 and locked_meta.get("history"):
                    locked_meta = _archive_legacy(name, locked_meta, locked_variants[0])
                    _save_metadata(index, locked_meta)
                    return locked_meta, []
                return locked_meta, locked_variants
        except TemplateNotFoundError:
            raise
        except (OSError, LockAcquisitionError) as exc:
            logger.debug("Serving legacy Watchlist template {} during upgrade: {}", name, exc)
    return meta, variants


def _record(
    name: str, meta: dict[str, Any], header: dict[str, Any], versions: list[int], content: str
) -> TemplateRecord:
    ast, schema, sync_hash, status = _load_composer_metadata(meta)
    return TemplateRecord(
        name=name,
        format=header["format"],
        content=content,
        description=header.get("description"),
        updated_at=header["updated_at"],
        version=header["version"],
        history_count=len(versions) - 1,
        available_versions=versions,
        composer_ast=ast,
        composer_schema_version=schema,
        composer_sync_hash=sync_hash,
        composer_sync_status=status,
    )


def _file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    """Detect replacements and same-size, in-place edits without reading the body."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_SEED_CATALOG_EPOCH = 0
_SEED_CATALOG_EPOCH_LOCK = threading.Lock()


def _bump_seed_catalog_epoch() -> None:
    global _SEED_CATALOG_EPOCH
    with _SEED_CATALOG_EPOCH_LOCK:
        _SEED_CATALOG_EPOCH += 1


@functools.lru_cache(maxsize=16)
def _legacy_seed_files(directory: Path, directory_stamp: tuple[int, ...]) -> tuple[Path, ...]:
    """Discover legacy inputs and indexed .meta.json files only when the directory changes."""
    files = set()
    for path in directory.iterdir():
        if (path.suffix.lower() in _SUPPORTED_SUFFIXES or path.name.endswith(".meta.json")) and path.is_file():
            files.add(path)
            if path.suffix.lower() in _SUPPORTED_SUFFIXES:
                metadata = path.with_suffix(".meta.json")
                if metadata.is_file():
                    files.add(metadata)
    return tuple(sorted(files))


def seed_catalog_version() -> tuple[Any, ...]:
    """Track atomic revision publications and mutable legacy files independently.

    The store publishes immutable bodies by replacing the index, which changes
    the .meta.json inode (st_ino) and bumps the in-process catalog epoch even
    within the same filesystem timestamp tick.
    """
    _seed_defaults()
    directory = _resolved_dir().resolve()
    stamp = _file_stamp(directory)
    with _SEED_CATALOG_EPOCH_LOCK:
        epoch = _SEED_CATALOG_EPOCH
    return directory, stamp, epoch, tuple(_file_stamp(path) for path in _legacy_seed_files(directory, stamp))


def list_templates(*, owner_id: int | None = None) -> list[TemplateRecord]:
    _seed_defaults()
    base = _resolved_dir(owner_id)
    published = {} if is_single_user_mode() else _PUBLISHED_TEMPLATES
    names = sorted(
        {
            path.name.removesuffix(".meta.json") if path.name.endswith(".meta.json") else path.stem
            for path in base.iterdir()
            if (path.name.endswith(".meta.json") or path.suffix.lower() in _SUPPORTED_SUFFIXES) and path.is_file()
        }
    )
    records = published_templates() if published else []
    for name in names:
        if name in published:
            continue
        try:
            meta, variants = _read_state(name, base)
            history = _load_history(meta)
            entry_records = []
            for path in variants or (None,):
                current = _current_header(meta, path)
                versions = sorted({current["version"], *(e["version"] for e in history)})
                entry_records.append(_record(name, meta, current, versions, ""))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable Watchlist template {}: {}", name, exc)
            continue
        records.extend(entry_records)
    return sorted(records, key=lambda rec: rec.name)


def load_template(name: str, *, version: int | None = None, owner_id: int | None = None) -> TemplateRecord:
    _seed_defaults()
    name = _sanitize_name(name)
    if not is_single_user_mode() and name in _PUBLISHED_TEMPLATES:
        if version is not None and version != 1:
            raise TemplateVersionNotFoundError(f"{name}:{version}")
        return _published_record(name)
    base = _resolved_dir(owner_id)
    meta, variants = _read_state(name, base)
    legacy = variants[0] if variants else None
    try:
        current = _current_header(meta, legacy)
    except FileNotFoundError as exc:
        raise TemplateNotFoundError(name) from exc
    versions = {e["version"]: e for e in _load_history(meta)}
    versions[current["version"]] = current
    requested = _safe_int(version, default=current["version"])
    if requested not in versions:
        raise TemplateVersionNotFoundError(f"{name}:{requested}")
    selected = versions[requested]
    if legacy is not None and "content" in selected:
        content = selected["content"]
    else:
        path = legacy if legacy is not None else _revision_path(name, selected["body"], base)
        try:
            content = path.read_bytes().decode("utf-8")
        except FileNotFoundError as exc:
            if legacy is not None or _load_metadata(_meta_path(name, base)) != meta:
                raise TemplateNotFoundError(name) from exc
            raise
    return _record(name, meta, selected, sorted(versions), content)


def _composer_update(
    meta: dict[str, Any],
    ast: dict[str, Any] | None,
    schema: str | None,
    sync_hash: str | None,
    status: str | None,
) -> dict[str, Any]:
    """A code-only edit invalidates the previous visual composer representation."""
    old = _load_composer_metadata(meta)
    if all(value is None for value in (ast, schema, sync_hash, status)):
        return {"composer_sync_status": "needs_repair"} if any(value is not None for value in old) else {}
    old_ast, old_schema, old_hash, old_status = old
    return {
        "composer_ast": ast if ast is not None else old_ast,
        "composer_schema_version": schema if schema is not None else old_schema,
        "composer_sync_hash": sync_hash if sync_hash is not None else old_hash,
        "composer_sync_status": status if status in _VALID_COMPOSER_SYNC_STATUSES else old_status,
    }


def save_template(
    name: str,
    fmt: str,
    content: str,
    *,
    owner_id: int | None = None,
    description: str | None = None,
    overwrite: bool = False,
    composer_ast: dict[str, Any] | None = None,
    composer_schema_version: str | None = None,
    composer_sync_hash: str | None = None,
    composer_sync_status: str | None = None,
) -> TemplateRecord:
    name = _sanitize_name(name)
    fmt = fmt.lower()
    if fmt not in {"md", "html"}:
        raise InvalidTemplateFormatError(_INVALID_TEMPLATE_FORMAT_ERROR)
    if not is_single_user_mode() and name in _PUBLISHED_TEMPLATES:
        raise PublishedTemplateError(name)
    base = _resolved_dir(owner_id)
    with _template_lock(name, base):
        meta_path = _meta_path(name, base)
        existing_meta = _load_metadata(meta_path)
        indexed = "current" in existing_meta
        variants = [] if indexed else _legacy_variants(name, base)
        if (indexed or variants) and not overwrite:
            raise TemplateExistsError(name)

        if variants:
            # The legacy writer treated the most recently modified variant as current.
            legacy = max(variants, key=lambda path: path.stat().st_mtime)
            existing_meta = _archive_legacy(name, existing_meta, legacy)
        history = {entry["version"]: entry for entry in _load_history(existing_meta)}
        if indexed or variants:
            current = existing_meta["current"]
            history[current["version"]] = current
            next_version = max(history) + 1
        else:
            history = {}
            next_version = 1

        header = {
            "version": next_version,
            "format": fmt,
            "description": description,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        metadata = {
            "current": header,
            "history": [history[key] for key in sorted(history)],
            **_composer_update(
                existing_meta, composer_ast, composer_schema_version, composer_sync_hash, composer_sync_status
            ),
        }
        header["body"] = _stage_body(name, content.encode("utf-8"), base)
        _save_metadata(meta_path, metadata)
        _bump_seed_catalog_epoch()
        return _record(name, metadata, header, sorted({*history, next_version}), content)


def list_template_versions(name: str, *, owner_id: int | None = None) -> list[TemplateVersionRecord]:
    _seed_defaults()
    name = _sanitize_name(name)
    if not is_single_user_mode() and name in _PUBLISHED_TEMPLATES:
        record = _published_record(name)
        return [TemplateVersionRecord(1, record.format, record.description, record.updated_at, True)]
    base = _resolved_dir(owner_id)
    meta, variants = _read_state(name, base)
    try:
        current = _current_header(meta, variants[0] if variants else None)
    except FileNotFoundError as exc:
        raise TemplateNotFoundError(name) from exc
    headers = {entry["version"]: entry for entry in _load_history(meta)}
    headers[current["version"]] = current
    return [
        TemplateVersionRecord(
            version=version,
            format=entry["format"],
            description=entry.get("description"),
            updated_at=entry["updated_at"],
            is_current=version == current["version"],
        )
        for version, entry in sorted(headers.items())
    ]


def delete_template(name: str, *, owner_id: int | None = None) -> None:
    name = _sanitize_name(name)
    if not is_single_user_mode() and name in _PUBLISHED_TEMPLATES:
        raise PublishedTemplateError(name)
    base = _resolved_dir(owner_id)
    with _template_lock(name, base):
        variants = _legacy_variants(name, base)
        meta_path = _meta_path(name, base)
        if not variants and "current" not in _load_metadata(meta_path):
            raise TemplateNotFoundError(name)
        for legacy in variants:
            legacy.unlink()
        meta_path.unlink(missing_ok=True)
        _bump_seed_catalog_epoch()
        for path in base.glob(f".{name}.*.rev"):
            _assert_within_base(path, base)
            path.unlink()
