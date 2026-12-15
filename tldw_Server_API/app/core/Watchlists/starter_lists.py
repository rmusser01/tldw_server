"""Curated Watchlists starter feed catalog loader, validator, and annotation helpers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
import stat
import threading
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
import yaml

from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity
from tldw_Server_API.app.core.Utils.Utils import get_project_root
from tldw_Server_API.app.core.Watchlists.source_validation import SourceValidationError, validate_http_url
from tldw_Server_API.app.core.config_sections.watchlists import get_watchlists_starter_lists_file

STARTER_LISTS_ENV_VAR = "WATCHLISTS_STARTER_LISTS_FILE"
DEFAULT_STARTER_LISTS_REL_PATH = Path("tldw_Server_API") / "Config_Files" / "watchlist_starter_lists.yaml"

MAX_CATALOG_BYTES = 1024 * 1024  # 1 MiB
MAX_PACKS = 50
MAX_FEEDS_PER_PACK = 100
MAX_FEED_TAGS = 20

ALLOWED_STARTER_DOMAINS = frozenset({"general", "news", "cti_osint", "sports", "culture", "creator"})
ALLOWED_STARTER_SCHEDULES = frozenset({"daily", "weekdays", "hourly", "none"})
ALLOWED_STARTER_ICONS = frozenset(
    {
        "globe",
        "cpu",
        "flask-conical",
        "shield",
        "briefcase",
        "landmark",
        "code-2",
        "newspaper",
        "rss",
        "book-open",
        "sparkles",
        "radio",
    }
)
ALLOWED_STARTER_SOURCE_TYPES = frozenset({"rss", "site"})
ALLOWED_CONTENT_MODES = frozenset({"full", "summary"})

_PACK_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class StarterListsUnavailableError(RuntimeError):
    """Raised when the Watchlists starter catalog cannot be read or validated."""


def normalize_starter_url(url: str) -> str:
    """Normalize an HTTP(S) starter feed URL for deterministic matching and deduplication."""
    cleaned = validate_http_url(url, field_name="url")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise SourceValidationError(f"invalid_url: {exc}") from exc

    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    if not hostname:
        raise SourceValidationError("invalid_url_host")

    try:
        port = parts.port
    except ValueError as exc:
        raise SourceValidationError(f"invalid_url_port: {exc}") from exc

    host_part = f"[{hostname}]" if ":" in hostname else hostname
    is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host_part if (port is None or is_default_port) else f"{host_part}:{port}"

    if parts.username is not None:
        userinfo = parts.username if parts.password is None else f"{parts.username}:{parts.password}"
        netloc = f"{userinfo}@{netloc}"

    path = parts.path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _normalize_tag_list(tags: list[str], *, max_tags: int | None = None) -> list[str]:
    cleaned: list[str] = []
    for raw_tag in tags:
        trimmed = raw_tag.strip()
        if trimmed:
            cleaned.append(trimmed)
    deduped = list(dict.fromkeys(cleaned))
    if max_tags is not None and len(deduped) > max_tags:
        raise ValueError(f"at most {max_tags} tags are allowed")
    return deduped


class StarterListFeed(BaseModel):
    """Single feed entry within a curated Watchlists starter pack."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    url: str
    source_type: Literal["rss", "site"] = "rss"
    description: str = Field(default="", max_length=500)
    region: str | None = Field(default=None, max_length=100)
    language: str = Field(default="en", min_length=2, max_length=20)
    tags: list[str] = Field(default_factory=list)
    paywall_free: bool = True
    content_mode: Literal["full", "summary"] = "summary"
    last_verified_at: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        cleaned = validate_http_url(value, field_name="url")
        normalize_starter_url(cleaned)
        return cleaned

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str]) -> list[str]:
        return _normalize_tag_list(value, max_tags=MAX_FEED_TAGS)

    @field_validator("last_verified_at")
    @classmethod
    def _validate_last_verified_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _ISO_DATE_RE.fullmatch(value):
            raise ValueError("last_verified_at must use YYYY-MM-DD format")
        date.fromisoformat(value)
        return value


class StarterListPack(BaseModel):
    """Curated Watchlists starter pack definition."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., pattern=_PACK_ID_PATTERN)
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=500)
    domain: Literal["general", "news", "cti_osint", "sports", "culture", "creator"] = "news"
    default_objective: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list)
    recommended_schedule: Literal["daily", "weekdays", "hourly", "none"] = "daily"
    icon: str = "globe"
    feeds: list[StarterListFeed] = Field(..., min_length=1, max_length=MAX_FEEDS_PER_PACK)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: list[str]) -> list[str]:
        return _normalize_tag_list(value)

    @field_validator("icon")
    @classmethod
    def _validate_icon(cls, value: str) -> str:
        if value not in ALLOWED_STARTER_ICONS:
            raise ValueError("unsupported starter pack icon")
        return value

    @model_validator(mode="after")
    def _validate_unique_normalized_feed_urls(self) -> StarterListPack:
        seen: set[str] = set()
        for feed in self.feeds:
            norm = normalize_starter_url(feed.url)
            if norm in seen:
                raise ValueError("duplicate normalized feed URL within pack")
            seen.add(norm)
        return self


class StarterListsCatalog(BaseModel):
    """Top-level Watchlists starter packs YAML schema."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: Literal[1] = 1
    extends_default: bool = False
    packs: list[StarterListPack] = Field(..., max_length=MAX_PACKS)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _reject_bool_schema_version(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("schema_version must be integer 1")
        return value

    @model_validator(mode="after")
    def _validate_unique_pack_ids(self) -> StarterListsCatalog:
        seen: set[str] = set()
        for pack in self.packs:
            if pack.id in seen:
                raise ValueError("duplicate starter pack id")
            seen.add(pack.id)
        return self


_CacheKey = tuple[Path, int, Path | None, int | None]


@dataclass
class _StarterListsCacheState:
    key: _CacheKey | None = None
    value: StarterListsCatalog | None = None


_CACHE_LOCK = threading.Lock()
_CACHE_STATE = _StarterListsCacheState()


def _resolve_default_catalog_path() -> Path:
    return (Path(get_project_root()) / DEFAULT_STARTER_LISTS_REL_PATH).resolve()


def _resolve_configured_catalog_path() -> tuple[Path, bool]:
    raw = get_watchlists_starter_lists_file()
    if not raw:
        return _resolve_default_catalog_path(), False
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = Path(get_project_root()) / candidate
    return candidate.resolve(), True


def _stat_catalog_file(path: Path) -> int:
    try:
        st = path.stat()
    except OSError as exc:
        logger.warning("Starter lists catalog stat failed for {}: {}", path.name, type(exc).__name__)
        raise StarterListsUnavailableError("starter_lists_unavailable") from exc
    if not stat.S_ISREG(st.st_mode):
        logger.warning("Starter lists catalog is not a regular file: {}", path.name)
        raise StarterListsUnavailableError("starter_lists_unavailable")
    if st.st_size > MAX_CATALOG_BYTES:
        logger.warning("Starter lists catalog exceeds size limit ({} bytes): {}", st.st_size, path.name)
        raise StarterListsUnavailableError("starter_lists_unavailable")
    return st.st_mtime_ns


def _read_and_parse_yaml_file(path: Path) -> dict[str, Any]:
    _stat_catalog_file(path)
    try:
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > MAX_CATALOG_BYTES:
            logger.warning("Starter lists catalog exceeded byte limit during read: {}", path.name)
            raise StarterListsUnavailableError("starter_lists_unavailable")
        text = raw_bytes.decode("utf-8")
        data = yaml.safe_load(text)
    except StarterListsUnavailableError:
        raise
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        logger.warning("Starter lists catalog load failed for {}: {}", path.name, type(exc).__name__)
        raise StarterListsUnavailableError("starter_lists_unavailable") from exc

    if not isinstance(data, dict):
        logger.warning("Starter lists catalog top-level must be a mapping in {}", path.name)
        raise StarterListsUnavailableError("starter_lists_unavailable")
    return data


def _validate_catalog_payload(raw_data: dict[str, Any], path: Path) -> StarterListsCatalog:
    try:
        return StarterListsCatalog.model_validate(raw_data)
    except ValidationError as exc:
        locs = [tuple(str(part) for part in err.get("loc", ())) for err in exc.errors()[:5]]
        logger.warning(
            "Starter lists catalog schema validation failed for {} (error_count={}, locs={})",
            path.name,
            exc.error_count(),
            locs,
        )
        raise StarterListsUnavailableError("starter_lists_unavailable") from exc


def _merge_catalogs(default_catalog: StarterListsCatalog, override_catalog: StarterListsCatalog) -> StarterListsCatalog:
    override_by_id = {pack.id: pack for pack in override_catalog.packs}
    merged_packs: list[StarterListPack] = []
    seen_ids: set[str] = set()

    for pack in default_catalog.packs:
        merged_packs.append(override_by_id.get(pack.id, pack))
        seen_ids.add(pack.id)

    for pack in override_catalog.packs:
        if pack.id not in seen_ids:
            merged_packs.append(pack)
            seen_ids.add(pack.id)

    if len(merged_packs) > MAX_PACKS:
        logger.warning("Merged starter lists catalog exceeds MAX_PACKS ({})", len(merged_packs))
        raise StarterListsUnavailableError("starter_lists_unavailable")

    try:
        return StarterListsCatalog(
            schema_version=override_catalog.schema_version,
            extends_default=True,
            packs=merged_packs,
        )
    except ValidationError as exc:
        logger.warning("Merged starter lists catalog failed validation: {}", type(exc).__name__)
        raise StarterListsUnavailableError("starter_lists_unavailable") from exc


def clear_starter_lists_cache() -> None:
    """Clear the cached starter lists catalog (for tests and manual reloads)."""
    with _CACHE_LOCK:
        _CACHE_STATE.key = None
        _CACHE_STATE.value = None


def load_starter_lists_catalog(*, force_reload: bool = False) -> StarterListsCatalog:
    """Load, validate, and mtime-cache the Watchlists starter feed catalog."""
    with _CACHE_LOCK:
        resolved_path, is_override = _resolve_configured_catalog_path()
        try:
            primary_mtime_ns = _stat_catalog_file(resolved_path)

            if not force_reload and _CACHE_STATE.key is not None and _CACHE_STATE.value is not None:
                cached_path, cached_mtime_ns, cached_default_path, cached_default_mtime_ns = _CACHE_STATE.key
                if cached_path == resolved_path and cached_mtime_ns == primary_mtime_ns:
                    if cached_default_path is None:
                        return _CACHE_STATE.value
                    current_default_path = _resolve_default_catalog_path()
                    if current_default_path == cached_default_path:
                        current_default_mtime_ns = _stat_catalog_file(current_default_path)
                        if current_default_mtime_ns == cached_default_mtime_ns:
                            return _CACHE_STATE.value

            raw_primary = _read_and_parse_yaml_file(resolved_path)
            catalog = _validate_catalog_payload(raw_primary, resolved_path)

            default_path_for_key: Path | None = None
            default_mtime_for_key: int | None = None

            if is_override and catalog.extends_default:
                default_path = _resolve_default_catalog_path()
                default_mtime_ns = _stat_catalog_file(default_path)
                raw_default = _read_and_parse_yaml_file(default_path)
                default_catalog = _validate_catalog_payload(raw_default, default_path)
                catalog = _merge_catalogs(default_catalog, catalog)
                default_path_for_key = default_path
                default_mtime_for_key = default_mtime_ns

            _CACHE_STATE.key = (
                resolved_path,
                primary_mtime_ns,
                default_path_for_key,
                default_mtime_for_key,
            )
            _CACHE_STATE.value = catalog
            return catalog
        except StarterListsUnavailableError:
            _CACHE_STATE.key = None
            _CACHE_STATE.value = None
            raise


def get_starter_pack_by_id(catalog: StarterListsCatalog, pack_id: str) -> StarterListPack | None:
    """Return the starter pack matching ``pack_id``, or ``None`` if absent."""
    if not pack_id:
        return None
    for pack in catalog.packs:
        if pack.id == pack_id:
            return pack
    return None


def _safe_normalize_urls(urls: Iterable[str]) -> set[str]:
    normalized: set[str] = set()
    for raw_url in urls or ():
        if not isinstance(raw_url, str):
            continue
        try:
            normalized.add(normalize_starter_url(raw_url))
        except SourceValidationError:
            continue
    return normalized


def _pack_matches_query(pack: StarterListPack, query_lower: str) -> bool:
    query_identity = normalize_keyword_identity(query_lower)
    if (
        query_lower in pack.name.lower()
        or query_lower in pack.description.lower()
        or any(query_identity in normalize_keyword_identity(tag) for tag in pack.tags)
    ):
        return True
    for feed in pack.feeds:
        if (
            query_lower in feed.name.lower()
            or query_lower in feed.description.lower()
            or (feed.region is not None and query_lower in feed.region.lower())
            or any(query_identity in normalize_keyword_identity(tag) for tag in feed.tags)
        ):
            return True
    return False


def filter_and_annotate_starter_packs(
    catalog: StarterListsCatalog,
    *,
    domain: str | None = None,
    q: str | None = None,
    all_user_urls: Iterable[str] = (),
    watchlist_urls: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Filter starter packs and annotate feeds with user subscription and watchlist flags."""
    domain_filter = (domain or "").strip()
    query_filter = (q or "").strip().lower()
    all_norm = _safe_normalize_urls(all_user_urls)
    wl_norm = _safe_normalize_urls(watchlist_urls)

    results: list[dict[str, Any]] = []
    for pack in catalog.packs:
        if domain_filter and pack.domain != domain_filter:
            continue
        if query_filter and not _pack_matches_query(pack, query_filter):
            continue

        annotated_feeds: list[dict[str, Any]] = []
        subscribed_count = 0
        in_watchlist_count = 0
        for feed in pack.feeds:
            norm_url = normalize_starter_url(feed.url)
            already_subscribed = norm_url in all_norm
            already_in_watchlist = norm_url in wl_norm
            if already_subscribed:
                subscribed_count += 1
            if already_in_watchlist:
                in_watchlist_count += 1

            feed_dict = feed.model_dump()
            feed_dict["already_subscribed"] = already_subscribed
            feed_dict["already_in_watchlist"] = already_in_watchlist
            annotated_feeds.append(feed_dict)

        pack_dict = pack.model_dump(exclude={"feeds"})
        pack_dict["feeds"] = annotated_feeds
        pack_dict["feed_count"] = len(annotated_feeds)
        pack_dict["subscribed_count"] = subscribed_count
        pack_dict["in_watchlist_count"] = in_watchlist_count
        results.append(pack_dict)

    return results
