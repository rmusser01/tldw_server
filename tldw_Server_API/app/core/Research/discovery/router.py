"""Provider routing for research discovery sources."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Iterable, Mapping
from datetime import date
from typing import TYPE_CHECKING, Any, Protocol

from tldw_Server_API.app.core.exceptions import JSONDecodeError, NetworkError, ThirdPartyHTTPStatusError

from .catalog import ResearchSourceCatalog
from .models import ResearchSourceCatalogEntry, SourceStatus

if TYPE_CHECKING:
    from .monitoring import MonitoringPage, MonitoringQuery, ProviderPage

DEFAULT_ADAPTER_VERSION = "research-discovery-router-v1"
PROVIDER_REQUEST_FAILED_MESSAGE = "Provider request failed."
INTERNAL_ADAPTER_ERROR_MESSAGE = "Discovery adapter failed unexpectedly."
TIMEOUT_CONTINUATION_WARNING = "provider_call_may_continue_after_timeout"


class DiscoveryProviderError(Exception):
    """Sanitized exception for failures returned by external discovery providers."""

    def __init__(
        self,
        _message: str | None = None,
        *,
        safe_message: str = PROVIDER_REQUEST_FAILED_MESSAGE,
    ) -> None:
        self.safe_message = safe_message
        super().__init__(safe_message)


class DiscoveryProviderAdapter(Protocol):
    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]: ...


class SourceRateLimiter(Protocol):
    def __call__(self, source_id: str) -> bool | Awaitable[bool]: ...


class ResearchSourceRouter:
    """Route resolved catalog sources to configured provider adapters."""

    def __init__(
        self,
        *,
        catalog: ResearchSourceCatalog,
        adapters: Mapping[str, DiscoveryProviderAdapter],
        per_source_timeout_seconds: float = 10.0,
        max_concurrency: int = 4,
        rate_limiter: SourceRateLimiter | None = None,
    ) -> None:
        if per_source_timeout_seconds <= 0:
            raise ValueError("per_source_timeout_seconds must be positive")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")

        self._catalog = catalog
        self._adapters = dict(adapters)
        self._per_source_timeout_seconds = per_source_timeout_seconds
        self._max_concurrency = max_concurrency
        self._rate_limiter = rate_limiter
        self._adapter_names = tuple(sorted(self._adapters))

    @property
    def adapter_names(self) -> tuple[str, ...]:
        """Return configured adapter names in deterministic order."""
        return self._adapter_names

    @property
    def catalog_version(self) -> str:
        """Identify the catalog used for page provenance."""
        return str(self._catalog.catalog_version)

    async def refresh_paper(self, provider: str, identifier: str) -> dict[str, Any] | None:
        """Recheck source policy before exact-ID resolution for an authorized handoff."""
        source = self._catalog.get_source(provider)
        if self._preflight_status(source) or source.provider_adapter != provider:
            raise PermissionError("source_unavailable")
        reader = getattr(self._adapters[provider], "refresh_paper", None)
        if not reader:
            raise DiscoveryProviderError()
        async with asyncio.timeout(self._per_source_timeout_seconds):
            if not await self._rate_limit_allows(source.source_id):
                raise DiscoveryProviderError()
            record = await asyncio.to_thread(reader, identifier)
        if record is None:
            return None
        if not record.get("title"):
            raise DiscoveryProviderError()
        return self._enrich_record(record=record, source=source, provider=provider)

    async def monitor_page(self, query: MonitoringQuery, offset: int) -> ProviderPage | MonitoringPage:
        """Apply Discovery policy and normalize failures before returning a counted page."""
        from defusedxml.ElementTree import ParseError

        from .monitoring import MonitoringPage, ProviderPage

        try:
            source = self._catalog.get_source(query.provider)
        except KeyError:
            return MonitoringPage("provider_not_configured")
        blocked = self._preflight_status(source)
        if blocked:
            return MonitoringPage(blocked.status)
        if source.provider_adapter != query.provider:
            return MonitoringPage("provider_not_configured")
        reader = getattr(self._adapters[query.provider], "monitor_page", None)
        if reader is None:
            return MonitoringPage("provider_not_configured")
        try:
            async with asyncio.timeout(self._per_source_timeout_seconds):
                if not await self._rate_limit_allows(source.source_id):
                    return MonitoringPage("rate_limited")
                page: ProviderPage = await asyncio.to_thread(reader, query, offset)
            rows = _validate_adapter_records(page.records)
            kept = []
            misdated = 0
            for row in rows:
                try:
                    published = date.fromisoformat(row.get("published_at") or "")
                except ValueError:
                    continue
                if not query.start <= published <= query.end:
                    misdated += 1
                elif row.get("title"):
                    kept.append(row)
            # Providers keep single bad records for years. Skip those, but fail a page that ignored
            # the date filter or has several records and none usable.
            if rows and not kept and (misdated or len(rows) > 1):
                return MonitoringPage("invalid_response")
            enriched = [self._enrich_record(record=row, source=source, provider=query.provider) for row in kept]
            return ProviderPage(enriched, page.total, page.identities, skipped=len(rows) - len(kept))
        except TimeoutError:
            return MonitoringPage("timeout")
        except ThirdPartyHTTPStatusError as exc:
            status = "rate_limited" if exc.status_code == 429 else "provider_error"
            return MonitoringPage(status, retry_after=exc.retry_after)
        except NetworkError:
            return MonitoringPage("provider_error")
        except DiscoveryProviderError as exc:
            return MonitoringPage(
                "unresolved_identity" if exc.safe_message == "unresolved_identity" else "invalid_response"
            )
        except (JSONDecodeError, ParseError, KeyError, AttributeError, TypeError, ValueError):
            return MonitoringPage("invalid_response")

    async def search_sources(
        self,
        *,
        query: str,
        sources: Iterable[ResearchSourceCatalogEntry],
        per_source_limit: int,
        filters: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[SourceStatus]]:
        """Search selected sources and return raw records plus per-source statuses."""
        selected_sources = tuple(sorted(sources, key=_source_sort_key))
        semaphore = asyncio.Semaphore(self._max_concurrency)

        tasks = [
            asyncio.create_task(
                self._search_one_source(
                    query=query,
                    source=source,
                    per_source_limit=per_source_limit,
                    filters=dict(filters),
                    semaphore=semaphore,
                )
            )
            for source in selected_sources
        ]

        if not tasks:
            return [], []

        results = await asyncio.gather(*tasks)
        records: list[dict[str, Any]] = []
        statuses: list[SourceStatus] = []
        for source_records, status in results:
            records.extend(source_records)
            statuses.append(status)
        return records, statuses

    async def _search_one_source(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        per_source_limit: int,
        filters: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> tuple[list[dict[str, Any]], SourceStatus]:
        provider = source.provider_adapter

        blocked_status = self._preflight_status(source)
        if blocked_status is not None:
            return [], blocked_status

        if provider is None:
            return [], SourceStatus(
                source_id=source.source_id,
                provider=None,
                status="provider_not_configured",
                message="Source provider adapter is not configured.",
                result_count=0,
                elapsed_ms=None,
                warnings=(),
            )
        adapter = self._adapters[provider]

        async with semaphore:
            started_at = time.perf_counter()
            try:
                allowed = await self._rate_limit_allows(source.source_id)
                if not allowed:
                    return [], SourceStatus(
                        source_id=source.source_id,
                        provider=provider,
                        status="rate_limited",
                        message="Source rate limit denied this request.",
                        result_count=0,
                        elapsed_ms=_elapsed_ms(started_at),
                        warnings=(),
                    )

                raw_records = await asyncio.wait_for(
                    adapter.search(
                        query=query,
                        source=source,
                        limit=per_source_limit,
                        filters=filters,
                    ),
                    timeout=self._per_source_timeout_seconds,
                )
                enriched_records = [
                    self._enrich_record(record=record, source=source, provider=provider)
                    for record in _validate_adapter_records(raw_records)
                ]
            except TimeoutError:
                # asyncio.to_thread calls cannot be stopped once dispatched; the
                # timeout only releases this router task back to the caller.
                return [], SourceStatus(
                    source_id=source.source_id,
                    provider=provider,
                    status="timeout",
                    message="Provider request timed out.",
                    result_count=0,
                    elapsed_ms=_elapsed_ms(started_at),
                    warnings=(TIMEOUT_CONTINUATION_WARNING,),
                )
            except DiscoveryProviderError as exc:
                return [], SourceStatus(
                    source_id=source.source_id,
                    provider=provider,
                    status="provider_error",
                    message=exc.safe_message,
                    result_count=0,
                    elapsed_ms=_elapsed_ms(started_at),
                    warnings=(),
                )
            except Exception:
                return [], SourceStatus(
                    source_id=source.source_id,
                    provider=provider,
                    status="internal_error",
                    message=INTERNAL_ADAPTER_ERROR_MESSAGE,
                    result_count=0,
                    elapsed_ms=_elapsed_ms(started_at),
                    warnings=(),
                )

        return enriched_records, SourceStatus(
            source_id=source.source_id,
            provider=provider,
            status="ok",
            message=None,
            result_count=len(enriched_records),
            elapsed_ms=_elapsed_ms(started_at),
            warnings=(),
        )

    def _preflight_status(
        self,
        source: ResearchSourceCatalogEntry,
    ) -> SourceStatus | None:
        provider = source.provider_adapter
        if not source.enabled or source.default_discovery_mode == "disabled":
            return SourceStatus(
                source_id=source.source_id,
                provider=provider,
                status="policy_blocked",
                message="Source discovery is disabled by policy.",
                result_count=0,
                elapsed_ms=None,
                warnings=(),
            )

        if source.capabilities.requires_credentials and not source.configured:
            return SourceStatus(
                source_id=source.source_id,
                provider=provider,
                status="credentials_missing",
                message="Source credentials are not configured.",
                result_count=0,
                elapsed_ms=None,
                warnings=(),
            )

        if provider is None or provider not in self._adapters:
            return SourceStatus(
                source_id=source.source_id,
                provider=provider,
                status="provider_not_configured",
                message="Source provider adapter is not configured.",
                result_count=0,
                elapsed_ms=None,
                warnings=(),
            )

        return None

    async def _rate_limit_allows(self, source_id: str) -> bool:
        if self._rate_limiter is None:
            return True

        decision = self._rate_limiter(source_id)
        if isinstance(decision, Awaitable):
            decision = await decision
        return bool(decision)

    @staticmethod
    def _enrich_record(
        *,
        record: dict[str, Any],
        source: ResearchSourceCatalogEntry,
        provider: str,
    ) -> dict[str, Any]:
        enriched = dict(record)
        enriched["source_id"] = source.source_id
        enriched["source_category"] = source.category
        enriched["provider"] = enriched.get("provider") or provider
        enriched["discovery_mode"] = source.default_discovery_mode
        enriched["adapter_version"] = enriched.get("adapter_version") or (f"{provider}:{DEFAULT_ADAPTER_VERSION}")
        enriched["source_priority"] = source.priority
        return enriched


def _source_sort_key(source: ResearchSourceCatalogEntry) -> tuple[int, str]:
    return source.priority, source.source_id


def _validate_adapter_records(records: object) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise TypeError("adapter result must be a list")
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("adapter result records must be mappings")
    return records


def _elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000.0
