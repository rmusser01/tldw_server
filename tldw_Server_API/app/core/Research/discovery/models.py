"""Models for research discovery source catalog selection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class SourceCapabilities:
    searchable: bool
    full_text_resolvable: bool
    ingestable: bool
    requires_credentials: bool
    fallback_search_allowed: bool
    rate_limited: bool


@dataclass(frozen=True)
class ResearchSourceCatalogEntry:
    source_id: str
    display_name: str
    category: str
    subcategory: str | None
    content_types: tuple[str, ...]
    access_level: str
    enabled: bool
    configured: bool
    default_discovery_mode: str
    fallback_enabled: bool
    priority: int
    provider_adapter: str | None
    site_hosts: tuple[str, ...]
    trust_notes: str
    capabilities: SourceCapabilities
    catalog_version: str


@dataclass(frozen=True)
class SourceSelectionError:
    code: str
    message: str
    selected_count: int
    limit: int


@dataclass(frozen=True)
class SourceStatus:
    source_id: str
    provider: str | None
    status: str
    message: str | None
    result_count: int
    elapsed_ms: float | None
    warnings: tuple[str, ...]


DiscoverySourceStatus = SourceStatus


@dataclass(frozen=True)
class DiscoveryExecutionPolicy:
    per_source_timeout_seconds: float
    total_timeout_seconds: float
    max_concurrency: int


@dataclass(frozen=True)
class DiscoveryOACandidate:
    candidate_id: str
    candidate_type: str
    safe_url: str | None
    resolver_reference: str | None
    url_redacted: bool
    requires_reresolution: bool
    provider: str
    access_status: str | None
    license_hint: str | None
    content_type_hint: str | None
    rank: int
    confidence: float
    warnings: tuple[str, ...]


PHASE2A_MEDIA_HANDOFF_TYPES = frozenset({"pdf"})


def rank_oa_candidates(candidates: Iterable[DiscoveryOACandidate]) -> tuple[DiscoveryOACandidate, ...]:
    """Number distinct candidates in their final preference order for a single result."""
    return tuple(
        candidate if candidate.rank == rank else replace(candidate, rank=rank)
        for rank, candidate in enumerate(candidates, start=1)
    )


def is_phase2a_media_handoff_candidate(candidate: DiscoveryOACandidate) -> bool:
    """Return whether Media can ingest this discovery candidate in Phase 2A."""
    return (
        candidate.candidate_type in PHASE2A_MEDIA_HANDOFF_TYPES
        and bool(candidate.safe_url)
        and not candidate.url_redacted
        and not candidate.requires_reresolution
    )


def recommended_phase2a_media_candidate(
    candidates: tuple[DiscoveryOACandidate, ...],
) -> DiscoveryOACandidate | None:
    """Return the highest-ranked stable PDF candidate, if one exists."""
    ordered = sorted(candidates, key=lambda candidate: (candidate.rank, candidate.candidate_id))
    return next((candidate for candidate in ordered if is_phase2a_media_handoff_candidate(candidate)), None)


@dataclass(frozen=True)
class DiscoveryProvenance:
    source_id: str
    provider: str
    discovery_mode: str
    provider_ids: dict[str, str]
    url: str | None
    source_rank: int | None
    status: str
    warnings: tuple[str, ...]
    safe_metadata: dict[str, Any]
    adapter_version: str


@dataclass(frozen=True)
class DiscoveryResult:
    result_id: str
    fingerprint: str
    primary_source_id: str
    primary_provider: str
    discovery_mode: str
    title: str
    authors: tuple[str, ...]
    abstract: str | None
    doi: str | None
    pmid: str | None
    pmcid: str | None
    arxiv_id: str | None
    provider_ids: dict[str, str]
    canonical_url: str | None
    published_at: str | None
    updated_at: str | None
    source_category: str | None
    oa_candidates: tuple[DiscoveryOACandidate, ...]
    recommended_candidate_id: str | None
    ingest_eligible: bool
    dedupe_confidence: float
    ranking_signals: dict[str, Any]
    warnings: tuple[str, ...]
    merged_provenance: tuple[DiscoveryProvenance, ...]
    safe_metadata: dict[str, Any]
    adapter_version: str
    catalog_version: str


@dataclass(frozen=True)
class DiscoveryMetrics:
    selected_source_count: int
    result_count: int
    deduped_result_count: int
    oa_candidate_count: int
    elapsed_ms: float | None


@dataclass(frozen=True)
class DiscoverySearchResponse:
    discovery_id: str
    query: str
    results: tuple[DiscoveryResult, ...]
    source_statuses: tuple[DiscoverySourceStatus, ...]
    warnings: tuple[str, ...]
    effective_config: dict[str, Any]
    catalog_version: str
    metrics: DiscoveryMetrics
