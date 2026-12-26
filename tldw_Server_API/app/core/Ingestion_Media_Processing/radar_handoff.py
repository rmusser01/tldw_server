"""Recover authorized Radar papers through fresh Discovery snapshots and Media policy."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger
from starlette.exceptions import HTTPException

from ..DB_Management.backends.base import BackendType, DatabaseError
from ..DB_Management.media_db.api import get_all_document_versions, get_document_version, get_media_by_id
from ..DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from ..DB_Management.media_db.runtime.session import MediaDbSession
from ..DB_Management.research_radar_sources import lock_personal_media
from ..exceptions import (
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    ResearchDiscoveryError,
    ResearchDiscoveryValidationError,
    RetryExhaustedError,
)
from ..Research.discovery.identity import normalize_doi
from ..Research.discovery.models import DiscoveryResult
from ..Research.discovery.router import DiscoveryProviderError
from ..Research.discovery.selection import ResolvedDiscoverySelection
from ..Research.discovery.service import ResearchDiscoveryService
from ..Utils.metadata_utils import normalize_safe_metadata
from . import research_discovery_handoff as discovery
from .media_request_models import AddMediaForm

_ITEM_ERRORS = (
    LookupError,
    ValueError,
    TypeError,
    AttributeError,
    RuntimeError,
    OSError,
    HTTPException,
    sqlite3.Error,
    DatabaseError,
    MediaDatabaseError,
    NetworkError,
    RetryExhaustedError,
    JSONDecodeError,
    DiscoveryProviderError,
    ResearchDiscoveryError,
)
# Only causes the reader can fix in their own library. Other refusals stay unexplained.
_COPY_REASONS = {"media_changed", "multiple_copies"}


@dataclass(frozen=True)
class RadarMediaResult:
    """Public-safe outcome before Workspace access and readiness checks."""

    status: Literal["existing", "added", "restricted", "metadata_only", "failed"]
    media_id: int | None = None
    reason: str | None = None
    version_number: int | None = None


def _refused(exc: Exception) -> RadarMediaResult:
    """Explain a refusal only when it concerns the reader's own copies."""
    reason = str(exc)
    return RadarMediaResult("restricted", reason=reason if reason in _COPY_REASONS else None)


def _check_revision(record: dict[str, Any], *references: Any, require_match: bool = False) -> None:
    """Do not bind a pinned preprint to another known arXiv PDF version."""
    expected = record.get("provider_ids", {}).get("arxiv_id")
    if record["provider"] != "arxiv" or not expected:
        return
    matched = False
    for reference in references:
        if not reference:
            continue
        match = re.fullmatch(
            r"(?:https?://(?:www\.|export\.)?arxiv\.org/(?:pdf|abs)/|arxiv:|10\.48550/arxiv\.)?"
            r"((?:[a-z.-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})v[0-9]+)(?:\.pdf)?(?:[?#].*)?",
            str(reference),
            re.IGNORECASE,
        )
        if match and match[1].lower() != expected.lower():
            raise PermissionError("arxiv_revision_changed")
        if match:
            matched = True
    if require_match and re.search(r"v[0-9]+$", expected, re.IGNORECASE) and not matched:
        raise PermissionError("arxiv_revision_unknown")


def _matched_version(db: Any, media_id: int, version: int) -> dict[str, Any]:
    """Return the matched version if every later one lacks metadata and the current text is the same."""
    later = (v for v in get_all_document_versions(db, media_id) if v["version_number"] > version)
    if any(str(v["safe_metadata"] or "").strip() not in ("", "{}") for v in later):
        raise PermissionError("media_changed")
    matched, latest = get_document_version(db, media_id, version), get_document_version(db, media_id)
    # Missing text cannot prove that two versions hold the same document.
    if not matched or not latest or not matched["content"] or matched["content"] != latest["content"]:
        raise PermissionError("media_changed")
    return matched


def find_existing_media(
    db: Any, record: dict[str, Any], receipt: int | None, *, require_revision: bool = False
) -> tuple[int, int] | None:
    """Match only provider-scoped or standard identifiers, never titles or historical URLs."""
    aliases = record["aliases"]
    fields = {key: aliases[key] for key in ("pmid", "pmcid") if aliases.get(key)}
    if doi := normalize_doi(aliases.get("doi")):
        fields["doi"] = doi
    if arxiv := aliases.get("arxiv"):
        fields["arxiv_id"] = arxiv
    fields = normalize_safe_metadata(fields)
    identifiers = list(fields.items())
    if arxiv:
        # Media can hold only the DOI that arXiv registers for the preprint.
        identifiers.append(("doi", f"10.48550/arxiv.{arxiv}"))
    if aliases.get("arxiv") and (revision := record.get("provider_ids", {}).get("arxiv_id")):
        if revision.rsplit("v", 1)[0].lower() != aliases["arxiv"]:
            raise ValueError("inconsistent_revision")
        identifiers.append(("arxiv_id", revision))
    if work := aliases.get("openalex"):
        identifiers.extend([("openalex_id", work), ("openalex_id", f"https://openalex.org/{work}")])
    if not identifiers:
        raise ValueError("missing_paper_identity")
    rows, total = db.search_by_safe_metadata(
        filters=[{"field": key, "value": value, "op": "ieq" if key == "doi" else "eq"} for key, value in identifiers],
        media_ids_filter=[receipt] if receipt is not None else None,
        match_all=False,
        page=1,
        per_page=2,
        group_by_media=True,
    )
    if not rows:
        return None
    if total != 1:
        # Mention several copies only if these are the reader's own.
        with db.transaction():
            for copy in sorted(int(row["media_id"]) for row in rows):
                lock_personal_media(db, copy, db.client_id)
        raise PermissionError("multiple_copies")
    media_id = int(rows[0]["media_id"])
    if receipt is not None and receipt != media_id:
        raise PermissionError("unavailable_media")
    # Search can match a historic version. Do not attach a replacement document.
    with db.transaction():
        media = lock_personal_media(db, media_id, db.client_id)
        latest = get_document_version(db, media_id, include_content=False)
        if not latest:
            raise PermissionError("media_changed")
        # A saved analysis or note adds a version without identifiers.
        matched = latest
        if latest["version_number"] != rows[0]["version_number"]:
            matched = _matched_version(db, media_id, rows[0]["version_number"])
    raw = matched["safe_metadata"]
    try:
        metadata = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        raise PermissionError("invalid_paper_metadata") from None
    if not isinstance(metadata, dict):
        raise PermissionError("invalid_paper_metadata")
    provider_ids = metadata.get("provider_ids")
    if provider_ids is None:
        provider_ids = {}
    if not isinstance(provider_ids, dict):
        raise PermissionError("invalid_paper_metadata")
    # The original Media URL survives replacements. It can disprove a match
    # but cannot establish which revision a later document contains.
    original_url = media.get("url")
    if matched["version_number"] != 1:
        _check_revision(record, original_url)
        original_url = None
    _check_revision(
        record,
        original_url,
        metadata.get("pdf_url"),
        metadata.get("url"),
        metadata.get("arxiv_id"),
        provider_ids.get("arxiv_id"),
        provider_ids.get("id"),
        normalize_doi(metadata.get("doi")),
        normalize_doi(provider_ids.get("doi")),
        require_match=require_revision,
    )
    # Provider metadata is independent evidence. A matching top-level
    # identifier must never mask a contradictory nested identifier.
    for source in (metadata, provider_ids):
        preprint = re.fullmatch(r"10\.48550/arxiv\.(.+?)(?:v[0-9]+)?", normalize_doi(source.get("doi")) or "")
        if arxiv and preprint and preprint[1] != arxiv:
            raise PermissionError("conflicting_identifier")
        for key, value in fields.items():
            if key == "doi" and arxiv and preprint:
                continue
            stored = source.get(key)
            if stored is None or stored == "":
                continue
            if key == "doi":
                stored = normalize_doi(stored)
            if key == "arxiv_id":
                stored = re.sub(r"v[0-9]+$", "", str(stored).lower())
            if str(stored) != str(value):
                raise PermissionError("conflicting_identifier")
        openalex = source.get("openalex_id")
        if openalex is not None and not isinstance(openalex, str):
            raise PermissionError("invalid_paper_metadata")
        if work and openalex and openalex.removeprefix("https://openalex.org/") != work:
            raise PermissionError("conflicting_identifier")
    return media_id, int(latest["version_number"])


def _removed(db: Any, media_id: int) -> str | None:
    """Tell the reader's own deleted or trashed copy from one that they may no longer open."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    row = get_media_by_id(db, media_id, include_deleted=True, include_trash=True)
    if row is None:
        # PostgreSQL row security hides denied and deleted rows alike, so refuse both.
        return None if postgres else "media_removed"
    if row["owner_user_id"] is None:
        owned = not postgres or row["client_id"] == db.client_id
    else:
        owned = str(row["owner_user_id"]) == db.client_id
    if not owned or (row["visibility"] or "personal") != "personal":
        return None
    return "media_removed" if row["deleted"] else "media_in_trash" if row["is_trash"] else None


async def _read(db: Any, read: Callable[..., Any], *args: Any) -> Any:
    """Isolate worker connections while preserving private SQLite and transaction state."""
    if not isinstance(db, MediaDbSession) or not db.can_offload_read():
        return read(db, *args)

    def worker() -> Any:
        with db.worker_connection_scope():
            return read(db, *args)

    return await asyncio.to_thread(worker)


async def _lookup(db: Any, record: dict[str, Any], receipt: int | None) -> tuple[int, int] | None:
    """Find a readable copy without blocking other requests."""
    existing: tuple[int, int] | None = await _read(db, find_existing_media, record, receipt)
    return existing


async def _authorized(authorize: Callable[[int], Awaitable[bool]] | None, index: int) -> bool:
    """A missing grant or unavailable access check blocks only this selection."""
    try:
        return authorize is None or await authorize(index) is True
    except _ITEM_ERRORS as exc:
        logger.warning("Radar authorization unavailable ({})", type(exc).__name__)
        return False


async def _prepare(
    record: dict[str, Any],
    db: Any,
    service: ResearchDiscoveryService,
    allow_download: bool,
    authorize: Callable[[int], Awaitable[bool]] | None,
    index: int,
) -> DiscoveryResult | RadarMediaResult:
    """Reuse first, then refresh the trusted observation's exact provider identity."""
    aliases = record["aliases"]
    receipt = record.get("existing_media_id")
    removed = None if receipt is None else await _read(db, _removed, receipt)
    existing = await _lookup(db, record, None if removed else receipt)
    if existing:
        return RadarMediaResult("existing", existing[0], version_number=existing[1])
    if receipt is not None and not removed:
        return RadarMediaResult("restricted")
    if removed == "media_in_trash":
        # Media deduplicates against Trash. Restoring needs a grant this import does not check.
        return RadarMediaResult("failed", reason=removed)
    if not allow_download:
        return RadarMediaResult("failed", reason=removed or "confirmation_required")

    provider = record["provider"]
    if provider == "arxiv":
        identifier = record["provider_ids"]["arxiv_id"]
    elif provider == "openalex":
        identifier = aliases["openalex"]
    else:
        raise ValueError("unsupported_provider")
    if not await _authorized(authorize, index):
        return RadarMediaResult("restricted")
    paper = await service.refresh_paper(provider, identifier, observed_doi=normalize_doi(aliases.get("doi")))
    if paper is None:
        return RadarMediaResult("metadata_only")
    if not paper.recommended_candidate_id:
        return RadarMediaResult("restricted" if paper.oa_candidates else "metadata_only")
    _check_revision(
        record, *(c.safe_url for c in paper.oa_candidates if c.candidate_id == paper.recommended_candidate_id)
    )
    return paper


def _resolve_batch(
    owner: str, snapshot: str, pairs: list[tuple[str, str]]
) -> Sequence[ResolvedDiscoverySelection | None]:
    """A bad candidate must not invalidate other pairs from the same owner snapshot."""

    def resolve(selections: list[tuple[str, str]]) -> tuple[ResolvedDiscoverySelection, ...]:
        return discovery.resolve_discovery_selections(
            owner_user_id=owner,
            discovery_id=snapshot,
            selections=selections,
        )

    try:
        return resolve(pairs)
    except ResearchDiscoveryValidationError:
        if len(pairs) == 1:
            return [None]
    isolated: list[ResolvedDiscoverySelection | None] = []
    for pair in pairs:
        try:
            isolated.extend(resolve([pair]))
        except ResearchDiscoveryValidationError:
            isolated.append(None)
    return isolated


async def import_radar_media(
    records: Sequence[dict[str, Any]],
    *,
    db: Any,
    current_user: Any,
    request: Any,
    background_tasks: Any,
    usage_log: Any,
    allow_download: bool = True,
    authorize: Callable[[int], Awaitable[bool]] | None = None,
) -> list[RadarMediaResult]:
    """Import owner-authorized observations in input order with no analysis side effects."""
    owner = str(current_user.id)
    if db.client_id != owner:
        return [RadarMediaResult("restricted") for _ in records]
    service = ResearchDiscoveryService()
    outcomes = [RadarMediaResult("failed") for _ in records]
    pending: dict[int, DiscoveryResult] = {}
    form = AddMediaForm.model_validate(
        {
            "media_type": "pdf",
            "perform_analysis": False,
            "perform_claims_extraction": False,
            "generate_embeddings": False,
        }
    )

    async def flush() -> None:
        """Resolve bounded selections together, then isolate each persistence attempt."""
        try:
            snapshot = await service.snapshot_papers(owner, list(pending.values()))
            pairs = [(p.result_id, p.recommended_candidate_id or "") for p in pending.values()]
            resolved = await asyncio.to_thread(_resolve_batch, owner, snapshot, pairs)
        except _ITEM_ERRORS as exc:
            logger.warning("Radar snapshot unavailable ({})", type(exc).__name__)
            pending.clear()
            return
        for index, item in zip(pending, resolved, strict=True):
            if item is None or not await _authorized(authorize, index):
                outcomes[index] = RadarMediaResult("restricted")
                continue
            try:
                (result,) = await discovery.persist_discovery_pdfs(
                    [item],
                    db=db,
                    current_user=current_user,
                    request=request,
                    usage_log=usage_log,
                    background_tasks=background_tasks,
                    form_data=form,
                    allow_visual_analysis=False,
                )
                if result["outcome"] == "policy_blocked":
                    outcomes[index] = RadarMediaResult("restricted")
                elif result["outcome"] in ("created", "duplicate_existing") and result.get("db_id"):
                    media_id = int(result["db_id"])
                    verified = await _lookup(db, records[index], media_id)
                    if verified:
                        status: Literal["added", "existing"] = "added" if result["outcome"] == "created" else "existing"
                        outcomes[index] = RadarMediaResult(status, media_id, version_number=verified[1])
                    elif await _read(db, _removed, media_id):
                        outcomes[index] = RadarMediaResult("failed", reason="media_in_trash")
                    else:
                        outcomes[index] = RadarMediaResult("restricted")
            except (PermissionError, EgressPolicyError) as exc:
                outcomes[index] = _refused(exc)
            except _ITEM_ERRORS as exc:
                logger.warning("Radar PDF import failed ({})", type(exc).__name__)
        pending.clear()

    for index, record in enumerate(records):
        try:
            prepared = await _prepare(record, db, service, allow_download, authorize, index)
            if isinstance(prepared, RadarMediaResult):
                outcomes[index] = prepared
                continue
            if any(p.result_id == prepared.result_id for p in pending.values()):
                await flush()
            pending[index] = prepared
            if len(pending) == discovery.MAX_DISCOVERY_SELECTIONS:
                await flush()
        except (PermissionError, EgressPolicyError) as exc:
            outcomes[index] = _refused(exc)
        except _ITEM_ERRORS as exc:
            logger.warning("Radar paper resolution failed ({})", type(exc).__name__)
    if pending:
        await flush()
    return outcomes
