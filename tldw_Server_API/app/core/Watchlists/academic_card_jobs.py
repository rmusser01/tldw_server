"""Exclusive Jobs dispatch and lease-validated paper card extraction."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ..AuthNZ import blocked_owners
from ..DB_Management.research_radar_cards import CardStore
from ..DB_Management.scope_context import scoped_context
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from ..Jobs.operations.contracts import CreateJobCommand
from ..Jobs.resource_contracts import (
    ResourceAdmissionRequest,
    ResourceAttempt,
    ResourceBinding,
    ResourceScope,
    canonical_settings_json,
    settings_fingerprint,
)
from ..Jobs.resource_policy import radar_card_settings
from ..Jobs.worker_sdk import WorkerLeaseLost
from ..Usage.llm_roots import llm_call_root
from . import academic_cards, academic_monitor

if TYPE_CHECKING:
    from ..Jobs.manager import JobManager

DOMAIN = "research_radar"
JOB_TYPE = "radar_extract_card"
RESOURCE = "paper-card"


def dispatch(store: CardStore, manager: JobManager) -> str | None:
    """Reconcile the oldest eligible intent, including crashes on either side of admission."""
    if not academic_monitor.enabled() or blocked_owners.owner_blocked(store.owner):
        return None
    candidate = store.candidate()
    if not candidate:
        return None
    payload = {"owner_user_id": store.owner, **candidate}
    command = CreateJobCommand(DOMAIN, "default", JOB_TYPE, payload, store.owner, priority=5)
    request = ResourceAdmissionRequest(ResourceScope(DOMAIN, store.owner, RESOURCE), candidate)
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=store.owner):
        return str(manager.admit_resource_job(command, request=request).kind)


def _attempt(job: dict[str, Any]) -> tuple[ResourceAttempt, dict[str, Any]]:
    owner = job["owner_user_id"]
    candidate = radar_card_settings(job["payload"], owner)
    if (
        job["domain"] != DOMAIN
        or job["queue"] != "default"
        or job["job_type"] != JOB_TYPE
        or job["resource"] != RESOURCE
        or job["status"] != "processing"
        or job["resource_settings_json"] != canonical_settings_json(candidate)
        or job["resource_settings_fingerprint"] != settings_fingerprint(candidate)
    ):
        raise ValueError("invalid_card_job")
    binding = ResourceBinding(
        ResourceScope(DOMAIN, owner, RESOURCE), job["resource_authority_uuid"], job["resource_generation"]
    )
    return ResourceAttempt(job["id"], job["uuid"], job["worker_id"], job["lease_id"], binding), candidate


def _authorized(manager: JobManager, attempt: ResourceAttempt) -> bool:
    owner = attempt.binding.scope.owner_user_id
    if not academic_monitor.enabled() or blocked_owners.owner_blocked(owner):
        return False
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=owner):
        if not manager.validate_resource_attempt(attempt):
            raise WorkerLeaseLost()
    return True


async def process(job: dict[str, Any], manager: JobManager) -> dict[str, Any]:
    """Validate the acquired identity before storage, egress and authoritative completion."""
    attempt, candidate = _attempt(job)
    owner = attempt.binding.scope.owner_user_id
    if not await asyncio.to_thread(_authorized, manager, attempt):
        return {"outcome": "disabled"}
    with scoped_context(user_id=int(owner), is_admin=False), llm_call_root(owner, operation=JOB_TYPE):
        db = await asyncio.to_thread(WatchlistsDatabase.for_user, owner)
        if str(db.user_id) != owner:
            raise ValueError("card_owner_mismatch")
        store = CardStore(db)

        def authorized() -> bool:
            # Revalidate after waiting for the content owner lock. A replacement
            # worker can hold a newer lease on the very same Jobs generation.
            return _authorized(manager, attempt)

        source = await asyncio.to_thread(store.begin, candidate, attempt, authorized)
        if not source or not await asyncio.to_thread(_authorized, manager, attempt):
            return {"outcome": "skipped"}
        try:
            result = await academic_cards.extract(source)
        except ValueError:
            result = {"reason": "verification_failed"}
        except Exception:  # noqa: BLE001 - never copy provider errors or evidence to Jobs history.
            result = {"reason": "model_unavailable"}
        if not await asyncio.to_thread(_authorized, manager, attempt):
            return {"outcome": "disabled"}
        if not await asyncio.to_thread(store.publish, candidate, attempt, result, authorized):
            return {"outcome": "superseded"}
        return {"outcome": "ready" if result.get("claims") else "failed"}
