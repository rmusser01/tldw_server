"""Durable Chat document dispatch and lease-fenced per-document publication."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.orgs_teams import (
    list_active_team_memberships_for_user,
    list_org_memberships_for_user,
)
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.app.core.DB_Management.chacha.document_generation_store import DocumentGenerationStore
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import provider_auth_is_resolved
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.LLM_Calls.provider_metadata import provider_requires_api_key
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import capture_provider_override_call_snapshot
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime

DOMAIN = "chat_documents"


class GenerationFailed(RuntimeError):
    """A provider failure has already been recorded against the public item."""

    retryable = False


def submit_documents(
    db: CharactersRAGDB,
    service: DocumentGeneratorService,
    owner_id: int,
    team_ids: list[int],
    org_ids: list[int],
    provider: str,
    model: str,
    items: list[tuple[str, DocumentType]],
    *,
    custom_prompt: str | None = None,
    specific_message: str | None = None,
) -> list[str]:
    """Stage one bounded request in ChaCha and enqueue only its private references.

    Jobs commits separately. A worker observing the queue before ChaCha commits
    retries missing rows, and cannot use a dispatch whose native writes rolled back.
    """
    dispatch = uuid4()
    manager = jobs_manager_from_env()
    config = {
        "dispatch": str(dispatch),
        "owner": owner_id,
        "team_ids": team_ids,
        "org_ids": org_ids,
        "custom_prompt": custom_prompt,
        "specific_message": specific_message,
    }
    with db.transaction():
        ids = [
            service.create_generation_job(
                conversation_id=conversation_id,
                document_type=kind,
                provider=provider,
                model=model,
                prompt_config=config,
            )
            for conversation_id, kind in items
        ]
        manager.create_job(
            domain=DOMAIN,
            queue="default",
            job_type="generate",
            job_uuid=dispatch,
            owner_user_id=str(owner_id),
            payload={"generation_ids": ids},
            idempotency_key=f"chat-documents:{dispatch}",
        )
    return ids


async def _owner_runtime(owner_id: int, config: dict[str, Any]) -> ProviderCredentialRuntime:
    """Resolve only the submitted owner's still-active membership scope."""
    teams = config["team_ids"]
    orgs = config["org_ids"]
    if get_settings().AUTH_MODE != "single_user":
        user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(owner_id)
        if not user or not user.get("is_active"):
            raise GenerationFailed("Document owner unavailable")
        if teams:
            active = {int(row["team_id"]) for row in await list_active_team_memberships_for_user(owner_id)}
            if not active.issuperset(teams):
                raise GenerationFailed("Team membership unavailable")
        if orgs:
            active = {
                int(row["org_id"])
                for row in await list_org_memberships_for_user(owner_id)
                if row.get("status") == "active"
            }
            if not active.issuperset(orgs):
                raise GenerationFailed("Organization membership unavailable")
    return ProviderCredentialRuntime(
        user_id=owner_id,
        team_ids=teams,
        org_ids=orgs,
        trusted_base_url_override=False,
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )


async def _generate(service: DocumentGeneratorService, owner_id: int, row: dict[str, Any]) -> str:
    """Keep provider credentials in memory for this call only."""
    config = row["prompt_config"]
    runtime = await _owner_runtime(owner_id, config)
    try:
        provider = row["provider"]
        credentials = await runtime.resolve(provider, model=row["model"])
        if provider_requires_api_key(provider) and not provider_auth_is_resolved(
            provider,
            api_key=credentials.api_key,
            app_config=credentials.app_config,
            credentials_resolved=credentials.credentials_resolved,
        ):
            raise GenerationFailed("Provider credentials unavailable")
        content = await await_owned_worker(
            asyncio.to_thread(
                service.generate_document,
                conversation_id=row["conversation_id"],
                document_type=DocumentType(row["document_type"]),
                provider=provider,
                model=row["model"],
                api_key=credentials.api_key or "",
                app_config=credentials.app_config,
                credentials_resolved=True,
                provider_credentials=credentials,
                specific_message=config["specific_message"],
                custom_prompt=config["custom_prompt"],
                persist=False,
            )
        )
        if not isinstance(content, str) or not content.strip():
            raise GenerationFailed("No content available")
        await runtime.mark_used(credentials)
        return content
    finally:
        await await_owned_worker(runtime.close())


@contextmanager
def _lease_fenced_transaction(
    manager: JobManager, job: dict[str, Any], store: DocumentGenerationStore
) -> Iterator[None]:
    """Take native then Jobs locks just as admission does, committing only under the live lease."""
    with ExitStack() as guards, store.db.transaction():
        yield
        # Acquiring the guard last avoids a SQLite writer deadlock. ExitStack holds it
        # until after the native transaction has committed or rolled back.
        if not guards.enter_context(manager.lock_live_lease(job["id"], job["lease_id"])):
            raise WorkerLeaseLost()


def _claim(manager: JobManager, job: dict[str, Any], store: DocumentGenerationStore, public_id: str) -> dict | None:
    """Resume abandoned attempts only under the live shared lease."""
    row = store.job(public_id)
    if not row:
        raise RuntimeError("Document job is not available yet")
    config = row["prompt_config"]
    if config.get("dispatch") != str(job["uuid"]) or config.get("owner") != int(job["owner_user_id"]):
        raise GenerationFailed("Invalid document dispatch")
    if row["status"] in {"completed", "failed", "cancelled"}:
        return row
    with _lease_fenced_transaction(manager, job, store):
        return row if store.begin_attempt(public_id) else None


def _finish(
    manager: JobManager,
    job: dict[str, Any],
    store: DocumentGenerationStore,
    row: dict[str, Any],
    content: str | None,
    elapsed_ms: int,
) -> bool:
    """Order a native publication against queue cancellation or reassignment."""
    with _lease_fenced_transaction(manager, job, store):
        return store.finish_attempt(row, content, elapsed_ms)


async def handle_document_job(manager: JobManager, job: dict[str, Any]) -> dict[str, int]:
    """Process public items independently, skipping any already settled on a previous lease."""
    owner = int(job["owner_user_id"])
    failures = completed = 0
    with chacha_operation(independent=True):
        db = await chacha_db_provider.get_chacha_db_for_user_id(owner)
        service = DocumentGeneratorService(db, user_id=str(owner))
        for public_id in job["payload"]["generation_ids"]:
            item = await await_owned_worker(asyncio.to_thread(_claim, manager, job, service.store, public_id))
            if not item or item["status"] == "cancelled":
                continue
            if item["status"] in {"failed", "completed"}:
                failures += int(item["status"] == "failed")
                completed += int(item["status"] == "completed")
                continue
            start = time.monotonic()
            try:
                content = await _generate(service, owner, item)
            except Exception as exc:  # noqa: BLE001 - neither provider detail nor prompt data may enter Jobs
                logger.warning("Chat document provider failed ({})", type(exc).__name__)
                content = None
            elapsed = int((time.monotonic() - start) * 1000)
            if await await_owned_worker(
                asyncio.to_thread(_finish, manager, job, service.store, item, content, elapsed)
            ):
                failures += int(content is None)
                completed += int(content is not None)
    if failures:
        raise GenerationFailed("One or more documents failed to generate")
    return {"completed": completed}


async def run_chat_document_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    """Serve the Chat documents queue from an API process or standalone worker."""
    manager = jobs_manager_from_env()
    sdk = WorkerSDK(
        manager,
        WorkerConfig(
            domain=DOMAIN,
            queue="default",
            worker_id=f"chat-documents-{os.getpid()}-{uuid4()}",
            lease_seconds=60,
        ),
    )

    async def stop_when_requested() -> None:
        if stop_event is not None:
            await stop_event.wait()
            sdk.stop()

    watcher = asyncio.create_task(stop_when_requested())
    try:
        await sdk.run(handler=lambda job: handle_document_job(manager, job), job_type="generate")
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run_chat_document_jobs_worker())
