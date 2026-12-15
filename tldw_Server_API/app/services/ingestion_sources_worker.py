from __future__ import annotations

import asyncio
import contextlib
import os
import re
import tempfile
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.config_sections.jobs import jobs_lease_max_seconds
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import IngestionSinkReceipts
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import (
    ArchiveTextFile,
    build_archive_snapshot_from_file,
    prune_archive_source_retention,
)
from tldw_Server_API.app.core.Ingestion_Sources.attempt import (
    LeaseLost,
    SourceAttempt,
    SourceUnavailable,
    jobs_scope,
    terminal_job,
)
from tldw_Server_API.app.core.Ingestion_Sources.diffing import diff_snapshots
from tldw_Server_API.app.core.Ingestion_Sources.git_repository import (
    AppliedGitBlobs,
    build_git_repository_snapshot_with_failures,
)
from tldw_Server_API.app.core.Ingestion_Sources.jobs import (
    DOMAIN,
    dispatch_archive_upload,
    ingestion_sources_queue,
    reconcile_archive_upload_page,
)
from tldw_Server_API.app.core.Ingestion_Sources.local_directory import (
    build_local_directory_snapshot_with_failures,
)
from tldw_Server_API.app.core.Ingestion_Sources.product_publication import commit_product
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    acknowledge_sink_receipt,
    create_source_snapshot,
    finish_source_sync_job,
    get_latest_legacy_archive_stage,
    get_source_artifact_by_id,
    get_source_by_id,
    get_source_snapshot_by_id,
    list_source_items,
    lock_archive_source,
    pending_archive_uploads,
    record_ingestion_item_event,
    record_source_result,
    shared_source_media_ids,
    source_sink_acks,
    start_source_sync_job,
    update_source_artifact,
    update_source_item_state,
    update_source_snapshot,
    upsert_source_item,
)
from tldw_Server_API.app.core.Ingestion_Sources.sinks.media_sink import apply_media_change
from tldw_Server_API.app.core.Ingestion_Sources.sinks.notes_sink import apply_notes_change
from tldw_Server_API.app.core.testing import env_flag_enabled

try:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
except ImportError:  # pragma: no cover - optional
    get_db_pool = None  # type: ignore

try:
    from tldw_Server_API.app.core.External_Sources.connectors_service import (
        get_account_tokens,
    )
except ImportError:  # pragma: no cover - optional
    get_account_tokens = None  # type: ignore

try:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
        CharactersRAGDBError as NotesDatabaseError,
    )
except ImportError:  # pragma: no cover - optional
    NotesDatabaseError = None  # type: ignore

try:
    from tldw_Server_API.app.core.DB_Management.media_db.errors import (
        DatabaseError as MediaDatabaseError,
    )
except ImportError:  # pragma: no cover - optional
    MediaDatabaseError = None  # type: ignore

try:
    from tldw_Server_API.app.core.Jobs.manager import JobManager
except ImportError:  # pragma: no cover - optional
    JobManager = None  # type: ignore

_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
_SINK_ITEM_EXCEPTIONS = tuple(
    exc
    for exc in (
        NotesDatabaseError,
        MediaDatabaseError,
    )
    if exc is not None
) + _NONCRITICAL_EXCEPTIONS
_SINK_FAILURE_ERROR_LABEL = "ingestion_source_sink_failed"
_ITEM_FAILURE_ERROR_LABEL = "ingestion_source_item_failed"
_SYNC_FAILURE_ERROR_LABEL = "ingestion_source_sync_failed"
_DISABLED_SOURCE_ERROR = "Ingestion source is disabled. Re-enable the source and sync again."
_LEASE_SECONDS = 120
_RENEW_INTERVAL = 30


class _SourceDisabled(ValueError):
    """Leave an accepted archive staged rather than marking it failed on disable."""


class _SourcePool(Protocol):
    """Minimal pool interface required for Git source and linked-account lookups."""

    def transaction(self) -> Any:
        ...


def _index_source_history(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, str | None]], dict[str, dict[str, Any]]]:
    """Diff only active paths, but retain absent bindings for returning files."""
    history: dict[str, dict[str, Any]] = {}
    previous: dict[str, dict[str, str | None]] = {}
    for row in rows:
        relative_path = str(row.get("normalized_relative_path") or "").strip()
        if not relative_path:
            continue
        history[relative_path] = row
        if not row["present_in_source"]:
            continue
        previous[relative_path] = {
            "relative_path": relative_path,
            "content_hash": row.get("content_hash"),
        }
    return previous, history


def _iter_changes(diff_result: dict[str, list[dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    ordered: list[tuple[str, dict[str, Any]]] = []
    for event_type in ("created", "changed", "deleted"):
        for item in diff_result.get(event_type, []):
            ordered.append((event_type, item))
    return ordered


def _build_media_binding(result: dict[str, Any], previous_binding: dict[str, Any]) -> dict[str, Any]:
    action = str(result.get("action") or "").strip().lower()
    if action in {"created", "version_created"} and result.get("media_id") is not None:
        return {"media_id": int(result["media_id"])}
    if action in {"archived", "detached_shared"}:
        return {}
    return dict(previous_binding)


def _build_notes_binding(notes_db, result: dict[str, Any], previous_binding: dict[str, Any]) -> dict[str, Any]:
    action = str(result.get("action") or "").strip().lower()
    if action in {"created", "updated"} and result.get("note_id"):
        note_id = str(result["note_id"])
        note = notes_db.get_note_by_id(note_id=note_id) or {}
        return {
            "note_id": note_id,
            "sync_status": str(result.get("sync_status") or "sync_managed"),
            "current_version": int(note.get("version") or previous_binding.get("current_version") or 1),
        }
    if action in {"skipped_detached", "detached_conflict"}:
        binding = dict(previous_binding)
        binding["sync_status"] = "conflict_detached"
        note_id = binding.get("note_id")
        if note_id:
            note = notes_db.get_note_by_id(note_id=str(note_id)) or {}
            if note:
                binding["current_version"] = int(note.get("version") or binding.get("current_version") or 1)
        return binding
    if action == "archived":
        return {}
    return dict(previous_binding)


def _sync_status_for_result(
    *,
    sink_type: str,
    event_type: str,
    result: dict[str, Any],
    previous_row: dict[str, Any] | None,
) -> str:
    action = str(result.get("action") or "").strip().lower()
    if sink_type == "notes":
        if action in {"created", "updated"}:
            return str(result.get("sync_status") or "sync_managed")
        if action in {"skipped_detached", "detached_conflict"}:
            return "conflict_detached"
    else:
        if action in {"created", "version_created"}:
            return "active"

    if action == "detached_shared":
        return "missing_upstream"
    if action == "archived":
        return "archived_upstream_removed"
    if event_type == "deleted":
        return str((previous_row or {}).get("sync_status") or "missing_upstream")
    return str((previous_row or {}).get("sync_status") or "active")


def _create_sink_db(*, sink_type: str, user_id: int):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    if sink_type == "notes":
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

        return CharactersRAGDB(
            db_path=str(DatabasePaths.get_chacha_db_path(user_id)),
            client_id=str(user_id),
        )

    return create_media_database(
        client_id=str(user_id),
        db_path=str(DatabasePaths.get_media_db_path(user_id)),
    )


def _apply_change_to_sink(
    *,
    sink_db,
    sink_type: str,
    binding: dict[str, Any],
    change: dict[str, Any],
    policy: str,
) -> dict[str, Any]:
    if sink_type == "notes":
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError as NotesConflictError

        try:
            return apply_notes_change(
                sink_db,
                binding=binding or None,
                change=change,
                policy=policy,
            )
        except NotesConflictError:
            return {"action": "detached_conflict", "sync_status": "conflict_detached"}

    return apply_media_change(
        sink_db,
        binding=binding or None,
        change=change,
        policy=policy,
    )


def _load_local_directory_snapshot_data(
    *,
    config: dict[str, Any],
    sink_type: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    return build_local_directory_snapshot_with_failures(
        config,
        sink_type=sink_type,
    )


def _load_archive_snapshot_data(
    *,
    artifact: dict[str, Any],
    filename: str,
    sink_type: str,
    text_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    path = str(artifact.get("storage_path") or "").strip()
    if not path or not Path(path).is_file():
        raise ValueError("Archive artifact is missing from storage.")
    return build_archive_snapshot_from_file(archive_path=Path(path), filename=filename, sink_type=sink_type,
                                            text_dir=text_dir)


def _load_git_repository_snapshot_data(
    *,
    config: dict[str, Any],
    sink_type: str,
    access_token: str | None,
    applied_blobs: AppliedGitBlobs | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    return build_git_repository_snapshot_with_failures(
        config,
        sink_type=sink_type,
        access_token=access_token,
        applied_blobs=applied_blobs,
    )


async def _applied_git_blobs(pool: _SourcePool, sink_db: Any, source_id: int) -> AppliedGitBlobs:
    """Exclude paths whose unacknowledged Notes write can change the diff during recovery."""
    async with pool.transaction() as db:
        rows = await list_source_items(db, source_id=source_id, include_absent=False)
        acknowledged = await source_sink_acks(db, source_id)
    applied = {}
    for row in rows:
        binding = row["binding"]
        if (
            row["sync_status"] == "sync_managed"
            and binding.get("sync_status") == "sync_managed"
            and binding.get("note_id")
            and binding.get("git_blob")
            and row["content_hash"]
        ):
            applied[row["normalized_relative_path"]] = (binding["git_blob"], row["content_hash"])
    if applied:
        receipts = IngestionSinkReceipts(sink_db, "notes", source_id)
        for path, receipt_id in await asyncio.to_thread(receipts.identities):
            if receipt_id != acknowledged.get(path):
                applied.pop(path, None)
    return applied


async def _resolve_git_repository_access_token(
    *,
    pool: _SourcePool,
    source: dict[str, Any],
    user_id: int,
) -> str | None:
    if get_account_tokens is None:
        return None
    config = source.get("config") or {}
    mode = str(config.get("mode") or "").strip().lower()
    if mode != "remote_github_repo":
        return None
    account_id = config.get("account_id")
    if account_id in (None, ""):
        return None
    async with pool.transaction() as db:
        tokens = await get_account_tokens(db, user_id=user_id, account_id=int(account_id))
    if not tokens:
        return None
    token = str(tokens.get("access_token") or "").strip()
    return token or None


async def _load_current_source_snapshot(
    *,
    pool,
    source: dict[str, Any],
    sink_type: str,
    user_id: int,
    applied_blobs: AppliedGitBlobs | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    source_type = str(source.get("source_type") or "").strip().lower()
    if source_type == "local_directory":
        current_items, extraction_failures = await asyncio.to_thread(
            _load_local_directory_snapshot_data,
            config=source.get("config") or {},
            sink_type=sink_type,
        )
        return current_items, extraction_failures

    if source_type == "git_repository":
        access_token = await _resolve_git_repository_access_token(
            pool=pool,
            source=source,
            user_id=user_id,
        )
        current_items, extraction_failures = await asyncio.to_thread(
            _load_git_repository_snapshot_data,
            config=source.get("config") or {},
            sink_type=sink_type,
            access_token=access_token,
            applied_blobs=applied_blobs,
        )
        return current_items, extraction_failures

    raise NotImplementedError(f"Sync execution not implemented for source type '{source_type}'.")


def _product_projection(sink_db, sink_type, *, binding, previous, change, policy):
    """Capture the product binding and version at commit time."""
    result = _apply_change_to_sink(sink_db=sink_db, sink_type=sink_type, binding=binding,
                                   change=change, policy=policy)
    status = _sync_status_for_result(sink_type=sink_type, event_type=change["event_type"],
                                     result=result, previous_row=previous)
    next_binding = (
        _build_notes_binding(sink_db, result, binding)
        if sink_type == "notes"
        else _build_media_binding(result, binding)
    )
    if status == "sync_managed" and change.get("git_blob"):
        next_binding["git_blob"] = change["git_blob"]
    return {"action": result["action"], "status": status, "binding": next_binding}


async def _publish_item_receipt(db, source_id, receipt):
    """The catalog binding, event and acknowledgement advance together."""
    present = receipt["event"] != "deleted"
    row = await upsert_source_item(
        db, source_id=source_id, normalized_relative_path=receipt["path"],
        content_hash=receipt["hash"] if present else None, sync_status=receipt["status"],
        binding=receipt["binding"], present_in_source=present,
    )
    await record_ingestion_item_event(
        db, source_id=source_id, item_path=receipt["path"], event_type=receipt["event"],
        payload={"action": receipt["action"], "job_id": str(receipt["jid"]), "sync_status": receipt["status"]},
    )
    await acknowledge_sink_receipt(db, source_id, receipt["path"], receipt["receipt_id"])
    return row


async def _apply_snapshot_changes(
    *,
    db,
    sink_db,
    sink_type: str,
    policy: str,
    source_id: int,
    jid: int,
    current_items: dict[str, dict[str, Any]],
    extraction_failures: dict[str, dict[str, Any]],
    attempt: SourceAttempt,
) -> dict[str, Any]:
    recovered = []
    apply = partial(_product_projection, sink_db, sink_type)
    receipts = IngestionSinkReceipts(sink_db, sink_type, source_id)
    acknowledged = await source_sink_acks(db, source_id)
    for path, receipt_id in await asyncio.to_thread(receipts.identities):
        if receipt_id == acknowledged.get(path):
            continue
        receipt = await asyncio.to_thread(receipts.load, path)
        if "intent" in receipt:
            receipt = await await_cancellation_safe_cleanup(asyncio.to_thread(
                commit_product, receipts, attempt, apply, pending=receipt, **receipt["intent"]
            ))
            if not receipt or receipt["receipt_id"] == acknowledged.get(receipt["path"]):
                continue
        await _publish_item_receipt(db, source_id, receipt)
        if receipt["job_uuid"] == attempt.job_uuid:
            recovered.append(receipt)
    previous_map, all_rows = _index_source_history(
        await list_source_items(db, source_id=source_id, include_absent=True)
    )
    diff_result = diff_snapshots(previous=previous_map, current=current_items)
    del previous_map
    failed_paths = set(extraction_failures)
    if failed_paths:
        diff_result["deleted"] = [
            item
            for item in diff_result.get("deleted", [])
            if str(item.get("relative_path") or "") not in failed_paths
        ]

    result_summary: dict[str, Any] = {
        "status": "completed",
        "source_id": source_id,
        "processed": 0,
        "created": len(diff_result.get("created", [])),
        "changed": len(diff_result.get("changed", [])),
        "deleted": len(diff_result.get("deleted", [])),
        "unchanged": len(diff_result.get("unchanged", [])),
        "detached_conflicts": 0,
        "ingestion_failed_items": len(extraction_failures),
        "sink_failed_items": 0,
        "degraded_items": len(extraction_failures),
        "current_item_count": len(current_items) + len(extraction_failures),
    }

    unchanged = {item["relative_path"] for item in diff_result["unchanged"]}
    for item in diff_result["unchanged"]:
        # A newly verified blob can decode to the same text. Refresh the
        # catalog without writing another note version or changing its ID.
        unchanged_path = item["relative_path"]
        if not unchanged_path or not item.get("git_blob"):
            continue
        row = all_rows_map[unchanged_path]
        binding = row["binding"]
        if binding.get("sync_status") == "sync_managed" and binding.get("note_id"):
            await update_source_item_state(
                db,
                item_id=row["id"],
                sync_status="sync_managed",
                binding={**binding, "git_blob": item["git_blob"]},
            )
    for receipt in recovered:
        result_summary["processed"] += 1
        result_summary[receipt["event"]] += 1
        if receipt["path"] in unchanged:
            result_summary["unchanged"] -= 1
        if receipt["status"] == "conflict_detached":
            result_summary["detached_conflicts"] += 1

    # Snapshot legacy aliases once before moving any bindings in this attempt.
    # Two paths in the same batch must not both act as the last owner.
    changes = _iter_changes(diff_result)
    shared_ids = (
        await shared_source_media_ids(db, source_id) if sink_type == "media" and changes and all_rows else set()
    )
    for event_type, raw_change in changes:
        change = dict(raw_change)
        change["event_type"] = event_type
        change["source_id"] = source_id
        relative_path = str(change.get("relative_path") or "").strip()
        existing_row = all_rows.get(relative_path)
        existing_binding = (
            dict(existing_row.get("binding") or {})
            if existing_row
            else {}
        )
        try:
            if shared_ids and existing_binding.get("media_id") is not None:
                change["shared_media_binding"] = int(existing_binding["media_id"]) in shared_ids
            if isinstance(change.get("text"), ArchiveTextFile):
                with change["text"].path.open(encoding="utf-8", newline="") as handle:
                    change["text"] = handle.read()
            receipt = await await_cancellation_safe_cleanup(asyncio.to_thread(
                commit_product, receipts, attempt, apply, binding=existing_binding,
                previous=existing_row, change=change, policy=policy,
            ))
        except _SINK_ITEM_EXCEPTIONS as exc:
            preserved_content_hash = None if existing_row is None else existing_row.get("content_hash")
            preserved_present_in_source = (
                bool(existing_row.get("present_in_source"))
                if existing_row is not None
                else event_type != "deleted"
            )
            updated_row = await upsert_source_item(
                db,
                source_id=source_id,
                normalized_relative_path=relative_path,
                content_hash=None if preserved_content_hash is None else str(preserved_content_hash),
                sync_status="degraded_sink_error",
                binding=existing_binding,
                present_in_source=preserved_present_in_source,
            )
            all_rows[relative_path] = updated_row
            await record_ingestion_item_event(
                db,
                source_id=source_id,
                item_path=relative_path,
                event_type="sink_failed",
                payload={
                    "action": "sink_failed",
                    "job_id": str(jid),
                    "sync_status": "degraded_sink_error",
                    "error": _SINK_FAILURE_ERROR_LABEL,
                    "error_type": type(exc).__name__,
                    "event_type": event_type,
                },
            )
            result_summary["degraded_items"] += 1
            result_summary["sink_failed_items"] += 1
            continue

        all_rows[relative_path] = await _publish_item_receipt(db, source_id, receipt)
        result_summary["processed"] += 1
        if receipt["status"] == "conflict_detached":
            result_summary["detached_conflicts"] += 1

    for relative_path in sorted(failed_paths):
        failure = extraction_failures[relative_path]
        existing_row = all_rows.get(relative_path)
        existing_binding = dict(existing_row.get("binding") or {}) if existing_row else {}
        preserved_content_hash = None if existing_row is None else existing_row.get("content_hash")
        updated_row = await upsert_source_item(
            db,
            source_id=source_id,
            normalized_relative_path=relative_path,
            content_hash=None if preserved_content_hash is None else str(preserved_content_hash),
            sync_status="degraded_ingestion_error",
            binding=existing_binding,
            present_in_source=True,
        )
        all_rows[relative_path] = updated_row
        await record_ingestion_item_event(
            db,
            source_id=source_id,
            item_path=relative_path,
            event_type="ingestion_failed",
            payload={
                "action": "ingestion_failed",
                "job_id": str(jid),
                "sync_status": "degraded_ingestion_error",
                "error": _ITEM_FAILURE_ERROR_LABEL,
            },
        )

    return result_summary


async def _owned_archive_snapshot(db, source_id: int, snapshot_id: int) -> dict[str, Any]:
    row: dict[str, Any] | None = await get_source_snapshot_by_id(db, snapshot_id=snapshot_id)
    if not row or row["source_id"] != source_id or row["snapshot_kind"] != "archive_snapshot":
        raise ValueError("Archive snapshot does not belong to this source.")
    return row


def _archive_receipt(stage, source) -> dict[str, Any] | None:
    """Return a terminal result without touching the sink or moving the publication head."""
    summary = stage["summary"]
    if stage["status"] == "success":
        return dict(summary.get("job_result") or {"status": "completed", "source_id": source["id"],
                                                 "snapshot_id": stage["id"], "processed": 0})
    if stage["status"] == "failed":
        raise ValueError("Archive snapshot has already failed.")
    if stage["status"] == "cancelled":
        return {"status": "cancelled", "source_id": source["id"], "snapshot_id": stage["id"], "processed": 0}
    if stage["status"] == "superseded" or stage["id"] < (source.get("last_successful_snapshot_id") or 0):
        return {"status": "superseded", "source_id": source["id"], "snapshot_id": stage["id"], "processed": 0}
    if stage["status"] not in {"staged", "pending_enqueue"}:
        raise ValueError("Archive snapshot is not available for publication.")
    return None


async def _extract_archive_for_job(stage, artifact, sink_type, text_dir):
    if artifact is None:
        return {path: dict(item, relative_path=path) for path, item in (stage["summary"].get("items") or {}).items()}, {}
    filename = str((artifact.get("metadata") or {}).get("filename") or stage["summary"].get("filename") or "archive.zip")
    # Finish using the spool before a cancelled worker removes the directory.
    return await await_cancellation_safe_cleanup(asyncio.to_thread(
        _load_archive_snapshot_data, artifact=artifact, filename=filename, sink_type=sink_type, text_dir=text_dir,
    ))


async def _publish_archive_stage(pool, source, stage, artifact, items, failures, *, attempt, user_id):
    """Finish publication and save its receipt while holding the per-source write lock."""
    source_id, jid = source["id"], attempt.jid
    async with attempt.transaction(pool, archive=True) as (db, _state, _record):
        current = await lock_archive_source(db, source_id=source_id, user_id=user_id)
        if not current or current["source_type"] != "archive_snapshot":
            raise ValueError("Archive source is unavailable.")
        stage = await _owned_archive_snapshot(db, source_id, stage["id"])
        result = _archive_receipt(stage, current)
        if result is not None:
            if result["status"] == "superseded" and stage["status"] != "superseded":
                await update_source_snapshot(db, snapshot_id=stage["id"], status="superseded")
        elif not current["enabled"]:
            if current.get("active_job_id") == str(jid):
                await finish_source_sync_job(
                    db, source_id=source_id, job_id=str(jid), outcome="failure", error=_DISABLED_SOURCE_ERROR,
                )
            result = {"status": "failed", "source_id": source_id, "error": _DISABLED_SOURCE_ERROR}
        elif current["sink_type"] != source["sink_type"]:
            raise ValueError("Archive source changed during extraction.")
        else:
            previous = current.get("active_job_id")
            if previous and previous != str(jid):
                if not await asyncio.to_thread(terminal_job, attempt.jm, previous):
                    return None
                await finish_source_sync_job(db, source_id=source_id, job_id=previous, outcome="interrupted")
            await start_source_sync_job(db, source_id=source_id, job_id=str(jid))
            result = await _apply_snapshot_changes(
                db=db, sink_db=await asyncio.to_thread(_create_sink_db, sink_type=current["sink_type"], user_id=user_id),
                attempt=attempt,
                sink_type=current["sink_type"], policy=current["policy"], source_id=source_id, jid=jid,
                current_items=items, extraction_failures=failures,
            )
            result["snapshot_id"] = stage["id"]
            await update_source_snapshot(db, snapshot_id=stage["id"], status="success",
                                         summary={**result, "job_result": result})
            if artifact:
                await update_source_artifact(db, artifact_id=artifact["id"], status="active")
            await finish_source_sync_job(db, source_id=source_id, job_id=str(jid), outcome="success",
                                         snapshot_id=stage["id"])
        await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result)
    if result.get("status") == "failed":
        return result
    # Retention unlinks raw files. Its input must be the committed publication
    # head, including when the lease is lost at the preceding catalog boundary.
    with contextlib.suppress(_NONCRITICAL_EXCEPTIONS):
        async with pool.transaction() as db:
            current = await lock_archive_source(db, source_id=source_id, user_id=user_id)
            if current and not current.get("active_job_id"):
                await prune_archive_source_retention(db, source_id=source_id)
    return result


async def _process_archive_job(*, pool, source, snapshot_id, attempt, user_id):
    source_id, jid = int(source["id"]), attempt.jid
    stage = artifact = None
    disabled_before_extract = False
    try:
        async with pool.transaction() as db:
            if snapshot_id is None:
                stage = await get_latest_legacy_archive_stage(db, source_id=source_id)
            else:
                stage = await _owned_archive_snapshot(db, source_id, int(snapshot_id))
            if stage and _archive_receipt(stage, source) is None:
                if not source["enabled"]:
                    disabled_before_extract = True
                else:
                    artifact_id = stage["summary"].get("artifact_id")
                    if stage["summary"].get("upload_job") and artifact_id is None:
                        raise ValueError("Uploaded archive snapshot is missing its artifact.")
                    if artifact_id is not None:
                        row = await get_source_artifact_by_id(db, artifact_id=int(artifact_id))
                        if (not row or row["source_id"] != source_id or row["snapshot_id"] != stage["id"]
                                or row["artifact_kind"] != "archive_upload"):
                            raise ValueError("Archive artifact does not belong to this snapshot.")
                        artifact = row
        if disabled_before_extract:
            raise _SourceDisabled(_DISABLED_SOURCE_ERROR)
        if not stage:
            result = {"status": "no_staged_snapshot", "source_id": source_id, "processed": 0}
            async with attempt.transaction(pool, archive=True) as (db, _state, _record):
                await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result)
            return result

        with tempfile.TemporaryDirectory(prefix="tldw-source-archive-") as directory:
            items = failures = {}
            if _archive_receipt(stage, source) is None:
                items, failures = await _extract_archive_for_job(stage, artifact, source["sink_type"], Path(directory))
            return await await_cancellation_safe_cleanup(_publish_archive_stage(
                pool, source, stage, artifact, items, failures, attempt=attempt, user_id=user_id,
            ))
    except SourceUnavailable:
        return {"status": "failed", "source_id": source_id}
    except _NONCRITICAL_EXCEPTIONS as exc:
        disabled = isinstance(exc, _SourceDisabled)
        result = {
            "status": "failed",
            "source_id": source_id,
            **({"error": _DISABLED_SOURCE_ERROR} if disabled else {}),
        }
        try:
            async with attempt.transaction(pool, archive=True) as (db, _state, _record):
                if stage:
                    current = await lock_archive_source(db, source_id=source_id, user_id=user_id)
                    if current:
                        owned = await _owned_archive_snapshot(db, source_id, stage["id"])
                        if disabled:
                            if current.get("active_job_id") == str(jid):
                                await finish_source_sync_job(
                                    db, source_id=source_id, job_id=str(jid),
                                    outcome="failure", error=_DISABLED_SOURCE_ERROR,
                                )
                        elif owned["status"] in {"staged", "pending_enqueue"}:
                            await update_source_snapshot(db, snapshot_id=stage["id"], status="failed",
                                                         summary={"error": _SYNC_FAILURE_ERROR_LABEL})
                            if artifact:
                                await update_source_artifact(db, artifact_id=artifact["id"], status="failed",
                                                             metadata={"error": _SYNC_FAILURE_ERROR_LABEL})
                            if (current.get("active_job_id") in (None, "", str(jid))
                                    and stage["id"] > (current.get("last_successful_snapshot_id") or 0)):
                                await start_source_sync_job(db, source_id=source_id, job_id=str(jid))
                                await finish_source_sync_job(db, source_id=source_id, job_id=str(jid), outcome="failure",
                                                             error=_SYNC_FAILURE_ERROR_LABEL)
                await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result)
        except SourceUnavailable:
            pass
        return result


@owns_chacha_checkouts
async def _process_sync_job(
    jm,
    jid: int,
    lease_id: str | None,
    worker_id: str,
    source_id: int,
    user_id: int,
    snapshot_id: int | None = None,
) -> None:
    with jobs_scope(user_id):
        await _process_owned_sync_job(jm, jid, lease_id, worker_id, source_id, user_id, snapshot_id)


async def _process_owned_sync_job(jm, jid, lease_id, worker_id, source_id, user_id, snapshot_id):
    if get_db_pool is None:
        raise RuntimeError("Database pool unavailable for ingestion sources worker.")
    job = await asyncio.to_thread(jm.get_job, jid)
    if not job or not lease_id:
        return
    pool = await get_db_pool()
    attempt = SourceAttempt(jm, jid, job["uuid"], lease_id, worker_id, source_id)
    ack = {"worker_id": worker_id, "lease_id": lease_id, "completion_token": lease_id, "enforce": True}
    max_seconds = max(1, jobs_lease_max_seconds())
    interval = min(_RENEW_INTERVAL, max_seconds / 4)
    try:
        async with attempt.renewable(seconds=_LEASE_SECONDS, interval=interval):
            async with pool.transaction() as db:
                source = await get_source_by_id(db, source_id=source_id, user_id=user_id)
            if not source:
                await asyncio.to_thread(jm.fail_job, jid, error=_SYNC_FAILURE_ERROR_LABEL, retryable=False, **ack)
                return
            archive = source["source_type"] == "archive_snapshot"
            if snapshot_id is not None and not archive:
                await asyncio.to_thread(jm.fail_job, jid, error=_SYNC_FAILURE_ERROR_LABEL, retryable=False, **ack)
                return
            claimed, receipt = await attempt.claim(
                pool, reserve=not archive, disabled_error=_DISABLED_SOURCE_ERROR,
            )
            if not claimed:
                await asyncio.to_thread(jm.fail_job, jid, error=f"Active sync job already exists for source {source_id}",
                            retryable=True, backoff_seconds=30, **ack)
                return
            if receipt is None and archive:
                receipt = await _process_archive_job(pool=pool, source=source, snapshot_id=snapshot_id,
                                                     attempt=attempt, user_id=user_id)
                if receipt is None:
                    await asyncio.to_thread(jm.release_job, jid, worker_id=worker_id, lease_id=lease_id, enforce=True, reason="source already syncing")
                    return
            elif receipt is None:
                receipt = await _publish_sync_job(pool, source, attempt, user_id)
        if receipt["status"] == "failed":
            await asyncio.to_thread(
                jm.fail_job,
                jid,
                error=str(receipt.get("error") or _SYNC_FAILURE_ERROR_LABEL),
                retryable=False,
                **ack,
            )
        else:
            await asyncio.to_thread(jm.complete_job, jid, result=receipt, **ack)
    except SourceUnavailable:
        await asyncio.to_thread(jm.fail_job, jid, error=_SYNC_FAILURE_ERROR_LABEL, retryable=False, **ack)
    except LeaseLost:
        current = await asyncio.to_thread(jm.get_job, jid)
        if current and current.get("cancel_requested_at"):
            await asyncio.to_thread(jm.finalize_cancelled, jid, expected_uuid=attempt.job_uuid, worker_id=worker_id, lease_id=lease_id)
    except asyncio.CancelledError:
        await await_cancellation_safe_cleanup(
            asyncio.to_thread(jm.release_job, jid, worker_id=worker_id, lease_id=lease_id, enforce=True, reason="worker stopped")
        )
        raise


async def _publish_sync_job(pool, source, attempt, user_id):
    """Publish an acquired source job and persist its immutable queue acknowledgement."""
    source_id, jid = attempt.source_id, attempt.jid
    try:
        sink_type = str(source.get("sink_type") or "").strip().lower()
        policy = str(source.get("policy") or "canonical").strip().lower()
        sink_db = None
        applied_blobs = None
        if source["source_type"] == "git_repository" and source["config"].get("repo_url"):
            sink_db = await asyncio.to_thread(_create_sink_db, sink_type=sink_type, user_id=user_id)
            applied_blobs = await _applied_git_blobs(pool, sink_db, source_id)
        current_items, extraction_failures = await _load_current_source_snapshot(
            pool=pool,
            source=source,
            sink_type=sink_type,
            user_id=user_id,
            applied_blobs=applied_blobs,
        )

        async with attempt.transaction(pool) as (db, _state, _record):
            current = await get_source_by_id(db, source_id=source_id, user_id=user_id, for_update=True)
            if not current:
                raise SourceUnavailable()
            if not current["enabled"]:
                result = {"status": "failed", "source_id": source_id, "error": _DISABLED_SOURCE_ERROR}
                await finish_source_sync_job(
                    db,
                    source_id=source_id,
                    job_id=str(jid),
                    outcome="failure",
                    error=_DISABLED_SOURCE_ERROR,
                )
                await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result)
                return result
            if sink_db is None:
                sink_db = await asyncio.to_thread(_create_sink_db, sink_type=sink_type, user_id=user_id)
            result_summary = await _apply_snapshot_changes(
                db=db,
                sink_db=sink_db,
                sink_type=sink_type,
                policy=policy,
                source_id=source_id,
                jid=jid,
                attempt=attempt,
                current_items=current_items,
                extraction_failures=extraction_failures,
            )

            snapshot = await create_source_snapshot(
                db,
                source_id=source_id,
                snapshot_kind=str(source.get("source_type") or "local_directory"),
                status="success",
                summary=result_summary,
            )
            await finish_source_sync_job(
                db,
                source_id=source_id,
                job_id=str(jid),
                outcome="success",
                snapshot_id=int(snapshot["id"]),
            )
            await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result_summary)
        return result_summary
    except SourceUnavailable:
        return {"status": "failed", "source_id": source_id}
    except _NONCRITICAL_EXCEPTIONS as exc:
        disabled = isinstance(exc, _SourceDisabled)
        error = _DISABLED_SOURCE_ERROR if disabled else _SYNC_FAILURE_ERROR_LABEL
        result = {
            "status": "failed",
            "source_id": source_id,
            **({"error": _DISABLED_SOURCE_ERROR} if disabled else {}),
        }
        try:
            async with attempt.transaction(pool) as (db, _state, _record):
                await finish_source_sync_job(
                    db,
                    source_id=source_id,
                    job_id=str(jid),
                    outcome="failure",
                    error=error,
                )
                await record_source_result(db, source_id, attempt.job_uuid, attempt.lease, result)
        except SourceUnavailable:
            pass
        return result


async def _recover_archive_uploads(pool, after_id: int) -> int:
    """Retry committed handoffs even for sources without a recurring sync schedule."""
    async with pool.acquire() as db:
        rows = await pending_archive_uploads(db, after_id=after_id)
    for row in rows:
        try:
            await dispatch_archive_upload(pool, **row)
        except Exception as exc:  # noqa: BLE001 - each committed handoff is independently retryable
            logger.warning("Archive enqueue {} remains pending ({})", row["snapshot_id"], type(exc).__name__)
    return rows[-1]["snapshot_id"] if rows else 0


async def run_ingestion_sources_worker(stop_event: asyncio.Event | None = None) -> None:
    with jobs_scope(None):
        await _poll_ingestion_sources_worker(stop_event)


async def _poll_ingestion_sources_worker(stop_event: asyncio.Event | None) -> None:
    if JobManager is None:
        logger.warning("Jobs manager unavailable; ingestion sources worker disabled")
        return

    jm = None
    worker_id = "ingestion-sources-worker"
    poll_sleep = float(os.getenv("INGESTION_SOURCES_POLL_INTERVAL_SECONDS", "1.0") or "1.0")
    queue_name = ingestion_sources_queue()

    loop = asyncio.get_running_loop()
    next_recovery = loop.time() + 30
    recovery_cursor = 0
    receipt_cursor = None
    logger.info("Starting ingestion sources worker")
    while True:
        if stop_event and stop_event.is_set():
            logger.info("Stopping ingestion sources worker on shutdown signal")
            return
        try:
            if jm is None:
                jm = await asyncio.to_thread(JobManager)
            if loop.time() >= next_recovery and get_db_pool is not None:
                next_recovery = loop.time() + 30
                try:
                    pool = await get_db_pool()
                    recovery_cursor = await _recover_archive_uploads(pool, recovery_cursor)
                    receipt_cursor = await reconcile_archive_upload_page(pool, receipt_cursor)
                except Exception as exc:  # noqa: BLE001 - a storage failure must not stop normal job polling
                    logger.warning("Archive handoff recovery unavailable ({})", type(exc).__name__)
            job = await asyncio.to_thread(
                jm.acquire_next_job,
                domain=DOMAIN,
                queue=queue_name,
                lease_seconds=_LEASE_SECONDS,
                worker_id=worker_id,
            )
            if not job:
                await asyncio.sleep(poll_sleep)
                continue

            owner = job.get("owner_user_id")
            if (
                isinstance(owner, bool)
                or not isinstance(owner, (str, int))
                or (isinstance(owner, int) and not 0 < owner < 2**63)
                or (
                    isinstance(owner, str)
                    and (
                        not re.fullmatch(r"[0-9]{1,19}", owner)
                        or not 0 < int(owner) < 2**63
                    )
                )
            ):
                await asyncio.to_thread(
                    jm.fail_job,
                    int(job["id"]),
                    error="Missing or invalid ingestion source job owner",
                    retryable=False,
                    worker_id=worker_id,
                    lease_id=str(job.get("lease_id") or "") or None,
                    completion_token=str(job.get("lease_id") or "") or None,
                    enforce=True,
                )
                continue
            payload = job.get("payload") or {}
            if "snapshot_id" in payload:
                snapshot_id = payload["snapshot_id"]
                if type(snapshot_id) is not int or not 0 < snapshot_id < 2**63:
                    await asyncio.to_thread(jm.fail_job, int(job["id"]), error="Invalid archive snapshot identifier", retryable=False,
                                worker_id=worker_id, lease_id=job.get("lease_id"), completion_token=job.get("lease_id"), enforce=True)
                    continue
            with scoped_context(user_id=int(owner), is_admin=False):
                await _process_sync_job(
                    jm,
                    jid=int(job["id"]),
                    lease_id=str(job.get("lease_id") or ""),
                    worker_id=worker_id,
                    source_id=int(payload.get("source_id")),
                    user_id=int(owner),
                    **({"snapshot_id": payload["snapshot_id"]} if "snapshot_id" in payload else {}),
                )
        except Exception as exc:  # noqa: BLE001 - driver/connection loss must not stop the polling service
            logger.warning("Ingestion Jobs poll interrupted ({})", type(exc).__name__)
            await asyncio.sleep(poll_sleep)


async def start_ingestion_sources_worker() -> asyncio.Task | None:
    if not env_flag_enabled("INGESTION_SOURCES_WORKER_ENABLED"):
        return None
    stop = asyncio.Event()
    return asyncio.create_task(run_ingestion_sources_worker(stop), name="ingestion-sources-worker")
