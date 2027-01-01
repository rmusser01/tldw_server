"""Async output enrichment handler for watchlist outputs.

Runs as scheduler-backed background work to perform LLM-based enrichment:
- Topic-based grouping (LLM classification)
- Per-group summaries
- Briefing-level summary
- Re-renders template with enriched context
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase


@dataclass(frozen=True)
class OutputEnrichmentScheduleResult:
    """Result from attempting to schedule output enrichment."""

    status: str
    task_id: str | None = None
    reason: str | None = None

    @property
    def submitted(self) -> bool:
        return self.status == "submitted" and bool(self.task_id)


def _dump_config(config: Any) -> dict[str, Any] | None:
    if config is None:
        return None
    if isinstance(config, dict):
        return dict(config)
    model_dump = getattr(config, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except (TypeError, ValueError):
            return None
        if isinstance(dumped, dict):
            return dict(dumped)
    return None


def _build_enrichment_payload(
    *,
    output_id: int,
    user_id: int,
    grouping_config: Any | None,
    summary_config: Any | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "output_id": int(output_id),
        "user_id": int(user_id),
    }
    grouping_payload = _dump_config(grouping_config)
    summary_payload = _dump_config(summary_config)
    if grouping_payload is not None:
        payload["grouping_config"] = grouping_payload
    if summary_payload is not None:
        payload["summary_config"] = summary_payload
    return payload


async def schedule_output_enrichment(
    *,
    output_id: int,
    user_id: int,
    grouping_config: Any | None = None,
    summary_config: Any | None = None,
    scheduler: Any | None = None,
) -> OutputEnrichmentScheduleResult:
    """Wake the registered consumer. The persisted output remains retryable on admission failure."""
    payload = _build_enrichment_payload(
        output_id=output_id,
        user_id=user_id,
        grouping_config=grouping_config,
        summary_config=summary_config,
    )
    metadata = {
        "source": "watchlists_output_enrichment",
        "watchlist_output_id": payload["output_id"],
        "user_id": str(payload["user_id"]),
    }

    try:
        # This service registers the built-in Watchlists handlers and provisions a worker for their queue.
        from tldw_Server_API.app.services.workflows_scheduler import ensure_schedule_queue_worker

        if scheduler is None:
            from tldw_Server_API.app.core.Scheduler import get_global_scheduler

            scheduler = await get_global_scheduler()
        await ensure_schedule_queue_worker(scheduler, "watchlists")
        task_id = await scheduler.submit(
            "watchlists_enrich_output",
            payload=payload,
            queue_name="watchlists",
            idempotency_key=f"watchlists-output-enrichment:{payload['user_id']}:{payload['output_id']}",
            metadata=metadata,
            max_retries=1,
        )
        logger.info(
            "Output enrichment submitted for output {}, task_id={}",
            payload["output_id"],
            task_id,
        )
        return OutputEnrichmentScheduleResult(status="submitted", task_id=task_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "Output enrichment scheduler submit failed for output {} (error_type={})",
            payload["output_id"],
            type(exc).__name__,
        )
        return OutputEnrichmentScheduleResult(status="queue_unavailable", reason="scheduler_submit_failed")


async def enrich_output(
    *,
    output_id: int,
    user_id: int,
    grouping_config: dict[str, Any] | None = None,
    summary_config: dict[str, Any] | None = None,
    retry_transient: bool = False,
) -> str:
    """Enrich an output artifact with LLM-generated grouping and summaries.

    Called by Scheduler as a background task after initial output creation.
    Stores phase results in output metadata. The durable caller can request a
    retry for transient provider failures after the failed attempt is recorded.
    """
    with CollectionsDatabase.for_user(user_id) as db:
        metadata = json.loads(db.get_output_artifact(output_id).metadata_json or "{}")
        if metadata.get("enrichment_status") == "completed":
            return "completed"
        if metadata.get("enrichment_status") == "failed" and metadata.get("enrichment_error") not in {
            "rate_limit", "provider_failure",
        }:
            return "failed"
        return await _enrich_output(db, output_id, user_id, metadata, grouping_config, summary_config, retry_transient)


async def _enrich_output(
    collections_db: CollectionsDatabase, output_id: int, user_id: int, metadata: dict[str, Any],
    grouping_config: dict[str, Any] | None, summary_config: dict[str, Any] | None, retry_transient: bool,
) -> str:
    from tldw_Server_API.app.services.outputs_service import (
        build_source_name_map,
        classify_items_by_topic,
        generate_briefing_summary,
        generate_group_summaries,
        group_watchlist_items,
    )

    # Merge configs from metadata if not passed as arguments
    if grouping_config is None and metadata.get("_enrichment_grouping_config"):
        grouping_config = metadata["_enrichment_grouping_config"]
    if summary_config is None and metadata.get("_enrichment_summary_config"):
        summary_config = metadata["_enrichment_summary_config"]

    item_ids = metadata.get("item_ids", [])
    if not item_ids:
        logger.warning(f"enrich_output: no item_ids in output {output_id}")
        _update_enrichment_status(collections_db, output_id, metadata, "failed", error="no_item_ids")
        return "failed"

    # Resolve LLM provider
    api_name = None
    model_override = None
    if summary_config:
        api_name = summary_config.get("llm_provider")
        model_override = summary_config.get("llm_model")
    if not api_name and grouping_config:
        api_name = grouping_config.get("topic_llm_provider")
        model_override = grouping_config.get("topic_llm_model")
    if not api_name:
        logger.error(f"enrich_output: no LLM provider for output {output_id}")
        _update_enrichment_status(collections_db, output_id, metadata, "failed", error="no_llm_provider")
        return "failed"

    provider_errors: list[str] = []
    summaries_failed = False
    groups: list[dict[str, Any]] = []
    watchlists_db = WatchlistsDatabase.for_user(user_id)
    items_data = _reconstruct_items_data(watchlists_db, item_ids)
    try:
        # Phase 1: Grouping
        if grouping_config:
            group_by = grouping_config.get("group_by", "tag")

            if group_by == "topic":
                topic_groups = await classify_items_by_topic(
                    items_data,
                    api_name=api_name,
                    model_override=model_override,
                    max_groups=grouping_config.get("max_groups", 7),
                )
                if topic_groups:
                    groups = topic_groups
                    metadata["grouping_status"] = "completed"
                else:
                    # Fallback to tag grouping when topic classification fails
                    groups = group_watchlist_items(items_data, {**grouping_config, "group_by": "tag"})
                    metadata["grouping_status"] = "fallback_tag"
            else:
                # Non-topic modes: tag, source, custom
                source_names = None
                if group_by == "source":
                    source_ids = list(dict.fromkeys(item["source_id"] for item in items_data if item.get("source_id")))
                    source_names = build_source_name_map(watchlists_db, source_ids)
                groups = group_watchlist_items(items_data, grouping_config, source_name_map=source_names)
                metadata["grouping_status"] = "completed"

            metadata["group_count"] = len(groups)

        # Phase 2: Per-group summaries
        if summary_config and summary_config.get("per_group_summaries"):
            metadata["group_summary_status"] = "failed"
            groups = await generate_group_summaries(
                groups,
                api_name=api_name,
                model_override=model_override,
                custom_prompt=summary_config.get("per_group_prompt"),
                on_provider_error=provider_errors.append,
            )
            expected = [g.get("summary") for g in groups if g.get("items")]
            if expected and all(expected):
                metadata["group_summary_status"] = "completed"
            else:
                summaries_failed = True

        # Phase 3: Briefing summary
        briefing_summary = ""
        if summary_config and summary_config.get("enabled", True):
            prior_errors = len(provider_errors)
            metadata["summary_status"] = "failed"
            briefing_summary = await generate_briefing_summary(
                items_data,
                groups=groups if groups else None,
                api_name=api_name,
                model_override=model_override,
                custom_prompt=summary_config.get("prompt"),
                max_items_for_direct=summary_config.get("max_items_for_direct_summary", 30),
                on_provider_error=provider_errors.append,
            )
            if briefing_summary and len(provider_errors) == prior_errors:
                metadata["summary_status"] = "completed"
            else:
                summaries_failed = True
            metadata["briefing_summary_text"] = briefing_summary

        # Phase 4: Re-render template with enriched context
        # (This would require the original template + context reconstruction)
        # For now, store enrichment data in metadata for frontend consumption
        if groups:
            # Store group names and summaries (not full items to keep metadata lean)
            metadata["enriched_groups"] = [
                {"name": g.get("name"), "item_count": g.get("item_count"), "summary": g.get("summary")}
                for g in groups
            ]

    except Exception as exc:
        if groups:
            metadata["enriched_groups"] = [
                {"name": g.get("name"), "item_count": g.get("item_count"), "summary": g.get("summary")}
                for g in groups
            ]
        logger.error(f"enrich_output: failed for output {output_id}: {exc}")
        _update_enrichment_status(collections_db, output_id, metadata, "failed", error=str(exc))
        return "failed"

    if summaries_failed:
        retry_code = next((code for code in provider_errors if code in {"rate_limit", "provider_failure"}), None)
        reason = retry_code or next(iter(provider_errors), "no_summary")
        _update_enrichment_status(collections_db, output_id, metadata, "failed", error=reason)
        if retry_transient and retry_code:
            raise RuntimeError(f"Watchlist summary failed: {retry_code}")
        return "failed"

    metadata.pop("enrichment_error", None)
    _update_enrichment_status(collections_db, output_id, metadata, "completed")
    logger.info(f"enrich_output: completed enrichment for output {output_id}")
    return "completed"


def _reconstruct_items_data(db: WatchlistsDatabase, item_ids: list[int]) -> list[dict[str, Any]]:
    """Read distinct selected Watchlists items once and reconstruct the saved order, including missing IDs."""
    unique_ids = list(dict.fromkeys(item_ids))
    by_id = {}
    for start in range(0, len(unique_ids), 500):
        for row in db.get_items_by_ids(unique_ids[start:start + 500]):
            by_id[row.id] = {
                "id": row.id, "title": row.title or "Untitled", "url": row.url or "",
                "summary": row.summary or "", "tags": row.tags(), "source_id": row.source_id,
            }
    return [by_id.get(item_id, {"id": item_id, "title": f"Item {item_id}", "tags": []}) for item_id in item_ids]


def mark_enrichment_skipped(*, output_id: int, user_id: int, reason: str) -> None:
    """Persist blocked-owner evidence before acknowledging a skipped delivery."""
    with CollectionsDatabase.for_user(user_id) as db:
        metadata = json.loads(db.get_output_artifact(output_id).metadata_json or "{}")
        if metadata.get("enrichment_status") != "completed":
            _update_enrichment_status(db, output_id, metadata, "failed", error=reason)


def _update_enrichment_status(
    collections_db: CollectionsDatabase, output_id: int, metadata: dict[str, Any], status: str, *, error: str | None = None,
) -> None:
    """Publish only enrichment-owned fields. A failed terminal write must reach Scheduler."""
    fields = ("grouping_status", "group_summary_status", "summary_status", "group_count",
              "enriched_groups", "briefing_summary_text")
    updates = {key: metadata[key] for key in fields if key in metadata}
    updates["enrichment_status"] = status
    if error:
        updates["enrichment_error"] = error
    collections_db.patch_output_artifact_metadata(
        output_id, updates=updates, remove=("enrichment_error",), required_status=metadata.get("enrichment_status"),
    )
