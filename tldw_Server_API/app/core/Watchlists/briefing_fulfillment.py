"""Idempotent artifact fulfillment for completed Watchlists runs."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.Collections.output_files import publish_output_text
from tldw_Server_API.app.core.Utils.iso_datetime import utc_now_iso as _utcnow_iso
from tldw_Server_API.app.core.Watchlists import academic_delivery
from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
    apply_audio_briefing_result_metadata,
    trigger_audio_briefing,
)
from tldw_Server_API.app.core.Watchlists.briefing_contract import (
    BRIEFING_PIPELINE_KEY,
    briefing_selection_limit,
    get_briefing_contract,
)
from tldw_Server_API.app.core.Watchlists.briefing_delivery import (
    external_delivery_adapters,
    schedule_briefing_delivery,
)
from tldw_Server_API.app.services.outputs_service import (
    _build_output_filename,
    _outputs_dir_for_user,
    _resolve_output_path_for_user,
    build_items_context_from_content_items,
    render_output_template,
)

_STAGE_NAMES = (
    "collect",
    "select",
    "render_text",
    "persist_text",
    "compose_audio_script",
    "persist_audio_script",
    "generate_audio",
    "persist_audio",
    "deliver",
)
_AUDIO_STAGES = (
    "compose_audio_script",
    "persist_audio_script",
    "generate_audio",
    "persist_audio",
)


@dataclass(frozen=True)
class BriefingSelection:
    """One bounded, ordered selection shared by text and audio."""

    items: tuple[Any, ...]
    candidate_count: int
    selected_count: int
    omitted_count: int


@dataclass(frozen=True)
class FulfillmentResult:
    """Durable briefing occurrence projection returned to pipeline callers."""

    occurrence_id: int
    output_id: int | None
    audio_task_id: str | None
    artifact_status: str
    delivery_status: str
    selected_count: int
    omitted_count: int
    stages: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _TextFlowResult:
    occurrence: Any
    items: list[dict[str, Any]]
    output_id: int | None


def _stage(
    status: str = "not_started",
    *,
    started_at: str | None = None,
    finished_at: str | None = None,
    code: str | None = None,
    retryable: bool = False,
    **details: Any,
) -> dict[str, Any]:
    return {
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "code": code,
        "retryable": retryable,
        **details,
    }


def _initial_stages(run: Any, *, audio_enabled: bool, delivery_configured: bool) -> dict[str, dict[str, Any]]:
    now = _utcnow_iso()
    stages = {name: _stage() for name in _STAGE_NAMES}
    stages["collect"] = _stage(
        "ready",
        started_at=getattr(run, "started_at", None),
        finished_at=getattr(run, "finished_at", None) or now,
    )
    if not audio_enabled:
        for name in _AUDIO_STAGES:
            stages[name] = _stage("skipped", finished_at=now, code="audio_not_selected")
    if not delivery_configured:
        stages["deliver"] = _stage("skipped", finished_at=now, code="delivery_not_configured")
    return stages


def _read_stages(
    occurrence: Any,
    *,
    run: Any,
    audio_enabled: bool,
    delivery_configured: bool,
) -> dict[str, dict[str, Any]]:
    defaults = _initial_stages(
        run,
        audio_enabled=audio_enabled,
        delivery_configured=delivery_configured,
    )
    try:
        stored = json.loads(getattr(occurrence, "stages_json", None) or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        stored = {}
    if not isinstance(stored, dict):
        return defaults
    for name, value in stored.items():
        if not isinstance(value, dict):
            continue
        if name in defaults:
            defaults[name] = {**defaults[name], **value}
        elif str(name).startswith("deliver:"):
            defaults[str(name)] = copy.deepcopy(value)
    return defaults


def _transition(
    stages: dict[str, dict[str, Any]],
    name: str,
    status: str,
    *,
    code: str | None = None,
    retryable: bool = False,
    **details: Any,
) -> None:
    previous = stages.get(name, _stage())
    now = _utcnow_iso()
    started_at = previous.get("started_at")
    if status in {"running", "queued"} and not started_at:
        started_at = now
    finished_at = now if status in {"ready", "failed", "skipped", "cancelled"} else None
    stages[name] = _stage(
        status,
        started_at=started_at,
        finished_at=finished_at,
        code=code,
        retryable=retryable,
        **details,
    )


def _save_occurrence(watchlists_db: Any, occurrence_id: int, stages: dict[str, dict[str, Any]], **patch: Any) -> Any:
    return watchlists_db.update_briefing_occurrence(
        occurrence_id,
        stages=copy.deepcopy(stages),
        **patch,
    )


def _result(occurrence: Any, stages: dict[str, dict[str, Any]]) -> FulfillmentResult:
    return FulfillmentResult(
        occurrence_id=int(occurrence.id),
        output_id=int(occurrence.output_id) if occurrence.output_id is not None else None,
        audio_task_id=str(occurrence.audio_task_id) if occurrence.audio_task_id else None,
        artifact_status=str(occurrence.artifact_status),
        delivery_status=str(occurrence.delivery_status),
        selected_count=int(occurrence.selected_count or 0),
        omitted_count=int(occurrence.omitted_count or 0),
        stages=copy.deepcopy(stages),
    )


def _job_output_prefs(job: Any) -> dict[str, Any]:
    raw = getattr(job, "output_prefs_json", None)
    if isinstance(raw, Mapping):
        return copy.deepcopy(dict(raw))
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _occurrence_key(user_id: int, job: Any, run: Any, contract: Mapping[str, Any]) -> str:
    if reference := contract.get("academic"):
        slot = reference["occurrence"]
        return f"user:{user_id}:radar:{reference['monitor_id']}:{slot['slot']}:{slot['scheduled_for']}"
    version = int(contract.get("version") or 1)
    return f"user:{user_id}:job:{int(job.id)}:run:{int(run.id)}:v{version}"


def audio_request_id_for_occurrence(occurrence_key: str, *, output_version: int = 1) -> str:
    """Return the stable opaque request ID for an occurrence or explicit version."""
    source = occurrence_key if output_version <= 1 else f"{occurrence_key}:output:v{output_version}"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return f"wla_{digest[:32]}"


def _text_output_idempotency_key(occurrence_key: str, *, output_version: int = 1) -> str:
    source = f"{occurrence_key}:text:v{output_version}"
    return f"wlt_{hashlib.sha256(source.encode('utf-8')).hexdigest()[:32]}"


def _stable_item_id(item: Any) -> str:
    raw = item.get("id") if isinstance(item, Mapping) else getattr(item, "id", "")
    try:
        return f"{int(raw):020d}"
    except (TypeError, ValueError):
        return str(raw or "")


def _published_at(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("published_at") or item.get("created_at") or "")
    return str(getattr(item, "published_at", None) or getattr(item, "created_at", None) or "")


def _normalize_items(rows: tuple[Any, ...]) -> list[dict[str, Any]]:
    normalized = build_items_context_from_content_items(rows)
    for row, item in zip(rows, normalized):
        stable_id = row.get("id") if isinstance(row, Mapping) else getattr(row, "id", None)
        source_id = row.get("source_id") if isinstance(row, Mapping) else getattr(row, "source_id", None)
        item["id"] = stable_id
        item["source_id"] = source_id
    return normalized


async def _load_selection(
    watchlists_db: Any,
    *,
    run_id: int,
    limit: int,
) -> BriefingSelection:
    rows, total = await asyncio.to_thread(
        watchlists_db.list_items,
        run_id=run_id,
        status="ingested",
        sort="published_desc",
        limit=limit,
        offset=0,
    )
    ordered = tuple(
        sorted(
            rows,
            key=lambda item: (_published_at(item), _stable_item_id(item)),
            reverse=True,
        )
    )
    candidate_count = max(len(ordered), int(total or 0))
    return BriefingSelection(
        items=ordered,
        candidate_count=candidate_count,
        selected_count=len(ordered),
        omitted_count=max(0, candidate_count - len(ordered)),
    )


async def _load_durable_selection(
    watchlists_db: Any,
    stages: Mapping[str, Mapping[str, Any]],
) -> BriefingSelection:
    select_stage = stages.get("select", {})
    item_ids = select_stage.get("selected_item_ids")
    if not isinstance(item_ids, list):
        raise ValueError("briefing_selection_missing")
    normalized_item_ids = [int(item_id) for item_id in item_ids]
    fetched_rows = await asyncio.to_thread(
        watchlists_db.get_items_by_ids,
        normalized_item_ids,
    )
    rows_by_id = {int(row.id): row for row in fetched_rows}
    try:
        rows = tuple(rows_by_id[item_id] for item_id in normalized_item_ids)
    except KeyError as exc:
        raise ValueError("briefing_selection_item_missing") from exc
    selected_count = int(select_stage.get("selected_count", len(rows)) or 0)
    candidate_count = int(select_stage.get("candidate_count", selected_count) or 0)
    omitted_count = int(select_stage.get("omitted_count", max(0, candidate_count - selected_count)) or 0)
    return BriefingSelection(
        items=rows,
        candidate_count=candidate_count,
        selected_count=selected_count,
        omitted_count=omitted_count,
    )


def _run_stats(run: Any) -> dict[str, Any]:
    raw = getattr(run, "stats_json", None)
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _source_counts(run: Any) -> dict[str, int]:
    counts = {"succeeded": 0, "failed": 0, "deferred": 0}
    statuses = _run_stats(run).get("source_statuses")
    if not isinstance(statuses, list):
        return counts
    for entry in statuses:
        status = str(entry.get("status") or "") if isinstance(entry, Mapping) else ""
        if status == "deferred" or status.startswith(("not_modified_backoff", "paused")):
            counts["deferred"] += 1
        elif status.startswith(("error", "partial:")):
            counts["failed"] += 1
        else:
            counts["succeeded"] += 1
    return counts


def no_material_updates_markdown(
    *,
    title: str,
    checked_at: str,
    next_run_at: str | None,
    source_counts: Mapping[str, int],
) -> str:
    """Render deterministic zero-item status Markdown without an LLM."""
    return "\n".join(
        (
            f"# {title}",
            "",
            "No qualifying new material was found.",
            "",
            f"- Sources succeeded: {int(source_counts.get('succeeded', 0))}",
            f"- Sources failed: {int(source_counts.get('failed', 0))}",
            f"- Sources deferred: {int(source_counts.get('deferred', 0))}",
            f"- Checked: {checked_at}",
            f"- Next run: {next_run_at or 'Not scheduled'}",
            "",
        )
    )


def _no_material_updates_spoken_summary(
    *,
    checked_at: str,
    next_run_at: str | None,
    source_counts: Mapping[str, int],
) -> str:
    return (
        "No qualifying new material was found. "
        f"Sources succeeded: {int(source_counts.get('succeeded', 0))}. "
        f"Sources failed: {int(source_counts.get('failed', 0))}. "
        f"Sources deferred: {int(source_counts.get('deferred', 0))}. "
        f"Checked: {checked_at}. "
        f"Next run: {next_run_at or 'Not scheduled'}."
    )


def _next_run_at(watchlists_db: Any, job: Any) -> str | None:
    try:
        refreshed_job = watchlists_db.get_job(int(job.id))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        refreshed_job = job
    return getattr(refreshed_job, "next_run_at", None) or getattr(job, "next_run_at", None)


def _render_briefing_text(
    *,
    user_id: int,
    title: str,
    items: list[dict[str, Any]],
    contract: Mapping[str, Any],
    checked_at: str,
    next_run_at: str | None,
    source_counts: Mapping[str, int],
    selection: BriefingSelection,
    selection_cap: int,
) -> str:
    if not items:
        return no_material_updates_markdown(
            title=title,
            checked_at=checked_at,
            next_run_at=next_run_at,
            source_counts=source_counts,
        )

    text = contract["text"]
    template_name = str(text.get("template_name") or "").strip()
    context = {
        "title": title,
        "generated_at": checked_at,
        "items": items,
        "item_count": len(items),
        "candidate_count": selection.candidate_count,
        "included_count": selection.selected_count,
        "selected_count": selection.selected_count,
        "omitted_count": selection.omitted_count,
        "selection_cap": selection_cap,
    }
    if template_name:
        from tldw_Server_API.app.core.Watchlists import template_store

        template = template_store.load_template(template_name, owner_id=user_id)
        return render_output_template(template.content, context)

    lines = [f"# {title}", ""]
    if selection.omitted_count:
        lines.extend(
            (
                f"Included {selection.selected_count} of {selection.candidate_count} candidate items; "
                f"{selection.omitted_count} omitted by the selection cap.",
                "",
            )
        )
    for index, item in enumerate(items, 1):
        item_title = str(item.get("title") or "Untitled")
        item_url = str(item.get("url") or "")
        summary = str(item.get("summary") or "")
        lines.append(f"{index}. [{item_title}]({item_url})" if item_url else f"{index}. {item_title}")
        if summary:
            lines.append(f"   {summary[:200]}")
        lines.append("")
    return "\n".join(lines)


def _provenance(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "item_id": item.get("id"),
            "source_id": item.get("source_id"),
            "url": item.get("url"),
            "published_at": item.get("published_at"),
        }
        for item in items
    ]


def _metadata(
    *,
    occurrence: Any,
    contract: Mapping[str, Any],
    selection: BriefingSelection,
    items: list[dict[str, Any]],
    run: Any,
    job: Any,
    checked_at: str,
    next_run_at: str | None,
    source_counts: Mapping[str, int],
    output_version: int = 1,
) -> dict[str, Any]:
    editorial = copy.deepcopy(dict(contract["editorial"]))
    audio_enabled = bool(contract["audio"]["enabled"])
    return {
        "origin": "watchlists",
        "generation_mode": "auto_output",
        "fulfillment_mode": "briefing_occurrence",
        "auto_output": True,
        "run_id": int(run.id),
        "job_id": int(job.id),
        "occurrence_id": int(occurrence.id),
        "occurrence_key": str(occurrence.occurrence_key),
        "output_version": output_version,
        "candidate_count": selection.candidate_count,
        "selected_count": selection.selected_count,
        "included_count": selection.selected_count,
        "omitted_count": selection.omitted_count,
        "item_count": selection.selected_count,
        "item_ids": [] if "academic" in contract else [item.get("id") for item in items],
        **({"academic_briefing_id": contract["academic"]["id"]} if "academic" in contract else {}),
        "briefing_items": copy.deepcopy(items),
        "no_material_updates": selection.selected_count == 0,
        "checked_at": checked_at,
        "next_run_at": next_run_at,
        "source_counts": dict(source_counts),
        "editorial": editorial,
        "program_format": editorial.get("program_format"),
        "outcome_noun": editorial.get("outcome_noun"),
        "show_name": editorial.get("show_name"),
        "show_identity": {
            "name": editorial.get("show_name"),
            "premise": editorial.get("premise"),
        },
        "provenance": [] if "academic" in contract else _provenance(items),
        "audio_selected": audio_enabled,
        "ai_generated_speech": False,
        "speech_disclosure": "Synthetic speech generation pending" if audio_enabled else None,
        "audio_output_version": output_version,
    }


async def _persist_text_output(
    *,
    user_id: int,
    collections_db: Any,
    occurrence: Any,
    job: Any,
    run: Any,
    contract: Mapping[str, Any],
    content: str,
    metadata: Mapping[str, Any],
    output_version: int = 1,
) -> int:
    output_format = str(contract["text"].get("format") or "md")
    output_type = str(contract["text"].get("type") or "briefing_markdown")
    show_name = str(contract["editorial"].get("show_name") or "").strip()
    base_title = show_name or f"{getattr(job, 'name', 'Watchlist')} briefing"
    title = f"{base_title} (run {int(run.id)})"
    if output_version > 1:
        title = f"{title} (version {output_version})"
    suffix = f"occurrence-{int(occurrence.id)}-v{output_version}"
    digest = hashlib.sha256(str(occurrence.occurrence_key).encode("utf-8")).hexdigest()[:12]
    filename = _build_output_filename(title, suffix, digest, output_format)
    output_dir = _outputs_dir_for_user(user_id)
    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)
    path: Path = _resolve_output_path_for_user(user_id, filename)
    register = partial(
        collections_db.create_output_artifact,
        disambiguate_title=True,
        type_=output_type,
        title=title,
        format_=output_format,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        job_id=int(job.id),
        run_id=int(run.id),
        idempotency_key=_text_output_idempotency_key(
            str(occurrence.occurrence_key),
            output_version=output_version,
        ),
    )
    artifact = await asyncio.to_thread(publish_output_text, path, content, register, idempotent=True)
    return int(artifact.id)


def _parse_output_metadata(row: Any, occurrence: Any, output_version: int) -> dict[str, Any] | None:
    try:
        metadata = json.loads(getattr(row, "metadata_json", None) or "{}")
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(metadata, dict):
        return None
    if metadata.get("occurrence_id") != int(occurrence.id):
        return None
    if metadata.get("occurrence_key") != str(occurrence.occurrence_key):
        return None
    if int(metadata.get("output_version") or 1) != output_version:
        return None
    return metadata


def _existing_output(
    collections_db: Any,
    occurrence: Any,
    *,
    output_version: int = 1,
) -> tuple[Any, dict[str, Any]] | None:
    if occurrence.output_id is not None:
        try:
            row = collections_db.get_output_artifact(int(occurrence.output_id))
            metadata = _parse_output_metadata(row, occurrence, output_version)
            if metadata is not None:
                return row, metadata
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
    try:
        row = collections_db.get_output_artifact_by_idempotency_key(
            _text_output_idempotency_key(
                str(occurrence.occurrence_key),
                output_version=output_version,
            )
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    metadata = _parse_output_metadata(row, occurrence, output_version)
    return (row, metadata) if metadata is not None else None


async def _update_output_audio_metadata(
    collections_db: Any,
    output_id: int,
    audio_result: Any,
    *,
    output_version: int,
) -> None:
    row = await asyncio.to_thread(collections_db.get_output_artifact, output_id)
    try:
        metadata = json.loads(getattr(row, "metadata_json", None) or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    metadata["audio_output_version"] = output_version
    apply_audio_briefing_result_metadata(metadata, audio_result, requested=True, retry=output_version > 1)
    metadata["ai_generated_speech"] = False
    metadata["speech_disclosure"] = "Synthetic speech generation pending"
    await asyncio.to_thread(
        collections_db.update_output_artifact_metadata,
        output_id,
        metadata_json=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
    )


def _recover_audio_submission(
    *,
    metadata: Mapping[str, Any],
    occurrence: Any,
    stages: dict[str, dict[str, Any]],
    watchlists_db: Any,
) -> Any | None:
    task_id = str(metadata.get("audio_briefing_task_id") or "").strip()
    if not task_id or metadata.get("audio_briefing_status") != "queued":
        return None
    request_id = str(metadata.get("audio_request_id") or "").strip() or None
    _transition(
        stages,
        "compose_audio_script",
        "queued",
        audio_request_id=request_id,
        task_id=task_id,
    )
    return _save_occurrence(
        watchlists_db,
        int(occurrence.id),
        stages,
        artifact_status="running",
        audio_task_id=task_id,
    )


def audio_refused(stages: Mapping[str, Mapping[str, Any]]) -> bool:
    """Return whether audio was turned away before submission, so repeating it cannot duplicate audio."""
    stage = stages.get("compose_audio_script", {})
    return stage.get("status") == "failed" and stage.get("trigger_status") == "queue_unavailable"


def _delivery_configured(contract: Mapping[str, Any]) -> bool:
    return bool(external_delivery_adapters(contract))


async def _schedule_delivery_after_artifacts(
    result: FulfillmentResult,
    *,
    contract: Mapping[str, Any],
    watchlists_db: Any,
    scheduler: Any | None,
) -> FulfillmentResult:
    """Queue configured delivery once text exists and selected audio has a dependency."""
    if not _delivery_configured(contract) or result.output_id is None:
        return result
    occurrence = watchlists_db.get_briefing_occurrence(result.occurrence_id)
    audio_enabled = bool(contract.get("audio", {}).get("enabled"))
    if audio_enabled and not occurrence.audio_task_id:
        return result
    stages = _read_stages(
        occurrence,
        run=watchlists_db.get_run(int(occurrence.run_id)),
        audio_enabled=audio_enabled,
        delivery_configured=True,
    )
    audio_dependency_task_id = str(occurrence.audio_task_id) if occurrence.audio_task_id else None
    previous_dependency = stages.get("deliver", {}).get("audio_dependency_task_id")
    if occurrence.delivery_task_id and (
        not audio_enabled or str(previous_dependency or "") == str(audio_dependency_task_id)
    ):
        return result
    try:
        task_id = await schedule_briefing_delivery(
            occurrence=occurrence,
            audio_task_id=audio_dependency_task_id,
            scheduler=scheduler,
            watchlists_db=watchlists_db,
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - scheduling boundary must persist truthful failure
        _transition(stages, "deliver", "failed", code="delivery_enqueue_failed", retryable=True)
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            delivery_status="failed",
        )
        return _result(occurrence, stages)
    _transition(
        stages,
        "deliver",
        "queued",
        task_id=task_id,
        audio_dependency_task_id=audio_dependency_task_id,
    )
    occurrence = _save_occurrence(
        watchlists_db,
        int(occurrence.id),
        stages,
        delivery_status="waiting_for_artifacts",
        delivery_task_id=task_id,
    )
    return _result(occurrence, stages)


async def _submit_audio(
    *,
    user_id: int,
    job: Any,
    run: Any,
    contract: Mapping[str, Any],
    occurrence: Any,
    stages: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
    collections_db: Any,
    watchlists_db: Any,
    scheduler: Any | None,
    output_version: int,
    tenant_id: str | None = None,
    requested_stage: str = "compose_audio_script",
    allow_retry: bool = False,
) -> FulfillmentResult:
    if "academic" in contract:
        await asyncio.to_thread(academic_delivery.require_current, watchlists_db, contract["academic"], job.id)
    previous_attempt = None
    get_latest_attempt = getattr(watchlists_db, "get_latest_briefing_attempt", None)
    if callable(get_latest_attempt):
        previous_attempt = get_latest_attempt(
            occurrence_id=int(occurrence.id),
            artifact_version=output_version,
            adapter="audio",
        )
    claim_attempt = getattr(watchlists_db, "claim_briefing_attempt", None)
    attempt = (
        claim_attempt(
            occurrence_id=int(occurrence.id),
            artifact_version=output_version,
            adapter="audio",
            requested_stage=requested_stage,
            allow_retry=allow_retry,
        )
        if callable(claim_attempt)
        else None
    )
    if attempt is not None and str(attempt.state) != "intent":
        refreshed = watchlists_db.get_briefing_occurrence(int(occurrence.id))
        refreshed_stages = _read_stages(
            refreshed,
            run=run,
            audio_enabled=True,
            delivery_configured=_delivery_configured(contract),
        )
        return _result(refreshed, refreshed_stages)
    _transition(stages, requested_stage, "running", attempt_count=getattr(attempt, "attempt", 1))
    occurrence = _save_occurrence(
        watchlists_db,
        int(occurrence.id),
        stages,
        artifact_status="running",
    )
    request_id = audio_request_id_for_occurrence(
        str(occurrence.occurrence_key),
        output_version=output_version,
    )
    no_material = not items
    render_stage = stages["render_text"]
    checked_at = str(render_stage.get("checked_at") or getattr(run, "finished_at", None) or _utcnow_iso())
    next_run_at = (
        render_stage.get("next_run_at")
        if "next_run_at" in render_stage
        else _next_run_at(watchlists_db, job)
    )
    stored_source_counts = render_stage.get("source_counts")
    source_counts = stored_source_counts if isinstance(stored_source_counts, Mapping) else _source_counts(run)
    audio_items = items or [
        {
            "id": f"status:{occurrence.id}",
            "title": "No material updates",
            "summary": _no_material_updates_spoken_summary(
                checked_at=checked_at,
                next_run_at=next_run_at,
                source_counts=source_counts,
            ),
            "url": "",
            "status_kind": "no_material_updates",
        }
    ]
    try:
        audio_result = await trigger_audio_briefing(
            user_id=user_id,
            job_id=int(job.id),
            run_id=int(run.id),
            output_prefs={BRIEFING_PIPELINE_KEY: copy.deepcopy(dict(contract))},
            db=watchlists_db,
            scheduler=scheduler,
            audio_request_id=request_id,
            items=copy.deepcopy(audio_items),
            occurrence_id=int(occurrence.id),
            **({"academic_briefing_id": contract["academic"]["id"]} if "academic" in contract else {}),
            output_id=int(occurrence.output_id),
            editorial=copy.deepcopy(dict(contract["editorial"])),
            selection_counts={
                "candidate_count": int(stages["select"].get("candidate_count") or len(items)),
                "included_count": int(stages["select"].get("selected_count") or len(items)),
                "omitted_count": int(stages["select"].get("omitted_count") or 0),
            },
            status_audio=no_material,
            tenant_id=tenant_id,
            attempt_id=int(attempt.id) if attempt is not None else None,
            attempt_number=int(attempt.attempt) if attempt is not None else 1,
            requested_stage=requested_stage,
            resume_workflow_run_id=(
                str(previous_attempt.workflow_run_id)
                if allow_retry
                and requested_stage != "compose_audio_script"
                and previous_attempt is not None
                and previous_attempt.workflow_run_id
                else None
            ),
            resume_step_id={
                "persist_audio_script": "generate_audio",
                "generate_audio": "generate_audio",
                "persist_audio": "generate_audio",
            }.get(requested_stage),
        )
    except asyncio.CancelledError:
        if attempt is not None:
            watchlists_db.transition_briefing_attempt(
                int(attempt.id),
                expected_states={"intent", "queued"},
                state="cancelled",
                code="audio_submit_cancelled",
            )
        _transition(stages, requested_stage, "cancelled", code="audio_submit_cancelled", retryable=True)
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="cancelled",
        )
        raise
    except Exception:  # noqa: BLE001 - orchestration boundary persists provider failures
        if attempt is not None:
            watchlists_db.transition_briefing_attempt(
                int(attempt.id),
                expected_states={"intent", "queued"},
                state="failed",
                code="audio_submit_failed",
            )
        _transition(stages, requested_stage, "failed", code="audio_submit_failed", retryable=True)
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="failed",
        )
        return _result(occurrence, stages)

    if not audio_result.submitted:
        code = str(audio_result.reason or audio_result.status)
        if attempt is not None:
            watchlists_db.transition_briefing_attempt(
                int(attempt.id),
                expected_states={"intent", "queued"},
                state="failed",
                code=code,
            )
        _transition(
            stages,
            requested_stage,
            "failed",
            code=code,
            retryable=audio_result.status in {"queue_unavailable", "enqueue_failed"},
            trigger_status=audio_result.status,
            audio_request_id=audio_result.audio_request_id or request_id,
        )
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="failed",
        )
        return _result(occurrence, stages)

    if attempt is not None:
        bind_attempt = getattr(watchlists_db, "bind_briefing_attempt_scheduler_task", None)
        if callable(bind_attempt):
            attempt = bind_attempt(
                int(attempt.id),
                scheduler_task_id=str(audio_result.task_id),
                request_id=request_id,
            )
        queued_attempt = watchlists_db.transition_briefing_attempt(
            int(attempt.id),
            expected_states={"intent"},
            state="queued",
            scheduler_task_id=str(audio_result.task_id),
            request_id=request_id,
        )
        if queued_attempt is None:
            refreshed = watchlists_db.update_briefing_occurrence(
                int(occurrence.id),
                audio_task_id=audio_result.task_id,
            )
            refreshed_stages = _read_stages(
                refreshed,
                run=run,
                audio_enabled=True,
                delivery_configured=_delivery_configured(contract),
            )
            return _result(refreshed, refreshed_stages)

    try:
        await _update_output_audio_metadata(
            collections_db,
            int(occurrence.output_id),
            audio_result,
            output_version=output_version,
        )
    except Exception:  # noqa: BLE001 - orchestration boundary persists metadata failures
        _transition(
            stages,
            requested_stage,
            "failed",
            code="audio_metadata_persist_failed",
            retryable=True,
            audio_request_id=request_id,
            task_id=audio_result.task_id,
        )
        guarded_update = getattr(watchlists_db, "update_briefing_occurrence_for_attempt", None)
        if attempt is not None and callable(guarded_update):
            occurrence = guarded_update(
                int(occurrence.id),
                int(attempt.id),
                expected_attempt_states={"queued"},
                stages=stages,
                artifact_status="failed",
                audio_task_id=audio_result.task_id,
            ) or watchlists_db.get_briefing_occurrence(int(occurrence.id))
        else:
            occurrence = _save_occurrence(
                watchlists_db,
                int(occurrence.id),
                stages,
                artifact_status="failed",
                audio_task_id=audio_result.task_id,
            )
        return _result(occurrence, stages)

    _transition(
        stages,
        requested_stage,
        "queued",
        audio_request_id=request_id,
        task_id=audio_result.task_id,
    )
    guarded_update = getattr(watchlists_db, "update_briefing_occurrence_for_attempt", None)
    if attempt is not None and callable(guarded_update):
        occurrence = guarded_update(
            int(occurrence.id),
            int(attempt.id),
            expected_attempt_states={"queued"},
            stages=stages,
            artifact_status="running",
            audio_task_id=audio_result.task_id,
        ) or watchlists_db.get_briefing_occurrence(int(occurrence.id))
        stages = _read_stages(
            occurrence,
            run=run,
            audio_enabled=True,
            delivery_configured=_delivery_configured(contract),
        )
    else:
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="running",
            audio_task_id=audio_result.task_id,
        )
    return _result(occurrence, stages)


async def _run_text_flow(
    *,
    user_id: int,
    job: Any,
    run: Any,
    contract: Mapping[str, Any],
    occurrence: Any,
    stages: dict[str, dict[str, Any]],
    watchlists_db: Any,
    collections_db: Any,
    output_version: int,
    rerender: bool = False,
    academic_snapshot: dict[str, Any] | None = None,
) -> _TextFlowResult:
    """Select once, then render and persist from that durable ordered snapshot."""
    selection: BriefingSelection
    durable_selection = stages["select"].get("status") == "ready" and isinstance(
        stages["select"].get("selected_item_ids"), list
    )
    if "academic" in contract:
        if academic_snapshot is None:
            academic_snapshot = await asyncio.to_thread(
                academic_delivery.read_snapshot, watchlists_db, contract["academic"]["id"]
            )
        items = academic_delivery.briefing_items(academic_snapshot)
        omitted = academic_snapshot["omitted_count"]
        selection = BriefingSelection(tuple(items), len(items) + omitted, len(items), omitted)
        _transition(
            stages,
            "select",
            "ready",
            candidate_count=selection.candidate_count,
            selected_count=selection.selected_count,
            omitted_count=selection.omitted_count,
            academic_briefing_id=academic_snapshot["id"],
        )
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            selected_count=selection.selected_count,
            omitted_count=selection.omitted_count,
        )
    elif durable_selection:
        try:
            selection = await _load_durable_selection(watchlists_db, stages)
        except asyncio.CancelledError:
            _transition(stages, "select", "cancelled", code="selection_reload_cancelled", retryable=True)
            _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="cancelled")
            raise
        except Exception:  # noqa: BLE001 - snapshot reload boundary persists failure
            _transition(stages, "select", "failed", code="selection_snapshot_missing", retryable=True)
            occurrence = _save_occurrence(
                watchlists_db,
                int(occurrence.id),
                stages,
                artifact_status="failed",
            )
            return _TextFlowResult(occurrence, [], None)
    else:
        _transition(stages, "select", "running")
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="running",
        )
        try:
            selection = await _load_selection(
                watchlists_db,
                run_id=int(run.id),
                limit=briefing_selection_limit(contract),
            )
        except asyncio.CancelledError:
            _transition(stages, "select", "cancelled", code="selection_cancelled", retryable=True)
            _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="cancelled")
            raise
        except Exception:  # noqa: BLE001 - orchestration boundary persists selection failures
            _transition(stages, "select", "failed", code="selection_load_failed", retryable=True)
            occurrence = _save_occurrence(
                watchlists_db,
                int(occurrence.id),
                stages,
                artifact_status="failed",
            )
            return _TextFlowResult(occurrence, [], None)
        selected_item_ids = [
            int(item.get("id") if isinstance(item, Mapping) else item.id)
            for item in selection.items
        ]
        _transition(
            stages,
            "select",
            "ready",
            candidate_count=selection.candidate_count,
            selected_count=selection.selected_count,
            omitted_count=selection.omitted_count,
            selected_item_ids=selected_item_ids,
        )
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            selected_count=selection.selected_count,
            omitted_count=selection.omitted_count,
        )

    if academic_snapshot is None:
        items = _normalize_items(selection.items)
    checked_at = str(getattr(run, "finished_at", None) or _utcnow_iso())
    next_run_at = _next_run_at(watchlists_db, job)
    source_counts = academic_delivery.source_counts(academic_snapshot) if academic_snapshot else _source_counts(run)
    title = str(contract["editorial"].get("show_name") or getattr(job, "name", "Watchlist briefing"))

    stored_content = stages["render_text"].get("content")
    if not rerender and stages["render_text"].get("status") == "ready" and isinstance(stored_content, str):
        content = stored_content
        checked_at = str(stages["render_text"].get("checked_at") or checked_at)
        if "next_run_at" in stages["render_text"]:
            next_run_at = stages["render_text"].get("next_run_at")
        stored_source_counts = stages["render_text"].get("source_counts")
        if isinstance(stored_source_counts, Mapping):
            source_counts = {key: int(stored_source_counts.get(key, 0)) for key in source_counts}
    else:
        _transition(stages, "render_text", "running")
        occurrence = _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="running")
        try:
            content = (
                academic_delivery.render_markdown(academic_snapshot, items)
                if academic_snapshot
                else _render_briefing_text(
                    user_id=user_id,
                    title=title,
                    items=items,
                    contract=contract,
                    checked_at=checked_at,
                    next_run_at=next_run_at,
                    source_counts=source_counts,
                    selection=selection,
                    selection_cap=briefing_selection_limit(contract),
                )
            )
        except asyncio.CancelledError:
            _transition(stages, "render_text", "cancelled", code="text_render_cancelled", retryable=True)
            _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="cancelled")
            raise
        except Exception:  # noqa: BLE001 - orchestration boundary persists renderer failures
            _transition(stages, "render_text", "failed", code="text_render_failed", retryable=True)
            occurrence = _save_occurrence(
                watchlists_db,
                int(occurrence.id),
                stages,
                artifact_status="failed",
            )
            return _TextFlowResult(occurrence, items, None)
        _transition(
            stages,
            "render_text",
            "ready",
            content=content,
            content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            checked_at=checked_at,
            next_run_at=next_run_at,
            source_counts=dict(source_counts),
        )
        occurrence = _save_occurrence(watchlists_db, int(occurrence.id), stages)

    metadata = _metadata(
        occurrence=occurrence,
        contract=contract,
        selection=selection,
        items=items,
        run=run,
        job=job,
        checked_at=checked_at,
        next_run_at=next_run_at,
        source_counts=source_counts,
        output_version=output_version,
    )
    if "academic" in contract:
        await asyncio.to_thread(academic_delivery.require_current, watchlists_db, contract["academic"], job.id)
    _transition(stages, "persist_text", "running", output_version=output_version)
    occurrence = _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="running")
    try:
        output_id = await _persist_text_output(
            user_id=user_id,
            collections_db=collections_db,
            occurrence=occurrence,
            job=job,
            run=run,
            contract=contract,
            content=content,
            metadata=metadata,
            output_version=output_version,
        )
    except asyncio.CancelledError:
        _transition(stages, "persist_text", "cancelled", code="text_persist_cancelled", retryable=True)
        _save_occurrence(watchlists_db, int(occurrence.id), stages, artifact_status="cancelled")
        raise
    except Exception:  # noqa: BLE001 - orchestration boundary persists storage failures
        _transition(stages, "persist_text", "failed", code="text_persist_failed", retryable=True)
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            artifact_status="failed",
        )
        return _TextFlowResult(occurrence, items, None)

    # The row is now the durable idempotency anchor. A crash in this link update is
    # deliberately allowed to propagate; replay recovers the row by its stable key.
    _transition(
        stages,
        "persist_text",
        "ready",
        artifact_id=output_id,
        output_version=output_version,
    )
    occurrence = _save_occurrence(
        watchlists_db,
        int(occurrence.id),
        stages,
        output_id=output_id,
        artifact_status="running" if contract["audio"]["enabled"] else "ready",
    )
    return _TextFlowResult(occurrence, items, output_id)


async def fulfill_watchlist_briefing(
    *,
    user_id: int,
    job: Any,
    run: Any,
    watchlists_db: Any,
    collections_db: Any,
    scheduler: Any | None = None,
    tenant_id: str | None = None,
    academic_snapshot: dict[str, Any] | None = None,
) -> FulfillmentResult:
    """Fulfill one logical Watchlists occurrence without duplicate artifacts."""
    output_prefs = academic_snapshot["output_prefs"] if academic_snapshot else _job_output_prefs(job)
    contract = get_briefing_contract(
        output_prefs,
        scheduled=bool(getattr(job, "schedule_expr", None)),
    )
    if academic_snapshot:
        contract["academic"] = {
            key: academic_snapshot[key] for key in ("id", "monitor_id", "revision", "occurrence")
        }
    occurrence_key = _occurrence_key(user_id, job, run, contract)
    occurrence = watchlists_db.create_or_get_briefing_occurrence(
        run_id=int(run.id),
        occurrence_key=occurrence_key,
        contract_json=json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    )
    if academic_snapshot:
        # The first committed contract owns both the selection and its channel receipts.
        if json.loads(occurrence.contract_json)["academic"] != contract["academic"] or occurrence.run_id != run.id:
            raise ValueError("stale_radar_briefing")
        contract = json.loads(occurrence.contract_json)
    audio_enabled = bool(contract["audio"]["enabled"])
    delivery_configured = _delivery_configured(contract)
    stages = _read_stages(
        occurrence,
        run=run,
        audio_enabled=audio_enabled,
        delivery_configured=delivery_configured,
    )
    if academic_snapshot and occurrence.output_id and (not audio_enabled or occurrence.audio_task_id):
        return await _schedule_delivery_after_artifacts(
            _result(occurrence, stages), contract=contract, watchlists_db=watchlists_db, scheduler=scheduler
        )
    is_new_occurrence = (
        str(getattr(occurrence, "stages_json", None) or "{}").strip() == "{}"
        and occurrence.output_id is None
        and occurrence.audio_task_id is None
    )
    if is_new_occurrence and not delivery_configured and occurrence.delivery_status == "waiting_for_artifacts":
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            delivery_status="not_configured",
        )
    output_version = int(stages["persist_text"].get("output_version") or 1)
    retry_audio = academic_snapshot is not None and audio_refused(stages)
    existing = _existing_output(collections_db, occurrence, output_version=output_version)
    if existing is not None:
        row, metadata = existing
        if stages["select"].get("status") != "ready":
            _transition(
                stages,
                "select",
                "ready",
                candidate_count=int(metadata.get("candidate_count") or 0),
                selected_count=int(metadata.get("selected_count") or 0),
                omitted_count=int(metadata.get("omitted_count") or 0),
                selected_item_ids=list(metadata.get("item_ids") or []),
            )
        if stages["render_text"].get("status") != "ready":
            _transition(stages, "render_text", "ready")
        _transition(
            stages,
            "persist_text",
            "ready",
            artifact_id=int(row.id),
            output_version=output_version,
        )
        occurrence = _save_occurrence(
            watchlists_db,
            int(occurrence.id),
            stages,
            output_id=int(row.id),
            selected_count=int(metadata.get("selected_count") or 0),
            omitted_count=int(metadata.get("omitted_count") or 0),
            artifact_status=(
                "ready"
                if not audio_enabled
                else occurrence.artifact_status
                if occurrence.artifact_status in {"failed", "cancelled"}
                else "running"
            ),
        )
        recovered_audio = _recover_audio_submission(
            metadata=metadata,
            occurrence=occurrence,
            stages=stages,
            watchlists_db=watchlists_db,
        )
        if recovered_audio is not None:
            return await _schedule_delivery_after_artifacts(
                _result(recovered_audio, stages),
                contract=contract,
                watchlists_db=watchlists_db,
                scheduler=scheduler,
            )
        if not audio_enabled or occurrence.audio_task_id:
            return await _schedule_delivery_after_artifacts(
                _result(occurrence, stages),
                contract=contract,
                watchlists_db=watchlists_db,
                scheduler=scheduler,
            )
        if stages["compose_audio_script"]["status"] == "failed" and not retry_audio:
            return _result(occurrence, stages)
        items = metadata.get("briefing_items")
        if not isinstance(items, list):
            raise ValueError("briefing_selection_missing")
    else:
        text_flow = await _run_text_flow(
            user_id=user_id,
            job=job,
            run=run,
            contract=contract,
            occurrence=occurrence,
            stages=stages,
            watchlists_db=watchlists_db,
            collections_db=collections_db,
            output_version=output_version,
            academic_snapshot=academic_snapshot,
        )
        occurrence = text_flow.occurrence
        if text_flow.output_id is None:
            return _result(occurrence, stages)
        items = text_flow.items
        if not audio_enabled:
            return await _schedule_delivery_after_artifacts(
                _result(occurrence, stages),
                contract=contract,
                watchlists_db=watchlists_db,
                scheduler=scheduler,
            )
    result = await _submit_audio(
        user_id=user_id,
        job=job,
        run=run,
        contract=contract,
        occurrence=occurrence,
        stages=stages,
        items=items,
        collections_db=collections_db,
        watchlists_db=watchlists_db,
        scheduler=scheduler,
        output_version=output_version,
        tenant_id=tenant_id,
        allow_retry=retry_audio,
    )
    return await _schedule_delivery_after_artifacts(
        result,
        contract=contract,
        watchlists_db=watchlists_db,
        scheduler=scheduler,
    )


async def retry_briefing_stage(
    *,
    user_id: int,
    occurrence_id: int,
    stage: str,
    watchlists_db: Any,
    collections_db: Any,
    scheduler: Any | None = None,
    regenerate: bool = False,
    tenant_id: str | None = None,
) -> FulfillmentResult:
    """Retry one failed/missing artifact stage while reusing durable outputs."""
    if stage not in {
        "render_text",
        "persist_text",
        "compose_audio_script",
        "persist_audio_script",
        "generate_audio",
        "persist_audio",
    }:
        raise ValueError("unsupported_briefing_retry_stage")
    occurrence = watchlists_db.get_briefing_occurrence(occurrence_id)
    job = watchlists_db.get_job(int(occurrence.job_id))
    run = watchlists_db.get_run(int(occurrence.run_id))
    try:
        contract = json.loads(occurrence.contract_json)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_briefing_occurrence_contract") from exc
    if not isinstance(contract, dict):
        raise ValueError("invalid_briefing_occurrence_contract")
    if "academic" in contract:
        await asyncio.to_thread(academic_delivery.require_current, watchlists_db, contract["academic"], job.id)
        if regenerate:
            raise ValueError("immutable_radar_briefing")
    audio_enabled = bool(contract.get("audio", {}).get("enabled"))
    stages = _read_stages(
        occurrence,
        run=run,
        audio_enabled=audio_enabled,
        delivery_configured=_delivery_configured(contract),
    )
    current_status = stages[stage]["status"]
    if not regenerate and current_status not in {"failed", "not_started"}:
        return _result(occurrence, stages)

    if stage in {"render_text", "persist_text"}:
        current_version = int(stages["persist_text"].get("output_version") or 1)
        output_version = current_version + 1 if regenerate else current_version
        text_flow = await _run_text_flow(
            user_id=user_id,
            job=job,
            run=run,
            contract=contract,
            occurrence=occurrence,
            stages=stages,
            watchlists_db=watchlists_db,
            collections_db=collections_db,
            output_version=output_version,
            rerender=stage == "render_text",
        )
        occurrence = text_flow.occurrence
        if text_flow.output_id is None:
            return _result(occurrence, stages)
        result = _result(occurrence, stages)
        if audio_enabled:
            result = await _submit_audio(
                user_id=user_id,
                job=job,
                run=run,
                contract=contract,
                occurrence=occurrence,
                stages=stages,
                items=text_flow.items,
                collections_db=collections_db,
                watchlists_db=watchlists_db,
                scheduler=scheduler,
                output_version=output_version,
                tenant_id=tenant_id,
                requested_stage="compose_audio_script",
                allow_retry=True,
            )
        return await _schedule_delivery_after_artifacts(
            result,
            contract=contract,
            watchlists_db=watchlists_db,
            scheduler=scheduler,
        )

    if not audio_enabled:
        raise ValueError("audio_not_selected")
    text_version = int(stages["persist_text"].get("output_version") or 1)
    existing = _existing_output(collections_db, occurrence, output_version=text_version)
    if existing is None:
        raise ValueError("ready_text_output_required")
    _, metadata = existing
    items = metadata.get("briefing_items")
    if not isinstance(items, list):
        raise ValueError("briefing_selection_missing")
    current_version = int(metadata.get("audio_output_version") or 1)
    output_version = current_version + 1 if regenerate else current_version
    result = await _submit_audio(
        user_id=user_id,
        job=job,
        run=run,
        contract=contract,
        occurrence=occurrence,
        stages=stages,
        items=copy.deepcopy(items),
        collections_db=collections_db,
        watchlists_db=watchlists_db,
        scheduler=scheduler,
        output_version=output_version,
        tenant_id=tenant_id,
        requested_stage=stage,
        allow_retry=True,
    )
    return await _schedule_delivery_after_artifacts(
        result,
        contract=contract,
        watchlists_db=watchlists_db,
        scheduler=scheduler,
    )


__all__ = [
    "BriefingSelection",
    "FulfillmentResult",
    "audio_refused",
    "audio_request_id_for_occurrence",
    "fulfill_watchlist_briefing",
    "no_material_updates_markdown",
    "retry_briefing_stage",
]
