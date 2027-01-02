"""State management adapters: batch, cache_result, retry, checkpoint.

These adapters handle workflow state and caching operations.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

from loguru import logger

from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Workflows.adapters._common import (
    resolve_artifacts_dir,
    resolve_workflow_cache_owner,
    workflow_chroma_manager,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import get_adapter, registry
from tldw_Server_API.app.core.Workflows.adapters.control._config import (
    BatchConfig,
    CacheResultConfig,
    CheckpointConfig,
    RetryConfig,
)
from tldw_Server_API.app.core.Workflows.failures import is_retriable_reason

_ChromaError: type[BaseException] | None = None
try:
    from chromadb.errors import ChromaError as _ImportedChromaError
except ImportError:
    pass
else:
    _ChromaError = _ImportedChromaError

_STATE_ADAPTER_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    ConnectionError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    *((_ChromaError,) if _ChromaError is not None else ()),
)
_STATE_JSON_EXCEPTIONS = (TypeError, ValueError, json.JSONDecodeError)


def _close_chroma_manager(manager: Any) -> None:
    """Deterministically release a ChromaDBManager handle after cache operations complete."""
    close = getattr(manager, "close", None)
    if callable(close):
        with contextlib.suppress(*_STATE_ADAPTER_EXCEPTIONS):
            close()


def _get_workflow_cache_collection(collection_name: str, user_id: str) -> tuple[Any, Collection | None]:
    """Resolve the Chroma manager and collection holding one account's workflow cache.

    Returning ``(manager, collection)`` keeps ``ChromaDBManager`` (and its
    ``GuardedClient`` reference count) alive across the caller's operations.
    """
    manager = workflow_chroma_manager(user_id)
    if not manager:
        return None, None
    try:
        collection = manager.get_or_create_collection(collection_name=collection_name)
    except BaseException:
        _close_chroma_manager(manager)
        raise
    return manager, collection


@registry.register(
    "batch",
    category="control",
    description="Batch items into chunks for processing",
    parallelizable=False,
    tags=["control", "data"],
    config_model=BatchConfig,
)
async def run_batch_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Batch items into chunks for processing.

    Config:
      - items: list (or from prev)
      - batch_size: int (default 10)
    Output: { "batches": [...], "batch_count": n, "total_items": n }
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    items = config.get("items")
    if items is None:
        prev = context.get("prev") or context.get("last") or {}
        items = prev.get("items") or prev.get("documents") or prev.get("records")
        if items is None and isinstance(prev, list):
            items = prev

    if not isinstance(items, list):
        return {"error": "missing_items", "batches": [], "batch_count": 0}

    batch_size = int(config.get("batch_size", 10))
    if batch_size < 1:
        batch_size = 1

    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]

    return {"batches": batches, "batch_count": len(batches), "total_items": len(items), "batch_size": batch_size}


@registry.register(
    "cache_result",
    category="control",
    description="Cache step result by key for reuse",
    parallelizable=False,
    tags=["control", "cache"],
    config_model=CacheResultConfig,
)
async def run_cache_result_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Cache step result by key for reuse.

    Config:
      - key: str (cache key)
      - ttl_seconds: int (default 3600)
      - action: get|set|get_or_set|invalidate (default get_or_set)
      - data: any (data to cache, defaults to prev)
    Output: { "cached": bool, "data": any, ... }
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    action = config.get("action", "get_or_set")  # get, set, get_or_set, invalidate
    cache_key = config.get("key")
    if not cache_key:
        if action == "invalidate":
            return {"invalidated": False, "key": cache_key, "error": "missing_cache_key"}
        return {"error": "missing_cache_key", "cached": False}

    ttl_seconds = int(config.get("ttl_seconds", 3600))

    # Get data to cache (for set operations)
    data = config.get("data")
    if data is None:
        prev = context.get("prev") or context.get("last") or {}
        data = prev

    def _error_response(error_code: str) -> dict[str, Any]:
        if action == "invalidate":
            return {"invalidated": False, "key": cache_key, "error": error_code}
        return {"cached": False, "data": data, "error": error_code}

    owner = resolve_workflow_cache_owner(context)
    if owner is None:
        return _error_response("missing_user_id")

    manager: Any = None
    try:
        # Only the former process-wide store needs a cold start. Do not read,
        # overwrite or delete its ambiguous entries, even in single-user mode.
        cache_collection_name = "workflow_cache_v2" if owner.legacy_store else "workflow_cache"
        try:
            resolved = _get_workflow_cache_collection(cache_collection_name, owner.user_id)
            if isinstance(resolved, tuple) and len(resolved) == 2:
                manager, collection = resolved
            else:
                collection = resolved
        except _STATE_ADAPTER_EXCEPTIONS:
            return _error_response("cache_collection_error")
        if not collection:
            return _error_response("cache_unavailable")

        if action == "invalidate":
            try:
                # Chroma treats a missing ID as a successful no-op.
                collection.delete(ids=[cache_key])
            except _STATE_ADAPTER_EXCEPTIONS:
                logger.exception("Workflow cache invalidate failed key={}", cache_key)
                return {"invalidated": False, "key": cache_key, "error": "cache_invalidate_error"}
            return {"invalidated": True, "key": cache_key}

        if action in ("get", "get_or_set"):
            try:
                result = collection.get(ids=[cache_key], include=["metadatas", "documents"])
                if result and result.get("ids") and result["ids"]:
                    meta = result.get("metadatas", [{}])[0] or {}
                    cached_at = meta.get("cached_at", 0)
                    if time.time() - cached_at <= ttl_seconds:
                        cached_data = meta.get("data")
                        if isinstance(cached_data, str):
                            with contextlib.suppress(_STATE_JSON_EXCEPTIONS):
                                cached_data = json.loads(cached_data)
                        return {"cached": True, "data": cached_data, "key": cache_key, "age_seconds": int(time.time() - cached_at)}
            except _STATE_ADAPTER_EXCEPTIONS:
                pass

        if action in ("set", "get_or_set"):
            try:
                data_str = json.dumps(data) if not isinstance(data, str) else data
                collection.upsert(
                    ids=[cache_key],
                    documents=[cache_key],
                    metadatas=[{"data": data_str, "cached_at": time.time()}],
                )
                return {"cached": False, "stored": True, "data": data, "key": cache_key}
            except _STATE_ADAPTER_EXCEPTIONS:
                return {"cached": False, "data": data, "error": "cache_store_error"}

        return {"cached": False, "data": data}

    except _STATE_ADAPTER_EXCEPTIONS:
        logger.exception("Cache result error")
        return _error_response("cache_result_error")
    finally:
        if manager is not None:
            _close_chroma_manager(manager)


@registry.register(
    "retry",
    category="control",
    description="Wrap a step with retry logic",
    parallelizable=False,
    tags=["control", "error-handling"],
    config_model=RetryConfig,
)
async def run_retry_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Wrap a registered step with its own attempt budget.

    Catalog definitions count the first call in max_attempts and specify the
    initial delay in milliseconds. Stored flat definitions count additional
    retries and use a one-second initial delay with capped exponential backoff.
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    try:
        if "step" in config:
            settings = RetryConfig.model_validate(config)
            step_type = settings.step.get("type")
            step_config = settings.step.get("config", {})
            attempts = settings.max_attempts
            delay = settings.delay_ms / 1000
            multiplier = settings.backoff_multiplier
            max_delay = float("inf")
            patterns = settings.retry_on_errors
        else:
            step_type = config.get("step_type")
            step_config = config.get("step_config", {})
            if "max_attempts" in config:
                attempts = int(config["max_attempts"])
            else:
                attempts = int(config.get("max_retries", 3)) + 1
            delay = float(config.get("delay_ms", 1000)) / 1000
            multiplier = float(config.get("backoff_multiplier", config.get("backoff_base", 2.0)))
            max_delay = float(config.get("backoff_max", 30.0))
            patterns = config.get("retry_on_errors")
    except (TypeError, ValueError, OverflowError):
        return {"error": "invalid_retry_config", "result": None}

    if not isinstance(step_type, str) or not step_type:
        return {"error": "missing_step_type", "result": None}
    if not isinstance(step_config, dict) or attempts < 1:
        return {"error": "invalid_retry_config", "result": None}
    adapter = get_adapter(step_type)
    if adapter is None:
        return {"error": f"unknown_step_type: {step_type}", "result": None}

    attempt = 1
    while True:
        try:
            result = await adapter(step_config, context)
        except ModerationExecutionError:
            raise
        except _STATE_ADAPTER_EXCEPTIONS as exc:
            # Match the original reason locally, without exposing exception details.
            reason = str(exc)
            error = "retry_step_error"
            retryable = getattr(exc, "retryable", True)
        else:
            if isinstance(result, dict) and result.get("__status__") == "cancelled":
                return result
            if not isinstance(result, dict) or not result.get("error"):
                return {"result": result, "attempts": attempt, "success": True}
            reason = error = str(getattr(result, "reason_code", None) or result["error"])
            retryable = getattr(result, "retryable", result.get("retryable", True))

        if (
            attempt >= attempts
            or not retryable
            or not is_retriable_reason(reason)
            or (patterns and not any(pattern in reason for pattern in patterns))
        ):
            return {"error": error, "attempts": attempt, "success": False}

        if not await _wait_for_retry(min(delay, max_delay), context):
            return {"__status__": "cancelled"}
        delay *= multiplier
        attempt += 1


async def _wait_for_retry(delay: float, context: dict[str, Any]) -> bool:
    """Return false if the run is cancelled before or during backoff."""
    is_cancelled = context.get("is_cancelled")
    if not callable(is_cancelled):
        if delay > 0:
            await asyncio.sleep(delay)
        return True

    # The engine's callback checks the database. Poll only during long waits.
    while not is_cancelled():
        if delay <= 0:
            return True
        interval = min(delay, 1.0)
        await asyncio.sleep(interval)
        delay -= interval
    return False


@registry.register(
    "checkpoint",
    category="control",
    description="Save workflow state for recovery",
    parallelizable=False,
    tags=["control", "state"],
    config_model=CheckpointConfig,
)
async def run_checkpoint_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Save workflow state for recovery.

    Config:
      - checkpoint_id: str (auto-generated if not provided)
      - data: any (defaults to prev + inputs)
    Output: { "checkpoint_id": str, "saved": bool, "run_id": str }
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    checkpoint_id = config.get("checkpoint_id") or f"checkpoint_{int(time.time()*1000)}"
    data = config.get("data")
    if data is None:
        prev = context.get("prev") or context.get("last") or {}
        data = {"prev": prev, "inputs": context.get("inputs", {})}

    run_id = context.get("run_id")

    try:
        # Store checkpoint as an event
        if callable(context.get("append_event")):
            context["append_event"]("checkpoint", {
                "checkpoint_id": checkpoint_id,
                "data": data,
            })

        # Also store as artifact for persistence
        if callable(context.get("add_artifact")):
            step_run_id = str(context.get("step_run_id") or checkpoint_id)
            art_dir = resolve_artifacts_dir(step_run_id)
            art_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_file = art_dir / f"{checkpoint_id}.json"
            checkpoint_file.write_text(json.dumps(data, default=str), encoding="utf-8")

            context["add_artifact"](
                type="checkpoint",
                uri=f"file://{checkpoint_file}",
                size_bytes=checkpoint_file.stat().st_size,
                mime_type="application/json",
                metadata={"checkpoint_id": checkpoint_id},
            )

        return {"checkpoint_id": checkpoint_id, "saved": True, "run_id": run_id}

    except _STATE_ADAPTER_EXCEPTIONS:
        logger.exception("Checkpoint error")
        return {"error": "checkpoint_error", "checkpoint_id": checkpoint_id, "saved": False}
