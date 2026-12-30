"""Embeddings Redis Streams worker (minimal pipeline)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypedDict
from uuid import UUID, uuid4

from loguru import logger

from tldw_Server_API.app.core.config_sections.embeddings import redis_reclaim_idle_ms
from tldw_Server_API.app.core.Embeddings import redis_pipeline
from tldw_Server_API.app.core.Embeddings.content_payload import decode_content_payload
from tldw_Server_API.app.core.Embeddings.services import jobs_worker
from tldw_Server_API.app.core.Infrastructure.redis_factory import (
    InMemoryAsyncRedis,
    create_async_redis_client,
    create_sync_redis_client,
)

_STAGE_JOB_TYPES = {
    "chunking": "embeddings_chunking",
    "embedding": "embeddings_embedding",
    "storage": "embeddings_storage",
    "content": "content_embeddings",
}


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    try:
        return int(raw) if raw is not None else int(default)
    except (TypeError, ValueError):
        return int(default)


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    try:
        return float(raw) if raw is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


def _retry_limits() -> dict[str, int]:
    return {
        "max_retries": _env_int("EMBEDDINGS_REDIS_MAX_RETRIES", 2),
        "base_backoff": _env_int("EMBEDDINGS_REDIS_RETRY_BACKOFF_BASE", 2),
        "max_backoff": _env_int("EMBEDDINGS_REDIS_RETRY_BACKOFF_MAX", 30),
    }


async def _ensure_group(client: Any, *, stream: str, group: str) -> None:
    try:
        try:
            await client.xgroup_create(stream, group, id="0", mkstream=True)
        except TypeError:
            await client.xgroup_create(stream, group, id="0")
    except Exception as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def _normalize_payload(fields: dict[str, Any]) -> dict[str, Any]:
    payload = dict(fields)
    # These fields are objects on the Jobs path and JSON strings on the wire.
    # Text, document IDs and other user strings must remain literal.
    for key in ("metadata", "provenance"):
        value = payload.get(key)
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                decoded = json.loads(value)
                if isinstance(decoded, dict):
                    payload[key] = decoded
    return payload


# The PEL is the ownership authority. Redis scripts do not roll back on
# command errors: XADD must precede XACK and removal of the saved decision.
_DELIVERY = """
local p = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[3], ARGV[3], 1)
if #p == 0 or p[1][2] ~= ARGV[2] then return {0} end
local action = ARGV[4]
if action == 'resume' then
    redis.call('XCLAIM', KEYS[1], ARGV[1], ARGV[2], 0, ARGV[3], 'JUSTID')
    return {1, redis.call('GET', KEYS[2])}
elseif action == 'save' then
    redis.call('SET', KEYS[2], ARGV[5])
else
    if redis.acl_check_cmd then
        if not redis.acl_check_cmd('XACK', KEYS[1], ARGV[1], ARGV[3]) or
           not redis.acl_check_cmd('DEL', KEYS[2], KEYS[3]) then
            return redis.error_reply('Embedding delivery settlement denied')
        end
    else
        redis.call('XACK', KEYS[1], ARGV[1], '0-0')
    end
    if #KEYS == 4 then redis.call('XADD', KEYS[4], '*', unpack(ARGV, 5)) end
    redis.call('XACK', KEYS[1], ARGV[1], ARGV[3])
    -- The entry carries the user's text and nothing reads it again.
    local removed = redis.pcall('XDEL', KEYS[1], ARGV[3])
    local cleanup = redis.pcall('DEL', KEYS[2], KEYS[3])
    if (type(cleanup) == 'table' and cleanup.err) or (type(removed) == 'table' and removed.err) then return {2} end
end
return {1}
"""

_RENEW = """
for i = 3, #ARGV do
    local p = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[i], ARGV[i], 1)
    if #p > 0 and p[1][2] == ARGV[2] then
        redis.call('XCLAIM', KEYS[1], ARGV[1], ARGV[2], 0, ARGV[i], 'JUSTID')
    end
end
return 1
"""


@dataclass(frozen=True)
class _Delivery:
    client: Any
    stream: str
    group: str
    owner: str
    message_id: str

    @property
    def key(self) -> str:
        return f"{self.stream}:embedding-pending:{self.group}:{self.message_id}"

    async def command(self, action: str, *args: Any, target: str | None = None, admin_key: str | None = None) -> Any:
        keys = [self.stream, self.key, admin_key or self.key]
        if target:
            keys.append(target)
        response = await self.client.eval(_DELIVERY, len(keys), *keys, self.group, self.owner,
                                          self.message_id, action, *args)
        if response[0] == 2:
            logger.warning("Embeddings entry {} settled but Redis denied removing it or its checkpoint", self.message_id)
        if not response[0]:
            raise RuntimeError("Redis embedding delivery is no longer owned")
        return response[1] if len(response) > 1 else None


class _DeliveryToken(TypedDict, total=False):
    delivery_token: str


async def _run_stage(stage: str, payload: dict[str, Any], job: dict[str, Any], root_uuid: str,
                     media_id: int | None, user_id: str) -> tuple[str, dict[str, Any]]:
    embedding_model, embedding_provider = jobs_worker._resolve_model_provider(
        payload.get("embedding_model"), payload.get("embedding_provider"),
    )
    payload.update(embedding_model=embedding_model, embedding_provider=embedding_provider)
    chunk_size = jobs_worker._coerce_int(payload.get("chunk_size"), 1000)
    chunk_overlap = jobs_worker._coerce_int(payload.get("chunk_overlap"), 200)
    if stage != "content" and media_id is None:
        raise jobs_worker.EmbeddingsJobError("Missing media_id in job payload", retryable=False)
    if stage == "chunking" and media_id is not None:
        result, skip = await jobs_worker._handle_chunking_job(
            job,
            payload,
            media_id=media_id,
            user_id=user_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            root_uuid=root_uuid,
        )
        if skip:
            payload_result = jobs_worker._empty_stage_result(result, embedding_model, embedding_provider)
            return "completed", payload_result
        next_payload = dict(payload)
        next_payload.update(result)
        return "embedding", next_payload

    if stage == "embedding" and media_id is not None:
        result = await jobs_worker._handle_embedding_job(
            job,
            payload,
            media_id=media_id,
            user_id=user_id,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            root_uuid=root_uuid,
        )
        next_payload = dict(payload)
        next_payload.update(result)
        next_payload["embedding_model"] = result.get("embedding_model") or embedding_model
        next_payload["embedding_provider"] = result.get("embedding_provider") or embedding_provider
        return "storage", next_payload

    if stage == "storage" and media_id is not None:
        result = await jobs_worker._handle_storage_job(
            job,
            payload,
            media_id=media_id,
            user_id=user_id,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            root_uuid=root_uuid,
        )
        return "completed", result

    if stage == "content":
        result = await jobs_worker._handle_content_job(
            job,
            payload,
            media_id=media_id,
            user_id=user_id,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            root_uuid=root_uuid,
        )
        return "completed", result

    raise jobs_worker.EmbeddingsJobError(f"Unsupported embeddings stage {stage}", retryable=False)


async def _decide(stage: str, message_id: str, fields: dict[str, Any],
                  streams: redis_pipeline.RedisEmbeddingsQueues) -> dict[str, Any]:
    payload = dict(fields)
    payload["current_stage"] = stage
    root = payload.get("root_job_uuid") or payload.get("job_id") or payload.get("root_job_id")
    job = {"uuid": message_id, "queue": streams.streams[stage], "job_type": _STAGE_JOB_TYPES[stage],
           "owner_user_id": payload.get("user_id"), "request_id": payload.get("request_id"),
           "trace_id": payload.get("trace_id")}
    media_id = user_id = None
    try:
        if not root:
            raise jobs_worker.EmbeddingsJobError("Missing root_job_uuid in embeddings payload")
        payload["root_job_uuid"] = str(root)
        if stage == "content":
            payload = decode_content_payload(payload)
        payload = _normalize_payload(payload)
        media_id = jobs_worker._job_media_id(_STAGE_JOB_TYPES[stage], payload)
        user_id = jobs_worker._get_user_id(job, payload)
        action, result = await _run_stage(stage, payload, job, str(root), media_id, user_id)
    except Exception as exc:
        retry = _retry_limits()
        count = jobs_worker._coerce_int(payload.get("retry_count"), 0)
        if isinstance(exc, jobs_worker.EmbeddingsJobError) and exc.retryable and count < retry["max_retries"]:
            backoff = getattr(exc, "backoff_seconds", retry["base_backoff"] * 2 ** count)
            await asyncio.sleep(min(backoff, retry["max_backoff"]))
            return {"action": stage, "result": dict(payload, retry_count=count + 1, last_error=str(exc))}
        action, result = "failed", {"error": str(exc), "failed_stage": stage, "failed_at": int(time.time())}
    return {"action": action, "result": result, "payload": payload, "media_id": media_id, "user_id": user_id}


def _job_was_cancelled(root_uuid: Any) -> bool:
    """Whether the job behind a queued message was cancelled, also by erasing its owner's data.

    The message still carries the text, so running it would write erased content back (ADR-374).
    """
    try:
        root = str(UUID(str(root_uuid)))
    except ValueError:
        return False  # Some old standalone stages used another kind of key and have no job.
    manager = jobs_worker._jobs_manager()
    with manager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
        job = manager.get_job_or_archived_by_uuid(root)
    if job is None:
        # Not proof of a cancellation. The worker may not share the API's Jobs database.
        logger.warning("Embeddings root job {} not found, so a cancellation cannot be seen. "
                       "Workers need the Jobs database of the API.", root)
    return job is not None and job.get("status") == "cancelled"


async def _admin_recovery(delivery: _Delivery, fields: dict[str, Any], ref: str) -> tuple[str | None, bool]:
    """Authorize only the operator-created entry for this exact failed root."""
    from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import (
        EmbeddingsDLQRecovery,
        matches_embeddings_stage_failure,
    )

    key = redis_pipeline.admin_receipt_key(delivery.stream, ref)
    record = await delivery.client.get(key)
    if not record:
        return None, False
    mid, _, data = record.partition(" ")
    if mid != delivery.message_id:
        return None, False
    proof = json.loads(data)
    if fields.get("root_job_uuid") != proof["root"] or fields.get("user_id") != proof["owner"]:
        return key, False
    manager = jobs_worker._jobs_manager()
    root = manager.get_job_by_uuid(proof["root"])
    if not root or root.get("owner_user_id") != proof["owner"] or root.get("domain") != "embeddings":
        return key, False
    failure = EmbeddingsDLQRecovery(proof["token"], proof["error"], f"embedding-admin:{delivery.key}")
    if root.get("status") in {"queued", "processing"}:
        if root.get("completion_token") != failure.next_token:
            return key, False
    elif not matches_embeddings_stage_failure(root, failure.previous_token, failure.error):
        return key, False
    manager.retry_failed_job_admission(
        job_id=root["id"], owner_user_id=proof["owner"], expected_uuid=proof["root"],
        domain="embeddings", queue=root["queue"], job_type="embeddings_pipeline",
        expected_payload=root["payload"], idempotency_key=root.get("idempotency_key"), embeddings_dlq_failure=failure,
    )
    fields["_embedding_recovery_token"] = failure.next_token
    return key, True


async def _handle_stage_message(
    *, stage: str, message_id: str, fields: dict[str, Any], client: Any,
    streams: redis_pipeline.RedisEmbeddingsQueues, delivery: _Delivery | None = None,
) -> None:
    # A retry by an operator checks its job below and also settles its receipt.
    is_admin_retry = delivery and fields.get("_embedding_admin_retry")
    if not is_admin_retry and await asyncio.to_thread(
        _job_was_cancelled, fields.get("root_job_uuid") or fields.get("job_id"),
    ):
        logger.info("Embeddings {} message {} dropped because its job was cancelled", stage, message_id)
        if delivery:
            await delivery.command("finish")
        return
    saved = await delivery.command("resume") if delivery else None
    admin_key = None
    fields = dict(fields)
    ref = fields.pop("_embedding_admin_retry", None)
    if saved:
        decision = json.loads(saved)
        admin_key = decision.get("admin_key")
    else:
        if delivery and ref:
            admin_key, allowed = await _admin_recovery(delivery, fields, ref)
            if not allowed:
                await delivery.command("finish", admin_key=admin_key)
                return
        generation = fields.get("_embedding_recovery_token") or (delivery.key if delivery else None)
        if stage in {"chunking", "content"} and fields.get("root_job_uuid"):
            jobs_worker._update_root_progress(fields["root_job_uuid"], progress_percent=1.0,
                                              progress_message=f"{stage} started", active_only=True, delivery_token=generation)
        decision = await _decide(stage, message_id, fields, streams)
        decision["delivery_token"] = generation
        if admin_key:
            decision["admin_key"] = admin_key
        if delivery:
            await delivery.command("save", json.dumps(decision))
    generation = decision.get("delivery_token") or (delivery.key if delivery else None)
    action, result = decision["action"], decision["result"]
    target = None
    wire = {}
    if action in streams.streams:
        if action != stage:
            root = result["root_job_uuid"]
            counts = {"total_chunks": result.get("total_chunks")}
            if stage == "embedding":
                counts["embedding_count"] = result.get("embedding_count")
            jobs_worker._update_root_result(root, result=counts, active_only=True, delivery_token=generation)
            jobs_worker._update_root_progress(root, progress_percent=33.0 if stage == "chunking" else 66.0,
                                              progress_message=f"{stage} completed", active_only=True, delivery_token=generation)
        target = streams.streams[action]
        wire = redis_pipeline.encode_stream_payload(result)
    else:
        payload = decision["payload"]
        root = payload.get("root_job_uuid")
        if not decision.get("projected"):
            projected = None
            token: _DeliveryToken = {"delivery_token": generation} if delivery and generation is not None else {}
            if root:
                if action == "completed":
                    projected = jobs_worker._update_root_job(root, status=action, result=result, **token)
                else:
                    projected = jobs_worker._update_root_job(root, status=action, error=result["error"], **token)
            user, media = decision["user_id"], decision["media_id"]
            if projected is not False and user is not None and media is not None and jobs_worker._should_track_media_state(
                _STAGE_JOB_TYPES[stage], payload,
            ):
                if action == "completed" and delivery and projected and generation is not None:
                    jobs_worker._project_stream_completion(payload=payload, user_id=user, media_id=media, root_uuid=root,
                                                           job={"uuid": message_id}, delivery_token=generation)
                elif action == "completed":
                    jobs_worker._mark_media_embeddings_complete(user_id=user, media_id=media)
                else:
                    jobs_worker._project_job_error(payload=payload, user_id=user, media_id=media,
                                                   error_message=result["error"], root_uuid=root,
                                                   job={"uuid": message_id}, **(token if projected else {}))
            if delivery:
                if projected and action == "failed":
                    decision["failure_token"] = generation
                decision["projected"] = True
                await delivery.command("save", json.dumps(decision))
        if action == "failed":
            target = streams.dlq_stream(stage)
            # Admin requeue reads flat wire fields and optionally validates the original object.
            wire = redis_pipeline.encode_stream_payload({
                **payload, **result, "payload": json.dumps(payload), "embedding_failure_token": decision.get("failure_token"),
            })
    if delivery:
        await delivery.command("finish", *(v for item in wire.items() for v in item), target=target, admin_key=admin_key)
    elif target:
        await client.xadd(target, wire)


def _renew_batch(stop: threading.Event, stream: str, group: str, owner: str,
                 ids: list[str], idle_ms: int) -> None:
    # Chunking, artifact I/O and local embedding work can block the worker's
    # event loop. Renew through an independent connection even during that work.
    interval = idle_ms / 3000
    client = None
    try:
        while not stop.wait(interval):
            try:
                if client is None:
                    timeout = min(5.0, max(interval, 0.1))
                    client = create_sync_redis_client(context="embeddings-redis-renew",
                                                      redis_kwargs={"socket_connect_timeout": timeout,
                                                                    "socket_timeout": timeout})
                client.eval(_RENEW, 1, stream, group, owner, *ids)
            except Exception as exc:
                logger.warning("Embeddings Redis lease renewal failed: {}", exc)
    finally:
        if client is not None:
            client.close()


async def _process_batch(
    client: Any, streams: redis_pipeline.RedisEmbeddingsQueues, stage: str, owner: str,
    messages: list, idle_ms: int, renew_pool: ThreadPoolExecutor | None,
) -> None:
    stream, group = streams.streams[stage], streams.groups[stage]
    stop = threading.Event()
    heartbeat = None
    if renew_pool:
        heartbeat = asyncio.get_running_loop().run_in_executor(
            renew_pool, _renew_batch, stop, stream, group, owner, [mid for mid, _ in messages], idle_ms,
        )
    try:
        for mid, fields in messages:
            delivery = _Delivery(client, stream, group, owner, mid) if renew_pool else None
            try:
                await _handle_stage_message(stage=stage, message_id=mid, fields=fields, client=client,
                                            streams=streams, delivery=delivery)
            except Exception as exc:
                logger.warning("Embeddings Redis delivery pending stage={} id={}: {}", stage, mid, exc)
            if delivery is None:
                await client.xdel(stream, mid)  # The in-memory stub never redelivers.
    finally:
        if heartbeat:
            stop.set()
            await heartbeat


async def _reclaim(client: Any, stream: str, group: str, owner: str, idle_ms: int,
                   cursor: str, batch: int, auto: bool) -> tuple[str, list, bool]:
    """Inspect one bounded PEL page; Redis 6.0 lacks XAUTOCLAIM."""
    if auto:
        from redis.exceptions import ResponseError
        try:
            cursor, claimed, *deleted = await client.xautoclaim(stream, group, owner, idle_ms,
                                                                start_id=cursor, count=batch)
        except ResponseError as exc:
            if "unknown command" not in str(exc).lower() or "xautoclaim" not in str(exc).lower():
                raise
        else:
            if deleted and deleted[0]:
                await client.delete(*(_Delivery(client, stream, group, owner, mid).key for mid in deleted[0]))
            return cursor, claimed, True
    entries = await client.xpending_range(stream, group, cursor, "+", batch)
    next_cursor = redis_pipeline.next_stream_id(entries[-1]["message_id"]) if len(entries) == batch else "0-0"
    ids = [entry["message_id"] for entry in entries if entry["time_since_delivered"] >= idle_ms]
    # XCLAIM rechecks actual idle time atomically; an intervening renewal wins.
    claimed = await client.xclaim(stream, group, owner, idle_ms, ids) if ids else []
    return next_cursor, claimed, False


async def _remove_handled(client: Any, stream: str, group: str) -> None:
    """Delete entries that were acknowledged but left in the stream, as versions before ADR-374 did.

    Everything up to the last delivered entry is either pending or handled, and a handled entry never
    becomes pending again, so reading and deleting need not be one step.
    """
    (state,) = [entry for entry in await client.xinfo_groups(stream) if entry["name"] == group]
    start = "-"
    while page := await client.xrange(stream, start, state["last-delivered-id"], count=100):
        first, last = page[0][0], page[-1][0]
        # Pending entries can outnumber the page, because deleted entries stay pending.
        entries = await client.xpending_range(stream, group, first, last, max(1, state["pending"]))
        pending = {entry["message_id"] for entry in entries}
        if handled := [mid for mid, _ in page if mid not in pending]:
            await client.xdel(stream, *handled)
        start = redis_pipeline.next_stream_id(last)


async def _worker_loop(stage: str, worker_id: str, stop_event: asyncio.Event) -> None:
    streams = redis_pipeline.load_queues()
    stream, group = streams.streams[stage], streams.groups[stage]
    batch = max(1, min(100, _env_int("EMBEDDINGS_REDIS_BATCH_SIZE", 1)))
    block_ms = max(1, _env_int("EMBEDDINGS_REDIS_POLL_INTERVAL_MS", 1000))
    idle_ms = redis_reclaim_idle_ms()
    client = await create_async_redis_client(context=f"embeddings-redis-{stage}",
                                             fallback_to_fake=redis_pipeline.allow_stub())
    native = not (isinstance(client, InMemoryAsyncRedis) or getattr(client, "_tldw_is_stub", False))
    owner = f"{worker_id}:{uuid4().hex}" if native else worker_id
    renew_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embeddings-lease") if native else None
    cursor = "0-0"
    auto = True
    try:
        await _ensure_group(client, stream=stream, group=group)
        if native:
            try:
                await _remove_handled(client, stream, group)
            except Exception as exc:
                logger.warning("Handled embeddings messages were not removed stage={}: {}", stage, exc)
        while not stop_event.is_set():
            try:
                claimed: list = []
                if native:
                    cursor, claimed, auto = await _reclaim(client, stream, group, owner, idle_ms, cursor, batch, auto)
                if claimed:
                    await _process_batch(client, streams, stage, owner, claimed, idle_ms, renew_pool)
                if stop_event.is_set():
                    break
                fresh = await client.xreadgroup(group, owner, streams={stream: ">"}, count=batch,
                                                block=None if claimed else block_ms)
                for _, messages in fresh:
                    await _process_batch(client, streams, stage, owner, messages, idle_ms, renew_pool)
            except Exception as exc:
                logger.warning("Embeddings Redis worker read error stage={}: {}", stage, exc)
                await asyncio.sleep(1)
    finally:
        if renew_pool:
            renew_pool.shutdown(wait=False, cancel_futures=True)
        with contextlib.suppress(Exception):
            await client.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Embeddings Redis Streams worker")
    parser.add_argument("--stage", choices=("chunking", "embedding", "storage", "content", "all"), default="all")
    args = parser.parse_args()

    stop_event = asyncio.Event()
    stages = ("chunking", "embedding", "storage", "content") if args.stage == "all" else (args.stage,)

    # The embedding and content stages call the batch function, which refuses until the override store is loaded
    # (ADR-086). Load it before any stage task exists; a store that cannot be read stops the worker.
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides

    async with contextlib.AsyncExitStack() as stack:
        if args.stage in {"embedding", "content", "all"}:
            await jobs_worker._enter_override_store(stack, standalone_llm_provider_overrides())
        tasks = []
        for stage in stages:
            count = _env_int(f"EMBEDDINGS_REDIS_WORKERS_{stage.upper()}", 1)
            for idx in range(max(1, count)):
                worker_id = (
                    os.getenv("EMBEDDINGS_REDIS_WORKER_ID") or f"embeddings-redis-{stage}-{os.getpid()}-{idx}"
                ).strip()
                tasks.append(asyncio.create_task(_worker_loop(stage, worker_id, stop_event)))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            stop_event.set()
        except Exception:
            stop_event.set()
            raise


if __name__ == "__main__":
    asyncio.run(main())
