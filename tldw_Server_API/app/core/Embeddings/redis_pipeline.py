"""Embeddings Redis Streams pipeline helpers."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any

from loguru import logger
from redis.exceptions import ConnectionError as RedisConnectionError

from tldw_Server_API.app.core.config import get_config_value
from tldw_Server_API.app.core.Infrastructure.redis_factory import (
    DEFAULT_REDIS_URL,
    InMemorySyncRedis,
    _resolve_url,
    create_sync_redis_client,
)
from tldw_Server_API.app.core.testing import is_truthy

_STAGE_STREAM_DEFAULTS = {
    "chunking": "embeddings:chunking",
    "embedding": "embeddings:embedding",
    "storage": "embeddings:storage",
    "content": "embeddings:content",
}
_STAGE_GROUP_DEFAULTS = {
    "chunking": "chunking-workers",
    "embedding": "embedding-workers",
    "storage": "storage-workers",
    "content": "content-workers",
}


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return is_truthy(str(raw).strip().lower())


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    try:
        return int(raw) if raw is not None else int(default)
    except (TypeError, ValueError):
        return int(default)


def _sanitize_stream_value(value: Any) -> Any | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (bytes, str, int, float)):
        return value
    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=True)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def encode_stream_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in (payload or {}).items():
        clean_value = _sanitize_stream_value(value)
        if clean_value is None:
            continue
        sanitized[str(key)] = clean_value
    return sanitized


def _stage_key(stage: str) -> str:
    stage_norm = str(stage or "").strip().lower()
    if stage_norm not in _STAGE_STREAM_DEFAULTS:
        raise ValueError(f"Unsupported embeddings stage: {stage}")
    return stage_norm


def stream_name(stage: str) -> str:
    stage_norm = _stage_key(stage)
    env_key = f"EMBEDDINGS_REDIS_STREAM_{stage_norm.upper()}"
    return (os.getenv(env_key) or _STAGE_STREAM_DEFAULTS[stage_norm]).strip()


def group_name(stage: str) -> str:
    stage_norm = _stage_key(stage)
    env_key = f"EMBEDDINGS_REDIS_GROUP_{stage_norm.upper()}"
    return (os.getenv(env_key) or _STAGE_GROUP_DEFAULTS[stage_norm]).strip()


def dlq_prefix() -> str:
    return (os.getenv("EMBEDDINGS_REDIS_DLQ_PREFIX") or "").strip()


def allow_stub() -> bool:
    return _env_bool("EMBEDDINGS_REDIS_ALLOW_STUB", False)


def idempotency_ttl_seconds() -> int:
    return _env_int("EMBEDDINGS_REDIS_IDEMPOTENCY_TTL", 86400)


@dataclass(frozen=True)
class RedisEmbeddingsQueues:
    streams: dict[str, str]
    groups: dict[str, str]
    dlq_prefix: str

    def dlq_stream(self, stage: str) -> str:
        return f"{self.dlq_prefix}:{stage}" if self.dlq_prefix else f"{self.streams[stage]}:dlq"


class RedisEnqueueError(RuntimeError):
    """Raised when an embeddings Redis enqueue operation cannot be completed."""


def load_queues() -> RedisEmbeddingsQueues:
    return RedisEmbeddingsQueues(
        streams={stage: stream_name(stage) for stage in _STAGE_STREAM_DEFAULTS},
        groups={stage: group_name(stage) for stage in _STAGE_GROUP_DEFAULTS},
        dlq_prefix=dlq_prefix(),
    )


# Redis does not roll back earlier writes on script errors. Validate the
# Redis 7 marker permission before appending; write the receipt only after
# XADD succeeds. The caller bounds the expiry to a valid Redis EX argument.
_GUARDED_APPEND = """
local existing = redis.call('GET', KEYS[1])
if existing == '1' then return -1 end
if existing then return false end
if redis.acl_check_cmd then
    if not redis.acl_check_cmd('SET', KEYS[1], '1', 'EX', ARGV[1]) then
        return redis.error_reply('Embedding dispatch marker write denied')
    end
else
    redis.call('SET', KEYS[1], '1', 'XX', 'EX', ARGV[1])
end
local entry = redis.call('XADD', KEYS[2], '*', unpack(ARGV, 2))
redis.call('SET', KEYS[1], entry, 'EX', ARGV[1])
return entry
"""


def _marker(root_uuid: str, stage: str) -> str:
    suffix = "enqueued" if stage == "chunking" else f"{stage}_enqueued"
    return f"embeddings:root:{root_uuid}:{suffix}"


def next_stream_id(entry: str) -> str:
    """Inclusive lower bound just after entry, also on Redis 6.0."""
    ms, sequence = map(int, entry.split("-"))
    if sequence < (1 << 64) - 1:
        return f"{ms}-{sequence + 1}"
    return f"{ms + 1}-0"


def _repair_legacy_guard(redis: Any, root_uuid: str, stage: str) -> None:
    """Resolve an old failed SET-before-XADD using the existing stream history."""
    marker, stream = _marker(root_uuid, stage), stream_name(stage)
    if redis.get(marker) != "1":
        return
    # Only legacy bare markers take this upgrade path. Bound each read
    # and fix the upper limit so new arrivals cannot prolong the scan.
    tail = redis.xrevrange(stream, count=1)
    start = "-"
    found = None
    while tail and not found:
        page = redis.xrange(stream, min=start, max=tail[0][0], count=100)
        if not page:
            break
        found = next((mid for mid, data in page if data.get("root_job_uuid") == root_uuid), None)
        if page[-1][0] == tail[0][0]:
            break
        start = next_stream_id(page[-1][0])
    redis.eval("""
        if redis.call('GET', KEYS[1]) == '1' then
            if ARGV[1] == '' then return redis.call('DEL', KEYS[1]) end
            return redis.call('SET', KEYS[1], ARGV[1], 'KEEPTTL')
        end
        """, 1, marker, found or "")


def fail_dispatch_root(manager: Any, root: dict[str, Any], reason: str) -> None:
    """Retain the original enqueue error while recording the Jobs admission failure."""
    from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import EMBEDDINGS_DISPATCH_FAILED

    try:
        manager.fail_job(int(root["id"]), expected_uuid=root["uuid"], error=reason,
                         error_code=EMBEDDINGS_DISPATCH_FAILED, retryable=False, enforce=False,
                         completion_token=f"embedding-dispatch:{root['uuid']}")
    except Exception as exc:
        logger.warning("Failed to record embeddings dispatch failure for root {} ({})",
                       root.get("uuid"), type(exc).__name__)


def recover_dispatch_root(manager: Any, root: dict[str, Any]) -> dict[str, Any]:
    """Readmit only a keyed Jobs root failed by a previous producer dispatch."""
    from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import is_failed_embeddings_dispatch

    if not root.get("idempotency_key") or not is_failed_embeddings_dispatch(root):
        return root
    from tldw_Server_API.app.core.Embeddings.media_embeddings import admitted_media_payload

    payload = admitted_media_payload(root, {})
    return manager.retry_failed_job_admission(
        job_id=int(root["id"]), owner_user_id=str(root["owner_user_id"]), expected_uuid=str(root["uuid"]),
        domain=root["domain"], queue=root["queue"], job_type=root["job_type"],
        expected_payload=payload, idempotency_key=root["idempotency_key"],
    )


def admin_receipt_key(live_stream: str, reference: str) -> str:
    return f"{live_stream}:embedding-admin-requeue:{reference}"


def prepare_admin_requeue(
    dlq: str, entry_id: str, failed: dict, recovered: dict
) -> tuple[dict[str, Any], str]:
    """Prepare the worker proof for the atomic Redis publication, if this is a Jobs failure."""
    wire = encode_stream_payload(recovered)
    wire.pop("_embedding_admin_retry", None)
    wire.pop("_embedding_recovery_token", None)
    wire.pop("embedding_failure_token", None)
    root, owner = failed.get("root_job_uuid"), failed.get("user_id")
    token, error = failed.get("embedding_failure_token"), failed.get("error")
    if not (root and owner and error and failed.get("failed_stage")):
        return wire, ""
    if wire.get("root_job_uuid") != root or wire.get("user_id") != owner:
        raise ValueError("Admin recovery must preserve the failed root and owner")
    ref = hashlib.sha256(f"{dlq} {entry_id}".encode()).hexdigest()
    wire["_embedding_admin_retry"] = ref
    proof = json.dumps({"root": root, "owner": owner, "token": token, "error": error})
    return wire, proof


def enqueue_stage(
    *,
    stage: str,
    payload: dict[str, Any],
    redis_client: Any | None = None,
    require_redis: bool = True,
    root_job_uuid: str | None = None,
    force_regenerate: bool = False,
) -> str | None:
    """Return the new ID, or None for an already admitted root and stage."""
    stage = _stage_key(stage)
    stream = stream_name(stage)
    fields = encode_stream_payload(payload)
    fields.pop("_embedding_admin_retry", None)
    fields.pop("_embedding_recovery_token", None)
    created_client = redis_client is None
    client = redis_client
    if client is None:
        client = create_sync_redis_client(
            context="embeddings-redis-enqueue", fallback_to_fake=not require_redis and allow_stub(),
        )
    try:
        if not root_job_uuid or force_regenerate:
            return client.xadd(stream, fields)
        marker = _marker(root_job_uuid, stage)
        ttl = idempotency_ttl_seconds()
        if not 0 < ttl <= 2**31 - 1:
            raise ValueError("Redis idempotency TTL must be between 1 and 2147483647 seconds")
        if isinstance(client, InMemorySyncRedis):
            return client.xadd_once(stream, fields, marker=marker, ttl=ttl)
        args = [value for item in fields.items() for value in item]
        try:
            entry = client.eval(_GUARDED_APPEND, 2, marker, stream, ttl, *args)
            if entry == -1:
                _repair_legacy_guard(client, root_job_uuid, stage)
                entry = client.eval(_GUARDED_APPEND, 2, marker, stream, ttl, *args)
                if entry == -1:
                    raise RedisEnqueueError("Legacy embeddings marker was recreated during recovery")
            return entry
        except Exception:
            # A lost reply can follow a committed script. A valid receipt is
            # proof of acceptance; an unavailable or damaged guard is not.
            receipt = client.get(marker)
            if isinstance(receipt, bytes):
                receipt = receipt.decode("ascii")
            if receipt and all(part.isdigit() for part in receipt.split("-", 1)) and "-" in receipt:
                return None
            raise
    except Exception as exc:
        raise RedisEnqueueError(f"Failed to enqueue embeddings {stage} with Redis idempotency guard") from exc
    finally:
        if created_client:
            with contextlib.suppress(Exception):
                client.close()


def enqueue_chunking_job(
    *, payload: dict[str, Any], root_job_uuid: str | None, force_regenerate: bool,
    redis_client: Any | None = None, require_redis: bool = True,
) -> str | None:
    """Enqueue chunking with its historical per-root marker."""
    if not root_job_uuid:
        raise ValueError("root_job_uuid is required for embeddings chunking enqueue")
    return enqueue_stage(stage="chunking", payload=payload, root_job_uuid=root_job_uuid,
                         force_regenerate=force_regenerate, redis_client=redis_client, require_redis=require_redis)


def enqueue_content_job(
    *, payload: dict[str, Any], root_job_uuid: str | None, force_regenerate: bool,
    redis_client: Any | None = None, require_redis: bool = True,
) -> str | None:
    """Enqueue collection or Kanban content with its historical per-root marker."""
    if not root_job_uuid:
        raise ValueError("root_job_uuid is required for embeddings content enqueue")
    return enqueue_stage(stage="content", payload=payload, root_job_uuid=root_job_uuid,
                         force_regenerate=force_regenerate, redis_client=redis_client, require_redis=require_redis)


# What the address resolves to when nobody chose one.
_LOCAL_DEFAULTS = {DEFAULT_REDIS_URL, "redis://localhost:6379/0"}


def _redis_is_set_up() -> bool:
    """Whether this server names a Redis, rather than only trying the local default.

    ``settings["REDIS_ENABLED"]`` does not tell: it is true when nothing was configured.
    """
    return bool(
        os.getenv("EMBEDDINGS_REDIS_URL")
        or os.getenv("REDIS_URL")
        or get_config_value("Redis", "redis_url")
        or is_truthy(os.getenv("REDIS_ENABLED") or get_config_value("Redis", "redis_enabled") or "")
        or _resolve_url() not in _LOCAL_DEFAULTS
    )


def _record_owner(record: Any) -> str:
    """The user a message, checkpoint or requeue key belongs to, or an empty string when it names nobody."""
    if isinstance(record, str):
        try:
            record = json.loads(record)
        except (ValueError, RecursionError):
            return ""
    if not isinstance(record, dict):
        return ""
    owner = record.get("user_id") or record.get("owner")
    # Older dead letters and the checkpoint of a retry name the owner only inside the message they hold.
    return str(owner).strip() if owner else _record_owner(record.get("payload")) or _record_owner(record.get("result"))


def erase_subject_messages(user_id: int | str, *, include_unowned: bool = False) -> int:
    """Delete one user's messages, dead letters, checkpoints and requeue keys from Redis (ADR-374).

    Cancel the user's jobs first. Otherwise an operator could requeue a dead letter meanwhile.

    Args:
        user_id: The account whose messages are erased.
        include_unowned: Also erase messages that name no owner. Only for the account of a single-user server.

    Returns:
        How many messages were deleted.

    Raises:
        Exception: Redis is set up but cannot be read or written. Running it again finishes.
    """
    owners = {str(user_id), ""} if include_unowned else {str(user_id)}
    try:
        client = create_sync_redis_client(context="embeddings-redis-erasure")
    except RedisConnectionError as exc:
        # Any other failure, such as a missing password or too many clients, means that there is a server.
        nobody_there = isinstance(exc.__context__, ConnectionRefusedError) or getattr(
            exc.__context__, "errno", None
        ) in {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT}  # "localhost" as an IPv6 address, on a machine without IPv6.
        if not nobody_there or _redis_is_set_up():
            logger.error("Erasure stopped: Redis is set up but cannot be used, and it can hold embeddings text. "
                         "Start or repair it, or remove its settings if this server has none.")
            raise
        logger.info("Erasure skipped the embeddings streams, because no Redis is set up")
        return 0
    queues = load_queues()
    erased = 0
    try:
        # A message can move between streams meanwhile, so finish with a pass that finds nothing.
        while found := sum(_erase_stream(client, queues, stage, owners) for stage in queues.streams):
            erased += found
        # Afterwards, because a worker cannot write a checkpoint for a message it no longer owns.
        prefixes = tuple(f"{stream}:embedding-" for stream in queues.streams.values())
        for key in client.scan_iter(match="*:embedding-*", count=1000):
            if key.startswith(prefixes) and (value := client.get(key)):
                # A requeue key holds an entry ID before its record.
                if _record_owner(value[value.find("{"):]) in owners:
                    client.delete(key)
    finally:
        client.close()
    logger.info("Data-subject erasure removed {} embeddings messages from Redis", erased)
    return erased


def _erase_stream(client: Any, queues: RedisEmbeddingsQueues, stage: str, owners: set[str]) -> int:
    """Delete the owners' entries from one live stream and its dead-letter streams."""
    erased = 0
    # Versions before 2026-12-12 wrote failures to the second name, and nothing moves them.
    dead = dict.fromkeys((queues.dlq_stream(stage), f"embeddings:dlq:{stage}"))
    # On both sides of the live stream, because workers and operators move entries in both directions.
    for stream in (*dead, queues.streams[stage], *dead):
        start = "-"
        while page := client.xrange(stream, start, "+", count=100):
            for mid, fields in page:
                if _record_owner(fields) in owners:
                    with client.pipeline(transaction=True) as step:
                        # Without its claim, a worker that is busy with the message cannot pass the text on.
                        step.xack(stream, queues.groups[stage], mid)
                        step.xdel(stream, mid)
                        # What operators noted about a dead letter, and the receipt of its requeue.
                        step.delete(f"dlqstate:{stream}:{mid}", f"dlqrequeue:{stream}:{mid}")
                        erased += step.execute()[1]
            start = next_stream_id(page[-1][0])
    return erased


__all__ = [
    "RedisEmbeddingsQueues",
    "allow_stub",
    "dlq_prefix",
    "enqueue_chunking_job",
    "enqueue_content_job",
    "enqueue_stage",
    "erase_subject_messages",
    "group_name",
    "load_queues",
    "stream_name",
]
