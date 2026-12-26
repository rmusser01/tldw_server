"""Atomic publication and replay of embedding dead letters for both admin routes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Embeddings.messages import validate_schema
from tldw_Server_API.app.core.Embeddings.redis_pipeline import admin_receipt_key, prepare_admin_requeue
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

# Retained source IDs remain spent. After deletion keep a bounded retry window.
_REPLAY_SECONDS = 86400
_WARNING = "Payload schema validation failed"
_DROP = {
    "consumer_group",
    "worker_id",
    "failed_at",
    "failed_stage",
    "error",
    "dlq_state",
    "operator_note",
    "_embedding_admin_retry",
    "_embedding_recovery_token",
    "embedding_failure_token",
}

# Stream fields are immutable. The initial XRANGE is only for preparing and
# validating payloads. Recheck the exact ID and authoritative state at publication.
# Redis scripts isolate concurrent operations but do not roll back writes on error.
# Check receipt write access before XADD and record its outcome before cleanup.
_PUBLISH = """
local source, live, sidecar, receipt = unpack(KEYS)
local id, remove, digest, warning, ttl, root, proof = unpack(ARGV, 1, 7)
local saved = redis.call('GET', receipt)
local function cleanup()
    if remove == '1' then
        if redis.acl_check_cmd and (
            not redis.acl_check_cmd('XDEL', source, id)
            or not redis.acl_check_cmd('DEL', sidecar)
            or not redis.acl_check_cmd('EXPIRE', receipt, ttl)
        ) then
            return redis.error_reply('Requeue permission denied')
        end
        redis.call('XDEL', source, id)
        redis.call('DEL', sidecar)
        redis.call('EXPIRE', receipt, ttl)
    end
    return nil
end
local previous, live_id, warned
if saved then
    previous, live_id, warned, root = string.match(saved, '^(%x+) (%d+%-%d+) ([01]) (.*)$')
    if not previous then return redis.error_reply('Invalid requeue receipt') end
    if digest ~= previous then return {'conflict'} end
    if remove == '0' or redis.call('TTL', receipt) >= 0 then
        return {'success', live_id, warned, root}
    end
end
local rows = redis.call('XRANGE', source, id, id, 'COUNT', 1)
if #rows == 0 or rows[1][1] ~= id then
    if not saved then return {'not_found'} end
    local err = cleanup()
    if err then return err end
    return {'success', live_id, warned, root}
end
local state = redis.call('HGET', sidecar, 'state')
if not state then
    if redis.call('EXISTS', sidecar) == 1 then return redis.error_reply('Missing quarantine state') end
    local fields = rows[1][2]
    for i = 1, #fields, 2 do
        if fields[i] == 'dlq_state' then state = fields[i+1] end
    end
end
if state and state ~= 'approved_for_requeue' then return {'blocked', state} end
-- An operator can retire a retained source after publication. Check the
-- current quarantine state before cleanup, without issuing another XADD.
if saved then
    local err = cleanup()
    if err then return err end
    return {'success', live_id, warned, root}
end
if #ARGV <= 7 then return redis.error_reply('Missing live fields') end
-- A worker may still own an admission from before replay receipts existed.
-- Never replace its proof with an unrelated live entry.
if proof ~= '' and redis.call('EXISTS', KEYS[5]) == 1 then return {'conflict'} end
if redis.acl_check_cmd then
    if proof ~= '' and not redis.acl_check_cmd('SET', KEYS[5], proof) then
        return redis.error_reply('Embedding admin receipt write denied')
    end
    if not redis.acl_check_cmd('SET', receipt, digest) or (remove == '1' and (
        not redis.acl_check_cmd('XDEL', source, id) or not redis.acl_check_cmd('DEL', sidecar)
        or not redis.acl_check_cmd('EXPIRE', receipt, ttl))) then
        return redis.error_reply('Requeue permission denied')
    end
else
    if proof ~= '' then redis.call('SET', KEYS[5], proof, 'XX') end
    redis.call('SET', receipt, digest, 'XX')
end
live_id = redis.call('XADD', live, '*', unpack(ARGV, 8))
if proof ~= '' then redis.call('SET', KEYS[5], live_id .. ' ' .. proof) end
redis.call('SET', receipt, digest .. ' ' .. live_id .. ' ' .. warning .. ' ' .. root)
cleanup()
return {'success', live_id, warning, root}
"""

_SET_STATE = """
local entries = redis.call('XRANGE', KEYS[1], ARGV[1], ARGV[1], 'COUNT', 1)
if #entries == 0 or entries[1][1] ~= ARGV[1] then return 0 end
redis.call('HSET', KEYS[2], unpack(ARGV, 2))
return 1
"""


@dataclass(frozen=True)
class Outcome:
    """Public fields for one publication or an exact replay."""

    status: str
    live_entry_id: str | None = None
    warning: str | None = None
    root_job_uuid: str | None = None


def _pairs(fields: dict[str, Any]) -> list[Any]:
    return [item for key, value in fields.items() for item in (key, value)]


def _valid_id(entry_id: str) -> bool:
    return bool(re.fullmatch(r"(?:0|[1-9][0-9]{0,19})-(?:0|[1-9][0-9]{0,19})", entry_id)) and all(
        int(part) < 2**64 for part in entry_id.split("-")
    )


async def set_state(client: Any, source: str, sidecar: str, entry_id: str, values: dict[str, Any]) -> bool:
    """Prevent a concurrent delete from leaving an orphaned quarantine hash."""
    if not _valid_id(entry_id):
        return False
    if isinstance(client, InMemoryAsyncRedis):

        def update(core: Any) -> bool:
            if not core.xrange(source, entry_id, entry_id):
                return False
            core.hset(sidecar, mapping=values)
            return True

        return bool(client.run_atomic(update))
    return bool(await client.eval(_SET_STATE, 2, source, sidecar, entry_id, *_pairs(values)))


def _prepare(
    fields: dict[str, str], overrides: dict[str, Any], *, stage: str, entry_id: str, source: str, bulk: bool
) -> tuple[dict[str, Any], bool]:
    """Keep schema warnings advisory and keep private payload data out of logs."""
    warned = False
    raw = fields.get("payload")
    if raw:
        try:
            original = json.loads(raw)
        except (ValueError, TypeError, RecursionError):
            original = None
        if isinstance(original, dict):
            try:
                validate_schema(stage, original)
            except (TypeError, ValueError) as exc:
                logger.bind(
                    operation="dlq_requeue_bulk" if bulk else "dlq_requeue",
                    stage=stage.strip().lower(),
                    stream=source,
                    entry_id=entry_id,
                ).warning("DLQ payload schema validation failed: {}", type(exc).__name__)
                warned = True
    wire = {key: value for key, value in {**fields, **overrides}.items() if key not in _DROP}
    if len(wire) > 1:
        wire.pop("payload", None)
    return wire, warned


def _publish_in_memory(
    core: Any,
    source: str,
    live: str,
    sidecar: str,
    receipt: str,
    entry_id: str,
    remove: bool,
    digest: str,
    warning: str,
    wire: dict[str, Any],
    root: str,
    proof: str,
    proof_key: str,
) -> list[str]:
    """Mirror the Lua operation under the process-local adapter lock."""
    saved = core.get(receipt)
    if saved:
        previous, live_id, warning, root = saved.split(" ", 3)
        if previous != digest:
            return ["conflict"]
        if not remove or core.ttl(receipt) >= 0:
            return ["success", live_id, warning, root]
    entries = core.xrange(source, entry_id, entry_id)
    if not entries and not saved:
        return ["not_found"]
    if entries:
        state_map = core.hgetall(sidecar)
        if core.get(sidecar) is not None or (state_map and "state" not in state_map):
            raise ValueError("Invalid quarantine state")
        state = state_map.get("state", entries[0][1].get("dlq_state"))
        if state is not None and state != "approved_for_requeue":
            return ["blocked", state]
    if not saved:
        if not wire:
            raise ValueError("Missing live fields")
        if proof and core.get(proof_key) is not None:
            return ["conflict"]
        live_id = core.xadd(live, wire)
        if proof:
            core.set(proof_key, f"{live_id} {proof}")
        core.set(receipt, f"{digest} {live_id} {warning} {root}")
    if remove:
        core.xdel(source, entry_id)
        core.delete(sidecar)
        core.expire(receipt, _REPLAY_SECONDS)
    return ["success", live_id, warning, root]


async def requeue(
    client: Any,
    *,
    source: str,
    live: str,
    sidecar: str,
    entry_id: str,
    stage: str,
    remove: bool,
    overrides: dict[str, Any] | None,
    bulk: bool,
) -> Outcome:
    """Linearize a recovery by source stream and ID, including cross-route retries."""
    if not _valid_id(entry_id):
        return Outcome("not_found")
    if source == live:
        raise ValueError("Source and destination must be distinct")
    fields = await client.xrange(source, min=entry_id, max=entry_id, count=1)
    failed = fields[0][1] if fields else {}
    wire, warned = _prepare(
        failed, overrides or {}, stage=stage, entry_id=entry_id, source=source, bulk=bulk
    )
    root = failed.get("root_job_uuid") or ""
    invalid_override = False
    try:
        wire, proof = prepare_admin_requeue(source, entry_id, failed, wire)
    except ValueError:
        invalid_override = True
        wire, proof = {}, ""
    proof_key = admin_receipt_key(live, wire["_embedding_admin_retry"]) if proof else ""
    identity = json.dumps([live, overrides or {}], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(identity.encode()).hexdigest()
    keys = (source, live, sidecar, f"dlqrequeue:{source}:{entry_id}")
    warning = "1" if warned else "0"
    if isinstance(client, InMemoryAsyncRedis):
        try:
            result = client.run_atomic(
                lambda core: _publish_in_memory(
                    core, *keys, entry_id, remove, digest, warning, wire, root, proof, proof_key
                ),
                notify_stream=live,
            )
        except ValueError as exc:
            if invalid_override and "Missing live fields" in str(exc):
                return Outcome("invalid_override")
            raise
    else:
        redis_keys = (*keys, proof_key) if proof else keys
        try:
            result = await client.eval(
                _PUBLISH, len(redis_keys), *redis_keys, entry_id, int(remove), digest, warning, _REPLAY_SECONDS,
                root, proof, *_pairs(wire)
            )
        except Exception as exc:
            if invalid_override and "Missing live fields" in str(exc):
                return Outcome("invalid_override")
            raise
    if result[0] == "success":
        return Outcome("success", result[1], _WARNING if result[2] == "1" else None, result[3] or None)
    if result[0] == "blocked":
        state = result[1] if result[1] in ("quarantined", "ignored") else "invalid"
        return Outcome(f"blocked:{state}")
    if result[0] not in ("conflict", "not_found"):
        raise ValueError("Unexpected Redis requeue result")
    return Outcome(result[0])
