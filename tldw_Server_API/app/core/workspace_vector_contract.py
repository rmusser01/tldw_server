"""Version-one workspace indexing commands, independent of application startup."""

from __future__ import annotations

import os
import re
from typing import Any
from uuid import UUID

from tldw_Server_API.app.core.Jobs.resource_contracts import settings_fingerprint
from tldw_Server_API.app.core.Jobs.settings import JobsSettings
from tldw_Server_API.app.core.testing import is_truthy

JOB_TYPE = "workspace_source_reindex"
RESOURCE = "workspace-vector-index"
DOMAIN = "media_ingest"
QUEUE_PREFIX = "workspace-vector-v1-"

# The fixed-width v1 capability contains two independent 128-bit tags. Only
# proof-only reconciliation may match the stable authority/storage tag alone.
RECOVERY_TAG_HEX = 32

_MAX_BIGINT = 2**63 - 1
_FIELDS = frozenset({
    "version", "owner_user_id", "workspace_id", "source_id", "media_uuid",
    "binding_revision", "offer_revision", "deployment_id", "action",
    "predecessor_uuid", "generation", "media_generation",
})


def recovery_scope(deployment_id: str) -> str:
    """Return the journal authority of a well-formed deployment capability."""
    if not isinstance(deployment_id, str) or not re.fullmatch(r"[0-9a-f]{64}", deployment_id):
        raise ValueError("invalid deployment_id")
    return deployment_id[:RECOVERY_TAG_HEX]


def matches_deployment(admitted: str, active: str, *, reconciliation: bool) -> bool:
    """Only an immutable recovery lease can ignore a provider configuration change."""
    if reconciliation:
        return recovery_scope(admitted) == recovery_scope(active)
    return admitted == active


def is_vector_queue(queue: str) -> bool:
    """Reserve the namespace even for malformed suffixes and unsupported versions."""
    return isinstance(queue, str) and queue.strip().lower().startswith("workspace-vector-v")


def vector_queue(base: str) -> str:
    """Derive a single unambiguous Jobs route without normalization or truncation."""
    if (
        not isinstance(base, str)
        or len(QUEUE_PREFIX) + len(base) > 64
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", base)
        or is_vector_queue(base)
    ):
        raise ValueError("invalid workspace vector queue base")
    return QUEUE_PREFIX + base


def resolve_vector_queue(override: str | None = None) -> str:
    """Resolve a new producer/worker route, never a retained attempt's route."""
    if not is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        raise ValueError("workspace vector indexing disabled")
    configured = os.getenv("MEDIA_INGEST_JOBS_QUEUE") or os.getenv("MEDIA_INGEST_JOBS_DEFAULT_QUEUE") or "default"
    base = configured if override is None else override
    queue = vector_queue(base)
    if base != configured:
        raise ValueError("workspace vector worker queue does not match producer")
    allowed = {"default", "high", "low", *JobsSettings.from_env().allowed_queue_extras_for_domain(DOMAIN)}
    if base not in allowed or queue not in allowed:
        raise ValueError("workspace vector queue not allowed")
    return queue


def _require_uuid(value: object) -> None:
    """Reject alternate encodings of the same logical identity."""
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("expected canonical UUID")


def validate_vector_payload(payload: object) -> dict[str, Any]:
    """Validate the closed wire format without consulting mutable job or media state."""
    if not isinstance(payload, dict) or payload.keys() != _FIELDS:
        raise ValueError("invalid workspace vector payload fields")
    data = dict(payload)
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported workspace vector payload version")
    owner = data["owner_user_id"]
    if not isinstance(owner, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", owner) or int(owner) > _MAX_BIGINT:
        raise ValueError("invalid workspace vector owner")
    for field in ("workspace_id", "source_id"):
        value = data[field]
        if (
            not isinstance(value, str)
            or not 1 <= len(value) <= 128
            or value.strip() != value
            or not value.isprintable()
        ):
            raise ValueError(f"invalid {field}")
    for field in ("binding_revision", "offer_revision", "deployment_id"):
        value = data[field]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"invalid {field}")
    _require_uuid(data["media_uuid"])
    action = data["action"]
    if action not in ("initial", "retry", "rebuild"):
        raise ValueError("unsupported workspace vector action")
    if action != "initial" or data["predecessor_uuid"] is not None:
        _require_uuid(data["predecessor_uuid"])
    for field in ("generation", "media_generation"):
        value = data[field]
        if field == "generation" and value is None and action != "rebuild":
            continue
        if type(value) is not int or not 1 <= value <= _MAX_BIGINT:
            raise ValueError(f"invalid {field}")
    if action == "retry" and data["generation"] is not None:
        raise ValueError("retry must not specify a generation")
    return data


def canonical_vector_settings(payload: object) -> dict[str, object]:
    """Bind all consent and predecessor facts, excluding only the new reservation."""
    settings = validate_vector_payload(payload)
    del settings["media_generation"]
    return settings


def vector_request_key(payload: object) -> str:
    """Use Jobs' canonical encoding for deterministic queue-independent replay."""
    return settings_fingerprint(canonical_vector_settings(payload))
