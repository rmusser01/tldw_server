"""Database-clock worker presence in the caller's Jobs transaction."""

from __future__ import annotations

import re

from ...workspace_vector_contract import QUEUE_PREFIX, vector_queue
from .resource import ResourceAdmissionStore


def _validate_queue(queue: str) -> None:
    """Reject malformed reserved routes without consulting queue flags."""
    if not isinstance(queue, str) or vector_queue(queue.removeprefix(QUEUE_PREFIX)) != queue:
        raise ValueError("invalid vector queue")


def _validate_worker(worker_id: str) -> None:
    """Require an exact, nonempty instance identity."""
    if (
        not isinstance(worker_id, str)
        or not 1 <= len(worker_id) <= 256
        or not worker_id.isprintable()
        or worker_id.strip() != worker_id
    ):
        raise ValueError("invalid vector worker")


def _validate_deployment(deployment_id: str) -> None:
    """Only the nonsecret storage/deployment digest belongs in Jobs."""
    if not isinstance(deployment_id, str) or not re.fullmatch("[0-9a-f]{64}", deployment_id):
        raise ValueError("invalid vector deployment")


def register_vector_worker(
    store: ResourceAdmissionStore, *, worker_id: str, queue: str, deployment_id: str, version: int = 1
) -> None:
    """Refresh an instance, including unsupported versions so mixed queues fail closed."""
    _validate_queue(queue)
    _validate_worker(worker_id)
    _validate_deployment(deployment_id)
    if type(version) is not int or not 1 <= version < 2**63:
        raise ValueError("invalid vector worker version")
    p = store.marker
    now = "statement_timestamp()" if store.postgres else "strftime('%Y-%m-%d %H:%M:%f','now')"
    store.execute(
        "INSERT INTO workspace_vector_capabilities "  # nosec B608 - fixed backend syntax
        f"(queue,worker_id,deployment_id,version,heartbeat_at) VALUES ({p},{p},{p},{p},{now}) "
        "ON CONFLICT(queue,worker_id) DO UPDATE SET deployment_id=excluded.deployment_id, "
        "version=excluded.version, heartbeat_at=excluded.heartbeat_at",
        (queue, worker_id, deployment_id, version),
    )


def withdraw_vector_worker(store: ResourceAdmissionStore, *, worker_id: str, queue: str) -> None:
    """Withdraw one instance from one route on drain."""
    _validate_queue(queue)
    _validate_worker(worker_id)
    p = store.marker
    store.execute(
        f"DELETE FROM workspace_vector_capabilities WHERE queue={p} AND worker_id={p}",  # nosec B608
        (queue, worker_id),
    )


def vector_worker_available(
    store: ResourceAdmissionStore, *, queue: str, deployment_id: str, worker_id: str | None = None
) -> bool:
    """Require a fresh match and no incompatible live peer in one DB snapshot."""
    try:
        _validate_queue(queue)
        if worker_id is not None:
            _validate_worker(worker_id)
        _validate_deployment(deployment_id)
    except ValueError:
        return False
    if store.postgres:
        row = store.execute(
            "SELECT jobs_vector_ready(%s,%s,%s) AS ready", (queue, deployment_id, worker_id)
        ).fetchone()
    else:
        row = store.execute(
            """
            SELECT min(version=1 AND deployment_id=? AND heartbeat_at<=strftime('%Y-%m-%d %H:%M:%f','now'))
                   AND max(? IS NULL OR worker_id=?) AS ready
            FROM workspace_vector_capabilities
            WHERE queue=? AND heartbeat_at>strftime('%Y-%m-%d %H:%M:%f','now','-60 seconds')
            """,
            (deployment_id, worker_id, worker_id, queue),
        ).fetchone()
    return bool(row and row["ready"])
