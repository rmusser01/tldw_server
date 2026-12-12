"""Drains of the Sync v2 outbox outside the request that saved the rows (#3182; sync doc §4.2).

Besides the inline drain after a save, an owner's outbox is drained by the
periodic sweep (``services/sync_outbox_drain_service.py``) and at the start of
a device's push or pull. Draining the same owner twice at once is safe (the
drain publishes by object id) but the second drain only waits on the dataset
projection fence the first one holds. So each drain in this process first
claims the owner, and a drain that finds the owner claimed leaves the rows to
the drain already running.

Every drain outside the saving request goes through :func:`drain_owner_outbox`,
which also commits the outbox writes on PostgreSQL (see there).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

from .outbox import SyncOutboxDrainResult, drain_sync_outbox

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    from .service import SyncV2Service

_claims_lock = threading.Lock()
_claimed_owners: set[str] = set()


def try_claim_owner_drain(owner_id: str) -> bool:
    """Claim the owner for one drain in this process; ``False`` when another drain holds the claim."""
    with _claims_lock:
        if owner_id in _claimed_owners:
            return False
        _claimed_owners.add(owner_id)
        return True


def release_owner_drain(owner_id: str) -> None:
    """Release a claim taken with :func:`try_claim_owner_drain`."""
    with _claims_lock:
        _claimed_owners.discard(owner_id)


def drain_owner_outbox(
    db: CharactersRAGDB,
    *,
    owner_id: str,
    sync_service: SyncV2Service | None,
    limit: int,
) -> SyncOutboxDrainResult:
    """Run :func:`drain_sync_outbox` and commit what it settled in the outbox.

    The drain settles rows (delete, mark failed, count an attempt) through the
    outbox store, whose writes join a transaction the connection already has
    open instead of committing it. On PostgreSQL the drain's own row reads
    leave such an implicit transaction open, so those writes would stay
    uncommitted, holding their row locks, until something else committed the
    connection, and an operation-owned checkout would roll them back when it
    goes back to the pool. So once the drain returns, an empty transaction
    commits them. It commits nothing when the caller is inside an explicit
    transaction. On SQLite each write commits by itself.

    The arguments and the errors are :func:`drain_sync_outbox`'s.
    """
    result = drain_sync_outbox(db, user_id=owner_id, sync_service=sync_service, limit=limit)
    if db.backend_type == BackendType.POSTGRESQL:
        with db.transaction():
            pass
    return result


__all__ = ["drain_owner_outbox", "release_owner_drain", "try_claim_owner_drain"]
