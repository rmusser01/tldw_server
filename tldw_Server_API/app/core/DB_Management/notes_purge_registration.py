"""Persist the immutable Notes purge commitment in the device registration transaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Sync_Contracts.notes_purge import PurgeError, _device_feature, _proof_commitment

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Sync_Contracts.models import SyncDeviceUpsert

    from .Sync_DB import SyncDatabase


def record_registration(db: SyncDatabase, device: SyncDeviceUpsert, *, fresh: bool, connection: Any) -> None:
    """Keep the trusted first capability write distinct from historical self-reported metadata."""
    feature = _device_feature(device.capabilities)
    if feature is None:
        return
    pin = _proof_commitment(feature)
    if pin is None:
        raise PurgeError("notes_purge_invalid_request", 422)
    if fresh:
        result = db.execute_notes(
            device.user_id,
            """INSERT INTO sync_notes_purge_replicas (owner_id,device_id,incarnation)
                            VALUES (?,?,?) ON CONFLICT DO NOTHING""",
            (device.user_id, device.device_id, pin),
            connection=connection,
        )
        if result.rowcount != 1:
            raise PurgeError("notes_purge_replica_mismatch")
    else:
        rows = db.execute_notes(
            device.user_id,
            "SELECT incarnation FROM sync_notes_purge_replicas WHERE owner_id=? AND device_id=?",
            (device.user_id, device.device_id),
            connection=connection,
        ).rows
        if not rows or rows[0]["incarnation"] != pin:
            raise PurgeError("notes_purge_replica_mismatch")


def ensure_schema(db: SyncDatabase, connection: Any) -> None:
    """Create the per-device credential, expiring offer and content-free receipt tables."""
    for ddl in (
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_replicas (
        owner_id TEXT NOT NULL, device_id TEXT NOT NULL, incarnation TEXT NOT NULL,
        PRIMARY KEY(owner_id,device_id), UNIQUE(owner_id,incarnation))""",
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_plans (
        plan_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
        consent_id TEXT NOT NULL, expires BIGINT NOT NULL, plan TEXT NOT NULL)""",
        """CREATE INDEX IF NOT EXISTS sync_notes_purge_expiry ON sync_notes_purge_plans(expires)""",
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_progress (
        owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, generation TEXT NOT NULL,
        purge_id TEXT NOT NULL, roster TEXT NOT NULL, backups TEXT NOT NULL, PRIMARY KEY(owner_id,dataset_id,generation,purge_id))""",
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_ack (
        owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, generation TEXT NOT NULL, purge_id TEXT NOT NULL,
        device_id TEXT NOT NULL, incarnation TEXT NOT NULL, sequence BIGINT NOT NULL,
        PRIMARY KEY(owner_id,dataset_id,generation,purge_id,device_id,incarnation))""",
        """CREATE INDEX IF NOT EXISTS sync_notes_purge_device_receipts
        ON sync_notes_purge_ack(owner_id,dataset_id,generation,device_id,incarnation,sequence)""",
    ):
        db.execute(ddl, connection=connection)
