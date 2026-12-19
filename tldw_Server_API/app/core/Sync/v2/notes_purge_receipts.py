"""Private, expiring consent plans and content-free progress for permanently deleted Notes."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    NotesDeletionCleanupPending,
    _bindings,
    _ledger,
    _verify_scope,
)
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
    WIRE_PURGE_ID,
    LedgerStamp,
    NotePurgeSelection,
)
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.models import SyncDataset, SyncDevice, SyncDeviceUpsert
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service


FEATURE = "notes.purge.v1"
_DIGEST = re.compile(r"[a-f0-9]{64}")
BACKUPS = [
    {"class": "managed_snapshot", "state": "unknown", "expires_by": None},
    {"class": "offline_backup", "state": "unknown", "expires_by": None},
    {"class": "external_export", "state": "external_unmanaged", "expires_by": None},
]


class PurgeError(SyncStoreError):
    """A stable, content-free refusal code and its public HTTP classification."""

    def __init__(self, code: str, http: int = 409) -> None:
        self.code = code
        self.http = http
        super().__init__(code)


def _not_found() -> PurgeError:
    return PurgeError("sync_resource_not_found", 404)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _keyed(key: bytes, value: object) -> str:
    return hmac.new(key, _json(value).encode(), hashlib.sha256).hexdigest()


def _device_feature(capabilities: Mapping[str, Any]) -> object:
    features = capabilities.get("features")
    return features.get(FEATURE) if isinstance(features, dict) else None


def _proof_commitment(feature: object) -> str | None:
    """Read only authenticated-version fields understood by this release."""
    if not isinstance(feature, dict) or set(feature) != {"available", "version", "proof_sha256"}:
        return None
    pin = feature["proof_sha256"]
    if (
        feature["available"] is not True
        or type(feature["version"]) is not int
        or feature["version"] != 1
        or not isinstance(pin, str)
        or not _DIGEST.fullmatch(pin)
    ):
        return None
    return pin


def record_registration(db: SyncDatabase, device: SyncDeviceUpsert, *, fresh: bool, connection: Any) -> None:
    """Keep the trusted first capability write distinct from historical self-reported metadata."""
    feature = _device_feature(device.capabilities)
    if feature is None:
        return
    pin = _proof_commitment(feature)
    if pin is None:
        raise PurgeError("notes_purge_invalid_request", 422)
    if fresh:
        result = db.execute(
            """INSERT INTO sync_notes_purge_replicas (owner_id,device_id,incarnation)
                            VALUES (?,?,?) ON CONFLICT DO NOTHING""",
            (device.user_id, device.device_id, pin),
            connection=connection,
        )
        if result.rowcount != 1:
            raise PurgeError("notes_purge_replica_mismatch")
    else:
        rows = db.execute(
            "SELECT incarnation FROM sync_notes_purge_replicas WHERE owner_id=? AND device_id=?",
            (device.user_id, device.device_id),
            connection=connection,
        ).rows
        if not rows or rows[0]["incarnation"] != pin:
            raise PurgeError("notes_purge_replica_mismatch")


def protect_replica_binding(
    existing: SyncDevice | None, incoming: Mapping[str, object], updated: dict[str, object]
) -> None:
    """Only a new registration establishes a replica's immutable proof commitment."""
    previous = _device_feature(existing.capabilities) if existing else None
    submitted = _device_feature(incoming)
    if previous is None and submitted is None:
        return
    if submitted is not None and _proof_commitment(submitted) is None:
        raise PurgeError("notes_purge_invalid_request", 422)
    if existing is not None and submitted is not None and submitted != previous:
        raise PurgeError("notes_purge_replica_mismatch")
    features = updated.get("features")
    updated["features"] = {**(features if isinstance(features, dict) else {}), FEATURE: previous or submitted}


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


def _qualified_native_home(service: SyncV2Service, dataset: SyncDataset | None) -> bool:
    """Require the same physical owner and permanently stored product supported by the erasure transaction."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import native_dependency_inventory_visible
    from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer

    if (
        dataset is None
        or service.notes_deletion_home is None
        or dataset.scope_type != "personal"
        or dataset.archived_at
        or dataset.metadata.get("default_personal") is not True
        or dataset.metadata.get("client_family") != "chatbook"
        or "notes.note" not in dataset.domains
        or dataset.encryption_policy != "server_trusted_v1"
        or not service.settings.server_trusted_encryption.ready
    ):
        return False
    materializer = service.materializers.get("notes.note")
    if not isinstance(materializer, NotesMaterializer) or not isinstance(materializer.note_db, CharactersRAGDB):
        return False
    product = materializer.note_db
    if str(product.owner_user_id) != dataset.owner_user_id:
        return False
    if product.backend_type == BackendType.POSTGRESQL:
        with product.transaction() as product_conn:
            if not native_dependency_inventory_visible(product, product_conn):
                return False
    for db in (service.store.db, product):
        if db.backend_type == BackendType.POSTGRESQL:
            continue
        path = db.backend.config.sqlite_path
        if (
            db.backend_type != BackendType.SQLITE
            or not path
            or str(path) == ":memory:"
            or str(path).startswith("file:")
        ):
            return False
    return True


def capability(service: SyncV2Service, dataset: SyncDataset | None) -> dict[str, dict[str, object]]:
    """Advertise the external authority only for an eligible, permanently stored default Notes home."""
    if dataset is None or service.notes_deletion_home is None or not _qualified_native_home(service, dataset):
        return {}
    row = service.notes_deletion_home._row(dataset.owner_user_id, dataset.dataset_id)
    if not row:
        return {}
    # Dataset access has already verified the independent ledger and recovery admission.
    return {
        FEATURE: {
            "available": True,
            "version": 1,
            "authority_id": row["authority_id"],
            "owner_id": row["owner_id"],
            "dataset_generation": row["generation"],
        }
    }


def quick_notes_available(service, dataset, purge_features, user_id):
    """Even unscoped discovery advertises only this physical product's enrolled deletion home."""
    if dataset is not None:
        return bool(purge_features)
    product = getattr(service.materializers.get("notes.note"), "note_db", None)
    owner = getattr(product, "owner_user_id", None)
    if service.notes_deletion_home is None or not owner or (user_id is not None and str(owner) != user_id):
        return False
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    from .errors import SyncStoreError

    try:
        home = service._profile_manager()._default_personal_dataset(str(owner))
        return bool(capability(service, home))
    except (LedgerUnavailable, SyncStoreError):
        # Unavailable Notes must not prevent discovery or operation of unrelated products.
        return False


def _barrier(scope: dict[str, str], decision: tuple[LedgerStamp, NotePurgeSelection]) -> dict[str, Any]:
    stamp, selection = decision
    if not WIRE_PURGE_ID.fullmatch(selection.purge_id):
        raise NotesDeletionCleanupPending("Unqualified Notes deletion record")
    return {
        "scope": scope,
        "purge_id": selection.purge_id,
        "barrier_sequence": stamp.sequence,
        "items": [{"note_id": n, "incarnation_id": i} for n, i in selection.items],
    }


def _receipt(barrier: dict[str, Any]) -> dict[str, Any]:
    return {
        "purge_id": barrier["purge_id"],
        "barrier_sequence": barrier["barrier_sequence"],
        "barrier_state": "accepted",
        "barrier": barrier,
    }


class NotesPurgeAuthority:
    """Recheck the live account, generation and registered device at each admission."""

    def __init__(self, service: SyncV2Service, owner: str, dataset_id: str | None) -> None:
        self.service = service
        self.db = service.store.db
        self.owner = owner
        if dataset_id is None:
            defaults = [
                dataset.dataset_id
                for dataset in service.store.list_datasets_for_user(owner)
                if dataset.scope_type == "personal" and dataset.metadata.get("default_personal") is True
            ]
            if len(defaults) != 1:
                raise _not_found()
            dataset_id = defaults[0]
        self.dataset_id = dataset_id
        dataset = self.db.get_dataset(dataset_id, owner_user_id=owner)
        if not dataset or dataset.archived_at or dataset.scope_type != "personal":
            raise _not_found()
        home = service.notes_deletion_home
        if home is None or not _qualified_native_home(service, dataset):
            raise PurgeError("notes_purge_unavailable")
        self.home = home
        self.binding = _bindings(owner).get(dataset_id)
        self.row = self.home._row(owner, dataset_id)
        if self.binding is None and self.row is None:
            raise PurgeError("notes_purge_unavailable")
        self.stamp, _ = _verify_scope(self.row, self.binding, self.db.backend.config.sqlite_path)
        if self.binding is None or self.row is None:
            raise PurgeError("notes_purge_scope_unverified")
        self.ledger = _ledger(self.binding, self.db.backend.config.sqlite_path)
        self.scope = {
            "authority_id": self.row["authority_id"],
            "owner_id": owner,
            "dataset_id": dataset_id,
            "dataset_generation": self.row["generation"],
        }
        self.scope_key = (owner, dataset_id, self.row["generation"])

    def _check_scope(self, scope: dict[str, str]) -> None:
        if self.scope["owner_id"] != scope["owner_id"]:
            raise _not_found()
        if self.scope != scope:
            raise PurgeError("notes_purge_scope_unverified")

    def _require_notes_selection(self, device_id: str, connection: Any) -> None:
        from tldw_Server_API.app.core.Sync_Contracts.manual_products import selected_for_device

        dataset = self.db.get_dataset(self.dataset_id, owner_user_id=self.owner, connection=connection)
        if dataset is None or not selected_for_device(dataset.metadata, device_id, ("notes.note",)):
            raise _not_found()

    def _roster(self, connection: Any) -> list[dict[str, Any]]:
        # SQLite's enclosing dataset write transaction already locks registry writes.
        if self.db.backend_type == BackendType.POSTGRESQL:
            self.db.execute("LOCK TABLE sync_devices IN SHARE MODE", connection=connection)
        rows = self.db.execute(
            """SELECT d.device_id,d.capabilities_json,d.status,d.revoked_at,r.incarnation
               FROM sync_devices d LEFT JOIN sync_notes_purge_replicas r
               ON r.owner_id=d.user_id AND r.device_id=d.device_id
               WHERE d.user_id=? AND d.device_id<>? ORDER BY d.device_id""",
            (self.owner, "server-origin"),
            connection=connection,
        ).rows
        result = []
        for row in rows:
            caps = row["capabilities_json"]
            if isinstance(caps, str):
                caps = json.loads(caps)
            pin = _proof_commitment(_device_feature(caps))
            result.append(
                {
                    "device_id": row["device_id"],
                    "incarnation": pin if pin == row["incarnation"] else None,
                    "status": "revoked" if row["revoked_at"] else row["status"],
                }
            )
        return result

    @staticmethod
    def _actor(roster: list[dict[str, Any]], device_id: str | None, proof: str | None) -> dict[str, Any]:
        if not isinstance(proof, str) or not _DIGEST.fullmatch(proof):
            raise PurgeError("notes_purge_replica_mismatch")
        digest = hashlib.sha256(proof.encode("ascii")).hexdigest()
        candidates = [
            member
            for member in roster
            if member["status"] == "active" and (device_id is None or member["device_id"] == device_id)
        ]
        if device_id is not None and not candidates:
            raise _not_found()
        matches = [
            member
            for member in candidates
            if isinstance(member["incarnation"], str) and hmac.compare_digest(member["incarnation"], digest)
        ]
        if len(matches) != 1:
            raise PurgeError("notes_purge_replica_mismatch")
        return matches[0]

    def _heads(self, items: list[dict[str, Any]], connection: Any) -> None:
        """Match both the current product head and the original accepted wire incarnation."""
        for item in items:
            note = item["note_id"]
            head = self.db.get_current_head(self.dataset_id, "notes.note", note, connection=connection)
            if head is None:
                raise _not_found()
            if (
                head.status != "accepted"
                or head.apply_status != "applied"
                or head.adapter_version != 1
                or item["expected_head"]
                != {
                    "server_cursor": head.server_cursor,
                    "object_revision": head.object_revision,
                    "object_hash": head.payload_hash,
                }
            ):
                raise PurgeError("notes_purge_plan_changed")
            roots = self.db.execute(
                """SELECT client_envelope_id FROM sync_envelopes WHERE dataset_id=? AND domain='notes.note'
                   AND entity_id=? AND adapter_version=1 AND status='accepted' AND apply_status<>'superseded'
                   ORDER BY server_sequence LIMIT 1""",
                (self.dataset_id, note),
                connection=connection,
            ).rows
            if not roots or roots[0]["client_envelope_id"] != item["incarnation_id"]:
                raise PurgeError("notes_purge_scope_unverified")

    def _frozen(
        self, device_id: str, items: list[dict[str, Any]], roster: list[dict[str, Any]], counts: dict[str, int]
    ) -> tuple[dict[str, Any], str]:
        if any(member["status"] != "revoked" and not member["incarnation"] for member in roster):
            raise PurgeError("notes_purge_peer_unsupported")
        if not all(item["include_active_copies"] for item in items):
            # No live all-peer trash-only attestation protocol exists.
            raise PurgeError("notes_purge_scope_unverified")
        roster_digest = _keyed(self.ledger.key, ["members/v1", roster])
        public = {
            "scope": self.scope,
            "origin_device_id": device_id,
            "items": items,
            "dependent_counts": {k: v for k, v in counts.items() if k not in {"_attachment_witness", "_placement_witness"}},
            "membership_revision": int(roster_digest[:13], 16),
            "retention_revision": 1,
            "backups": BACKUPS,
        }
        signed: list[object] = ["consent/v1", public, roster]
        if "_attachment_witness" in counts:
            signed.append(counts["_attachment_witness"])
        if "_placement_witness" in counts:
            signed.append(["quick-notes/v1", counts["_placement_witness"]])
        return public, _keyed(self.ledger.key, signed)

    def preview(self, request: dict[str, Any], proof: str | None) -> dict[str, Any]:
        """Pin the exact selection and issue an expiring grant without erasing any Note."""
        from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection

        self._check_scope(request["scope"])
        items = sorted(request["items"], key=lambda item: item["note_id"])
        if len({item["note_id"] for item in items}) != len(items):
            raise PurgeError("notes_purge_invalid_request", 422)
        self.home.require_ready(self.owner, self.dataset_id)
        with self.db.conflict_resolution_transaction(self.dataset_id) as conn:
            self.home.require_ready(self.owner, self.dataset_id, connection=conn)
            roster = self._roster(conn)
            device_id = request["origin_device_id"]
            self._actor(roster, device_id, proof)
            self._require_notes_selection(device_id, conn)
            self._heads(items, conn)
            with fence_selection(self.service, self.scope, items, connection=conn) as counts:
                public, consent = self._frozen(device_id, items, roster, counts)
                now = datetime.now(timezone.utc)
                expires = now + timedelta(minutes=15)
                grant = str(uuid4())
                self.db.execute(
                    "DELETE FROM sync_notes_purge_plans WHERE expires <= ?", (int(now.timestamp()),), connection=conn
                )
                self.db.execute(
                    """INSERT INTO sync_notes_purge_plans
                    (plan_id,owner_id,dataset_id,device_id,consent_id,expires,plan) VALUES (?,?,?,?,?,?,?)""",
                    (grant, self.owner, self.dataset_id, device_id, consent, int(expires.timestamp()), _json(public)),
                    connection=conn,
                )
        return {**public, "plan_id": grant, "consent_id": consent, "expires_at": expires.isoformat()}

    def _finish_home(self) -> bool:
        try:
            self.home.require_ready(self.owner, self.dataset_id)
        except NotesDeletionCleanupPending:
            return False
        return True

    def commit(self, request: dict[str, Any], proof: str | None, key: str | None) -> dict[str, Any]:
        """Accept only the confirmed selection and recover exact retries from independent evidence."""
        from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection

        if not request["confirmed"]:
            raise PurgeError("notes_purge_confirmation_required", 400)
        if (
            not isinstance(key, str)
            or not key.isascii()
            or not key.isprintable()
            or any(ch.isspace() for ch in key)
            or not 1 <= len(key) <= 192
        ):
            raise PurgeError("notes_purge_invalid_request", 422)
        device_id = request["device_id"]
        purge_id = "notes-purge-v1:" + _keyed(self.ledger.key, ["request/v1", self.scope, device_id, key])
        evidence = _keyed(self.ledger.key, ["commit/v1", request, key])
        self._finish_home()
        with self.db.conflict_resolution_transaction(self.dataset_id) as conn:
            roster = self._roster(conn)
            self._actor(roster, device_id, proof)
            stamp, _ = _verify_scope(
                self.home._row(self.owner, self.dataset_id, conn), self.binding, self.db.backend.config.sqlite_path
            )
            previous = self.ledger.accepted_decision(stamp, self.scope_key, purge_id, consent_id=evidence)
            if previous:
                return _receipt(_barrier(self.scope, previous))
            self._require_notes_selection(device_id, conn)
            self.home.require_ready(self.owner, self.dataset_id, connection=conn)
            plans = self.db.execute(
                """SELECT plan,expires,consent_id FROM sync_notes_purge_plans
                WHERE plan_id=? AND owner_id=? AND dataset_id=? AND device_id=?""",
                (request["plan_id"], self.owner, self.dataset_id, device_id),
                connection=conn,
            ).rows
            if not plans or not hmac.compare_digest(plans[0]["consent_id"], request["consent_id"]):
                raise PurgeError("notes_purge_plan_changed")
            if int(datetime.now(timezone.utc).timestamp()) >= plans[0]["expires"]:
                raise PurgeError("notes_purge_plan_changed")
            saved = json.loads(plans[0]["plan"])
            items = saved["items"]
            self._heads(items, conn)
            with fence_selection(self.service, self.scope, items, connection=conn) as counts:
                public, consent = self._frozen(device_id, items, roster, counts)
                if public != saved or not hmac.compare_digest(consent, request["consent_id"]):
                    raise PurgeError("notes_purge_plan_changed")
                selected = NotePurgeSelection(
                    *self.scope_key, purge_id, tuple((i["note_id"], i["incarnation_id"]) for i in items)
                )
                accepted = self.ledger.append(stamp, evidence, selected)
                installed = self.db.execute(
                    """UPDATE sync_notes_deletion_home
                    SET sequence=?, stamp_mac=?, quarantined=1 WHERE owner_id=? AND dataset_id=?
                    AND generation=? AND ledger_id=? AND sequence=? AND stamp_mac=?""",
                    (accepted.sequence, accepted.mac, *self.scope_key, stamp.ledger_id, stamp.sequence, stamp.mac),
                    connection=conn,
                )
                if installed.rowcount != 1:
                    raise PurgeError("notes_purge_plan_changed")
                for note_id, incarnation in selected.items:
                    self.db.execute(
                        """INSERT INTO sync_notes_deletion_barriers
                        (owner_id,dataset_id,generation,note_id,incarnation,purge_id,sequence)
                        VALUES (?,?,?,?,?,?,?)""",
                        (*self.scope_key, note_id, incarnation, purge_id, accepted.sequence),
                        connection=conn,
                    )
                barrier = _barrier(self.scope, (accepted, selected))
                self.db.execute(
                    """INSERT INTO sync_notes_purge_progress
                    (owner_id,dataset_id,generation,purge_id,roster,backups) VALUES (?,?,?,?,?,?)""",
                    (*self.scope_key, purge_id, _json(roster), _json(BACKUPS)),
                    connection=conn,
                )
                # No obsolete grants, canonical hashes or reusable consent remain on successful admission.
                chosen = {item["note_id"] for item in items}
                local_plans = self.db.execute(
                    """SELECT plan_id,plan FROM sync_notes_purge_plans
                    WHERE owner_id=? AND dataset_id=?""",
                    (self.owner, self.dataset_id),
                    connection=conn,
                ).rows
                for plan in local_plans:
                    if any(item["note_id"] in chosen for item in json.loads(plan["plan"])["items"]):
                        self.db.execute(
                            "DELETE FROM sync_notes_purge_plans WHERE plan_id=?", (plan["plan_id"],), connection=conn
                        )
        self._finish_home()
        return _receipt(barrier)

    def _device_receipts(self, actor: dict[str, Any], connection: Any) -> Iterator[tuple[int, str]]:
        """Stream a single replica's surviving receipts in ordered, bounded batches."""
        after = 0
        while True:
            rows = self.db.execute(
                """SELECT sequence,purge_id FROM sync_notes_purge_ack
                   WHERE owner_id=? AND dataset_id=? AND generation=? AND device_id=? AND incarnation=? AND sequence>?
                   ORDER BY sequence LIMIT 100""",
                (*self.scope_key, actor["device_id"], actor["incarnation"], after),
                connection=connection,
            ).rows
            for row in rows:
                after = int(row["sequence"])
                yield after, row["purge_id"]
            if len(rows) < 100:
                break

    def feed(
        self, generation: str, device_id: str | None, proof: str | None, *, after: int, through: int | None, limit: int
    ) -> dict[str, Any]:
        """Read a bounded authoritative page and the contiguous home ACK prefix for its recipient."""
        if generation != self.scope_key[2]:
            raise PurgeError("notes_purge_scope_unverified")
        with self.db.conflict_resolution_transaction(self.dataset_id) as conn:
            actor = self._actor(self._roster(conn), device_id, proof)
            entries, last, more, acknowledged = self.ledger.barrier_page(
                self.stamp, self.scope_key, after, through, limit, self._device_receipts(actor, conn)
            )
        return {
            "barriers": [_barrier(self.scope, entry) for entry in entries],
            "next_after": entries[-1][0].sequence if more else last,
            "through": last,
            "has_more": more,
            "acknowledged_through": acknowledged,
        }

    def acknowledge(self, purge_id: str, request: dict[str, Any], proof: str | None) -> dict[str, Any]:
        """Record an idempotent application receipt for the actual authenticated installation."""
        self._check_scope(request["scope"])
        with self.db.conflict_resolution_transaction(self.dataset_id) as conn:
            pin = self._actor(self._roster(conn), request["device_id"], proof)["incarnation"]
            accepted = self.ledger.accepted_decision(self.stamp, self.scope_key, purge_id)
            if not accepted:
                raise _not_found()
            _barrier(self.scope, accepted)
            if (
                request["purge_id"] != purge_id
                or request["barrier_sequence"] != accepted[0].sequence
                or not hmac.compare_digest(request["device_incarnation"], pin)
            ):
                raise PurgeError("notes_purge_replica_mismatch")
            self.db.execute(
                """INSERT INTO sync_notes_purge_ack
                (owner_id,dataset_id,generation,purge_id,device_id,incarnation,sequence) VALUES (?,?,?,?,?,?,?)
                ON CONFLICT (owner_id,dataset_id,generation,purge_id,device_id,incarnation) DO NOTHING""",
                (*self.scope_key, purge_id, request["device_id"], pin, accepted[0].sequence),
                connection=conn,
            )
        return request

    def status(self, purge_id: str, device_id: str | None, proof: str | None) -> dict[str, Any]:
        """Return content-free home cleanup, current and frozen peer progress, and backup disclosure."""
        from tldw_Server_API.app.core.DB_Management.notes_purge_attachments import managed_status
        from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import semantic_disposal_pending

        ready = self._finish_home()
        with self.db.conflict_resolution_transaction(self.dataset_id) as conn:
            current = self._roster(conn)
            self._actor(current, device_id, proof)
            accepted = self.ledger.accepted_decision(self.stamp, self.scope_key, purge_id)
            if not accepted:
                raise _not_found()
            progress = self.db.execute(
                """SELECT roster,backups FROM sync_notes_purge_progress
                   WHERE owner_id=? AND dataset_id=? AND generation=? AND purge_id=?""",
                (*self.scope_key, purge_id),
                connection=conn,
            ).rows
            byte_state = managed_status(self.service, self.db, conn, self.owner, self.dataset_id, purge_id) if ready else "pending"
            frozen = json.loads(progress[0]["roster"]) if progress else []
            receipts = self.db.execute(
                """SELECT device_id,incarnation FROM sync_notes_purge_ack
                   WHERE owner_id=? AND dataset_id=? AND generation=? AND purge_id=? AND sequence=?""",
                (*self.scope_key, purge_id, accepted[0].sequence),
                connection=conn,
            ).rows
            live = self.db.execute(
                "SELECT device_id FROM sync_background_leases WHERE dataset_id=? AND expires_at>?",
                (self.dataset_id, self.service.clock() or datetime.now(timezone.utc).isoformat()),
                connection=conn,
            ).rows
        online = {member["device_id"] for member in live}
        confirmed = {(r["device_id"], r["incarnation"]) for r in receipts}
        members = {(m["device_id"], m["incarnation"]): "unavailable" for m in frozen}
        for member in current:
            pair = (member["device_id"], member["incarnation"])
            if member["status"] == "revoked":
                members[pair] = "revoked_unverified"
            elif pair in confirmed:
                members[pair] = "owner_applied"
            elif not pair[1] or member["status"] != "active":
                members[pair] = "unavailable"
            else:
                members[pair] = "pending_online" if member["device_id"] in online else "pending_offline"
        barrier = _barrier(self.scope, accepted)
        if ready and semantic_disposal_pending(self.service, self.dataset_id, [i["note_id"] for i in barrier["items"]]):
            byte_state = "pending"
        return {
            **barrier,
            "barrier_state": "accepted",
            "server_cleanup": "complete" if ready else "pending",
            "managed_bytes": byte_state,
            "backups": json.loads(progress[0]["backups"]) if progress else BACKUPS,
            "membership_recovered": bool(progress),
            "peers": [{"device_id": device, "state": state} for (device, _), state in members.items()],
        }
