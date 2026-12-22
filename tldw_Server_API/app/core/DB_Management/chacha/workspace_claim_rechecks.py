"""Private operation receipts and attempt staging for ADR-348. Jobs owns execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from pydantic import TypeAdapter

from ...Research_Workspace.claim_ledger import (
    CheckedRun,
    Head,
    Inputs,
    InvalidReview,
    ReviewConflict,
    ReviewUnavailable,
    canonical,
    digest,
    require_uuid,
)
from .operation_scope import owns_chacha_checkouts
from .workspace_claim_reviews import ClaimReviewStore

_RUN = TypeAdapter(CheckedRun)


@dataclass(frozen=True)
class Reservation:
    """Original immutable input and private receipt for one owner intent."""

    base: Head
    operation_id: str
    targets: tuple[str, ...]
    queue: str
    fingerprint: str
    input_digest: str
    expires: datetime
    job_uuid: str | None = None
    outcome: str | None = None
    failure: str | None = None

    @property
    def key(self) -> tuple[str, ...]:
        return (*self.base.key, self.operation_id)

    def require_live(self, inputs: Inputs) -> None:
        if (
            self.failure
            or self.outcome
            or datetime.now(timezone.utc) >= self.expires
            or digest(canonical(asdict(inputs))) != self.input_digest
        ):
            raise ReviewConflict


class RecheckStore(ClaimReviewStore):
    """Serialize only short native checks and writes. Never call Jobs inside a transaction."""

    @owns_chacha_checkouts
    def lookup(self, ledger_id: str, operation: str, *, expected: Head | None = None) -> Reservation | None:
        require_uuid(operation)
        require_uuid(ledger_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                """SELECT * FROM workspace_claim_operations WHERE owner_id=? AND ledger_id=? AND operation_id=? LIMIT 2""",
                (self._owner(), ledger_id, operation),
            ).fetchall()
            if not rows:
                return None
            row = rows[0]
            if len(rows) != 1 or row["kind"] != "recheck" or not row["recovery_deadline"]:
                raise ReviewConflict
            data = json.loads(row["targets_json"])
            base = Head(**data["base"])
            if base.key != (self._owner(), row["workspace_id"], row["artifact_id"], ledger_id) or (
                expected and base.key != expected.key
            ):
                raise ReviewUnavailable
            return Reservation(
                base,
                operation,
                tuple(data["targets"]),
                data["queue"],
                row["request_digest"],
                row["inputs_digest"],
                datetime.fromisoformat(row["recovery_deadline"]),
                row["job_uuid"],
                row["outcome_id"],
                row["failure_code"],
            )

    @owns_chacha_checkouts
    def reserve(self, base: Head, operation: str, targets: tuple[str, ...], queue: str, inputs: Inputs) -> Reservation:
        """Pin the original request before external admission, including an expiry for safe replay."""
        require_uuid(operation)
        fingerprint = digest(canonical(["recheck", asdict(base), targets]))
        with self.db.savepoint_transaction() as conn:
            live, _ = self._live(conn, base, inputs)
            existing: Reservation | None = self.lookup(base.ledger_id, operation, expected=base)
            if existing:
                if existing.fingerprint != fingerprint:
                    raise ReviewConflict
                return existing
            if live != base:
                raise ReviewConflict
            if targets:
                self._run(conn, base, inputs)
                ids = {item["occurrence_id"] for item in self._rows(conn, base)}
                if not set(targets) <= ids or len(set(targets)) != len(targets):
                    raise InvalidReview("Unknown or duplicate recheck scope.")
            expires = datetime.now(timezone.utc) + timedelta(hours=24)
            pinned = digest(canonical(asdict(inputs)))
            conn.execute(
                """INSERT INTO workspace_claim_operations
                   (owner_id,workspace_id,artifact_id,ledger_id,operation_id,kind,request_digest,
                    artifact_version_id,base_run_id,base_revision,source_revision,inputs_digest,
                    targets_json,created_at,recovery_deadline) VALUES (?,?,?,?,?,'recheck',?,?,?,?,?,?,?,?,?)""",
                (
                    *base.key,
                    operation,
                    fingerprint,
                    base.artifact_version_id,
                    base.run_id,
                    base.revision,
                    base.source_revision,
                    pinned,
                    canonical({"base": asdict(base), "targets": targets, "queue": queue}),
                    self.db.ctx.utc_now_iso(),
                    expires.isoformat(),
                ),
            )
            return Reservation(base, operation, targets, queue, fingerprint, pinned, expires)

    @owns_chacha_checkouts
    def bind(self, reservation: Reservation, job_uuid: str) -> None:
        require_uuid(job_uuid)
        with self.db.transaction() as conn:
            if self._owner() != reservation.base.owner_id:
                raise ReviewUnavailable
            bound = conn.execute(
                """UPDATE workspace_claim_operations SET job_uuid=? WHERE owner_id=? AND workspace_id=?
                   AND artifact_id=? AND ledger_id=? AND operation_id=? AND request_digest=?
                   AND (job_uuid IS NULL OR job_uuid=?)""",
                (job_uuid, *reservation.key, reservation.fingerprint, job_uuid),
            )
            if bound.rowcount != 1:
                raise ReviewConflict

    @owns_chacha_checkouts
    def stage(self, reservation: Reservation, run: CheckedRun) -> dict:
        """The queue carries opaque references. Keep the bounded findings in the owner database."""
        reservation.require_live(run.inputs)
        raw = _RUN.dump_json(run).decode()
        if len(raw.encode()) > 4 * 1024 * 1024:
            raise InvalidReview("Oversized recheck.")
        with self.db.savepoint_transaction() as conn:
            live, content = self._live(conn, run.base, run.inputs)
            if live != run.base or run.base != reservation.base or run.job_uuid != reservation.job_uuid:
                raise ReviewConflict
            run.validate_table(content)
            conn.execute(
                """DELETE FROM workspace_claim_candidates WHERE owner_id=? AND expires_at<=?""",
                (self._owner(), datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """INSERT INTO workspace_claim_candidates
                   (owner_id,workspace_id,artifact_id,ledger_id,operation_id,attempt_id,job_uuid,
                    candidate_digest,findings_json,manifest_json,expires_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    *reservation.key,
                    run.attempt_id,
                    run.job_uuid,
                    digest(raw),
                    raw,
                    canonical({"input_digest": reservation.input_digest}),
                    reservation.expires.isoformat(),
                ),
            )
        return {"attempt_id": run.attempt_id, "candidate_digest": digest(raw)}

    @owns_chacha_checkouts
    def supersede(self, op: Reservation) -> None:
        """Retire a completed result that lost its input or revision race."""
        if self._owner() != op.base.owner_id:
            raise ReviewUnavailable
        with self.db.savepoint_transaction() as conn:
            changed = conn.execute(
                """UPDATE workspace_claim_operations SET failure_code='superseded'
                   WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND ledger_id=? AND operation_id=?
                     AND job_uuid=? AND outcome_id IS NULL AND failure_code IS NULL""",
                (*op.key, op.job_uuid),
            )
            if changed.rowcount:
                conn.execute(
                    """DELETE FROM workspace_claim_candidates WHERE owner_id=? AND workspace_id=? AND artifact_id=?
                       AND ledger_id=? AND operation_id=?""",
                    op.key,
                )

    @owns_chacha_checkouts
    def publish(self, reservation: Reservation, result: dict, completion_digest: str, current: Inputs) -> str:
        """Install only the exact successful lease. Reject edits and competing commits atomically."""
        base = reservation.base
        with self.db.savepoint_transaction() as conn:
            live, content = self._live(conn, base, current)
            op = self.lookup(base.ledger_id, reservation.operation_id, expected=base)
            if not op or op.job_uuid != reservation.job_uuid:
                raise ReviewConflict
            if op.outcome:
                return str(op.outcome)
            op.require_live(current)
            if live != base:
                raise ReviewConflict
            row = conn.execute(
                """SELECT findings_json FROM workspace_claim_candidates
                   WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND ledger_id=? AND operation_id=?
                     AND attempt_id=? AND job_uuid=? AND candidate_digest=?""",
                (*op.key, result.get("attempt_id"), op.job_uuid, result.get("candidate_digest")),
            ).fetchone()
            if not row or digest(row["findings_json"]) != result["candidate_digest"]:
                raise ReviewConflict
            run = _RUN.validate_json(row["findings_json"])
            if (
                run.base != base
                or run.inputs != current
                or run.job_uuid != op.job_uuid
                or run.operation_id != op.operation_id
                or run.attempt_id != result["attempt_id"]
                or run.completion_digest != completion_digest
            ):
                raise ReviewConflict
            run.validate_table(content)
            origins = {}
            if op.targets:
                self._run(conn, base, current)
                for item in self._rows(conn, base):
                    if item["occurrence_id"] in op.targets:
                        continue
                    ordinal = item["unit_ordinal"]
                    finding = run.findings[ordinal - 1]
                    if (
                        finding.assertion_digest != item["assertion_digest"]
                        or finding.context_digest != item["context_digest"]
                        or digest(canonical([asdict(p) for p in finding.evidence])) != item["evidence_digest"]
                        or finding.status != item["machine_status"]
                        or canonical(finding.issues) != item["issues_json"]
                    ):
                        raise ReviewConflict
                    inherited = not item["review_version"] and item["origin_run_id"]
                    origins[ordinal] = {
                        "run_id": item["origin_run_id"] if inherited else base.run_id,
                        "occurrence_id": item["origin_occurrence_id"] if inherited else item["occurrence_id"],
                        "checked_at": item["checked_at"],
                    }
            run_id = str(uuid4())
            written = conn.execute(
                """UPDATE workspace_claim_operations SET outcome_id=?
                   WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND ledger_id=? AND operation_id=?
                     AND job_uuid=? AND failure_code IS NULL AND outcome_id IS NULL""",
                (run_id, *op.key, op.job_uuid),
            )
            if written.rowcount != 1:
                raise ReviewConflict
            conn.execute(
                """DELETE FROM workspace_claim_candidates WHERE owner_id=? AND workspace_id=? AND artifact_id=?
                   AND ledger_id=? AND operation_id=?""",
                op.key,
            )
            return self._insert_run(conn, run, run_id, self.db.ctx.utc_now_iso(), origins)
