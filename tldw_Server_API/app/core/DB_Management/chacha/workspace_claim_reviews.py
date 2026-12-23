"""Private, transactional owner reviews for saved Studio tables (ADR-348).

The caller resolves current Media fingerprints under the authenticated account
before calling this store. Only the trusted Jobs completion installer may supply
a CheckedRun. Neither client metadata nor a portable snapshot is a run.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ...Collections.reading_bookmark_exchange import BookmarkConflict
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
    validate_client_table,
    validate_transition,
)
from .. import research_studio_exchange as studio
from ..backends.base import BackendType
from ..scope_context import get_scope
from .operation_scope import owns_chacha_checkouts
from .research_study_store import ResearchStudyStore

if TYPE_CHECKING:
    from ..ChaChaNotes_DB import CharactersRAGDB


class OwnerStore:
    """Private workspace records in the authenticated owner's database.

    Write inside `db.transaction()`, never `savepoint_transaction()`. On PostgreSQL the latter joins a transaction
    that an earlier plain read in the same request left open, and nothing commits it.
    """

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    def _owner(self) -> str:
        scope = get_scope()
        if scope is None or scope.user_id is None or str(scope.user_id) != self.db.owner_user_id:
            raise ReviewUnavailable
        return self.db.owner_user_id

    def _workspace(self, conn: Any, ws: str) -> str | None:
        """Lock the owner's live workspace and return its source revision."""
        owner = self._owner()
        sql = (
            "SELECT source_revision FROM workspaces WHERE id=? AND deleted=FALSE "
            "AND system_operation_state IS NULL AND native_chat_admission_closed=FALSE"
        )
        params: tuple[str, ...] = (ws,)
        if self.db.backend_type == BackendType.POSTGRESQL:
            sql += " AND client_id=? FOR UPDATE"
            params += (owner,)
        workspace = conn.execute(sql, params).fetchone()
        if not workspace:
            raise ReviewUnavailable
        revision: str | None = workspace["source_revision"]
        return revision


class ClaimReviewStore(OwnerStore):
    """Bind every operation to the live personal card in the authenticated owner's database."""

    def _card(self, conn: Any, ws: str, card: str) -> tuple[dict, str | None]:
        """Lock the workspace first, then use the same native card predicate as Studio."""
        revision = self._workspace(conn, ws)
        try:
            row = studio._native(self.db, conn, ws, card)
            if not studio._visible(row):
                raise ReviewUnavailable
        except (BookmarkConflict, ValueError, TypeError) as exc:
            raise ReviewUnavailable from exc
        client = row["version_metadata"].get("workspaceClient", {})
        redaction = row["redaction"]
        if (
            row["artifact_type"] != "data_table"
            or not row["content"]
            or redaction.get("redacted")
            or redaction.get("redacted_fields")
            or redaction.get("support_safe") is False
        ):
            raise ReviewUnavailable
        validate_client_table(row["content"], client)
        audit = conn.execute(
            """SELECT 1 FROM workspace_artifact_versions
               WHERE workspace_id=? AND artifact_id=? AND version=? AND artifact_version_id=? AND content=?""",
            (ws, card, row["version"], row["artifact_version_id"], row["content"]),
        ).fetchone()
        if not audit:
            raise ReviewConflict
        return row, revision

    def _snapshot(self, conn: Any, ws: str, card: str, *, enroll: str | None = None) -> tuple[Head | None, str]:
        row, revision = self._card(conn, ws, card)
        key = (self._owner(), ws, card)
        if enroll is not None:
            if enroll != row["artifact_version_id"]:
                raise ReviewConflict
            conn.execute(
                """INSERT INTO workspace_claim_ledgers(owner_id, workspace_id, artifact_id, ledger_id, revision, created_at)
                   VALUES (?,?,?,?,0,?) ON CONFLICT(owner_id, workspace_id, artifact_id) DO NOTHING""",
                (*key, str(uuid4()), self.db.ctx.utc_now_iso()),
            )
        sql = (
            "SELECT ledger_id, revision, current_run_id FROM workspace_claim_ledgers "
            "WHERE owner_id=? AND workspace_id=? AND artifact_id=?"
        )
        if self.db.backend_type == BackendType.POSTGRESQL:
            sql += " FOR UPDATE"
        ledger = conn.execute(sql, key).fetchone()
        if not ledger:
            return None, row["content"]
        return Head(
            *key,
            ledger["ledger_id"],
            row["version"],
            row["artifact_version_id"],
            digest(row["content"]),
            revision,
            ledger["revision"],
            ledger["current_run_id"],
        ), row["content"]

    @owns_chacha_checkouts
    def head(self, workspace_id: str, artifact_id: str) -> Head | None:
        """Read private write preconditions without enrolling a legacy card."""
        with self.db.transaction() as conn:
            return self._snapshot(conn, workspace_id, artifact_id)[0]

    @owns_chacha_checkouts
    def enroll(self, workspace_id: str, artifact_id: str, expected_version_id: str) -> Head:
        """Create one empty private identity for this card lifetime."""
        with self.db.transaction() as conn:
            head, _ = self._snapshot(conn, workspace_id, artifact_id, enroll=expected_version_id)
            if head is None:
                raise ReviewConflict
            return head

    def _live(self, conn: Any, base: Head, current: Inputs) -> tuple[Head, str]:
        """Check lifetime and source membership before either replay or a fresh write."""
        live, content = self._snapshot(conn, base.workspace_id, base.artifact_id)
        if (
            not live
            or live.key != base.key
            or not live.source_revision
            or live.source_revision != base.source_revision
            or not ResearchStudyStore(self.db).sources_current(
                conn, base.workspace_id, tuple(s.association() for s in current.sources)
            )
        ):
            raise ReviewConflict
        return live, content

    @staticmethod
    def _receipt(conn: Any, base: Head, operation: str, fingerprint: str) -> str | None:
        """Only the exact same intent may recover an immutable success reference."""
        require_uuid(operation)
        row = conn.execute(
            """SELECT request_digest, outcome_id FROM workspace_claim_operations
               WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND ledger_id=? AND operation_id=?""",
            (*base.key, operation),
        ).fetchone()
        if not row:
            return None
        if row["request_digest"] != fingerprint or not row["outcome_id"]:
            raise ReviewConflict
        return str(row["outcome_id"])

    @staticmethod
    def _record(
        conn: Any,
        base: Head,
        operation: str,
        fingerprint: str,
        outcome: str,
        current: Inputs,
        now: str,
        *,
        job_uuid: str | None = None,
        occurrence: str | None = None,
    ) -> None:
        conn.execute(
            """INSERT INTO workspace_claim_operations
               (owner_id, workspace_id, artifact_id, ledger_id, operation_id, kind, request_digest,
                artifact_version_id, base_run_id, base_revision, source_revision, inputs_digest,
                targets_json, job_uuid, outcome_id, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                *base.key,
                operation,
                "recheck" if job_uuid else "decision",
                fingerprint,
                base.artifact_version_id,
                base.run_id,
                base.revision,
                base.source_revision,
                digest(canonical(asdict(current))),
                canonical([occurrence] if occurrence else []),
                job_uuid,
                outcome,
                now,
            ),
        )

    @staticmethod
    def _advance(conn: Any, base: Head, run_id: str) -> None:
        """The event, receipt and conditional head advance commit or roll back together."""
        result = conn.execute(
            """UPDATE workspace_claim_ledgers SET current_run_id=?, revision=revision+1
               WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND ledger_id=? AND revision=?""",
            (run_id, *base.key, base.revision),
        )
        if result.rowcount != 1:
            raise ReviewConflict

    @owns_chacha_checkouts
    def install(self, checked: CheckedRun, *, current: Inputs) -> str:
        """Install one normalized full-table completion after external Jobs and Media validation."""
        base = checked.base
        if current != checked.inputs:
            raise ReviewConflict
        fingerprint = digest(canonical(asdict(checked)))
        with self.db.transaction() as conn:
            live, content = self._live(conn, base, current)
            prior = self._receipt(conn, base, checked.operation_id, fingerprint)
            if prior:
                return prior
            if live != base:
                raise ReviewConflict
            checked.validate_table(content)
            now, run_id = self.db.ctx.utc_now_iso(), str(uuid4())
            self._record(conn, base, checked.operation_id, fingerprint, run_id, current, now, job_uuid=checked.job_uuid)
            return self._insert_run(conn, checked, run_id, now, {})

    def _insert_run(self, conn: Any, checked: CheckedRun, run_id: str, now: str, origins: dict[int, dict]) -> str:
        """Publish all rows with explicit provenance for unchanged units, then advance once."""
        base, current = checked.base, checked.inputs
        conn.execute(
            """INSERT INTO workspace_claim_runs
               (owner_id, workspace_id, artifact_id, ledger_id, run_id, operation_id, parent_run_id,
                version, artifact_version_id, content_digest, parser_version, policy_digest, source_revision,
                sources_json, verdict, expected_units, checked_units, issues_json, checked_at, attempt_id, completion_digest)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                *base.key,
                run_id,
                checked.operation_id,
                base.run_id,
                base.version,
                base.artifact_version_id,
                base.content_digest,
                checked.parser_version,
                current.policy_digest,
                base.source_revision,
                current.manifest,
                checked.verdict,
                checked.expected_units,
                sum(not f.issues for f in checked.findings),
                canonical(checked.issues),
                now,
                checked.attempt_id,
                checked.completion_digest,
            ),
        )
        for item in checked.findings:
            origin = origins.get(item.ordinal, {})
            evidence = canonical([asdict(p) for p in item.evidence])
            conn.execute(
                """INSERT INTO workspace_claim_occurrences
                   (owner_id, workspace_id, artifact_id, ledger_id, run_id, occurrence_id, unit_key,
                    unit_ordinal, claim_id, claim_ordinal, assertion_digest, context_digest, machine_status,
                    issues_json, evidence_json, evidence_digest, checked_at, origin_run_id, origin_occurrence_id)
                   VALUES (?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?,?)""",
                (
                    *base.key,
                    run_id,
                    str(uuid4()),
                    item.unit_key,
                    item.ordinal,
                    item.claim_id,
                    item.assertion_digest,
                    item.context_digest,
                    item.status,
                    canonical(item.issues),
                    evidence,
                    digest(evidence),
                    origin.get("checked_at", now),
                    origin.get("run_id"),
                    origin.get("occurrence_id"),
                ),
            )
        self._advance(conn, base, run_id)
        return run_id

    @staticmethod
    def _run(conn: Any, base: Head, current: Inputs) -> dict:
        """Require an exact server run with the caller's freshly resolved dependencies."""
        row = conn.execute(
            """SELECT * FROM workspace_claim_runs WHERE owner_id=? AND workspace_id=? AND artifact_id=?
               AND ledger_id=? AND run_id=? AND version=? AND artifact_version_id=? AND content_digest=?
               AND source_revision=? AND policy_digest=? AND sources_json=?""",
            (
                *base.key,
                base.run_id,
                base.version,
                base.artifact_version_id,
                base.content_digest,
                base.source_revision,
                current.policy_digest,
                current.manifest,
            ),
        ).fetchone()
        if not row:
            raise ReviewConflict
        return dict(row)

    @staticmethod
    def _rows(conn: Any, base: Head, occurrence: str | None = None) -> list[dict]:
        """Resolve the most recent event per occurrence without changing verifier status."""
        rows = conn.execute(
            """SELECT o.occurrence_id, o.origin_run_id, o.origin_occurrence_id, o.context_digest, o.assertion_digest, o.unit_key, o.unit_ordinal, o.claim_id, o.machine_status, o.issues_json,
                      o.evidence_json, o.evidence_digest, o.checked_at, d.event_id, d.actor, d.reason, d.decided_at,
                      COALESCE(d.review_version, 0) AS review_version,
                      CASE WHEN d.action IS NULL OR d.action='reopen' THEN 'pending' ELSE d.action END AS action
               FROM workspace_claim_occurrences o LEFT JOIN workspace_claim_decisions d
               USING(owner_id, workspace_id, artifact_id, ledger_id, run_id, occurrence_id)
               WHERE o.owner_id=? AND o.workspace_id=? AND o.artifact_id=? AND o.ledger_id=? AND o.run_id=?
                 AND o.occurrence_id=COALESCE(?, o.occurrence_id)
                 AND (d.review_version IS NULL OR d.review_version=(
                    SELECT MAX(e.review_version) FROM workspace_claim_decisions e
                    WHERE e.owner_id=o.owner_id AND e.workspace_id=o.workspace_id AND e.artifact_id=o.artifact_id
                      AND e.ledger_id=o.ledger_id AND e.run_id=o.run_id AND e.occurrence_id=o.occurrence_id))
               ORDER BY o.unit_ordinal, o.occurrence_id""",
            (*base.key, base.run_id, occurrence),
        ).fetchall()
        result = [dict(row) for row in rows]
        for item in result:
            if item["review_version"] or not item["origin_run_id"]:
                continue
            inherited = conn.execute(
                """SELECT event_id, actor, reason, decided_at, action
                   FROM workspace_claim_decisions WHERE owner_id=? AND workspace_id=? AND artifact_id=?
                     AND ledger_id=? AND run_id=? AND occurrence_id=? ORDER BY review_version DESC LIMIT 1""",
                (*base.key, item["origin_run_id"], item["origin_occurrence_id"]),
            ).fetchone()
            if inherited:
                item.update(dict(inherited))
                if item["action"] == "reopen":
                    item["action"] = "pending"
        return result

    def occurrences(self, base: Head, *, current: Inputs) -> list[dict]:
        """Return the bounded full-table projection only while all checked inputs still match."""
        rows: list[dict] = self.checked_snapshot(base, current=current)[1]
        return rows

    @owns_chacha_checkouts
    def checked_snapshot(self, base: Head, *, current: Inputs) -> tuple[dict, list[dict]]:
        """Read the original verdict, coverage and effective decisions at one pinned revision."""
        with self.db.transaction() as conn:
            live, _ = self._live(conn, base, current)
            if base != live:
                raise ReviewConflict
            run = self._run(conn, base, current)
            rows = self._rows(conn, base)
            if len(rows) != run["expected_units"]:
                raise ReviewConflict
            return run, rows

    @owns_chacha_checkouts
    def history(self, base: Head, occurrence: str, *, current: Inputs, after: int = 0) -> list[dict]:
        """Page prior events by monotonic review version, subject to current owner and source checks."""
        with self.db.transaction() as conn:
            self._live(conn, base, current)
            self._run(conn, base, current)
            rows = conn.execute(
                """SELECT event_id, previous_event_id, review_version, actor, action, reason, decided_at
                   FROM workspace_claim_decisions WHERE owner_id=? AND workspace_id=? AND artifact_id=?
                     AND ledger_id=? AND run_id=? AND occurrence_id=? AND review_version>?
                   ORDER BY review_version LIMIT 100""",
                (*base.key, base.run_id, occurrence, after),
            ).fetchall()
            return [dict(row) for row in rows]

    @owns_chacha_checkouts
    def decide(
        self,
        base: Head,
        occurrence: str,
        *,
        operation_id: str,
        expected_review_version: int,
        current: Inputs,
        action: str,
        reason: str | None = None,
    ) -> str:
        """Append exactly one owner event or recover the same operation's original event ID."""
        require_uuid(occurrence)
        if type(expected_review_version) is not int or expected_review_version < 0:
            raise InvalidReview("Invalid review version.")
        fingerprint = digest(canonical(["decision", asdict(base), occurrence, expected_review_version, action, reason]))
        with self.db.transaction() as conn:
            live, _ = self._live(conn, base, current)
            run = self._run(conn, base, current)
            prior = self._receipt(conn, base, operation_id, fingerprint)
            if prior:
                return prior
            if base != live or not base.run_id:
                raise ReviewConflict
            rows = self._rows(conn, base, occurrence)
            if not rows or rows[0]["review_version"] != expected_review_version:
                raise ReviewConflict
            item = rows[0]
            supported = (
                item["machine_status"] == "verified"
                and item["claim_id"] is not None
                and item["issues_json"] == "[]"
                and run["issues_json"] == "[]"
                and digest(item["evidence_json"]) == item["evidence_digest"]
                and bool(json.loads(item["evidence_json"]))
            )
            validate_transition(action, reason, item["action"], supported=supported)
            event_id, now = str(uuid4()), self.db.ctx.utc_now_iso()
            self._record(conn, base, operation_id, fingerprint, event_id, current, now, occurrence=occurrence)
            conn.execute(
                """INSERT INTO workspace_claim_decisions
                   (owner_id, workspace_id, artifact_id, ledger_id, run_id, occurrence_id, review_version,
                    event_id, previous_event_id, operation_id, action, reason, actor, decided_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    *base.key,
                    base.run_id,
                    occurrence,
                    expected_review_version + 1,
                    event_id,
                    item["event_id"],
                    operation_id,
                    action,
                    reason,
                    self._owner(),
                    now,
                ),
            )
            self._advance(conn, base, base.run_id)
            return event_id
