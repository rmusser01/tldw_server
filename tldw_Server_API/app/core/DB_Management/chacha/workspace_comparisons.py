"""Private, transactional comparison versions for a native workspace (ADR-360).

The caller resolves a fresh Manifest under the authenticated account before calling this store.
Only the trusted Jobs completion may stage and install a result. Neither a request body nor a
portable file is one. No transaction stays open across a model call.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pydantic import TypeAdapter

from ...Research_Workspace.claim_ledger import (
    InvalidReview,
    ReviewConflict,
    ReviewUnavailable,
    canonical,
    digest,
    require_uuid,
)
from ...Research_Workspace.disagreements import Position
from ...Research_Workspace.structured_drafts import (
    SCHEMA_VERSION,
    Asked,
    AskedState,
    Attempt,
    Completion,
    Draft,
    Edit,
    Extraction,
    Machine,
    Manifest,
    PositionRef,
    Receipt,
    Request,
    Reservation,
    Undo,
    Version,
    View,
    correct,
    first_view,
)
from ..backends.base import BackendType
from .operation_scope import owns_chacha_checkouts
from .research_study_store import ResearchStudyStore
from .workspace_claim_reviews import OwnerStore

WINDOW = timedelta(hours=24)
MAX_RESULT_BYTES = 4 * 1024 * 1024
_EXTRACTION, _MACHINE = TypeAdapter(Extraction), TypeAdapter(Machine)
_REQUEST, _VIEW = TypeAdapter(Request), TypeAdapter(View)
_KEY = "owner_id=? AND workspace_id=? AND comparison_id=?"
_EXACT = f"{_KEY} AND operation_id=? AND job_uuid=? AND attempt_id=? AND completion_digest=? AND candidate_digest=?"


class ComparisonStore(OwnerStore):
    """Every method checks the owner, the live workspace and the current sources in one transaction."""

    # Shared checks

    def _head(self, conn: Any, base: Version) -> tuple[tuple[str, str, str], dict]:
        """Lock the workspace, then this comparison. Missing and foreign ones look the same."""
        self._workspace(conn, base.workspace_id)
        key = (self._owner(), base.workspace_id, base.comparison_id)
        sql = f"SELECT revision, run_id FROM workspace_comparison_heads WHERE {_KEY} AND deleted_at IS NULL"  # nosec B608 -- constant key.
        if self.db.backend_type == BackendType.POSTGRESQL:
            sql += " FOR UPDATE"
        head = conn.execute(sql, key).fetchone()
        if not head:
            raise ReviewUnavailable
        return key, dict(head)

    def _sources(self, conn: Any, workspace_id: str, current: Manifest) -> None:
        """Lock the selected links through the end of this transaction."""
        links = tuple(source.association() for source in current.sources)
        if current.workspace_id != workspace_id or not ResearchStudyStore(self.db).sources_current(
            conn, workspace_id, links
        ):
            raise ReviewConflict

    @staticmethod
    def _machine(conn: Any, key: tuple[str, str, str], run_id: str | None) -> Machine:
        row = conn.execute(
            f"SELECT schema_version, body_json, body_digest FROM workspace_comparison_runs WHERE {_KEY} AND run_id=?",  # nosec B608 -- constant key.
            (*key, run_id),
        ).fetchone()
        if not row or row["schema_version"] != SCHEMA_VERSION or digest(row["body_json"]) != row["body_digest"]:
            raise ReviewConflict
        machine: Machine = _MACHINE.validate_json(row["body_json"])
        return machine

    @staticmethod
    def _events(conn: Any, key: tuple[str, str, str], run_id: str | None) -> list[dict]:
        rows = conn.execute(
            f"""SELECT revision, event_id, kind, target_event_id, edit_json, actor, created_at
                FROM workspace_comparison_versions WHERE {_KEY} AND run_id=? ORDER BY revision""",  # nosec B608 -- constant key.
            (*key, run_id),
        ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _view(conn: Any, key: tuple[str, str, str], revision: int) -> View:
        """Every version stores a whole view, so read only the one that is needed."""
        row = conn.execute(
            f"SELECT view_json FROM workspace_comparison_versions WHERE {_KEY} AND revision=?",  # nosec B608 -- constant key.
            (*key, revision),
        ).fetchone()
        view: View = _VIEW.validate_json(row["view_json"])
        return view

    def _draft(self, conn: Any, base: Version, current: Manifest) -> tuple[tuple[str, str, str], Draft, list[dict]]:
        """Load the installed version only while all of its inputs still match."""
        key, head = self._head(conn, base)
        self._sources(conn, base.workspace_id, current)
        machine = self._machine(conn, key, head["run_id"])
        events = self._events(conn, key, head["run_id"])
        if not machine.request.manifest.same_inputs(current) or events[-1]["revision"] != head["revision"]:
            raise ReviewConflict
        undone = {event["target_event_id"] for event in events}
        applied = [
            e["event_id"] for e in events if e["kind"] not in ("install", "undo") and e["event_id"] not in undone
        ]
        draft = Draft(
            base.workspace_id,
            base.comparison_id,
            head["revision"],
            head["run_id"],
            machine,
            self._view(conn, key, head["revision"]),
            applied[-1] if applied else None,
            machine.request.manifest.policy_digest != current.policy_digest,
        )
        return key, draft, events

    @staticmethod
    def _receipt(conn: Any, key: tuple[str, str, str], event_id: str) -> Receipt:
        row = conn.execute(
            f"SELECT event_id, revision, run_id FROM workspace_comparison_versions WHERE {_KEY} AND event_id=?",  # nosec B608 -- constant key.
            (*key, event_id),
        ).fetchone()
        return Receipt(row["event_id"], row["revision"], row["run_id"])

    @staticmethod
    def _advance(conn: Any, key: tuple[str, str, str], revision: int, run_id: str) -> None:
        """The version, receipt and head commit or roll back together."""
        moved = conn.execute(
            f"UPDATE workspace_comparison_heads SET run_id=?, revision=revision+1 WHERE {_KEY} AND revision=?",  # nosec B608 -- constant key.
            (run_id, *key, revision),
        )
        if moved.rowcount != 1:
            raise ReviewConflict

    def _append(
        self,
        conn: Any,
        key: tuple[str, str, str],
        base_revision: int,
        run_id: str,
        event_id: str,
        operation_id: str,
        view: View,
        edit: Edit | None = None,
    ) -> Receipt:
        """Add one immutable version and make it current."""
        conn.execute(
            """INSERT INTO workspace_comparison_versions
               (owner_id, workspace_id, comparison_id, revision, run_id, event_id, operation_id, kind,
                target_event_id, edit_json, view_json, actor, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                *key,
                base_revision + 1,
                run_id,
                event_id,
                operation_id,
                edit.kind if edit else "install",
                edit.event_id if isinstance(edit, Undo) else None,
                canonical(asdict(edit)) if edit else None,
                canonical(asdict(view)),
                key[0],
                self.db.ctx.utc_now_iso(),
            ),
        )
        self._advance(conn, key, base_revision, run_id)
        return Receipt(event_id, base_revision + 1, run_id)

    # Owner reads and corrections

    def _asked(self, conn: Any, key: tuple[str, str, str], head: dict) -> Asked:
        """Find the owner's own request. It holds nothing taken from a source."""
        rows = conn.execute(
            f"""SELECT operation_id, request_json, job_uuid, outcome_id, failure_code, recovery_deadline
                FROM workspace_comparison_operations WHERE {_KEY} AND kind='run'
                ORDER BY outcome_id IS NULL, base_revision DESC, created_at DESC""",  # nosec B608 -- constant key.
            key,
        ).fetchall()
        now = datetime.now(timezone.utc)
        waiting = [
            row["operation_id"]
            for row in rows
            if row["job_uuid"]
            and not (row["outcome_id"] or row["failure_code"])
            and datetime.fromisoformat(row["recovery_deadline"]) > now
        ]
        state: AskedState = "pending" if waiting else "ended"
        if head["run_id"] or rows[0]["outcome_id"]:
            state = "ready" if head["run_id"] else "closed"
        request = _REQUEST.validate_json(rows[0]["request_json"])
        return Asked(key[1], key[2], head["revision"], state, request, waiting[0] if waiting else None)

    @owns_chacha_checkouts
    def asked(self, workspace_id: str, comparison_id: str) -> Asked:
        """What the owner asked, also while nothing is readable. A closed comparison needs a new run."""
        with self.db.transaction() as conn:
            return self._asked(conn, *self._head(conn, Version(workspace_id, comparison_id, 0)))

    @owns_chacha_checkouts
    def summaries(self, workspace_id: str, *, offset: int, limit: int) -> list[Asked]:
        """List the newest comparisons first. A request that never got a job is not listed."""
        with self.db.transaction() as conn:
            self._workspace(conn, workspace_id)
            heads = conn.execute(
                """SELECT h.comparison_id, h.revision, h.run_id FROM workspace_comparison_heads h
                   WHERE h.owner_id=? AND h.workspace_id=? AND h.deleted_at IS NULL AND EXISTS (
                       SELECT 1 FROM workspace_comparison_operations o WHERE o.owner_id=h.owner_id
                       AND o.workspace_id=h.workspace_id AND o.comparison_id=h.comparison_id AND o.job_uuid IS NOT NULL)
                   ORDER BY h.created_at DESC, h.comparison_id LIMIT ? OFFSET ?""",
                (self._owner(), workspace_id, limit, offset),
            ).fetchall()
            return [self._asked(conn, (self._owner(), workspace_id, h["comparison_id"]), dict(h)) for h in heads]

    @owns_chacha_checkouts
    def read(self, workspace_id: str, comparison_id: str, current: Manifest) -> Draft:
        """Open the current version."""
        with self.db.transaction() as conn:
            return self._draft(conn, Version(workspace_id, comparison_id, 0), current)[1]

    @owns_chacha_checkouts
    def history(self, workspace_id: str, comparison_id: str, current: Manifest) -> list[dict]:
        """List the events of the current run in order, under the same checks as reading it."""
        with self.db.transaction() as conn:
            events = self._draft(conn, Version(workspace_id, comparison_id, 0), current)[2]
        fields = ("revision", "event_id", "kind", "target_event_id", "actor", "created_at")
        result = []
        for event in events:
            edit = json.loads(event["edit_json"]) if event["edit_json"] else {}
            result.append({**{k: event[k] for k in fields}, "reason": edit.get("reason"), "edit": edit})
        return result

    @owns_chacha_checkouts
    def resolve_positions(self, ref: PositionRef, current: Manifest) -> tuple[Position, ...]:
        """Resolve a reference only against the revision and visible group it was made from."""
        with self.db.transaction() as conn:
            draft = self._draft(conn, ref, current)[1]
        if ref.revision != draft.revision:
            raise ReviewConflict
        group = next((g for g in draft.groups if g.id == ref.group_id and not g.dismissed), None)
        wanted = set(ref.position_ids)
        if not group or not wanted or len(wanted) != len(ref.position_ids) or not wanted <= set(group.position_ids):
            raise InvalidReview("Choose positions from one visible group.")
        by_id = {position.id: position for position in draft.machine.extraction.positions}
        return tuple(by_id[key] for key in ref.position_ids)

    @owns_chacha_checkouts
    def apply(self, base: Version, edit: Edit, current: Manifest) -> Receipt:
        """Append one correction to the revision the owner saw, or return the same retry's receipt."""
        address = [base.workspace_id, base.comparison_id, base.revision]
        fingerprint = digest(canonical(["edit", *address, asdict(edit)]))
        with self.db.transaction() as conn:
            key, draft, events = self._draft(conn, base, current)
            prior = self._operation(conn, base.workspace_id, edit.operation_id)
            if prior:
                if prior["request_digest"] != fingerprint:
                    raise ReviewConflict
                return self._receipt(conn, key, prior["outcome_id"])
            if draft.revision != base.revision:
                raise ReviewConflict
            if isinstance(edit, Undo):
                if edit.event_id != draft.undo_event_id:
                    raise InvalidReview("Only the latest edit still in effect can be undone.")
                at = next(i for i, event in enumerate(events) if event["event_id"] == edit.event_id)
                view = self._view(conn, key, events[at - 1]["revision"])
            else:
                view = correct(draft.machine, draft.view, edit, key[0])
            event_id = str(uuid4())
            conn.execute(
                """INSERT INTO workspace_comparison_operations
                   (owner_id, workspace_id, comparison_id, operation_id, kind, request_digest, base_revision,
                    outcome_id, created_at) VALUES (?,?,?,?,'edit',?,?,?,?)""",
                (*key, edit.operation_id, fingerprint, base.revision, event_id, self.db.ctx.utc_now_iso()),
            )
            return self._append(conn, key, base.revision, draft.run_id, event_id, edit.operation_id, view, edit)

    # Runs

    def _operation(self, conn: Any, workspace_id: str, operation_id: str) -> dict | None:
        """An operation ID means one thing across the whole workspace."""
        row = conn.execute(
            "SELECT * FROM workspace_comparison_operations WHERE owner_id=? AND workspace_id=? AND operation_id=?",
            (self._owner(), workspace_id, operation_id),
        ).fetchone()
        return dict(row) if row else None

    @owns_chacha_checkouts
    def lookup(self, workspace_id: str, operation_id: str) -> Reservation | None:
        """Read back one recorded request, even after the workspace closed, so its job can be retired."""
        require_uuid(operation_id)
        with self.db.transaction() as conn:
            row = self._operation(conn, workspace_id, operation_id)
        return self._reservation(row)

    @owns_chacha_checkouts
    def locate(self, comparison_id: str, operation_id: str) -> Reservation | None:
        """Find a job's request. The job names no workspace, because its name could be private."""
        require_uuid(comparison_id)
        require_uuid(operation_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                """SELECT * FROM workspace_comparison_operations
                   WHERE owner_id=? AND comparison_id=? AND operation_id=? LIMIT 2""",
                (self._owner(), comparison_id, operation_id),
            ).fetchall()
        return self._reservation(dict(rows[0])) if len(rows) == 1 else None

    @staticmethod
    def _reservation(row: dict | None) -> Reservation | None:
        """An edit has no job, and a deleted comparison keeps only the fact that the ID was used."""
        if not row or row["kind"] != "run" or not row["request_json"]:
            return None
        return Reservation(
            row["workspace_id"],
            row["comparison_id"],
            row["base_revision"],
            row["operation_id"],
            _REQUEST.validate_json(row["request_json"]),
            row["request_digest"],
            datetime.fromisoformat(row["recovery_deadline"]),
            row["job_uuid"],
            row["outcome_id"],
            row["failure_code"],
        )

    @owns_chacha_checkouts
    def reserve(
        self, workspace_id: str, request: Request, *, operation_id: str, target: Version | None = None
    ) -> Reservation:
        """Record the exact request before Jobs admission. Without a target it opens a new comparison."""
        require_uuid(operation_id)
        address = [target.workspace_id, target.comparison_id, target.revision] if target else []
        asked = replace(request, manifest=request.manifest.content())
        fingerprint = digest(canonical(["run", workspace_id, address, asdict(asked)]))
        with self.db.transaction() as conn:
            self._workspace(conn, workspace_id)
            self._sources(conn, workspace_id, request.manifest)
            now = datetime.now(timezone.utc)
            # Forget deleted comparisons, and questions that never got a job.
            past = (now - WINDOW).isoformat()
            conn.execute(
                """DELETE FROM workspace_comparison_heads AS h WHERE h.owner_id=? AND (h.deleted_at<=? OR (
                       h.created_at<=? AND h.deleted_at IS NULL AND NOT EXISTS (
                           SELECT 1 FROM workspace_comparison_operations o WHERE o.owner_id=h.owner_id
                           AND o.workspace_id=h.workspace_id AND o.comparison_id=h.comparison_id
                           AND o.job_uuid IS NOT NULL)))""",
                (self._owner(), past, past),
            )
            prior = self._operation(conn, workspace_id, operation_id)
            if prior:
                if prior["request_digest"] != fingerprint:
                    raise ReviewConflict
                if not prior["request_json"]:
                    raise ReviewUnavailable
            else:
                if target:
                    key, head = self._head(conn, target)
                    if target.workspace_id != workspace_id or head["revision"] != target.revision:
                        raise ReviewConflict
                else:
                    key = (self._owner(), workspace_id, str(uuid4()))
                    conn.execute(
                        """INSERT INTO workspace_comparison_heads
                           (owner_id, workspace_id, comparison_id, revision, created_at) VALUES (?,?,?,0,?)""",
                        (*key, now.isoformat()),
                    )
                conn.execute(
                    """INSERT INTO workspace_comparison_operations
                       (owner_id, workspace_id, comparison_id, operation_id, kind, request_digest, base_revision,
                        request_json, created_at, recovery_deadline) VALUES (?,?,?,?,'run',?,?,?,?,?)""",
                    (
                        *key,
                        operation_id,
                        fingerprint,
                        target.revision if target else 0,
                        canonical(asdict(request)),
                        now.isoformat(),
                        (now + WINDOW).isoformat(),
                    ),
                )
            saved: Reservation | None = self.lookup(workspace_id, operation_id)
            if not saved:
                raise ReviewConflict
            return saved

    @owns_chacha_checkouts
    def bind(self, op: Reservation, job_uuid: str) -> Reservation:
        """Tie the request to its first job. A different job can never take it over."""
        require_uuid(job_uuid)
        with self.db.transaction() as conn:
            bound = conn.execute(
                f"""UPDATE workspace_comparison_operations SET job_uuid=? WHERE {_KEY} AND operation_id=?
                    AND request_digest=? AND (job_uuid IS NULL OR job_uuid=?)""",  # nosec B608 -- constant key.
                (job_uuid, self._owner(), op.workspace_id, op.comparison_id, op.operation_id, op.fingerprint, job_uuid),
            )
            if bound.rowcount != 1:
                raise ReviewConflict
            saved: Reservation | None = self.lookup(op.workspace_id, op.operation_id)
        if not saved:
            raise ReviewConflict
        return saved

    def _pending(
        self, conn: Any, op: Reservation, attempt: Attempt, current: Manifest
    ) -> tuple[tuple[str, str, str], dict, Reservation]:
        """Match the caller's request and job with the recorded ones under the head lock."""
        key, head = self._head(conn, op)
        self._sources(conn, op.workspace_id, current)
        if self.db.backend_type == BackendType.POSTGRESQL:
            # Canceling takes only this row, so hold it until the result is saved or refused.
            conn.execute(
                f"SELECT 1 FROM workspace_comparison_operations WHERE {_KEY} AND operation_id=? FOR UPDATE",  # nosec B608 -- constant key.
                (*key, op.operation_id),
            )
        saved: Reservation | None = self.lookup(op.workspace_id, op.operation_id)
        if (
            not saved
            or (saved.comparison_id, saved.fingerprint) != (op.comparison_id, op.fingerprint)
            or not saved.job_uuid
            or saved.job_uuid != attempt.job_uuid
        ):
            raise ReviewConflict
        return key, head, saved

    @staticmethod
    def _require_open(head: dict, saved: Reservation, current: Manifest) -> None:
        """A correction, new input, new policy or missed deadline retires the pending result."""
        if (
            saved.outcome
            or saved.failure
            or datetime.now(timezone.utc) >= saved.expires
            or saved.request.manifest.content() != current.content()
            or saved.revision != head["revision"]
        ):
            raise ReviewConflict

    @owns_chacha_checkouts
    def confirm(self, op: Reservation, attempt: Attempt, current: Manifest) -> None:
        """Check that a result could still be installed, before paying for it."""
        with self.db.transaction() as conn:
            _, head, saved = self._pending(conn, op, attempt, current)
            self._require_open(head, saved, current)

    @owns_chacha_checkouts
    def retire(self, op: Reservation, code: str) -> None:
        """End a request without a result, unless it already ended. No staged result outlives this."""
        key = (self._owner(), op.workspace_id, op.comparison_id, op.operation_id)
        with self.db.transaction() as conn:
            conn.execute(
                f"""UPDATE workspace_comparison_operations SET failure_code=? WHERE {_KEY} AND operation_id=?
                    AND kind='run' AND outcome_id IS NULL AND failure_code IS NULL""",  # nosec B608 -- constant key.
                (code, *key),
            )
            conn.execute(f"DELETE FROM workspace_comparison_candidates WHERE {_KEY} AND operation_id=?", key)  # nosec B608 -- constant key.

    @owns_chacha_checkouts
    def delete(self, base: Version, operation_id: str) -> tuple[str, ...]:
        """Erase the revision the owner saw and return the jobs to stop. Used IDs stay known for 24 hours."""
        require_uuid(operation_id)
        fingerprint = digest(canonical(["delete", base.workspace_id, base.comparison_id, base.revision]))
        with self.db.transaction() as conn:
            self._workspace(conn, base.workspace_id)
            prior = self._operation(conn, base.workspace_id, operation_id)
            if prior and prior["request_digest"] != fingerprint:
                raise ReviewConflict
            if not prior:
                key, head = self._head(conn, base)
                if head["revision"] != base.revision:
                    raise ReviewConflict
                now = self.db.ctx.utc_now_iso()
                conn.execute(
                    f"""UPDATE workspace_comparison_operations SET failure_code='deleted' WHERE {_KEY}
                        AND kind='run' AND outcome_id IS NULL AND failure_code IS NULL""",  # nosec B608 -- constant key.
                    key,
                )
                conn.execute(f"UPDATE workspace_comparison_operations SET request_json=NULL WHERE {_KEY}", key)  # nosec B608 -- constant key.
                for table in ("candidates", "versions", "runs"):
                    conn.execute(f"DELETE FROM workspace_comparison_{table} WHERE {_KEY}", key)  # nosec B608 -- constants.
                conn.execute(
                    """INSERT INTO workspace_comparison_operations
                       (owner_id, workspace_id, comparison_id, operation_id, kind, request_digest, base_revision,
                        outcome_id, created_at) VALUES (?,?,?,?,'delete',?,?,?,?)""",
                    (*key, operation_id, fingerprint, base.revision, base.comparison_id, now),
                )
                conn.execute(
                    f"""UPDATE workspace_comparison_heads SET run_id=NULL, revision=revision+1, deleted_at=?
                        WHERE {_KEY}""",  # nosec B608 -- constant key.
                    (datetime.now(timezone.utc).isoformat(), *key),
                )
            rows = conn.execute(
                f"""SELECT job_uuid FROM workspace_comparison_operations
                    WHERE {_KEY} AND failure_code='deleted' AND job_uuid IS NOT NULL""",  # nosec B608 -- constant key.
                (self._owner(), base.workspace_id, base.comparison_id),
            ).fetchall()
            return tuple(row["job_uuid"] for row in rows)

    @staticmethod
    def _candidate(conn: Any, key: tuple[str, str, str], operation_id: str, done: Completion) -> Any:
        """The staged result of exactly this attempt."""
        return conn.execute(
            f"SELECT findings_json FROM workspace_comparison_candidates WHERE {_EXACT}",  # nosec B608 -- constant key.
            (*key, operation_id, *vars(done).values()),
        ).fetchone()

    @owns_chacha_checkouts
    def stage(self, op: Reservation, attempt: Attempt, extraction: Extraction, current: Manifest) -> Completion:
        """Keep a finished result private until Jobs confirms the attempt. The queue carries only digests."""
        first_view(op.request, extraction)
        raw = _EXTRACTION.dump_json(extraction).decode()
        if len(raw.encode()) > MAX_RESULT_BYTES:
            raise InvalidReview("The comparison result is too large.")
        done = Completion(attempt.job_uuid, attempt.attempt_id, attempt.completion_digest, digest(raw))
        with self.db.transaction() as conn:
            key, head, saved = self._pending(conn, op, attempt, current)
            self._require_open(head, saved, current)
            conn.execute(
                "DELETE FROM workspace_comparison_candidates WHERE owner_id=? AND expires_at<=?",
                (key[0], datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """INSERT INTO workspace_comparison_candidates
                   (owner_id, workspace_id, comparison_id, operation_id, job_uuid, attempt_id, completion_digest,
                    candidate_digest, findings_json, expires_at) VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT DO NOTHING""",
                (*key, op.operation_id, *vars(done).values(), raw, saved.expires.isoformat()),
            )
            # A worker may repeat its own step. It may not swap the result of an attempt.
            if not self._candidate(conn, key, op.operation_id, done):
                raise ReviewConflict
        return done

    @owns_chacha_checkouts
    def install(self, op: Reservation, done: Completion, current: Manifest) -> Receipt:
        """Publish exactly one finished attempt, unless the owner changed something first."""
        proof = tuple(vars(done).values())
        match = f"{_KEY} AND operation_id=?"
        with self.db.transaction() as conn:
            key, head, saved = self._pending(conn, op, done, current)
            if saved.outcome:
                same = conn.execute(
                    f"SELECT 1 FROM workspace_comparison_runs WHERE {_EXACT}",  # nosec B608 -- constant key.
                    (*key, op.operation_id, *proof),
                ).fetchone()
                if not same:
                    raise ReviewConflict
                return self._receipt(conn, key, saved.outcome)
            self._require_open(head, saved, current)
            row = self._candidate(conn, key, op.operation_id, done)
            if not row or digest(row["findings_json"]) != done.candidate_digest:
                raise ReviewConflict
            machine = first_view(saved.request, _EXTRACTION.validate_json(row["findings_json"]))
            body = _MACHINE.dump_json(machine).decode()
            run_id, event_id = str(uuid4()), str(uuid4())
            conn.execute(
                """INSERT INTO workspace_comparison_runs
                   (owner_id, workspace_id, comparison_id, run_id, operation_id, job_uuid, attempt_id,
                    completion_digest, candidate_digest, schema_version, body_json, body_digest, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    *key,
                    run_id,
                    op.operation_id,
                    *proof,
                    SCHEMA_VERSION,
                    body,
                    digest(body),
                    self.db.ctx.utc_now_iso(),
                ),
            )
            # Canceling does not wait for the head lock, so the last word is this row.
            taken = conn.execute(
                f"""UPDATE workspace_comparison_operations SET outcome_id=? WHERE {match}
                    AND outcome_id IS NULL AND failure_code IS NULL""",  # nosec B608 -- constant key.
                (event_id, *key, op.operation_id),
            )
            if taken.rowcount != 1:
                raise ReviewConflict
            conn.execute(f"DELETE FROM workspace_comparison_candidates WHERE {match}", (*key, op.operation_id))  # nosec B608 -- constant key.
            view = View(machine.groups, note=self._note(conn, key, saved.request.question))
            return self._append(conn, key, head["revision"], run_id, event_id, op.operation_id, view)

    def _note(self, conn: Any, key: tuple[str, str, str], question: str) -> Any:
        """The owner's note names no positions, so it outlives a new run of the same question, also after a restore."""
        last = conn.execute(
            f"SELECT run_id, view_json FROM workspace_comparison_versions WHERE {_KEY} ORDER BY revision DESC LIMIT 1",  # nosec B608 -- constant key.
            key,
        ).fetchone()
        if not last or self._machine(conn, key, last["run_id"]).request.question != question:
            return None
        return _VIEW.validate_json(last["view_json"]).note
