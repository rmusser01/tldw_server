"""Private, project-scoped state for measured bootstrap optimizations."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError

_SQLITE_SNAPSHOT_REF = '{"storage":"sqlite_ablation_v1"}'
_MAX_STATE_BYTES = 1024 * 1024
_SUMMARY_FIELDS = (
    "protocol",
    "raw_count",
    "eligible_count",
    "training_count",
    "held_out_count",
    "complete_count",
    "evaluation_count",
    "recommended_prompt_id",
    "decision_reason",
)
PRIVATE_FIELDS = (
    "holdout_snapshot",
    "holdout_checkpoint",
    "launch_actor",
    "launch_key",
    "launch_digest",
    "dispatch_job_id",
)


@dataclass(frozen=True)
class BootstrapLease:
    """Live worker authority for dispatch checks and short cross-store commits."""

    check: Callable[[], bool]
    guard: Callable[[], AbstractContextManager[None]]

    def __call__(self) -> bool:
        return self.check()


def lease_guard(validate: Callable[[], bool] | None) -> AbstractContextManager:
    """Keep Jobs locked through the Studio commit when processing a real delivery."""
    return validate.guard() if isinstance(validate, BootstrapLease) else nullcontext()


class AdmissionConflict(ValueError):
    """A submitted preview or launch receipt disagrees with current state."""


def ensure_bootstrap_columns(conn: Any, *, postgres: bool) -> None:
    """Keep Postgres state under optimization RLS and isolate large SQLite writes."""
    if postgres:
        rows = conn.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid = 'prompt_studio_optimizations'::regclass "
            "AND NOT attisdropped"
        ).fetchall()
        present = {r[0] for r in rows}
    else:
        present = {r[1] for r in conn.execute("PRAGMA table_info(prompt_studio_optimizations)").fetchall()}
        # SQLite rewrites overflow pages even when only another column changes.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS prompt_studio_ablation_snapshots ("
            "optimization_id INTEGER PRIMARY KEY REFERENCES prompt_studio_optimizations(id) ON DELETE CASCADE, "
            "optimization_uuid TEXT NOT NULL, frozen TEXT NOT NULL)"
        )
        # Some SQLite maintenance connections run with foreign keys disabled.
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS ps_purge_ablation_snapshot AFTER DELETE ON prompt_studio_optimizations "
            "BEGIN DELETE FROM prompt_studio_ablation_snapshots WHERE optimization_id=OLD.id; END"
        )
    for name in PRIVATE_FIELDS:
        if name not in present:
            modifier = "IF NOT EXISTS " if postgres else ""
            conn.execute(f"ALTER TABLE prompt_studio_optimizations ADD COLUMN {modifier}{name} TEXT")  # nosec B608 - fixed fields
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_ps_bootstrap_launch ON prompt_studio_optimizations "
        "(project_id, launch_actor, launch_key) WHERE launch_key IS NOT NULL"
    )


def summary_metrics(metrics: dict) -> dict:
    """Keep individual evaluations and examples on authorized detail only."""
    if not isinstance(metrics, dict) or not isinstance(metrics.get("held_out"), dict):
        return metrics
    report = metrics["held_out"]
    if report.get("protocol") == "bootstrap_holdout_v1":
        return {**metrics, "held_out": {k: v for k, v in report.items() if k != "pairs"}}
    return {"held_out": {key: report[key] for key in _SUMMARY_FIELDS if key in report}}


def compact_json(value: object) -> str:
    """Retain insertion order and native numeric types for renderer replay."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def restore_snapshot(raw: str) -> dict:
    """Rebuild the reviewed preview without storing two copies of the examples."""
    snapshot: dict = json.loads(raw)
    if snapshot.get("protocol") == "studio_ablation_v1":
        snapshot["preview"]["examples"] = snapshot["demonstrations"]
    return snapshot


def _ablation_admission(snapshot: dict) -> tuple[str, str, dict]:
    """Prepare a versioned checkpoint and reserve terminal storage before any insert."""
    from tldw_Server_API.app.core.DB_Management.prompt_studio_db.ablation_scores import ablation_report
    from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import MAX_SNAPSHOT_BYTES

    preview = snapshot["preview"]
    if preview["ready"] is not True:
        raise AdmissionConflict("preview_not_ready")
    stored_preview = {k: v for k, v in preview.items() if k != "examples"}
    frozen = compact_json({**snapshot, "preview": stored_preview})
    if len(frozen.encode("utf-8")) > MAX_SNAPSHOT_BYTES:
        raise AdmissionConflict("experiment_too_large")

    variant_ids = {
        "original": preview["initial_prompt_id"],
        "rewrite": preview["rewrite_prompt_id"],
        "original_examples": None,
        "rewrite_examples": None,
    }
    report = ablation_report(snapshot, {}, variant_ids, reason="pending")
    checkpoint = compact_json(
        {
            "version": 1,
            "preview_digest": preview["digest"],
            "attempt": -1,
            "lease": None,
            "variant_ids": variant_ids,
            "provider_succeeded": False,
            "sides": {str(i): {role: {"outcome": "not_run"} for role in variant_ids} for i in preview["held_out_ids"]},
        }
    )
    # A terminal report cell adds a signed 64-bit ID and a finite score or bounded
    # reason. The checkpoint also carries three usage numbers and a currency code.
    # Leave 4 KiB per document for lease, child IDs, counts, means and contrasts.
    cells = len(report["rows"]) * len(variant_ids)
    if (
        len(checkpoint.encode("utf-8")) + 512 * cells + 4096 > _MAX_STATE_BYTES
        or len(compact_json({"held_out": report}).encode("utf-8")) + 64 * cells + 4096 > _MAX_STATE_BYTES
    ):
        raise AdmissionConflict("experiment_too_large")
    return frozen, checkpoint, report


def public_row(row: dict) -> dict:
    """Remove private receipts, candidate contents, and frozen execution inputs."""
    return {k: v for k, v in row.items() if k not in PRIVATE_FIELDS}


def read_snapshot(db: Any, optimization_id: int, optimization_uuid: str, raw: str) -> dict:
    """Read the immutable inputs for this exact optimization, including legacy inline jobs."""
    if raw == _SQLITE_SNAPSHOT_REF and db.backend_type == BackendType.SQLITE:
        row = db._execute(
            "SELECT frozen FROM prompt_studio_ablation_snapshots WHERE optimization_id=? AND optimization_uuid=?",
            (optimization_id, str(optimization_uuid)),
        ).fetchone()
        if not row:
            raise ValueError("Missing private ablation snapshot")
        raw = row[0]
    return restore_snapshot(raw)


class BootstrapRepository:
    """Own atomic admission, dispatch acknowledgement and lease-fenced worker writes."""

    def __init__(self, db: Any):
        self.db = db
        self.postgres = db.backend_type == BackendType.POSTGRESQL

    @contextmanager
    def selection(
        self,
        project_id: int,
        prompt_id: int,
        case_ids: list[int],
        *,
        rewrite_prompt_id: int | None = None,
        child_ids: tuple[int, ...] = (),
    ) -> Iterator[None]:
        """Keep all sources stable across render, digest comparison and receipt insert."""
        with self.db._write_lock, self.db.transaction() as conn:
            if self.postgres:
                # Project lock serializes scoped receipts. Shared source locks prevent edits until commit.
                conn.execute("SELECT id FROM prompt_studio_projects WHERE id = ? FOR UPDATE", (project_id,)).fetchone()
                prompts = {prompt_id, *child_ids}
                if rewrite_prompt_id is not None:
                    prompts.add(rewrite_prompt_id)
                signatures = set()
                for source_id in sorted(prompts):
                    row = conn.execute(
                        "SELECT signature_id FROM prompt_studio_prompts WHERE project_id = ? AND id = ? FOR SHARE",
                        (project_id, source_id),
                    ).fetchone()
                    if row and row[0] is not None:
                        signatures.add(row[0])
                for signature_id in sorted(signatures):
                    conn.execute(
                        "SELECT id FROM prompt_studio_signatures WHERE project_id = ? AND id = ? FOR SHARE",
                        (project_id, signature_id),
                    ).fetchone()
                placeholders = ", ".join("?" for _ in case_ids)
                conn.execute(
                    f"SELECT id FROM prompt_studio_test_cases WHERE project_id = ? "  # nosec B608 - placeholders only
                    f"AND id IN ({placeholders}) ORDER BY id FOR SHARE",
                    (project_id, *case_ids),
                ).fetchall()
            yield

    def owns_cases(self, project_id: int, ids: list[int]) -> bool:
        """Reauthorize receipt replay without reading private case text."""
        placeholders = ", ".join("?" for _ in ids)
        count: int = self.db._execute(
            "SELECT COUNT(*) FROM prompt_studio_test_cases WHERE project_id = ? AND deleted = FALSE "
            f"AND id IN ({placeholders})",  # nosec B608 - bound IDs only
            (project_id, *ids),
        ).fetchone()[0]
        return count == len(ids)

    def bounded_cases(self, ids: list[int]) -> list[dict]:
        """Bound memory before collecting an entire selection of large case documents."""
        from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import MAX_SNAPSHOT_BYTES

        cases = []
        remaining = MAX_SNAPSHOT_BYTES
        for offset in range(0, len(ids), 16):
            batch = self.db.get_test_cases_by_ids(ids[offset : offset + 16])
            for case in batch:
                remaining -= len(json.dumps(case, default=str, ensure_ascii=False).encode())
                if remaining < 0:
                    raise AdmissionConflict("experiment_too_large")
            cases.extend(batch)
        return cases

    def receipt(self, project_id: int, actor: str, key: str | None, digest: str) -> tuple[dict, str | None] | None:
        """Look up an authorized, accepted submission before rebuilding its preview."""
        if key is None:
            return None
        row = self.db._execute(
            "SELECT id, launch_digest, dispatch_job_id FROM prompt_studio_optimizations "
            "WHERE project_id = ? AND launch_actor = ? AND launch_key = ? AND deleted = FALSE",
            (project_id, actor, key),
        ).fetchone()
        if not row:
            return None
        if row[1] != digest:
            raise AdmissionConflict("idempotency_conflict")
        return self.db.get_optimization(row[0]), row[2]

    def admit_optimization(
        self,
        *,
        actor: str,
        key: str,
        digest: str,
        fields: dict[str, Any],
        case_ids: list[int],
        create: Callable[[], dict],
        check_legacy: bool,
    ) -> tuple[dict, str | None, bool, bool]:
        """Reserve a launch and return its row, dispatch ID, replay and legacy flags."""
        project_id = fields["project_id"]
        with self.selection(project_id, fields["initial_prompt_id"], case_ids):
            existing = self.receipt(project_id, actor, key, digest)
            if existing and existing[1]:
                return *existing, True, False

            # Previous versions wrote an actor-scoped mapping before enqueue,
            # without a dispatch receipt. Do not create a second optimization
            # or lose the original job if adoption itself is interrupted.
            legacy = None
            if check_legacy:
                row = self.db._execute(
                    "SELECT entity_id FROM prompt_studio_idempotency "
                    "WHERE entity_type = 'optimization' AND idempotency_key = ? AND user_id = ?",
                    (key, actor),
                ).fetchone()
                if row:
                    legacy = self.db.get_optimization(row[0])
                    if legacy and legacy["project_id"] != project_id:
                        legacy = None
            if existing:
                return *existing, True, bool(legacy and legacy["id"] == existing[0]["id"])
            if legacy and (
                any(legacy.get(field) != value for field, value in fields.items())
                or legacy.get("test_case_ids") != case_ids
            ):
                raise AdmissionConflict("idempotency_conflict")
            record = legacy or create()
            self.db._execute(
                "UPDATE prompt_studio_optimizations SET launch_actor = ?, launch_key = ?, launch_digest = ? "
                "WHERE id = ?",
                (actor, key, digest, record["id"]),
            )
            return record, None, bool(legacy), bool(legacy)

    def admit(
        self, *, snapshot: dict, actor: str, key: str | None, digest: str, create_fields: dict, case_ids: list[int]
    ) -> dict:
        """Insert receipt, frozen sources, initial side allocation and dispatch intent together."""
        from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import held_out_report

        preview = snapshot["preview"]
        protocol = snapshot.get("protocol")
        if protocol != preview.get("protocol"):
            raise AdmissionConflict("unsupported_protocol")
        if protocol == "studio_ablation_v1":
            frozen, checkpoint, report = _ablation_admission(snapshot)
        elif protocol == "bootstrap_holdout_v1":
            reason = "pending" if preview["ready"] else "insufficient_groups"
            report = held_out_report(snapshot, {}, reason=reason)
            sides = {str(p["case_id"]): {k: p[k] for k in ("baseline", "candidate")} for p in report["pairs"]}
            frozen = json.dumps(snapshot, allow_nan=False)
            checkpoint = json.dumps(
                {"attempt": -1, "lease": None, "candidate_id": None, "demonstrations": [], "sides": sides}
            )
        else:
            raise AdmissionConflict("unsupported_protocol")
        record = self.db.create_optimization(**create_fields)
        if protocol == "studio_ablation_v1" and not self.postgres:
            self.db._execute(
                "INSERT INTO prompt_studio_ablation_snapshots (optimization_id, optimization_uuid, frozen) VALUES (?, ?, ?)",
                (record["id"], str(record["uuid"]), frozen),
            )
            frozen = _SQLITE_SNAPSHOT_REF
        self.db._execute(
            "UPDATE prompt_studio_optimizations SET holdout_snapshot = ?, holdout_checkpoint = ?, "
            "launch_actor = ?, launch_key = ?, launch_digest = ? WHERE id = ?",
            (frozen, checkpoint, actor, key, digest, record["id"]),
        )
        updates = {"test_case_ids": case_ids, "final_metrics": {"held_out": report}}
        if not preview["ready"]:
            updates.update(status="completed", optimized_prompt_id=snapshot["prompt"]["id"])
        updated: dict = self.db.update_optimization(record["id"], updates, set_completed_at=not preview["ready"])
        return updated

    def acknowledge(self, optimization_id: int, job_id: str) -> None:
        """A distinct Jobs ID cannot overwrite the accepted dispatch receipt."""
        with self.db._write_lock, self.db.transaction() as conn:
            row = conn.execute(
                "UPDATE prompt_studio_optimizations SET dispatch_job_id = ? WHERE id = ? AND "
                "(dispatch_job_id IS NULL OR dispatch_job_id = ?) RETURNING id",
                (job_id, optimization_id, job_id),
            ).fetchone()
            if not row:
                raise ConflictError("Dispatch receipt changed")

    def run_evidence(self, project_id: int, run_ids: set[int], *, lock: bool = False) -> dict[int, dict]:
        """Verify run ownership and grades in one bounded query without stored answer text."""
        if not run_ids:
            return {}
        placeholders = ", ".join("?" for _ in run_ids)
        sql = (
            "SELECT id, project_id, prompt_id, test_case_id, model_params, scores "  # nosec B608 - placeholders only
            "FROM prompt_studio_test_runs WHERE project_id = ? "
            f"AND id IN ({placeholders}) ORDER BY id"
        )
        if lock and self.postgres:
            sql += " FOR SHARE"
        cursor = self.db._execute(sql, (project_id, *sorted(run_ids)))
        rows = [self.db._row_to_dict(cursor, row) for row in cursor.fetchall()]
        if len(rows) != len(run_ids):
            raise ValueError("Missing ablation run evidence")
        return {row["id"]: row for row in rows}

    def active(self, optimization_id: int, attempt: int, lease: str) -> bool:
        """Check the active claim without fetching the frozen execution inputs."""
        claim = (
            "holdout_checkpoint::jsonb ->> 'attempt' = ? AND holdout_checkpoint::jsonb ->> 'lease' = ?"
            if self.postgres
            else "CAST(json_extract(holdout_checkpoint, '$.attempt') AS TEXT) = ? AND json_extract(holdout_checkpoint, '$.lease') = ?"
        )
        return (
            self.db._execute(
                "SELECT id FROM prompt_studio_optimizations WHERE id = ? AND status = 'running' AND deleted = FALSE AND "
                + claim,  # nosec B608 - fixed backend expressions
                (optimization_id, str(attempt), lease),
            ).fetchone()
            is not None
        )

    def optimization_by_uuid(self, project_id: int, uuid: str) -> int | None:
        """Resolve a protected run binding only within the authorized project."""
        row = self.db._execute(
            "SELECT id FROM prompt_studio_optimizations WHERE project_id = ? AND uuid = ? AND deleted = FALSE",
            (project_id, uuid),
        ).fetchone()
        return row[0] if row else None

    def state(self, optimization_id: int, *, lock: bool = False, mutable_only: bool = False) -> dict | None:
        """Avoid reading the potentially large frozen snapshot on each ablation write."""
        sql = "SELECT holdout_checkpoint, status, uuid, project_id"
        if not mutable_only:
            sql += ", holdout_snapshot"
        sql += " FROM prompt_studio_optimizations WHERE id = ? AND deleted = FALSE"
        if lock and self.postgres:
            sql += " FOR UPDATE"
        row = self.db._execute(sql, (optimization_id,)).fetchone()
        if not row or not row[0]:
            return None
        state = json.loads(row[0])
        if not mutable_only:
            state["snapshot"] = read_snapshot(self.db, optimization_id, row[2], row[4])
        if state.get("version") == 1:
            state.update(optimization_uuid=str(row[2]), project_id=row[3])
        return {**state, "status": row[1]}

    def _save(self, optimization_id: int, state: dict) -> None:
        from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import held_out_report

        if state.get("version") == 1:
            fields = ("version", "preview_digest", "attempt", "lease", "variant_ids", "provider_succeeded", "sides")
            encoded = compact_json({k: state[k] for k in fields})
            if len(encoded.encode()) > _MAX_STATE_BYTES or len((state["lease"] or "").encode()) > 256:
                raise AdmissionConflict("experiment_too_large")
            self.db._execute(
                "UPDATE prompt_studio_optimizations SET holdout_checkpoint = ? WHERE id = ?", (encoded, optimization_id)
            )
            return
        checkpoint = {k: state[k] for k in ("attempt", "lease", "candidate_id", "demonstrations", "sides")}
        checkpoint["training_exhausted"] = state.get("training_exhausted", False)
        report = held_out_report(
            state["snapshot"], state["sides"], candidate_id=state["candidate_id"], reason="running"
        )
        self.db._execute(
            "UPDATE prompt_studio_optimizations SET holdout_checkpoint = ?, final_metrics = ? WHERE id = ?",
            (json.dumps(checkpoint), json.dumps({"held_out": report}), optimization_id),
        )

    def claim(
        self, optimization_id: int, *, attempt: int, lease: str, validate_lease: Callable[[], bool] | None = None
    ) -> bool:
        """Fence stale claims and coordinate lease replacement under the Studio row lock."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self.state(optimization_id, lock=True)
            if not state or state["status"] not in ("pending", "running") or not lease or attempt < state["attempt"]:
                return False
            if validate_lease is not None and not validate_lease():
                return False
            if attempt == state["attempt"] and state["lease"] != lease and validate_lease is None:
                return False
            state.update(attempt=attempt, lease=lease)
            self._save(optimization_id, state)
            return True

    @contextmanager
    def worker_transition(self, optimization_id: int, validate_lease: Callable[[], bool]) -> Iterator[None]:
        """Serialize worker status writes with new claims and verify the live lease inside the lock."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            if not self.state(optimization_id, lock=True) or not validate_lease():
                raise ConflictError("Bootstrap lease lost")
            yield

    def _owned(
        self, optimization_id: int, attempt: int, lease: str, validate_lease: Callable[[], bool] | None = None
    ) -> dict | None:
        state = self.state(optimization_id, lock=True, mutable_only=True)
        if state and state.get("version") != 1:
            state = self.state(optimization_id)
        if (
            state
            and state["status"] in ("pending", "running")
            and state["attempt"] == attempt
            and state["lease"] == lease
            and (validate_lease is None or validate_lease())
        ):
            return state
        return None

    def ablation_children(
        self,
        optimization_id: int,
        *,
        attempt: int,
        lease: str,
        validate_lease: Callable[[], bool],
        create: Callable[[str], dict],
    ) -> dict:
        """Allocate both historical children and their durable identities atomically."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self._owned(optimization_id, attempt, lease, validate_lease)
            if not state or state.get("version") != 1:
                raise ConflictError("Ablation lease lost")
            ids: dict = state["variant_ids"]
            if ids["original_examples"] is None and ids["rewrite_examples"] is None:
                for role in ("original_examples", "rewrite_examples"):
                    ids[role] = create(role)["id"]
                if not validate_lease():
                    raise ConflictError("Ablation lease lost")
                self._save(optimization_id, state)
            if None in ids.values() or len(set(ids.values())) != 4:
                raise ValueError("Invalid experimental prompt identities")
            return ids

    def provider_succeeded(
        self, optimization_id: int, *, attempt: int, lease: str, validate_lease: Callable[[], bool]
    ) -> None:
        """Persist the inference fact before grading under the active claim."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self._owned(optimization_id, attempt, lease, validate_lease)
            if not state or state.get("version") != 1:
                raise ConflictError("Ablation lease lost")
            if not state["provider_succeeded"]:
                state["provider_succeeded"] = True
                self._save(optimization_id, state)

    def candidate(
        self,
        optimization_id: int,
        *,
        attempt: int,
        lease: str,
        demonstrations: list,
        create: Callable[[], dict],
        validate_lease: Callable[[], bool] | None = None,
    ) -> int:
        """Create one family-aware candidate inside the same transaction as its receipt."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self._owned(optimization_id, attempt, lease, validate_lease)
            if state is None:
                raise ConflictError("Bootstrap lease lost")
            if state["candidate_id"] is None:
                state.update(candidate_id=create()["id"], demonstrations=demonstrations)
                self._save(optimization_id, state)
            return int(state["candidate_id"])

    def finish_without_candidate(
        self, optimization_id: int, *, attempt: int, lease: str, validate_lease: Callable[[], bool]
    ) -> None:
        """Checkpoint completed training even when it produced no eligible demonstration."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self._owned(optimization_id, attempt, lease)
            if state is None or state["candidate_id"] is not None or not validate_lease():
                raise ConflictError("Bootstrap training lease lost")
            state["training_exhausted"] = True
            self._save(optimization_id, state)

    def checkpoint(
        self,
        optimization_id: int,
        *,
        attempt: int,
        lease: str,
        case_id: int,
        side: str,
        outcome: dict,
        validate_lease: Callable[[], bool] | None = None,
    ) -> bool:
        """Record one attempted side exactly once and update the authorized partial report."""
        with lease_guard(validate_lease), self.db._write_lock, self.db.transaction():
            state = self._owned(optimization_id, attempt, lease, validate_lease)
            if state is None:
                return False
            pair = state["sides"].get(str(case_id))
            if not pair:
                raise ValueError("Unknown held-out case")
            if side not in pair or outcome.get("outcome") not in ("failed", "graded"):
                raise ValueError("Invalid held-out side checkpoint")
            if pair[side]["outcome"] != "not_run":
                return bool(pair[side] == outcome)
            if state.get("version") == 1:
                from tldw_Server_API.app.core.DB_Management.prompt_studio_db.ablation_evidence import verify_cell

                seen = {
                    cell["run_id"] for row in state["sides"].values() for cell in row.values() if cell.get("run_id")
                }
                verify_cell(self.db, state, case_id, side, outcome, seen)
            pair[side] = outcome
            self._save(optimization_id, state)
            return True
