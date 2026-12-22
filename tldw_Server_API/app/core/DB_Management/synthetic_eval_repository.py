"""Persistence of synthetic evaluation drafts, reviews and promotion snapshots."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.synthetic_eval_schemas import (
    SyntheticEvalDraftSampleCreate,
    SyntheticEvalProvenance,
    SyntheticEvalReviewActionType,
    SyntheticEvalReviewState,
)


class SyntheticDraftIdConflict(ValueError):
    """One or more requested draft identities are already in use."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(sep=" ")


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _decode(row: Any, *fields: str) -> dict[str, Any]:
    record = dict(row)
    for field in fields:
        value = record.pop(f"{field}_json", None)
        record[field] = json.loads(value) if isinstance(value, str) and value else value or {}
    return record


def _draft(row: Any) -> dict[str, Any]:
    record = _decode(row, "sample_payload", "sample_metadata")
    record.pop("review_summary_json", None)
    return record


class SyntheticEvalRepository:
    """An owner-bound repository for workflows, or an unbound repository for maintenance."""

    def __init__(self, db: EvaluationsDatabase, *, owner_id: str | None = None) -> None:
        self._db = db
        self._owner_id = owner_id

    def for_owner(self, owner_id: str) -> SyntheticEvalRepository:
        """Bind an injected repository to the authenticated workflow owner."""
        if self._owner_id == owner_id:
            return self
        if self._owner_id is not None:
            raise ValueError("synthetic evaluation owner mismatch")
        scoped = copy(self)
        scoped._owner_id = owner_id
        return scoped

    def _owner(self, created_by: str | None) -> str | None:
        if self._owner_id is not None:
            if created_by is not None and created_by != self._owner_id:
                raise ValueError("synthetic evaluation owner mismatch")
            return self._owner_id
        return created_by.strip() if created_by is not None else None

    @contextmanager
    def write_transaction(self) -> Iterator[Any]:
        """Serialize SQLite writers before selection and release PostgreSQL row locks on exit."""
        with self._db.get_connection() as conn:
            try:
                cursor = conn.cursor()
                if self._db.backend_type == BackendType.SQLITE:
                    cursor.execute("BEGIN IMMEDIATE")
                yield cursor
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def _select_drafts(
        self,
        cursor: Any,
        sample_ids: Sequence[str],
        created_by: str | None,
        *,
        lock: bool = False,
    ) -> dict[str, dict[str, Any]]:
        # Both relations unpack a single parameter regardless of request size.
        pg = self._db.backend_type == BackendType.POSTGRESQL
        selection = "SELECT jsonb_array_elements_text(CAST(? AS JSONB))" if pg else "SELECT value FROM json_each(?)"
        query = "SELECT * FROM synthetic_eval_draft_samples WHERE sample_id IN (" + selection + ")"  # nosec B608
        params = [_dump(list(sample_ids))]
        owner = self._owner(created_by)
        if owner is not None:
            if not owner:
                return {}
            query += " AND created_by = ?"
            params.append(owner)
        if lock and pg:
            query += " ORDER BY sample_id FOR UPDATE"
        cursor.execute(query, params)
        return {row["sample_id"]: _draft(row) for row in cursor.fetchall()}

    def create_draft_samples(self, drafts: Sequence[SyntheticEvalDraftSampleCreate]) -> list[dict[str, Any]]:
        """Insert and acknowledge every draft in one transaction, preserving input order."""
        if not drafts:
            return []
        if self._owner_id == "":
            raise ValueError("user_id is required for synthetic draft generation")
        sample_ids = [draft.sample_id for draft in drafts]
        if len(set(sample_ids)) != len(sample_ids):
            raise SyntheticDraftIdConflict("duplicate draft ID")
        now = _now()
        rows = [
            (
                draft.sample_id,
                draft.recipe_kind,
                draft.provenance.value,
                draft.review_state.value,
                _dump(draft.sample_payload),
                _dump(draft.sample_metadata),
                draft.source_kind,
                self._owner(draft.created_by),
                now,
                now,
            )
            for draft in drafts
        ]
        with self.write_transaction() as cursor:
            # A consistent insertion order also orders simultaneous claims on explicit IDs.
            cursor.executemany(
                """
                INSERT INTO synthetic_eval_draft_samples
                    (sample_id, recipe_kind, provenance, review_state, sample_payload_json,
                     sample_metadata_json, source_kind, created_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sample_id) DO NOTHING
            """,
                sorted(rows, key=lambda row: row[0]),
            )
            if cursor.rowcount != len(rows):
                raise SyntheticDraftIdConflict("duplicate draft ID")
            stored = self._select_drafts(cursor, sample_ids, None)
            return [stored[sample_id] for sample_id in sample_ids]

    def create_draft_sample(
        self,
        *,
        sample_id: str,
        recipe_kind: str,
        sample_payload: dict[str, Any],
        provenance: str | SyntheticEvalProvenance,
        review_state: str | SyntheticEvalReviewState = SyntheticEvalReviewState.DRAFT,
        sample_metadata: dict[str, Any] | None = None,
        source_kind: str | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Insert a single draft without changing an existing draft's identity or history."""
        draft = SyntheticEvalDraftSampleCreate(
            sample_id=sample_id,
            recipe_kind=recipe_kind,
            sample_payload=sample_payload,
            provenance=SyntheticEvalProvenance(provenance),
            review_state=SyntheticEvalReviewState(review_state),
            sample_metadata=sample_metadata or {},
            source_kind=source_kind,
            created_by=created_by,
        )
        return self.create_draft_samples([draft])[0]

    def get_draft_sample(self, sample_id: str, *, created_by: str | None = None) -> dict[str, Any] | None:
        """Fetch a draft if it belongs to the requested scope."""
        with self._db.get_connection() as conn:
            return self._select_drafts(conn.cursor(), [sample_id], created_by).get(sample_id)

    def require_draft_sample(self, sample_id: str, *, created_by: str | None = None) -> dict[str, Any]:
        """Fetch a visible draft or report it missing."""
        sample = self.get_draft_sample(sample_id, created_by=created_by)
        if sample is None:
            raise ValueError("sample does not exist")
        return sample

    def get_draft_samples(self, sample_ids: list[str], *, created_by: str | None = None) -> list[dict[str, Any]]:
        """Read a complete selection in caller order."""
        with self._db.get_connection() as conn:
            rows = self._select_drafts(conn.cursor(), sample_ids, created_by)
        return self._ordered_samples(sample_ids, rows)

    @staticmethod
    def _ordered_samples(sample_ids: Sequence[str], rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        try:
            return [rows[sample_id] for sample_id in sample_ids]
        except KeyError:
            raise ValueError("sample does not exist") from None

    def approved_samples(
        self, cursor: Any, sample_ids: Sequence[str], *, created_by: str | None
    ) -> list[dict[str, Any]]:
        """Lock the selected rows in stable order before checking their current state."""
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplicate sample ID in promotion")
        samples = self._ordered_samples(sample_ids, self._select_drafts(cursor, sample_ids, created_by, lock=True))
        if any(sample["review_state"] != SyntheticEvalReviewState.APPROVED.value for sample in samples):
            raise ValueError("sample must be approved before promotion")
        return samples

    def _filters(
        self,
        recipe_kind: str | None,
        review_state: str | SyntheticEvalReviewState | None,
        source_kind: str | None,
        generation_batch_id: str | None,
        created_by: str | None,
    ) -> tuple[str, list[str]]:
        """Build predicates shared by queue data and count, binding every caller value."""
        clauses, params = ["1=1"], []
        for column, value in (
            ("recipe_kind", recipe_kind),
            ("review_state", review_state),
            ("source_kind", source_kind),
        ):
            if value:
                clauses.append(column + " = ?")
                params.append(value.value if isinstance(value, SyntheticEvalReviewState) else value)
        if generation_batch_id:
            clauses.append(
                "sample_metadata_json ->> 'generation_batch_id' = ?"
                if self._db.backend_type == BackendType.POSTGRESQL
                else "CASE WHEN json_valid(sample_metadata_json) "
                "THEN json_extract(sample_metadata_json, '$.generation_batch_id') END = ?"
            )
            params.append(generation_batch_id)
        owner = self._owner(created_by)
        if owner is not None:
            if owner:
                clauses.append("created_by = ?")
                params.append(owner)
            else:
                clauses.append("1=0")
        return " AND ".join(clauses), params

    def list_draft_samples(
        self,
        *,
        recipe_kind: str | None = None,
        review_state: str | SyntheticEvalReviewState | None = None,
        source_kind: str | None = None,
        generation_batch_id: str | None = None,
        created_by: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List one owner-filtered page in descending creation order."""
        where, params = self._filters(recipe_kind, review_state, source_kind, generation_batch_id, created_by)
        query = "SELECT * FROM synthetic_eval_draft_samples WHERE " + where  # nosec B608
        query += " ORDER BY created_at DESC, sample_id DESC LIMIT ? OFFSET ?"
        with self._db.get_connection() as conn:
            return [
                _draft(row)
                for row in conn.execute(query, [*params, max(1, int(limit)), max(0, int(offset))]).fetchall()
            ]

    def count_draft_samples(
        self,
        *,
        recipe_kind: str | None = None,
        review_state: str | SyntheticEvalReviewState | None = None,
        source_kind: str | None = None,
        generation_batch_id: str | None = None,
        created_by: str | None = None,
    ) -> int:
        """Count the same selection predicates as the review queue."""
        where, params = self._filters(recipe_kind, review_state, source_kind, generation_batch_id, created_by)
        query = "SELECT COUNT(*) AS total FROM synthetic_eval_draft_samples WHERE " + where  # nosec B608
        with self._db.get_connection() as conn:
            return int(conn.execute(query, params).fetchone()["total"])

    def record_review_action(
        self,
        *,
        sample_id: str,
        action: str | SyntheticEvalReviewActionType,
        reviewer_id: str | None = None,
        notes: str | None = None,
        action_payload: dict[str, Any] | None = None,
        resulting_review_state: str | SyntheticEvalReviewState | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Update review history, state and edited provenance under the same sample lock."""
        action = SyntheticEvalReviewActionType(action)
        default_states = {
            SyntheticEvalReviewActionType.APPROVE: SyntheticEvalReviewState.APPROVED,
            SyntheticEvalReviewActionType.EDIT_AND_APPROVE: SyntheticEvalReviewState.APPROVED,
            SyntheticEvalReviewActionType.REJECT: SyntheticEvalReviewState.REJECTED,
            SyntheticEvalReviewActionType.REQUEST_CHANGES: SyntheticEvalReviewState.IN_REVIEW,
            SyntheticEvalReviewActionType.EDIT: SyntheticEvalReviewState.EDITED,
        }
        state = SyntheticEvalReviewState(
            default_states[action] if resulting_review_state is None else resulting_review_state
        ).value
        now, action_id = _now(), f"synth_action_{uuid.uuid4().hex[:12]}"
        with self.write_transaction() as cursor:
            sample = self._select_drafts(cursor, [sample_id], created_by, lock=True).get(sample_id)
            if sample is None:
                raise ValueError("sample does not exist")
            cursor.execute(
                """
                INSERT INTO synthetic_eval_review_actions
                    (action_id, sample_id, action, reviewer_id, notes, action_payload_json, resulting_review_state, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (action_id, sample_id, action.value, reviewer_id, notes, _dump(action_payload or {}), state, now),
            )
            provenance = sample["provenance"]
            if action in (
                SyntheticEvalReviewActionType.EDIT_AND_APPROVE,
                SyntheticEvalReviewActionType.APPROVE,
            ) and provenance.startswith("synthetic_"):
                cursor.execute(
                    """
                    SELECT 1 FROM synthetic_eval_review_actions
                    WHERE sample_id = ? AND action IN ('edit', 'edit_and_approve') LIMIT 1
                """,
                    (sample_id,),
                )
                if cursor.fetchone():
                    provenance = SyntheticEvalProvenance.SYNTHETIC_HUMAN_EDITED.value
            cursor.execute(
                "UPDATE synthetic_eval_draft_samples SET review_state = ?, provenance = ?, updated_at = ? WHERE sample_id = ?",
                (state, provenance, now, sample_id),
            )
            cursor.execute("SELECT * FROM synthetic_eval_review_actions WHERE action_id = ?", (action_id,))
            return _decode(cursor.fetchone(), "action_payload")

    def get_review_action(self, action_id: str) -> dict[str, Any] | None:
        """Fetch a review action through its owning draft."""
        with self._db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT a.* FROM synthetic_eval_review_actions a JOIN synthetic_eval_draft_samples d ON d.sample_id = a.sample_id
                WHERE a.action_id = ? AND (CAST(? AS TEXT) IS NULL OR (d.created_by = ? AND d.created_by <> ''))
            """,
                (action_id, self._owner_id, self._owner_id),
            ).fetchone()
        return _decode(row, "action_payload") if row else None

    def list_review_actions(self, sample_id: str) -> list[dict[str, Any]]:
        """Read the visible review history in chronological order."""
        with self._db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT a.* FROM synthetic_eval_review_actions a JOIN synthetic_eval_draft_samples d ON d.sample_id = a.sample_id
                WHERE a.sample_id = ? AND (CAST(? AS TEXT) IS NULL OR (d.created_by = ? AND d.created_by <> ''))
                ORDER BY a.created_at, a.action_id
            """,
                (sample_id, self._owner_id, self._owner_id),
            ).fetchall()
        return [_decode(row, "action_payload") for row in rows]

    @staticmethod
    def insert_promotions(
        cursor: Any,
        sample_ids: Sequence[str],
        *,
        dataset_id: str | None,
        dataset_snapshot_ref: str | None,
        promoted_by: str | None,
        promotion_reason: str | None,
        promotion_metadata: dict[str, Any] | None,
    ) -> list[str]:
        """Insert links in request order on the caller's approval transaction."""
        ids = [f"synth_promo_{uuid.uuid4().hex[:12]}" for _ in sample_ids]
        now, metadata = _now(), _dump(promotion_metadata or {})
        cursor.executemany(
            """
            INSERT INTO synthetic_eval_promotions
                (promotion_id, sample_id, dataset_id, dataset_snapshot_ref, promoted_by,
                 promotion_reason, promotion_metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                (
                    promotion_id,
                    sample_id,
                    dataset_id,
                    dataset_snapshot_ref,
                    promoted_by,
                    promotion_reason,
                    metadata,
                    now,
                )
                for promotion_id, sample_id in zip(ids, sample_ids, strict=True)
            ],
        )
        cursor.executemany(
            "UPDATE synthetic_eval_draft_samples SET updated_at = ? WHERE sample_id = ?",
            [(now, sample_id) for sample_id in sample_ids],
        )
        return ids

    def record_promotion(
        self,
        *,
        sample_id: str,
        dataset_id: str | None = None,
        dataset_snapshot_ref: str | None = None,
        promoted_by: str | None = None,
        promotion_reason: str | None = None,
        promotion_metadata: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Record a single promotion for internal callers that already have a dataset."""
        with self.write_transaction() as cursor:
            self.approved_samples(cursor, [sample_id], created_by=created_by)
            ids = self.insert_promotions(
                cursor,
                [sample_id],
                dataset_id=dataset_id,
                dataset_snapshot_ref=dataset_snapshot_ref,
                promoted_by=promoted_by,
                promotion_reason=promotion_reason,
                promotion_metadata=promotion_metadata,
            )
            cursor.execute("SELECT * FROM synthetic_eval_promotions WHERE promotion_id = ?", (ids[0],))
            return _decode(cursor.fetchone(), "promotion_metadata")

    def get_promotion(self, promotion_id: str) -> dict[str, Any] | None:
        """Fetch a promotion through its owning draft."""
        with self._db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT p.* FROM synthetic_eval_promotions p JOIN synthetic_eval_draft_samples d ON d.sample_id = p.sample_id
                WHERE p.promotion_id = ? AND (CAST(? AS TEXT) IS NULL OR (d.created_by = ? AND d.created_by <> ''))
            """,
                (promotion_id, self._owner_id, self._owner_id),
            ).fetchone()
        return _decode(row, "promotion_metadata") if row else None
