"""Package-owned claims notification helpers."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from typing import Any, Literal

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS

# How long an attempt that never saved its outcome keeps others from sending.
CLAIMS_DELIVERY_RESERVATION_SECONDS = 900


def insert_claim_notification(
    self,
    *,
    user_id: str,
    kind: str,
    payload_json: str,
    target_user_id: str | None = None,
    target_review_group: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
) -> dict[str, Any]:
    now = self._get_current_utc_timestamp_str()
    insert_sql = (
        "INSERT INTO claims_notifications "
        "(user_id, kind, target_user_id, target_review_group, resource_type, resource_id, "
        "payload_json, created_at, delivered_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    if self.backend_type == BackendType.POSTGRESQL:
        insert_sql += " RETURNING id"
    cursor = self.execute_query(
        insert_sql,
        (
            str(user_id),
            str(kind),
            str(target_user_id) if target_user_id is not None else None,
            str(target_review_group) if target_review_group is not None else None,
            str(resource_type) if resource_type is not None else None,
            str(resource_id) if resource_id is not None else None,
            str(payload_json),
            str(now),
            None,
        ),
        commit=True,
    )
    if self.backend_type == BackendType.POSTGRESQL:
        row = cursor.fetchone()
        notif_id = int(row["id"]) if row else None
    else:
        notif_id = cursor.lastrowid
    return get_claim_notification(self, int(notif_id)) if notif_id else {}


def insert_claim_assignment_notifications(
    self, *, user_id: str, assignments: list[tuple[str | None, str | None, str, str]]
) -> list[int]:
    """Insert resolved assignments atomically, returning IDs in the input order."""
    ids: list[int] = []
    created_at = self._get_current_utc_timestamp_str()
    with self.transaction():
        for start in range(0, len(assignments), 100):
            batch = assignments[start:start + 100]
            # Six bound values per row stay below the legacy SQLite parameter limit.
            values = ", ".join(["(?, 'review_assignment', ?, ?, 'claim', ?, ?, ?)"] * len(batch))
            params = [(user_id, *assignment, created_at) for assignment in batch]
            rows = self.execute_query(
                f"INSERT INTO claims_notifications "  # nosec B608 - only placeholder groups vary
                "(user_id, kind, target_user_id, target_review_group, resource_type, "
                f"resource_id, payload_json, created_at) VALUES {values} RETURNING id, payload_json",
                tuple(value for row in params for value in row),
            ).fetchall()
            # RETURNING order is unspecified. Each payload includes the claim and both targets.
            by_payload: dict[str, deque[int]] = defaultdict(deque)
            for row in sorted(rows, key=lambda r: r["id"]):
                by_payload[row["payload_json"]].append(int(row["id"]))
            ids.extend(by_payload[payload].popleft() for _, _, _, payload in batch)
    return ids


def update_claims_delivery_receipts(
    self, *, source: Literal["review", "alert"], user_id: str, ids: list[int],
    destination: str, token: str, accepted: bool | None,
) -> tuple[set[int], set[int]]:
    """Reserve pending rows or acknowledge a reservation; return reserved and delivered IDs."""
    table = {"review": "claims_notifications", "alert": "claims_monitoring_events"}[source]
    lock = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
    reserved: set[int] = set()
    delivered: set[int] = set()
    ordered_ids = sorted(set(ids))
    with self.transaction():
        now = time.time()
        for start in range(0, len(ordered_ids), 500):
            batch = ordered_ids[start:start + 500]
            placeholders = ",".join("?" * len(batch))
            rows = self.execute_query(
                f"SELECT id, delivered_at, delivery_receipts FROM {table} "  # nosec B608 - allowlisted table, bound ids
                f"WHERE user_id = ? AND id IN ({placeholders}) ORDER BY id{lock}", (user_id, *batch),
            ).fetchall()
            updates = []
            for row in rows:
                row_id = int(row["id"])
                receipts = json.loads(row["delivery_receipts"])
                previous = receipts.get(destination)
                if row["delivered_at"] or previous is True:
                    delivered.add(row_id)
                    continue
                if accepted is None:
                    if previous and previous[1] > now:
                        continue
                    receipts[destination] = [token, now + CLAIMS_DELIVERY_RESERVATION_SECONDS]
                    reserved.add(row_id)
                elif previous and previous[0] == token:
                    if accepted:
                        receipts[destination] = True
                        delivered.add(row_id)
                    else:
                        del receipts[destination]
                else:
                    continue
                updates.append((json.dumps(receipts), row_id, user_id))
            if updates:
                self.execute_many(
                    f"UPDATE {table} SET delivery_receipts = ? WHERE id = ? AND user_id = ?",  # nosec B608 - allowlisted table
                    updates,
                )
    return reserved, delivered


def get_claim_notification(self, notification_id: int) -> dict[str, Any]:
    row = self.execute_query(
        "SELECT id, user_id, kind, target_user_id, target_review_group, resource_type, "
        "resource_id, payload_json, created_at, delivered_at "
        "FROM claims_notifications WHERE id = ?",
        (int(notification_id),),
    ).fetchone()
    return dict(row) if row else {}


def get_latest_claim_notification(
    self,
    *,
    user_id: str,
    kind: str,
    resource_type: str | None = None,
    resource_id: str | None = None,
) -> dict[str, Any] | None:
    conditions = ["user_id = ?", "kind = ?"]
    params: list[Any] = [str(user_id), str(kind)]
    if resource_type is not None:
        conditions.append("resource_type = ?")
        params.append(str(resource_type))
    if resource_id is not None:
        conditions.append("resource_id = ?")
        params.append(str(resource_id))
    sql = (
        "SELECT id, user_id, kind, target_user_id, target_review_group, resource_type, "  # nosec B608
        "resource_id, payload_json, created_at, delivered_at "
        "FROM claims_notifications "
        f"WHERE {' AND '.join(conditions)} "
        "ORDER BY created_at DESC LIMIT 1"
    )
    row = self.execute_query(sql, tuple(params)).fetchone()
    return dict(row) if row else None


def list_claim_notifications(
    self,
    *,
    user_id: str,
    kind: str | None = None,
    target_user_id: str | None = None,
    target_review_group: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    delivered: bool | None = None,
    visible_to: tuple[str | None, set[str]] | None = None,
    limit: int = 100,
    offset: int = 0,
    digest_page: bool = False,
) -> list[dict[str, Any]]:
    """Page visible workspace notifications. Digests reserve one row beyond their page."""
    try:
        limit = int(limit)
        offset = int(offset)
    except (TypeError, ValueError):
        limit, offset = 100, 0
    max_size = 2000 if digest_page else 1000
    limit = max(1, min(max_size, limit)) + int(digest_page)
    offset = max(0, offset)
    conditions = ["user_id = ?"]
    params: list[Any] = [str(user_id)]
    if visible_to is not None:
        recipient, groups = visible_to
        recipient_conditions = ["target_user_id = ?"]
        params.append(recipient)
        if groups:
            placeholders = ",".join("?" for _ in groups)
            recipient_conditions.append(f"target_review_group IN ({placeholders})")
            params.extend(groups)
        conditions.append("(" + " OR ".join(recipient_conditions) + ")")
    if kind:
        conditions.append("kind = ?")
        params.append(str(kind))
    if target_user_id:
        conditions.append("target_user_id = ?")
        params.append(str(target_user_id))
    if target_review_group:
        conditions.append("target_review_group = ?")
        params.append(str(target_review_group))
    if resource_type:
        conditions.append("resource_type = ?")
        params.append(str(resource_type))
    if resource_id:
        conditions.append("resource_id = ?")
        params.append(str(resource_id))
    if delivered is True:
        conditions.append("delivered_at IS NOT NULL")
    elif delivered is False:
        conditions.append("delivered_at IS NULL")
    sql = (
        "SELECT id, user_id, kind, target_user_id, target_review_group, resource_type, "  # nosec B608
        "resource_id, payload_json, created_at, delivered_at "
        "FROM claims_notifications "
        f"WHERE {' AND '.join(conditions)} "
        "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
    )
    params.extend([limit, offset])
    rows = self.execute_query(sql, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def get_claim_notifications_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
    if not ids:
        return []
    placeholders = ",".join("?" * len(ids))
    sql = (
        "SELECT id, user_id, kind, target_user_id, target_review_group, resource_type, "  # nosec B608
        "resource_id, payload_json, created_at, delivered_at "
        f"FROM claims_notifications WHERE id IN ({placeholders})"
    )
    rows = self.execute_query(sql, tuple(int(i) for i in ids)).fetchall()
    return [dict(row) for row in rows]


def mark_claim_notifications_delivered(self, ids: list[int]) -> int:
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    now = self._get_current_utc_timestamp_str()
    sql = (
        f"UPDATE claims_notifications SET delivered_at = ? "  # nosec B608
        f"WHERE delivered_at IS NULL AND id IN ({placeholders})"
    )
    params: list[Any] = [str(now)]
    params.extend(int(i) for i in ids)
    cursor = self.execute_query(sql, tuple(params), commit=True)
    try:
        return int(getattr(cursor, "rowcount", 0) or 0)
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        return 0
