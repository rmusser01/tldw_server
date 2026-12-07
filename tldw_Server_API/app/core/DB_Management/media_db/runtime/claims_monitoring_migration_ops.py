"""Migrate legacy Claims monitoring settings without losing active alerts."""

from __future__ import annotations

import json
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, TransientContentionError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError


def _legacy_alert_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the historical alert representation, including older email settings."""
    recipients = row["email_recipients"]
    email_enabled = bool(recipients and str(recipients).strip())
    if email_enabled:
        try:
            parsed = json.loads(str(recipients))
        except ValueError:
            parsed = recipients  # Older configurations also stored plain recipient strings.
        if isinstance(parsed, list):
            email_enabled = bool(parsed)
    channels = {
        "slack": bool(row["slack_webhook_url"]),
        "webhook": bool(row["webhook_url"]),
        "email": email_enabled,
    }
    return {
        "user_id": row["user_id"],
        "name": f"Legacy alert {row['id']}",
        "alert_type": "threshold_breach",
        "threshold_ratio": row["threshold_ratio"],
        "baseline_ratio": row["baseline_ratio"],
        "channels_json": json.dumps(channels),
        "slack_webhook_url": row["slack_webhook_url"],
        "webhook_url": row["webhook_url"],
        "email_recipients": recipients,
        "enabled": bool(row["enabled"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def migrate_legacy_claims_monitoring_alerts(self, user_id: str) -> int:
    """Consume this owner's legacy rows and publish missing alerts in one transaction."""
    owner = str(user_id)
    can_retry = self.backend_type == BackendType.POSTGRESQL and self._get_txn_conn() is None
    while self.execute_query("SELECT 1 FROM claims_monitoring_config WHERE user_id = ? LIMIT 1", (owner,)).fetchone():
        try:
            return _consume_legacy_configs(self, owner)
        except DatabaseError as exc:
            # A concurrent migration may have committed after a repeatable-read
            # snapshot was acquired. Only the owner of the transaction can retry it.
            if not can_retry or not isinstance(exc.__cause__, TransientContentionError):
                raise
            can_retry = False
    return 0


def _consume_legacy_configs(self, owner: str) -> int:
    with self.transaction() as conn:
        if self.backend_type == BackendType.POSTGRESQL:
            # Migrations and ordinary alert creation draw from the same numeric ID space.
            self._execute_with_connection(conn, "LOCK TABLE claims_monitoring_alerts IN SHARE ROW EXCLUSIVE MODE")
            rows = self._fetchall_with_connection(
                conn, "DELETE FROM claims_monitoring_config WHERE user_id = ? RETURNING *", (owner,)
            )
        else:
            # The SQLite transaction already owns the write lock across both statements.
            rows = self.list_claims_monitoring_configs(owner)
            self._execute_with_connection(conn, "DELETE FROM claims_monitoring_config WHERE user_id = ?", (owner,))
        if not rows:
            return 0

        # Retired alerts and pending configurations can also reserve numbers.
        sequence_query = (
            "SELECT pg_sequence_last_value(pg_get_serial_sequence('claims_monitoring_alerts','id')::regclass) AS id"
            if self.backend_type == BackendType.POSTGRESQL
            else "SELECT seq AS id FROM sqlite_sequence WHERE name = 'claims_monitoring_alerts'"
        )
        sequence = self._fetchone_with_connection(conn, sequence_query) or {}
        highest = self._fetchone_with_connection(
            conn,
            "SELECT MAX(id) AS id FROM (SELECT MAX(id) AS id FROM claims_monitoring_alerts "
            "UNION ALL SELECT MAX(id) AS id FROM claims_monitoring_config) AS allocated",
        )
        last_id = max(int(sequence.get("id") or 0), int(highest["id"] or 0), max(row["id"] for row in rows))
        migrated = 0
        for row in rows:
            target_id = row["id"]
            alert = _legacy_alert_fields(row)
            existing = self.get_claims_monitoring_alert(target_id)
            if existing:
                # An interrupted copy made by an older release has the original ID
                # and all original fields. Preserve independently created or edited alerts.
                if all(existing[key] == value for key, value in alert.items()):
                    continue
                last_id += 1
                target_id = last_id
            self.create_claims_monitoring_alert(alert_id=target_id, **alert)
            migrated += 1
        return migrated
