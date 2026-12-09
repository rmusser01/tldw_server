"""The last product mutation per source path, stored in the same DB as the product."""

from __future__ import annotations

import json

SINK_RECEIPT_DDL = """CREATE TABLE IF NOT EXISTS ingestion_sink_receipts (
    owner_user_id TEXT NOT NULL,
    source_id BIGINT NOT NULL,
    item_path TEXT NOT NULL,
    receipt_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (owner_user_id, source_id, item_path)
)"""

SINK_RECEIPT_RLS = (
    "ALTER TABLE ingestion_sink_receipts ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE ingestion_sink_receipts FORCE ROW LEVEL SECURITY",
    """CREATE POLICY ingestion_sink_receipts_owner ON ingestion_sink_receipts
       USING (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''))
       WITH CHECK (owner_user_id = NULLIF(current_setting('app.current_user_id', true), ''))""",
)


class IngestionSinkReceipts:
    """Use the owner's Media or Notes transaction and its backend placeholder adapter."""

    def __init__(self, product, sink_type: str, source_id: int):
        self.product = product
        self.media = sink_type == "media"
        self.owner = str(product.client_id)
        self.source_id = source_id

    def identities(self) -> list[tuple[str, str]]:
        """Load committed mutations so a new attempt can reconcile a lost catalog commit."""
        query = """SELECT item_path, receipt_id FROM ingestion_sink_receipts
                   WHERE owner_user_id = ? AND source_id = ? ORDER BY item_path"""
        args = (self.owner, self.source_id)
        with self.product.transaction() as conn:
            rows = (
                self.product._fetchall_with_connection(conn, query, args)
                if self.media
                else conn.execute(query, args).fetchall()
            )
        return [(row["item_path"], row["receipt_id"]) for row in rows]

    def load(self, path: str) -> dict:
        """Read one unacknowledged payload, including any bounded pending Notes text."""
        with self.product.transaction() as conn:
            receipt = self.previous(conn, path)
            if receipt is None:
                raise RuntimeError("Ingestion product receipt disappeared during recovery")
            return receipt

    def previous(self, conn, path: str) -> dict | None:
        """Keep an unacknowledged earlier effect when preparing an independent Sync command."""
        query = """SELECT payload_json FROM ingestion_sink_receipts
                   WHERE owner_user_id = ? AND source_id = ? AND item_path = ?"""
        args = (self.owner, self.source_id, path)
        row = (
            self.product._fetchone_with_connection(conn, query, args)
            if self.media
            else conn.execute(query, args).fetchone()
        )
        return json.loads(row["payload_json"]) if row else None

    def discard_pending(self, conn, receipt: dict) -> None:
        """Discard an intent which never reached canonical Sync, restoring the preceding handoff."""
        if receipt.get("prior"):
            self.save(conn, receipt["prior"])
        else:
            conn.execute(
                """DELETE FROM ingestion_sink_receipts WHERE owner_user_id = ? AND source_id = ?
                   AND item_path = ? AND receipt_id = ?""",
                (self.owner, self.source_id, receipt["path"], receipt["receipt_id"]),
            )

    def save(self, conn, receipt: dict) -> None:
        """Replace the previous handoff for this path inside the effect transaction."""
        query = """INSERT INTO ingestion_sink_receipts
            (owner_user_id, source_id, item_path, receipt_id, payload_json) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(owner_user_id, source_id, item_path) DO UPDATE SET
                receipt_id=excluded.receipt_id, payload_json=excluded.payload_json"""
        args = (self.owner, self.source_id, receipt["path"], receipt["receipt_id"], json.dumps(receipt))
        if self.media:
            self.product._execute_with_connection(conn, query, args)
        else:
            conn.execute(query, args)
