"""Indexed Chatbook business identifiers for active Jobs, including older payloads."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager

INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_chatbook_identity "
    "ON jobs(owner_user_id, job_type, chatbook_job_key, id DESC) WHERE domain = 'chatbooks'"
)
LEGACY_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_chatbook_legacy "
    "ON jobs(owner_user_id, job_type, id) WHERE domain = 'chatbooks' AND chatbook_job_key IS NULL"
)


def chatbook_job_digest(identity: str) -> str:
    """Keep the derived index fixed-width even when the payload is encrypted."""
    return hashlib.sha256(identity.encode()).hexdigest()


def stored_chatbook_key(domain: str, job_type: str, payload: Any, fallback: str) -> str | None:
    """Match the worker's business ID and fall back to the queue UUID for older jobs."""
    if domain != "chatbooks" or job_type not in {"export", "import"}:
        return None
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (ValueError, UnicodeError):
            return "-"
    if isinstance(payload, dict):
        envelope = payload if payload.get("_enc") == "aesgcm:v1" else payload.get("_encrypted")
        if isinstance(envelope, dict):
            payload = decrypt_json_blob(envelope)
            if payload is None:
                # Leave opaque history eligible for repair when the read key is restored.
                return None
    business_id = payload.get("chatbooks_job_id") if isinstance(payload, dict) else None
    return chatbook_job_digest(str(business_id or fallback))


def _repair_legacy(manager: JobManager, conn: Any, owner: str, job_type: str) -> None:
    """Classify only unindexed rows in this scope, in short transactions up to a fixed ID."""
    pg = manager.backend == "postgres"
    mark = "%s" if pg else "?"
    where = f"domain = 'chatbooks' AND owner_user_id = {mark} AND job_type = {mark} AND chatbook_job_key IS NULL"
    with manager._pg_cursor(conn) if pg else closing(conn.cursor()) as cur:
        cur.execute(f"SELECT id FROM jobs WHERE {where} ORDER BY id DESC LIMIT 1", (owner, job_type))  # nosec B608
        last = cur.fetchone()
    if last is None:
        return
    through = last["id"]
    after = 0
    while after < through:
        if not pg:
            conn.execute("BEGIN IMMEDIATE")
        with manager._pg_cursor(conn) if pg else closing(conn.cursor()) as cur:
            cur.execute(
                f"SELECT id, uuid, payload FROM jobs WHERE {where} AND id > {mark} AND id <= {mark} "  # nosec B608
                "ORDER BY id LIMIT 128" + (" FOR UPDATE" if pg else ""),
                (owner, job_type, after, through),
            )
            rows = cur.fetchall()
            updates = []
            for row in rows:
                key = stored_chatbook_key("chatbooks", job_type, row["payload"], row["uuid"] or row["id"])
                if key is not None:
                    updates.append((key, row["id"]))
            if updates:
                cur.executemany(f"UPDATE jobs SET chatbook_job_key = {mark} WHERE id = {mark}", updates)  # nosec B608
        conn.commit()
        after = rows[-1]["id"] if rows else through


def chatbook_jobs(
    manager: JobManager, *, owner: str, job_type: str, business_ids: set[str], active_only: bool = False
) -> list[dict[str, Any]]:
    """Return matching queue identities and states, newest first per business ID."""
    if not owner or not business_ids or job_type not in {"import", "export"}:
        return []
    pg = manager.backend == "postgres"
    mark = "%s" if pg else "?"
    identifiers = {chatbook_job_digest(value): value for value in business_ids}
    keys = list(identifiers)
    matches = []
    with closing(manager._connect()) as conn:
        _repair_legacy(manager, conn, owner, job_type)
        with manager._pg_cursor(conn) if pg else closing(conn.cursor()) as cur:
            for start in range(0, len(keys), 400):
                chunk = keys[start : start + 400]
                placeholders = ",".join([mark] * len(chunk))
                query = (
                    "SELECT id, uuid, status, chatbook_job_key FROM jobs "  # nosec B608
                    f"WHERE domain = 'chatbooks' AND owner_user_id = {mark} AND job_type = {mark} "
                    f"AND chatbook_job_key IN ({placeholders})"
                )
                if active_only:
                    query += " AND status IN ('queued', 'processing')"
                cur.execute(query + " ORDER BY chatbook_job_key, id DESC", (owner, job_type, *chunk))
                for row in cur.fetchall():
                    matches.append(
                        {
                            "id": row["id"],
                            "uuid": row["uuid"],
                            "status": row["status"],
                            "chatbooks_job_id": identifiers[row["chatbook_job_key"]],
                        }
                    )
    return matches
