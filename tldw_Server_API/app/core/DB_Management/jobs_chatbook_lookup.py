"""Indexed Chatbook business identifiers for active Jobs, including older payloads."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.config_sections.jobs import jobs_payload_read_keys
from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager

INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_chatbook_identity "
    "ON jobs(owner_user_id, job_type, chatbook_job_key, id DESC) WHERE domain = 'chatbooks'"
)
LEGACY_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_chatbook_legacy "
    "ON jobs(owner_user_id, job_type, id) WHERE domain = 'chatbooks' "
    "AND (chatbook_job_key IS NULL OR substr(chatbook_job_key, 1, 1) = '!')"
)


def chatbook_job_digest(identity: str) -> str:
    """Keep the derived index fixed-width even when the payload is encrypted."""
    return hashlib.sha256(identity.encode()).hexdigest()


def unreadable_marker() -> str:
    """Retry opaque legacy payloads only when configured Jobs AES read keys change."""
    keys = jobs_payload_read_keys()
    return "!" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()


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
                return unreadable_marker()
    business_id = payload.get("chatbooks_job_id") if isinstance(payload, dict) else None
    return chatbook_job_digest(str(business_id or fallback))


def _repair_legacy(manager: JobManager, conn: Any, owner: str, job_type: str) -> None:
    """Classify only unindexed rows in this scope, in short transactions up to a fixed ID."""
    pg = manager.backend == "postgres"
    mark = "%s" if pg else "?"
    marker = unreadable_marker()
    where = (
        f"domain = 'chatbooks' AND owner_user_id = {mark} AND job_type = {mark} "
        "AND (chatbook_job_key IS NULL OR substr(chatbook_job_key, 1, 1) = '!') "
        f"AND (chatbook_job_key IS NULL OR chatbook_job_key <> {mark})"
    )
    with manager._pg_cursor(conn) if pg else closing(conn.cursor()) as cur:
        cur.execute(f"SELECT id FROM jobs WHERE {where} ORDER BY id DESC LIMIT 1", (owner, job_type, marker))  # nosec B608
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
                (owner, job_type, marker, after, through),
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
    """Return the newest job per business ID or all live attempts for cancellation."""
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
                if active_only:
                    # Cancellation needs all outstanding attempts, including older ones.
                    placeholders = ",".join([mark] * len(chunk))
                    query = (
                        "SELECT id, uuid, status, chatbook_job_key FROM jobs "  # nosec B608 - fixed placeholders
                        f"WHERE domain = 'chatbooks' AND owner_user_id = {mark} AND job_type = {mark} "
                        f"AND chatbook_job_key IN ({placeholders}) AND status IN ('queued', 'processing') "
                        "ORDER BY chatbook_job_key, id DESC"
                    )
                    cur.execute(query, (owner, job_type, *chunk))
                else:
                    # One descending index seek per requested key, even after many retries.
                    values = ",".join([f"({mark})"] * len(chunk))
                    if pg:
                        query = (
                            f"WITH requested(key_digest) AS (VALUES {values}) "  # nosec B608 - fixed placeholders
                            "SELECT j.id, j.uuid, j.status, j.chatbook_job_key FROM requested "
                            "CROSS JOIN LATERAL ("
                            "SELECT id, uuid, status, chatbook_job_key FROM jobs WHERE domain = 'chatbooks' "
                            f"AND owner_user_id = {mark} AND job_type = {mark} "
                            "AND chatbook_job_key = requested.key_digest ORDER BY id DESC LIMIT 1"
                            ") j"
                        )
                    else:
                        query = (
                            f"WITH requested(key_digest) AS (VALUES {values}) "  # nosec B608 - fixed placeholders
                            "SELECT j.id, j.uuid, j.status, j.chatbook_job_key FROM requested "
                            "JOIN jobs j ON j.id = (SELECT id FROM jobs WHERE domain = 'chatbooks' "
                            f"AND owner_user_id = {mark} AND job_type = {mark} "
                            "AND chatbook_job_key = requested.key_digest ORDER BY id DESC LIMIT 1)"
                        )
                    cur.execute(query, (*chunk, owner, job_type))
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


def chatbook_import_in_use(manager: JobManager, *, owner: str, business_id: str) -> bool:
    """Protect staging while an import is live or an active legacy ID is unreadable."""
    if not owner or not business_id:
        return False
    pg = manager.backend == "postgres"
    mark = "%s" if pg else "?"
    scope = (
        "domain = 'chatbooks' AND job_type = 'import' "
        f"AND owner_user_id = {mark} AND status IN ('queued', 'processing')"
    )
    with closing(manager._connect()) as conn:
        _repair_legacy(manager, conn, owner, "import")
        with manager._pg_cursor(conn) if pg else closing(conn.cursor()) as cur:
            # Keep the exact ID and the partial legacy index independently usable.
            cur.execute(
                f"SELECT 1 FROM jobs WHERE {scope} AND chatbook_job_key = {mark} "  # nosec B608 - fixed predicates
                f"UNION ALL SELECT 1 FROM jobs WHERE {scope} "
                "AND (chatbook_job_key IS NULL OR substr(chatbook_job_key, 1, 1) = '!') LIMIT 1",
                (owner, chatbook_job_digest(business_id), owner),
            )
            return cur.fetchone() is not None
