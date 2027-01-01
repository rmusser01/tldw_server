"""Persist and repair the lookup identity of a study refresh independently of its batch receipt."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from tldw_Server_API.app.core.config_sections.jobs import jobs_payload_read_keys
from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob

DOMAIN = "study_suggestions"
REFRESH = "study_suggestions_refresh"
SCOPE = "domain = 'study_suggestions' AND job_type = 'study_suggestions_refresh'"
INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_study_anchor "
    "ON jobs(queue, owner_user_id, study_anchor_key, status, created_at DESC, id DESC) WHERE " + SCOPE
)


CANDIDATE_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_study_unindexed ON jobs(queue, owner_user_id, id) WHERE "
    + SCOPE
    + " AND (study_anchor_key IS NULL OR substr(study_anchor_key, 1, 1) = '!') AND status IN ('queued', 'processing', 'failed')"
)


def anchor_key(kind: str, anchor_id: int) -> str:
    """Normalize the anchor exactly as the study worker does."""
    identity = f"{str(kind).strip().lower()}:{int(anchor_id)}"
    return "anchor:" + hashlib.sha256(identity.encode()).hexdigest()


def unreadable_marker() -> str:
    """Retry opaque legacy payloads when either configured AES read key changes."""
    keys = jobs_payload_read_keys()
    return "!" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def stored_anchor_key(domain: str, job_type: str, payload: Any) -> str | None:
    """Classify the stored payload, including Jobs' bare and wrapped AES envelopes."""
    if (domain, job_type) != (DOMAIN, REFRESH):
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
    if isinstance(payload, dict) and payload.get("anchor_type"):
        try:
            return anchor_key(payload["anchor_type"], payload.get("anchor_id") or 0)
        except (TypeError, ValueError, OverflowError):
            pass
    return "-"


def legacy_page(
    cursor: Any,
    *,
    pg: bool,
    queue: str,
    owner: str | None,
    after_id: int = 0,
    through_id: int | None = None,
) -> int:
    """Find a fixed high-water ID or classify one ascending page up to that boundary."""
    marker = "%s" if pg else "?"
    owner_clause = f" AND owner_user_id = {marker}" if owner is not None else ""
    params: tuple[str, ...] = (queue, owner) if owner is not None else (queue,)
    where = (
        f"{SCOPE} AND queue = {marker}{owner_clause} "
        "AND (study_anchor_key IS NULL OR substr(study_anchor_key, 1, 1) = '!') "
        f"AND (study_anchor_key IS NULL OR study_anchor_key <> {marker}) "
        "AND status IN ('queued', 'processing', 'failed')"
    )
    params = (*params, unreadable_marker())
    if through_id is None:
        cursor.execute(f"SELECT id FROM jobs WHERE {where} ORDER BY id DESC LIMIT 1", params)  # nosec B608
        row = cursor.fetchone()
        return row["id"] if row else 0
    cursor.execute(
        f"SELECT id, payload FROM jobs WHERE {where} AND id > {marker} AND id <= {marker} "
        "ORDER BY id LIMIT 128" + (" FOR UPDATE" if pg else ""),  # nosec B608 - fixed scope and native placeholders
        (*params, after_id, through_id),
    )
    rows = cursor.fetchall()
    if rows:
        cursor.executemany(
            f"UPDATE jobs SET study_anchor_key = {marker} WHERE id = {marker}",  # nosec B608
            [(stored_anchor_key(DOMAIN, REFRESH, row["payload"]), row["id"]) for row in rows],
        )
        return int(rows[-1]["id"])
    return through_id
