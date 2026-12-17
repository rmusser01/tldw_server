"""Conditional exchange in the authenticated user's native Prompt Library database."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING
from uuid import UUID, uuid4, uuid5

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import (
    BookmarkConflict,
    BookmarkEpochError,
    BookmarkSelectionError,
)
from tldw_Server_API.app.core.DB_Management.sqlite_policy import execute_sqlite_schema
from tldw_Server_API.app.core.Sync_Contracts.prompt_artifacts import (
    FEATURE,
    MAX_BYTES,
    canonical_keywords,
    fingerprint,
    validate_record,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase


_FIELDS = (
    "name",
    "author",
    "details",
    "system_prompt",
    "user_prompt",
    "artifact_type",
    "prompt_format",
    "prompt_schema_version",
    "prompt_definition_json",
    "deleted",
)
_SCHEMA = """
CREATE TABLE prompt_artifact_store (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), generation TEXT NOT NULL
);
CREATE TABLE prompt_artifact_devices (
    user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
    PRIMARY KEY (user_id,dataset_id,device_id)
);
CREATE TABLE prompt_artifact_trash (
    prompt_uuid TEXT PRIMARY KEY REFERENCES Prompts(uuid) ON DELETE CASCADE,
    name TEXT NOT NULL, keywords_json TEXT NOT NULL
);
CREATE TABLE prompt_artifact_versions (
    prompt_id INTEGER NOT NULL REFERENCES Prompts(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL, head TEXT NOT NULL, record_hash TEXT,
    PRIMARY KEY(prompt_id,revision), UNIQUE(prompt_id,head)
);
CREATE TABLE prompt_artifact_dirty (
    prompt_id INTEGER PRIMARY KEY REFERENCES Prompts(id) ON DELETE CASCADE
);
CREATE TABLE prompt_artifact_receipts (
    user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
    request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
    PRIMARY KEY(user_id,dataset_id,device_id,mutation_id)
);
CREATE TRIGGER prompt_artifact_clear_trash AFTER UPDATE OF deleted ON Prompts
WHEN NEW.deleted=0 AND OLD.deleted!=0
BEGIN
    DELETE FROM prompt_artifact_trash WHERE prompt_uuid=NEW.uuid;
END;

-- Seal the final authored fields and membership together in the outer native
-- transaction. Usage telemetry and history pruning do not change an artifact.
CREATE TRIGGER prompt_artifact_mark_create AFTER INSERT ON Prompts
WHEN EXISTS(SELECT 1 FROM prompt_artifact_devices)
BEGIN INSERT OR IGNORE INTO prompt_artifact_dirty VALUES(NEW.id); END;

CREATE TRIGGER prompt_artifact_mark_edit AFTER UPDATE OF
    name,author,details,system_prompt,user_prompt,artifact_type,prompt_format,prompt_schema_version,
    prompt_definition_json,deleted ON Prompts
WHEN EXISTS(SELECT 1 FROM prompt_artifact_devices)
BEGIN INSERT OR IGNORE INTO prompt_artifact_dirty VALUES(NEW.id); END;

CREATE TRIGGER prompt_artifact_mark_link AFTER INSERT ON PromptKeywordLinks
WHEN EXISTS(SELECT 1 FROM prompt_artifact_devices)
BEGIN INSERT OR IGNORE INTO prompt_artifact_dirty VALUES(NEW.prompt_id); END;

CREATE TRIGGER prompt_artifact_mark_unlink AFTER DELETE ON PromptKeywordLinks
WHEN EXISTS(SELECT 1 FROM prompt_artifact_devices)
BEGIN INSERT OR IGNORE INTO prompt_artifact_dirty SELECT id FROM Prompts WHERE id=OLD.prompt_id; END;

CREATE TRIGGER prompt_artifact_mark_keyword AFTER UPDATE OF keyword,deleted ON PromptKeywordsTable
WHEN EXISTS(SELECT 1 FROM prompt_artifact_devices)
BEGIN
    INSERT OR IGNORE INTO prompt_artifact_dirty SELECT prompt_id FROM PromptKeywordLinks WHERE keyword_id=NEW.id;
END;
"""


def _legacy_trash_fields(conn: sqlite3.Connection, row) -> tuple[int, str, list[str]] | None:
    """Read back to the last complete authored revision, across known usage-only events."""
    history = iter(
        conn.execute(
            """SELECT version,operation,payload,change_id FROM sync_log
           WHERE entity='Prompts' AND entity_uuid=? AND version<=? ORDER BY version DESC,change_id DESC""",
            (row["uuid"], row["version"]),
        )
    )
    deletion = next(history, None)
    if deletion is None or deletion["operation"] != "delete" or deletion["version"] != row["version"]:
        return None
    expected = deletion["version"] - 1
    content = {"name", "author", "details", "system_prompt", "user_prompt", "keywords"}
    usage = {"usage_count", "last_used_at", "id", "last_modified", "version", "client_id"}
    for event in history:
        if event["version"] != expected or event["operation"] not in ("create", "update"):
            return None
        try:
            payload = json.loads(event["payload"] or "null")
            if not isinstance(payload, dict):
                return None
            if content <= payload.keys():
                name, words = payload["name"], payload["keywords"]
                older = next(history, None)
                if (
                    (older is not None and older["version"] == expected)
                    or not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(words, list)
                ):
                    return None
                return deletion["change_id"], name, canonical_keywords(words)
            if "usage_count" not in payload or payload.keys() - usage:
                return None
        except (ValueError, RecursionError):
            return None
        expected -= 1
    return None


def _backfill_trash(conn: sqlite3.Connection) -> None:
    """Recover legacy trash only when the recorded revision and its removed labels agree."""
    for row in conn.execute("SELECT uuid,version FROM Prompts WHERE deleted=1"):
        snapshot = _legacy_trash_fields(conn, row)
        if snapshot is None:
            continue
        deletion_id, name, words = snapshot
        # The delete event was reserved before its unlink events. A standalone
        # keyword edit after the authored revision makes its snapshot insufficient.
        removed = conn.execute(
            """SELECT k.keyword FROM sync_log l LEFT JOIN PromptKeywordsTable k
               ON k.uuid=substr(l.entity_uuid,length(?)+2)
               WHERE l.entity='PromptKeywordLinks' AND l.operation='unlink' AND l.change_id>?
                 AND l.entity_uuid>=? AND l.entity_uuid<?""",
            (row["uuid"], deletion_id, row["uuid"] + "_", row["uuid"] + "`"),
        )
        if {entry[0] for entry in removed} != set(words):
            continue
        conn.execute("INSERT INTO prompt_artifact_trash VALUES(?,?,?)", (row["uuid"], name, json.dumps(words)))


def install_schema(conn: sqlite3.Connection, prompt_validation_triggers: str) -> None:
    """Install v8 in the existing migration transaction without advancing native authored versions."""
    conn.execute("ALTER TABLE Prompts ADD COLUMN artifact_type TEXT NOT NULL DEFAULT 'prompt'")
    conn.execute("DROP TRIGGER prompts_validate_sync_update")
    conn.execute(
        """UPDATE Prompts SET artifact_type='recipe' WHERE prompt_format='structured' AND prompt_schema_version=2
           AND json_extract(CASE WHEN json_valid(prompt_definition_json) THEN prompt_definition_json END,
                            '$.definition_kind')='single_text_recipe'"""
    )
    execute_sqlite_schema(conn, prompt_validation_triggers)
    execute_sqlite_schema(conn, _SCHEMA)
    conn.execute("INSERT INTO prompt_artifact_store VALUES(1,?)", (str(uuid4()),))
    _backfill_trash(conn)


def _record(conn, row) -> dict:
    if not isinstance(row["uuid"], str) or str(UUID(row["uuid"])) != row["uuid"]:
        raise ValueError("Unsupported prompt identity")
    record = {key: row[key] for key in _FIELDS}
    record["v"] = 1
    record["deleted"] = bool(record["deleted"])
    record["prompt_definition"] = record.pop("prompt_definition_json")
    if record["deleted"]:
        trash = conn.execute(
            "SELECT name,keywords_json FROM prompt_artifact_trash WHERE prompt_uuid=?", (row["uuid"],)
        ).fetchone()
        if trash is None:
            raise ValueError("Unknown original prompt trash fields")
        record["name"] = trash["name"]
        words = json.loads(trash["keywords_json"])
        if not isinstance(words, list):
            raise ValueError("Unknown original prompt keywords")
    else:
        words = (
            item[0]
            for item in conn.execute(
                """SELECT k.keyword FROM PromptKeywordLinks l JOIN PromptKeywordsTable k ON k.id=l.keyword_id
               WHERE l.prompt_id=? AND k.deleted=0""",
                (row["id"],),
            )
        )
    record["keywords"] = canonical_keywords(words)
    return validate_record(record)


def _seal(conn, generation: str, row) -> tuple[str, dict | None]:
    """Remember one complete native state, including barriers for unrepresentable edits."""
    try:
        record = _record(conn, row)
    except (ValueError, RecursionError):
        record = None
    digest = fingerprint(record) if record is not None else None
    previous = conn.execute(
        "SELECT * FROM prompt_artifact_versions WHERE prompt_id=? ORDER BY revision DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    if previous is not None and previous["record_hash"] == digest:
        return previous["head"], record
    revision = previous["revision"] + 1 if previous else 1
    # Identical edits made independently after restoring a backup must have different heads.
    parent = previous["head"] if previous else None
    head = f"{revision}.{fingerprint([generation, row['uuid'], parent, digest, str(uuid4())])}"
    conn.execute("INSERT INTO prompt_artifact_versions VALUES(?,?,?,?)", (row["id"], revision, head, digest))
    return head, record


def capture_dirty(conn: sqlite3.Connection) -> None:
    """Finish native keyword, lifecycle and field changes before their owner transaction commits."""
    rows = conn.execute("SELECT p.* FROM prompt_artifact_dirty d JOIN Prompts p ON p.id=d.prompt_id")
    first = rows.fetchone()
    if first is None:
        return
    generation = conn.execute("SELECT generation FROM prompt_artifact_store").fetchone()[0]
    _seal(conn, generation, first)
    for row in rows:
        _seal(conn, generation, row)
    conn.execute("DELETE FROM prompt_artifact_dirty")


def _scope(db, conn, dataset, device, epoch=None, *, require_selected=True):
    result = conn.execute(
        """SELECT generation, EXISTS(SELECT 1 FROM prompt_artifact_devices WHERE
           user_id=? AND dataset_id=? AND device_id=?) AS selected FROM prompt_artifact_store WHERE singleton=1""",
        (db.user_id, dataset, device),
    ).fetchone()
    current = str(uuid5(UUID(result["generation"]), db.user_id))
    if epoch is not None and current != epoch:
        raise BookmarkEpochError
    selected = bool(result["selected"])
    if require_selected and not selected:
        raise BookmarkSelectionError
    return result["generation"], {"owner_epoch": current, "dataset_id": dataset, "device_id": device}, selected


def selection(db: PromptsDatabase, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Observe or enroll just this device, on the witnessed generation of this account's library."""
    with db.transaction() as conn:
        _, scope, selected = _scope(db, conn, dataset, device, enable_epoch, require_selected=False)
        if enable_epoch is not None:
            conn.execute("INSERT OR IGNORE INTO prompt_artifact_devices VALUES(?,?,?)", (db.user_id, dataset, device))
            selected = True
        return {**scope, "selected": selected}


def _cursor(scope: dict, lower: int, upper: int) -> str:
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(db: PromptsDatabase, dataset: str, device: str, epoch: str, after: str | None, limit: int) -> dict:
    """Return bounded, ordered pages of native records. Unrepresentable records count as held."""
    with db.transaction() as conn:
        generation, scope, _ = _scope(db, conn, dataset, device, epoch)
        if after is None:
            lower = 0
            upper = conn.execute("SELECT COALESCE(MAX(id),0) FROM Prompts").fetchone()[0]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not (0 < lower <= upper < 2**63) or after != _cursor(scope, lower, upper):
                raise ValueError("Invalid prompt page")
        ids = conn.execute(
            "SELECT id FROM Prompts WHERE id>? AND id<=? ORDER BY id LIMIT ?", (lower, upper, limit + 1)
        ).fetchall()
        items, held, used, last = [], 0, 0, lower
        for candidate in ids[:limit]:
            row = conn.execute("SELECT * FROM Prompts WHERE id=?", (candidate[0],)).fetchone()
            head, record = _seal(conn, generation, row)
            if record is None:
                held += 1
            else:
                size = len(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                if used and used + size > MAX_BYTES:
                    break
                used += size
                items.append({"id": row["uuid"], "head": head, "record": record})
            last = row["id"]
        following = _cursor(scope, last, upper) if ids and last < ids[-1][0] else None
        return {**scope, "items": items, "next": following, "held": held}


def ancestry(db: PromptsDatabase, dataset: str, device: str, epoch: str, uid: str, head: str, ancestor: str) -> dict:
    """Prove descent on the current branch, or signal a stale current-head witness."""
    if str(UUID(uid)) != uid:
        raise ValueError("Invalid prompt identity")
    with db.transaction() as conn:
        generation, scope, _ = _scope(db, conn, dataset, device, epoch)
        row = conn.execute("SELECT * FROM Prompts WHERE uuid=?", (uid,)).fetchone()
        if row is None or _seal(conn, generation, row)[0] != head:
            raise BookmarkConflict
        found = conn.execute(
            "SELECT 1 FROM prompt_artifact_versions WHERE prompt_id=? AND head=?", (row["id"], ancestor)
        ).fetchone()
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found is not None}


def put(
    db: PromptsDatabase,
    dataset: str,
    device: str,
    epoch: str,
    uid: str,
    mutation: str,
    expected_head: str | None,
    record: dict,
) -> dict:
    """Materialize once. A retry acknowledges its immutable result even after another native edit."""
    if str(UUID(uid)) != uid or str(UUID(mutation)) != mutation:
        raise ValueError("Invalid prompt mutation identity")
    validate_record(record)
    request_hash = fingerprint([epoch, uid, expected_head, record])
    with db.transaction() as conn:
        generation, scope, _ = _scope(db, conn, dataset, device, epoch)
        key = (db.user_id, dataset, device, mutation)
        receipt = conn.execute(
            """SELECT request_hash,accepted_head FROM prompt_artifact_receipts
               WHERE user_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).fetchone()
        if receipt is not None:
            if receipt["request_hash"] != request_hash:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": receipt["accepted_head"], "record": record}
        row = conn.execute("SELECT * FROM Prompts WHERE uuid=?", (uid,)).fetchone()
        if row is None:
            current = None
        else:
            current, native = _seal(conn, generation, row)
            if native is None:
                raise BookmarkConflict
        if current != expected_head:
            raise BookmarkConflict
        db.apply_prompt_artifact(conn, uid, record)
        row = conn.execute("SELECT * FROM Prompts WHERE uuid=?", (uid,)).fetchone()
        head, saved = _seal(conn, generation, row)
        if saved != record:
            raise BookmarkConflict
        conn.execute("INSERT INTO prompt_artifact_receipts VALUES(?,?,?,?,?,?)", (*key, request_hash, head))
        return {**scope, "id": uid, "head": head, "record": saved}
