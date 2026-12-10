"""Apply portable artifacts to the ordinary Prompt Library in the caller's transaction."""

from __future__ import annotations

import json
from sqlite3 import Connection

from tldw_Server_API.app.core.exceptions import PromptsConflictError
from tldw_Server_API.app.core.Sync_Contracts.prompt_artifacts import canonical_keywords, validate_record

from .prompts_db_helpers import prepare_recipe_storage_fields


def trash_storage_name(conn: Connection, name: str, uid: str | None = None) -> str:
    """Find a free native Trash label while retaining the authored name separately."""
    candidate = f"Deleted-{name}"
    suffix = 1
    while conn.execute("SELECT 1 FROM Prompts WHERE name=? AND uuid IS NOT ?", (candidate, uid)).fetchone():
        suffix += 1
        candidate = f"Deleted {suffix} - {name}"
    return candidate


def release_trash_storage_name(conn: Connection, name: str, *, except_uuid: str | None = None) -> None:
    """Free a witnessed Trash alias for an authored name in the caller's write transaction."""
    occupant = conn.execute(
        """SELECT p.uuid,t.name FROM Prompts p LEFT JOIN prompt_artifact_trash t ON t.prompt_uuid=p.uuid
           WHERE p.name=? AND p.deleted=1 AND p.uuid IS NOT ?""",
        (name, except_uuid),
    ).fetchone()
    if occupant is None:
        return
    if occupant["name"] is None:
        raise PromptsConflictError("An archived prompt with an unknown original name occupies this name.")
    # Include the current alias among occupied labels when finding a replacement. The
    # native version guard applies, but this changes neither the authored history nor its sync head.
    replacement = trash_storage_name(conn, occupant["name"])
    conn.execute("UPDATE Prompts SET name=?,version=version+1 WHERE uuid=?", (replacement, occupant["uuid"]))


def keep_trash_snapshot(conn: Connection, uid: str, name: str, words: list[str]) -> None:
    conn.execute(
        """INSERT INTO prompt_artifact_trash(prompt_uuid,name,keywords_json) VALUES(?,?,?)
           ON CONFLICT(prompt_uuid) DO UPDATE SET name=excluded.name, keywords_json=excluded.keywords_json""",
        (uid, name, json.dumps(canonical_keywords(words), ensure_ascii=False)),
    )


def apply_artifact(db, conn: Connection, uid: str, record: dict) -> None:
    """Install one accepted version without changing the local row ID, usage, or collection links."""
    if not conn.in_transaction or conn is not db.get_connection():
        raise RuntimeError("Prompt apply requires its owning transaction")
    validate_record(record)
    text = record["prompt_definition"]
    try:
        definition = json.loads(text) if text is not None else None
    except json.JSONDecodeError:
        definition = None
    if isinstance(definition, dict) and definition.get("definition_kind") == "single_text_recipe":
        # The server may store authored template snapshots, never the output of a fill.
        try:
            derived = prepare_recipe_storage_fields(
                record["prompt_format"],
                record["prompt_schema_version"],
                definition,
                system_prompt=record["system_prompt"],
                user_prompt=record["user_prompt"],
            )
        except ValueError:
            raise PromptsConflictError("The authored recipe could not be verified.") from None
        if record["artifact_type"] != "recipe" or any(
            record[field] != derived.get(field) for field in ("system_prompt", "user_prompt")
        ):
            raise PromptsConflictError("The authored recipe snapshot changed.")

    previous = conn.execute("SELECT * FROM Prompts WHERE uuid=?", (uid,)).fetchone()
    deleted = record["deleted"]
    name = record["name"]
    storage_name = trash_storage_name(conn, name, uid) if deleted else name
    if not deleted:
        release_trash_storage_name(conn, storage_name, except_uuid=uid)
    if conn.execute("SELECT 1 FROM Prompts WHERE name=? AND uuid<>?", (storage_name, uid)).fetchone():
        raise PromptsConflictError("Another prompt has this name.")
    if previous is not None and not previous["deleted"]:
        db._delete_fts_prompt(conn, previous)
        if deleted:
            db.update_keywords_for_prompt(previous["id"], [])
    version = previous["version"] + 1 if previous is not None else 1
    row = conn.execute(
        """INSERT INTO Prompts(uuid,name,author,details,system_prompt,user_prompt,artifact_type,
               prompt_format,prompt_schema_version,prompt_definition_json,deleted,version,last_modified,client_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(uuid) DO UPDATE SET
               name=excluded.name, author=excluded.author, details=excluded.details,
               system_prompt=excluded.system_prompt, user_prompt=excluded.user_prompt,
               artifact_type=excluded.artifact_type, prompt_format=excluded.prompt_format,
               prompt_schema_version=excluded.prompt_schema_version, prompt_definition_json=excluded.prompt_definition_json,
               deleted=excluded.deleted, version=excluded.version, last_modified=excluded.last_modified,
               client_id=excluded.client_id RETURNING *""",
        (
            uid,
            storage_name,
            record["author"],
            record["details"],
            record["system_prompt"],
            record["user_prompt"],
            record["artifact_type"],
            record["prompt_format"],
            record["prompt_schema_version"],
            text,
            deleted,
            version,
            db._get_current_utc_timestamp_str(),
            db.client_id,
        ),
    ).fetchone()

    if deleted:
        keep_trash_snapshot(conn, uid, name, record["keywords"])
        db._log_sync_event(
            conn,
            "Prompts",
            uid,
            "delete",
            version,
            {
                "uuid": uid,
                "version": version,
                "client_id": row["client_id"],
                "last_modified": row["last_modified"],
                "deleted": 1,
            },
        )
        return
    prompt_id = row["id"]
    event = db._log_sync_event(conn, "Prompts", uid, "create" if previous is None else "update", version)
    db.update_keywords_for_prompt(prompt_id, record["keywords"])
    if canonical_keywords(db.fetch_keywords_for_prompt(prompt_id)) != record["keywords"]:
        raise PromptsConflictError("The local keyword spelling would change.")
    db._update_fts_prompt(
        conn, prompt_id, name, row["author"], row["details"], row["system_prompt"], row["user_prompt"], text
    )
    db._finish_prompt_snapshot(conn, event, prompt_id, db._deserialize_prompt_record(dict(row)))
