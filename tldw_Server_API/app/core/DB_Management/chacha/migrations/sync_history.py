"""Identify the two published ChaCha catalogs before applying either history (ADR-152)."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha import notes_purge_schema, notes_sync_receipt_schema, schema_sql
from tldw_Server_API.app.core.DB_Management.chacha.chat_files import SQLITE_TABLE
from tldw_Server_API.app.core.DB_Management.chacha.research_study_schema import RESEARCH_STUDY_SCHEMA
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError
from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PERSONA_VIDEO_CONVERSION_SCHEMA
from tldw_Server_API.app.core.DB_Management.sql_utils import split_sql_statements

# These objects never existed before either published fork.
FORK_OBJECTS = (
    "sync_outbox",
    "idx_sync_outbox_owner_state_seq",
    "message_files",
    "notes_sync_first_create_receipts",
    "notes_purged_identities",
    "notes_purge_export_receipts",
    "notes_purge_first_link_roots",
    "notes_purged_insert",
    "notes_purged_update",
    "notes_purged_write",
    "persona_visual_conversion_sources",
    "persona_visual_conversion_publications",
    "reject_purged_note_identity",
    "conversation_scope_epoch_advance",
    "workspaces_tool_binding_revision_insert",
    "workspaces_tool_binding_revision_advance",
    "workspaces_tool_binding_revision_guard",
)


def only_version_marker(conn: sqlite3.Connection) -> bool:
    """Recognize an interrupted first start: a version table and no other table.

    Such a database has no history to verify. Normal initialization rebuilds it.
    """
    tables = conn.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    return [row[0] for row in tables] == ["db_schema_version"]


def verify_sqlite_predecessor(conn: sqlite3.Connection, version: int) -> None:
    """Prevent an invalid earlier stamp from entering legacy helpers that commit DDL."""
    names = FORK_OBJECTS if version == 86 else (*FORK_OBJECTS, "research_study_outputs", "document_chat_links")
    found = conn.execute(
        "SELECT name FROM sqlite_schema WHERE name IN (SELECT value FROM json_each(?)) "
        "OR (name='persona_visual_packs' AND instr(sql, ?)>0) LIMIT 1",
        (json.dumps(names), "'video_clips'"),
    ).fetchone()
    if _sqlite_pins_present(conn):
        raise SchemaError(f"ChaCha SQLite schema {version} already contains later pin columns.")
    if found:
        raise SchemaError(f"ChaCha SQLite schema {version} already contains a later fork object: {found[0]}.")
    if (
        version < 86
        and conn.execute(
            "SELECT 1 FROM pragma_table_xinfo('conversations') WHERE name='scope_epoch' UNION ALL "
            "SELECT 1 FROM pragma_table_xinfo('workspaces') WHERE name IN "
            "('tool_policy_profile_id','tool_policy_profile_eligibility_epoch','tool_policy_binding_revision') LIMIT 1"
        ).fetchone()
    ):
        raise SchemaError(f"ChaCha SQLite schema {version} already contains later revision columns.")
    if version == 86:
        sqlite_history(conn, version)


def identify(version: int, features: Sequence[bool], *, pins: bool, postgres: bool = False, chat: bool = False) -> str:
    """Accept only the exact prefix of one known history or the complete joined catalog."""
    depth = version - (92 if postgres else 86)
    if chat and not pins:
        if depth == 1 and not any(features):
            return "chat_document"
        if depth == 6 and list(features) == [True] * 5 + [False] * 3:
            return "chat"
    if depth == 7 and all(features) and pins:
        return "joined"
    if depth == 6 and all(features) and not pins:
        return "joined_before_pins"
    if 1 <= depth <= 6 and pins == (depth == 6) and list(features) == [i < depth for i in range(5)] + [False] * 3:
        return "dev"
    if not pins and 1 <= depth <= 3 and list(features) == [False] * 5 + [i < depth for i in range(3)]:
        return "checkpoint"
    raise SchemaError(
        f"Unsupported or mixed ChaCha schema at version {version} (Study/Persona/scope/binding, Notes receipts/Chat files: {list(features)}, pins: {pins})."
    )


def _sql_tokens(statement: str) -> list[str]:
    # SQLite quotes its table names after ALTER TABLE. Ignore identifier quoting
    # and spacing while keeping literal tokens, conditions and column order intact.
    return [token.strip('"') for token in re.findall(r"'(?:''|[^'])*'|\"[^\"]*\"|[\w]+|[^\s\w]", statement)]


def _sqlite_definitions(statements: Sequence[str]) -> dict[str, list[str]]:
    result = {}
    for sql in statements:
        tokens = _sql_tokens(sql.strip().replace("IF NOT EXISTS ", "").rstrip(";"))
        name_at = 3 if tokens[1] == "UNIQUE" else 2
        result[tokens[name_at]] = tokens
    return result


def _sqlite_revision_features(conn: sqlite3.Connection) -> tuple[bool, bool]:
    """Match each revision column, its checks and every released trigger on its table."""
    from ..workspace_tool_binding_schema import SQLITE_V91_TOOL_BINDING_GUARDS
    from .sqlite_steps import SQLITE_BINDING_COLUMNS, SQLITE_SCOPE_EPOCH_COLUMN, SQLITE_SCOPE_EPOCH_GUARD

    def revision_present(table: str, definitions: Sequence[str], guards: Sequence[str]) -> bool:
        expected = [_sql_tokens(ddl) for ddl in definitions]
        column_names = {tokens[0] for tokens in expected}
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE type='table' AND name=?", (table,)).fetchone()
        if row is None:
            raise SchemaError(f"Missing {table} in ChaCha revision history.")
        # Split complete top-level column clauses, leaving the checks and expressions intact.
        tokens = _sql_tokens(row[0])
        columns = [[]]
        depth = 0
        for token in tokens[tokens.index("(") + 1 : -1]:
            if token == "," and depth == 0:
                columns.append([])
            else:
                depth += (token == "(") - (token == ")")
                columns[-1].append(token)
        actual = [clause for clause in columns if column_names.intersection(clause)]
        required = _sqlite_definitions(guards)
        rows = conn.execute(
            "SELECT name,sql,tbl_name FROM sqlite_schema WHERE name IN (SELECT value FROM json_each(?))",
            (json.dumps(list(required)),),
        )
        installed = {}
        for name, sql, parent in rows:
            # Workspace evidence reads compare the stored trigger statement verbatim.
            if name in SQLITE_V91_TOOL_BINDING_GUARDS and sql != SQLITE_V91_TOOL_BINDING_GUARDS[name]:
                raise SchemaError(f"Changed SQLite Workspace binding guard {name}.")
            installed[name] = (_sql_tokens(sql or ""), parent)
        if not actual and not installed:
            return False
        if actual != expected or installed != {name: (tokens, table) for name, tokens in required.items()}:
            raise SchemaError(f"Changed SQLite revision columns or guards on {table}.")
        return True

    return (
        revision_present("conversations", (SQLITE_SCOPE_EPOCH_COLUMN,), (SQLITE_SCOPE_EPOCH_GUARD,)),
        revision_present("workspaces", SQLITE_BINDING_COLUMNS, tuple(SQLITE_V91_TOOL_BINDING_GUARDS.values())),
    )


def _sqlite_pins_present(conn: sqlite3.Connection) -> bool:
    """Accept two native nullable timestamps or the older unpinned schema."""
    rows = conn.execute(
        """SELECT 'notes', upper(type), "notnull", dflt_value, pk, hidden
             FROM pragma_table_xinfo('notes') WHERE name='pinned_at'
           UNION ALL
           SELECT 'conversations', upper(type), "notnull", dflt_value, pk, hidden
             FROM pragma_table_xinfo('conversations') WHERE name='pinned_at'"""
    ).fetchall()
    if rows and {tuple(row) for row in rows} != {
        ("notes", "DATETIME", 0, None, 0, 0),
        ("conversations", "DATETIME", 0, None, 0, 0),
    }:
        raise SchemaError("Unexpected SQLite pin columns in ChaCha history.")
    return bool(rows)


def _review_undo_columns(conn: sqlite3.Connection) -> bool:
    rows = [
        (r[1], r[2].upper(), r[3], r[4])
        for r in conn.execute("PRAGMA table_info(flashcard_reviews)")
        if r[1] in ("pre_review_state_json", "deleted")
    ]
    if not rows:
        return False
    if set(rows) != {("pre_review_state_json", "TEXT", 0, None), ("deleted", "BOOLEAN", 1, "0")}:
        raise SchemaError("Unexpected SQLite flashcard review Undo columns.")
    return True


def sqlite_outbox_present(conn: sqlite3.Connection) -> bool:
    """Require the released table, owner index and no extra triggers."""
    from .sqlite_steps import SQLITE_OUTBOX

    found = {
        name: _sql_tokens(sql)
        for name, sql in conn.execute(
            "SELECT name,sql FROM sqlite_schema WHERE (tbl_name='sync_outbox' "
            "OR name='idx_sync_outbox_owner_state_seq') AND sql IS NOT NULL"
        )
    }
    if found and found != _sqlite_definitions(SQLITE_OUTBOX):
        raise SchemaError("Unexpected SQLite Sync outbox schema.")
    return bool(found)


def incoming_sqlite_history(conn: sqlite3.Connection, version: int) -> str:
    """Dev v93 is v92 plus the outbox. The product v93 joined the two histories."""
    outbox = sqlite_outbox_present(conn)
    if outbox and version != 93 and version < 102:
        raise SchemaError("Unexpected SQLite outbox before the published version.")
    if version >= 102 and not outbox:
        raise SchemaError("Missing SQLite Sync outbox.")
    return sqlite_history(conn, 92 if version == 93 and outbox else min(version, 93))


def _chat_order_present(conn: sqlite3.Connection) -> bool:
    """Recognize the published Chat predecessor by its order ledger and both triggers."""
    if not conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='message_insertion_order'").fetchone():
        return False
    from .sqlite_steps import verify_sqlite_order_catalog

    verify_sqlite_order_catalog(conn)
    return True


def sqlite_history(conn: sqlite3.Connection, version: int) -> str:
    """Inspect complete tables, checks, referenced keys, indexes and reservation triggers."""
    has_undo_columns = _review_undo_columns(conn)
    pins = _sqlite_pins_present(conn)
    groups = [
        _sqlite_definitions(statements)
        for statements in (
            schema_sql.DOCUMENT_CHAT_LINK_SCHEMA,
            RESEARCH_STUDY_SCHEMA,
            PERSONA_VIDEO_CONVERSION_SCHEMA,
            (notes_sync_receipt_schema.TABLE_SQL,),
            notes_purge_schema.SQLITE,
            (SQLITE_TABLE,),
        )
    ]
    visuals = ("persona_visual_packs", "persona_visual_assets")
    original = split_sql_statements(schema_sql._MIGRATION_SQL_V44_TO_V45)
    visual_sql = [
        sql for sql in original if sql.startswith(tuple(f"CREATE TABLE IF NOT EXISTS {name} (" for name in visuals))
    ]
    # SQLite's ADD COLUMN on the v72 pack appends its definition before the closing parenthesis.
    visual_sql[0] = visual_sql[0].rstrip().rstrip(";").rstrip()[:-1] + ", companion_behavior_json TEXT)"
    indexes = _sqlite_definitions(
        [
            sql
            for sql in original
            if sql.startswith(
                (
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_visual_packs_",
                    "CREATE INDEX IF NOT EXISTS idx_persona_visual_packs_",
                    "CREATE INDEX IF NOT EXISTS idx_persona_visual_assets_",
                )
            )
        ]
    )
    actual_indexes = {
        name: _sql_tokens(sql)
        for name, sql in conn.execute(
            "SELECT name,sql FROM sqlite_schema WHERE tbl_name IN (?,?) AND type IN ('index','trigger') AND sql IS NOT NULL",
            visuals,
        )
    }
    if actual_indexes != indexes:
        raise SchemaError("Unsupported Persona visual indexes or triggers in ChaCha history.")
    old_visual = _sqlite_definitions(visual_sql)
    new_visual = _sqlite_definitions(
        [
            sql.replace("'live2d'", "'live2d','video_clips'").replace(
                "'generated_candidate'", "'generated_candidate','video_clip'"
            )
            for sql in visual_sql
        ]
    )
    names = (*visuals, *(name for group in groups for name in group))
    rows = conn.execute(
        "SELECT name,sql FROM sqlite_schema WHERE name IN (SELECT value FROM json_each(?))",
        (json.dumps(names),),
    )
    installed = {name: _sql_tokens(sql or "") for name, sql in rows}
    visual = {name: installed.get(name) for name in visuals}
    if visual not in (old_visual, new_visual):
        raise SchemaError("Unsupported Persona visual table definitions in ChaCha history.")
    present = []
    for group in groups:
        found = {name: installed[name] for name in group if name in installed}
        if found and found != group:
            if "document_chat_links" in group:
                raise SchemaError("Document chat links SQLite schema is missing or unsafe.")
            raise SchemaError("Incomplete or changed ChaCha schema for " + ", ".join(group))
        present.append(bool(found))
    document, study, conversion, receipt, purge, files = present
    scope, binding = _sqlite_revision_features(conn)
    if version == 86:
        if (document != study or (not document and not study and _chat_order_present(conn))) and not any((visual == new_visual, conversion, scope, binding, receipt, purge, files, pins)):
            return "predecessor"
        raise SchemaError("Unrecognized Document Workspace/Study predecessor at SQLite version 86.")
    if not document:
        raise SchemaError("Missing Document Workspace chat links in historical catalog.")
    history = identify(
        version, (study, visual == new_visual, conversion, scope, binding, receipt, purge, files),
        pins=pins, chat=version in (87, 92) and _chat_order_present(conn),
    )
    if history in ("joined", "joined_before_pins") and not has_undo_columns:
        raise SchemaError("Missing SQLite flashcard review Undo columns in joined catalog.")
    if (
        history == "checkpoint"
        and conn.execute(
            "SELECT 1 FROM db_schema_version WHERE schema_name='chat_document_generator' "
            "UNION ALL SELECT 1 FROM sqlite_schema WHERE name='uq_flashcard_active_review_scope' LIMIT 1"
        ).fetchone()
    ):
        raise SchemaError("Mixed ChaCha history: dev completed a later migration on the checkpoint database.")
    return history


def preflight_sqlite_file(
    ctx: Any,
    path: Path,
    target_version: int,
    *,
    repairs_marker: str | None = None,
) -> bool:
    """Inspect an existing file before its normal connection may switch it to WAL."""
    from tldw_Server_API.app.core.DB_Management.chacha.sqlite_schema import _get_db_version

    def inspect(uri: str) -> bool:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")
            version = _get_db_version(ctx, conn)
            if version > target_version:
                raise SchemaError(f"ChaCha database version {version} is newer than supported ({target_version}).")
            if version == target_version and only_version_marker(conn):
                return
            if version >= 87:
                incoming_sqlite_history(conn, version)
                if version >= 94:
                    from ..owned_workspace_schema import verify_sqlite

                    verify_sqlite(conn)
                if version >= 95:
                    from ..research_source_schema import verify_sqlite as verify_research_sources

                    verify_research_sources(conn)
                if version >= 96:
                    from ..research_quick_note_schema import verify_sqlite as verify_quick_notes

                    verify_quick_notes(conn)
                if version >= 97:
                    from ..research_chat_schema import verify_sqlite as verify_research_chat

                    verify_research_chat(conn)
                if version >= 98:
                    from ..research_chat_details_schema import verify_sqlite as verify_research_chat_details

                    verify_research_chat_details(conn)
                if version >= 99:
                    from ..research_studio_schema import verify_sqlite as verify_research_studio

                    verify_research_studio(conn, files=version >= 100, history=version >= 101)
            else:
                verify_sqlite_predecessor(conn, version)
            if repairs_marker is None or version != target_version:
                return False
            marker = conn.execute(
                "SELECT 1 FROM db_schema_version WHERE schema_name = ? "
                "AND version = (SELECT schema_version FROM pragma_schema_version)",
                (repairs_marker,),
            ).fetchone()
            return marker is not None

    # A normal read-only open of a closed WAL database creates both sidecars.
    # Immutable mode avoids that, but SQLite ignores committed WAL pages in it.
    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")
    shared_memory = path.with_name(path.name + "-shm")
    sources = (path, wal, journal)

    def fingerprints() -> dict[Path, tuple[int, int, int]]:
        result = {}
        for source in sources:
            try:
                stat = source.stat()
            except FileNotFoundError:
                continue
            result[source] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return result

    for _ in range(3):
        before = fingerprints()
        try:
            if wal in before and shared_memory.is_file() and journal not in before:
                # SQLite takes a consistent snapshot of committed WAL pages here.
                # It may update reader marks in the existing shared-memory index.
                # The database and WAL remain read-only.
                return inspect(path.as_uri() + "?mode=ro")
            if wal not in before and journal not in before:
                is_current = inspect(path.as_uri() + "?mode=ro&immutable=1")
            else:
                # A durable WAL may outlive its shared-memory index. A hot
                # rollback journal likewise needs local recovery writes. Recover
                # and inspect a stable private copy before touching user files.
                with TemporaryDirectory(prefix="chacha-schema-") as directory:
                    for source in before:
                        shutil.copyfile(source, Path(directory) / source.name)
                    if before != fingerprints():
                        continue
                    is_current = inspect((Path(directory) / path.name).as_uri() + "?mode=rw")
        except (SchemaError, sqlite3.Error, FileNotFoundError):
            if before == fingerprints():
                raise
        else:
            if before == fingerprints():
                return is_current
    raise SchemaError("SQLite files changed during the schema preflight. Retry initialization.")


def upgrade_sqlite(ctx: Any, conn: sqlite3.Connection, version: int) -> None:
    """Complete only missing fork steps under the caller's single SQLite transaction."""
    from tldw_Server_API.app.core.DB_Management.chacha.migrations import sqlite_steps

    history = incoming_sqlite_history(conn, version)
    if history == "joined":
        return
    if history == "chat_document":
        sqlite_steps._ensure_sqlite_workspace_catalogs(ctx, conn)
    if history == "checkpoint":
        for sql in RESEARCH_STUDY_SCHEMA:
            conn.execute(sql)
        sqlite_steps.install_persona_video_tables(conn)
    elif version == 87:
        sqlite_steps.install_persona_video_tables(conn)
    if history == "checkpoint" or version < 89:
        for sql in PERSONA_VIDEO_CONVERSION_SCHEMA:
            conn.execute(sql)
    if history == "checkpoint" or version < 90:
        sqlite_steps.install_conversation_scope_epoch(conn)
    if history == "checkpoint" or version < 91:
        sqlite_steps.install_workspace_tool_binding_revision(conn)
    for level, statements in (
        (87, (notes_sync_receipt_schema.TABLE_SQL,)),
        (88, notes_purge_schema.SQLITE),
        (89, (SQLITE_TABLE,)),
    ):
        if history in ("chat", "chat_document", "dev") or version < level:
            for sql in statements:
                conn.execute(sql)
    from tldw_Server_API.app.core.DB_Management.chacha import document_generator_schema, feedback_schema
    from tldw_Server_API.app.core.DB_Management.chacha.migrations.flashcard_sessions import (
        ensure_sqlite_review_session_scope,
    )
    from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import SINK_RECEIPT_DDL

    if not _review_undo_columns(conn):
        conn.execute("ALTER TABLE flashcard_reviews ADD COLUMN pre_review_state_json TEXT")
        conn.execute("ALTER TABLE flashcard_reviews ADD COLUMN deleted BOOLEAN NOT NULL DEFAULT 0")
    ensure_sqlite_review_session_scope(conn)
    conn.execute(SINK_RECEIPT_DDL)
    ctx.db.ensure_chat_grammars_table(connection=conn)
    feedback_schema.ensure_sqlite(ctx.db)
    document_generator_schema.ensure_document_schema(ctx.db)
    if version < 92 or history in ("chat", "joined_before_pins"):
        sqlite_steps.install_note_and_conversation_pins(conn)
    sqlite_history(conn, 93)
    if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise SchemaError("ChaCha sync history failed SQLite foreign key verification.")
    updated = conn.execute(
        "UPDATE db_schema_version SET version=93 WHERE schema_name=? AND version=?",
        (ctx.schema_name, version),
    )
    if updated.rowcount != 1:
        raise SchemaError("ChaCha SQLite history changed during migration.")
