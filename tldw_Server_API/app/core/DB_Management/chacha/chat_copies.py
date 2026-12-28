"""Erase chat text that other ChaCha tables keep without a cascading link to its chat.

Docs/Design/chat-erasure-inventory.md lists every table with its decision, including the ones kept.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_limits import (
    TRANSCRIPT_LOCK,
    transcript_lock_keys,
)

# Only persona sessions write these types. Other memories without a chat can be typed by the user.
_PERSONA_TURNS = "memory_type IN ('summary','usage_event')"
# Table, column naming the chat, and the rows an account erasure also removes when no chat is named.
_COPIES = (
    # An import can store a chat's document without the chat. Watchlist briefings name no chat and stay.
    (
        "generated_documents",
        "conversation_id",
        "conversation_id IS NULL AND provider <> 'watchlists' "
        "AND REPLACE(COALESCE(metadata, ''), '\"output_id\"', '') = COALESCE(metadata, '')",
    ),
    ("generation_jobs", "conversation_id", "conversation_id IS NULL"),
    ("chat_macro_runs", "conversation_id", "conversation_id IS NULL"),
    ("buddy_turns", "conversation_id", None),
    ("voice_sessions", "conversation_id", "conversation_id IS NULL"),
    ("dictionary_transform_activity", "chat_id", "chat_id IS NULL"),
    ("persona_memory_entries", "source_conversation_id", _PERSONA_TURNS),
)
_OWNER_COLUMNS = {
    "generated_documents": "client_id",
    "generation_jobs": "client_id",
    "native_chat_operations": "client_id",
    "research_chat_chunks": "owner_id",
    "research_studio_chunks": "owner_id",
    "sync_log": "client_id",
}
# SQLite keeps no owner on these. PostgreSQL finds a dictionary's owner through the dictionary.
_OWNERLESS_IN_SQLITE = {"generated_documents", "generation_jobs", "dictionary_transform_activity"}
# A stored fork request holds the new chat's title. The key stays used, so a replay cannot make the chat again.
_REDACT_FORKS = (
    "UPDATE native_chat_operations SET state = 'gone', canonical_request_json = NULL, result_json = NULL, "
    "terminal_reason = COALESCE(terminal_reason, 'child_deleted'), updated_at = ? WHERE "
)
# The header stays, as when a transcript expires, so an old session cannot publish it again.
_UNLINKED_LAST = (
    "UPDATE persona_session_transcripts SET turns_json = '[]', turn_count = 0, revision = revision + 1 "
    "WHERE turn_count > 0 AND "
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _has(execute: Callable[..., Any], table: str, *, postgres: bool) -> bool:
    """Old SQLite files, and tables created on first use, can be absent."""
    result = execute(
        "SELECT 1 FROM pg_class WHERE oid = to_regclass(?)"
        if postgres
        else "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    )
    return bool(result.rows) if hasattr(result, "rows") else result.fetchone() is not None


def _mine(execute: Callable[..., Any], table: str, owner: str, *, postgres: bool) -> tuple[str, tuple[str, ...]]:
    """Name the owner on shared PostgreSQL tables. In a SQLite file spare only owners that startup receipts prove.

    A SQLite library belongs to one person, whose rows can carry old device labels.
    """
    column = f"CAST({_OWNER_COLUMNS.get(table, 'user_id')} AS TEXT)"
    if postgres:
        if table == "dictionary_transform_activity":
            return "dictionary_id IN (SELECT id FROM chat_dictionaries WHERE client_id = ?)", (owner,)
        return f"{column} = ?", (owner,)
    if table in _OWNERLESS_IN_SQLITE or not _has(execute, "workspace_chat_startup_receipts", postgres=False):
        return "1 = 1", ()
    return (
        f"{column} NOT IN (SELECT owner_user_id FROM workspace_chat_startup_receipts WHERE owner_user_id <> ?)",  # nosec B608 - fixed SQL
        (owner,),
    )


def lock_workspace_copies(execute: Callable[..., Any], owner: str, workspace_id: str) -> None:
    """On PostgreSQL lock these rows before their workspace, in the order that a retried fork and a Buddy turn use."""
    for query in (
        "SELECT 1 FROM native_chat_operations WHERE client_id = ? AND workspace_id = ? "
        "ORDER BY operation_kind, operation_id FOR UPDATE",
        "SELECT 1 FROM buddy_turns WHERE user_id = ? AND workspace_id = ? ORDER BY id FOR UPDATE",
    ):
        execute(query, (owner, workspace_id))


def lock_copies(execute: Callable[..., Any], owner: str) -> None:
    """On PostgreSQL lock these rows before their chats, in the order that forks, ratings and Buddy turns use.

    A row added after this can still deadlock. PostgreSQL then stops one side, and the erasure can be run again.
    """
    for query in (
        "SELECT 1 FROM native_chat_operations WHERE client_id = ? ORDER BY operation_kind, operation_id FOR UPDATE",
        "SELECT 1 FROM feedback_idempotency WHERE feedback_id IN (SELECT f.id FROM conversation_feedback f "
        "JOIN conversations c ON c.id = f.conversation_id WHERE c.client_id = ?) ORDER BY dedupe_key FOR UPDATE",
        "SELECT 1 FROM buddy_turns WHERE user_id = ? ORDER BY id FOR UPDATE",
    ):
        execute(query, (owner,))
    # A persona turn reads its transcript under this lock and writes all of it back, erased turns included.
    execute(TRANSCRIPT_LOCK, transcript_lock_keys(owner))


def erase_linked_copies(
    execute: Callable[..., Any], owner: str, *, postgres: bool = False, ids: list[str] | None = None
) -> None:
    """Remove the copies of some chats before the chats go. SQLite reads the ids from the dsr_chats table."""
    chats, chat_params = ("SELECT unnest(?::text[])", (ids,)) if postgres else ("SELECT id FROM dsr_chats", ())
    if _has(execute, "feedback_idempotency", postgres=postgres):
        execute(
            "DELETE FROM feedback_idempotency WHERE feedback_id IN "
            f"(SELECT id FROM conversation_feedback WHERE conversation_id IN ({chats}))",  # nosec B608 - fixed SQL
            chat_params,
        )
    for table, link, _ in _COPIES:
        if _has(execute, table, postgres=postgres):
            mine, mine_params = _mine(execute, table, owner, postgres=postgres) if postgres else ("1 = 1", ())
            execute(f"DELETE FROM {table} WHERE {mine} AND {link} IN ({chats})", (*mine_params, *chat_params))  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, mine_params = (
            _mine(execute, "native_chat_operations", owner, postgres=postgres) if postgres else ("1 = 1", ())
        )
        execute(
            # A fork that outlives its source keeps its receipt.
            f"{_REDACT_FORKS}{mine} AND COALESCE(child_conversation_id, source_conversation_id) IN ({chats})",
            (_now(), *mine_params, *chat_params),
        )
    if _has(execute, "conversation_clusters", postgres=postgres):
        # A cluster is titled with its chats' topic. Another chat in it keeps it. PostgreSQL row security can hide
        # another owner's chat here. Their next clustering then writes the shared row again.
        execute(
            "DELETE FROM conversation_clusters WHERE cluster_id IN "
            f"(SELECT cluster_id FROM conversations WHERE id IN ({chats})) AND NOT EXISTS "  # nosec B608 - fixed SQL
            "(SELECT 1 FROM conversations c WHERE c.cluster_id = conversation_clusters.cluster_id "
            f"AND c.id NOT IN ({chats}))",
            (*chat_params, *chat_params),
        )


def erase_persona_turns(execute: Callable[..., Any], owner: str, chat_id: str, *, postgres: bool = False) -> None:
    """Remove what the persona sessions of one chat kept. Those rows name the session, and it forgets the chat."""
    sessions = "SELECT id FROM persona_sessions WHERE conversation_id = ?"
    if postgres:
        execute(TRANSCRIPT_LOCK, transcript_lock_keys(owner))
    for table, erase in (
        ("persona_memory_entries", f"DELETE FROM persona_memory_entries WHERE {_PERSONA_TURNS} AND "),  # nosec B608 - fixed SQL
        ("persona_session_transcripts", _UNLINKED_LAST),
    ):
        if _has(execute, table, postgres=postgres):
            mine, params = _mine(execute, table, owner, postgres=postgres) if postgres else ("1 = 1", ())
            execute(f"{erase}{mine} AND session_id IN ({sessions})", (*params, chat_id))


def erase_staged_files(
    execute: Callable[..., Any], owner: str, *, studio: bool = False, postgres: bool = False
) -> None:
    """Remove pieces of files that a device never finished sending. They expire only when the owner sends another.

    They name no workspace, but only workspace chats and, with studio, workspace artifacts have them.
    """
    for table in ("research_chat_chunks", *(("research_studio_chunks",) if studio else ())):
        if _has(execute, table, postgres=postgres):
            mine, params = _mine(execute, table, owner, postgres=postgres)
            execute(f"DELETE FROM {table} WHERE {mine}", params)  # nosec B608 - fixed SQL


def erase_unlinked_copies(execute: Callable[..., Any], owner: str, *, postgres: bool = False) -> None:
    """After an owner's chats are gone, remove copies that name no chat or one deleted earlier."""
    for table, link, unlinked in _COPIES:
        if _has(execute, table, postgres=postgres):
            mine, params = _mine(execute, table, owner, postgres=postgres)
            gone = f"({link} IS NOT NULL AND {link} NOT IN (SELECT id FROM conversations))"  # nosec B608 - fixed SQL
            execute(f"DELETE FROM {table} WHERE {mine} AND ({gone} OR ({unlinked or '1 = 0'}))", params)  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, params = _mine(execute, "native_chat_operations", owner, postgres=postgres)
        execute(
            # Deleting a fork for good marks it gone but keeps its request, so check the text and not only the state.
            f"{_REDACT_FORKS}{mine} AND (state <> 'gone' OR canonical_request_json IS NOT NULL "  # nosec B608 - fixed SQL
            "OR result_json IS NOT NULL) AND NOT EXISTS (SELECT 1 FROM conversations c "
            "WHERE c.id = COALESCE(child_conversation_id, source_conversation_id))",
            (_now(), *params),
        )
    if _has(execute, "sync_log", postgres=postgres):
        # Deleting a chat for good leaves its snapshots. Events without content stay, as for the chats erased now.
        mine, params = _mine(execute, "sync_log", owner, postgres=postgres)
        # On PostgreSQL either Media or ChaCha can have created the shared table.
        by_uuid = postgres and not execute(
            "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('sync_log') AND attname = 'entity_id' "
            "AND NOT attisdropped",
            (),
        ).rows
        ref = "entity_uuid" if by_uuid else "entity_id"
        for table in ("conversations", "messages"):
            execute(
                f"DELETE FROM sync_log WHERE {mine} AND entity = '{table}' AND operation IN ('create', 'update') "  # nosec B608 - fixed SQL
                f"AND NOT EXISTS (SELECT 1 FROM {table} t WHERE t.id = sync_log.{ref})",
                params,
            )
    if _has(execute, "feedback_idempotency", postgres=postgres):
        # These rows name no owner. On a shared database remove only the expired ones, as the next rating would.
        execute(
            "DELETE FROM feedback_idempotency WHERE created_at < CURRENT_TIMESTAMP - INTERVAL '300 seconds'"
            if postgres
            else "DELETE FROM feedback_idempotency WHERE feedback_id IS NULL "
            "OR feedback_id NOT IN (SELECT id FROM conversation_feedback)",
            (),
        )
    if not postgres and _has(execute, "conversation_clusters", postgres=False):
        # Renaming a chat leaves its old topic behind. A shared PostgreSQL row does not say whose topic it was.
        execute(
            "DELETE FROM conversation_clusters WHERE cluster_id NOT IN "
            "(SELECT cluster_id FROM conversations WHERE cluster_id IS NOT NULL)",
            (),
        )
    if _has(execute, "persona_session_transcripts", postgres=postgres):
        mine, params = _mine(execute, "persona_session_transcripts", owner, postgres=postgres)
        execute(f"{_UNLINKED_LAST}{mine}", params)
    erase_staged_files(execute, owner, postgres=postgres)
    if not postgres:
        refill_chat_search(execute)


def refill_chat_search(execute: Callable[..., Any]) -> None:
    """Empty SQLite's chat search indexes and fill them from the chats that are left, as their triggers do.

    An index keeps deleted words with their positions. Its 'optimize' command can keep them too, and 'rebuild' would
    add chats that are in the trash.

    This reads every chat that is left in one transaction, so other writers to the file wait meanwhile: 100,000 messages
    of 80 words took 42 seconds on a busy machine. It runs even if nothing was erased, because an earlier run can have
    stopped before it.
    """
    for index, table, column, also in (
        # The triggers count a message without text too. Leaving it out would make its later deletion fail.
        ("messages_fts", "messages", "content", ""),
        ("conversations_fts", "conversations", "title", " AND title IS NOT NULL"),
    ):
        if _has(execute, index, postgres=False):
            execute(f"INSERT INTO {index}({index}) VALUES ('delete-all')", ())  # nosec B608 - fixed names
            execute(
                f"INSERT INTO {index}(rowid, {column}) SELECT rowid, {column} FROM {table} "  # nosec B608 - fixed names
                f"WHERE deleted = 0{also}",
                (),
            )


def erase_workspace_copies(
    execute: Callable[..., Any], owner: str, workspace_id: str, *, postgres: bool = False
) -> None:
    """Remove copies that name a workspace but no chat of it."""
    for table in ("chat_macro_runs", "buddy_turns"):
        if _has(execute, table, postgres=postgres):
            mine, params = _mine(execute, table, owner, postgres=postgres)
            execute(f"DELETE FROM {table} WHERE {mine} AND workspace_id = ?", (*params, workspace_id))  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, params = _mine(execute, "native_chat_operations", owner, postgres=postgres)
        execute(f"{_REDACT_FORKS}{mine} AND workspace_id = ?", (_now(), *params, workspace_id))
