"""Erase chat text that other ChaCha tables keep without a cascading link to its chat.

Notes and flashcards made from a chat are kept: they have their own erasure categories.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Table, column naming the chat, and the rows an account erasure also removes when no chat is named.
# Generated documents without a chat are briefings. Memories without one can be typed by the user.
_COPIES = (
    ("generated_documents", "conversation_id", None),
    ("generation_jobs", "conversation_id", "conversation_id IS NULL"),
    ("chat_macro_runs", "conversation_id", "conversation_id IS NULL"),
    ("buddy_turns", "conversation_id", None),
    ("voice_sessions", "conversation_id", "conversation_id IS NULL"),
    ("dictionary_transform_activity", "chat_id", "chat_id IS NULL"),
    # Only persona sessions write these types: their turns, and the same turns copied from the older store.
    (
        "persona_memory_entries",
        "source_conversation_id",
        "memory_type IN ('summary','usage_event','legacy_semantic','legacy_usage_event')",
    ),
)
_OWNERS = {
    "generated_documents": "client_id = ?",
    "generation_jobs": "client_id = ?",
    "dictionary_transform_activity": "dictionary_id IN (SELECT id FROM chat_dictionaries WHERE client_id = ?)",
}
# A stored fork request holds the new chat's title. The key stays used, so a replay cannot make the chat again.
_REDACT_FORKS = (
    "UPDATE native_chat_operations SET state = 'gone', canonical_request_json = NULL, result_json = NULL, "
    "terminal_reason = COALESCE(terminal_reason, 'child_deleted') WHERE "
)


def _has(execute: Callable[..., Any], table: str, *, postgres: bool) -> bool:
    """Old SQLite files, and tables created on first use, can be absent."""
    result = execute(
        "SELECT 1 FROM pg_class WHERE oid = to_regclass(?)"
        if postgres
        else "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    )
    return bool(result.rows) if hasattr(result, "rows") else result.fetchone() is not None


def _mine(table: str, pg_owner: str | None) -> tuple[str, tuple[str, ...]]:
    """A SQLite file has one owner. Shared PostgreSQL tables need the owner named."""
    if pg_owner is None:
        return "1 = 1", ()
    return _OWNERS.get(table, "CAST(user_id AS TEXT) = ?"), (pg_owner,)


def erase_linked_copies(
    execute: Callable[..., Any], *, pg_owner: str | None = None, ids: list[str] | None = None
) -> None:
    """Remove the copies of some chats before the chats go. SQLite reads the ids from the dsr_chats table."""
    postgres = pg_owner is not None
    chats, chat_params = ("SELECT unnest(?::text[])", (ids,)) if postgres else ("SELECT id FROM dsr_chats", ())
    if _has(execute, "feedback_idempotency", postgres=postgres):
        execute(
            "DELETE FROM feedback_idempotency WHERE feedback_id IN "
            f"(SELECT id FROM conversation_feedback WHERE conversation_id IN ({chats}))",  # nosec B608 - fixed SQL
            chat_params,
        )
    for table, link, _ in _COPIES:
        if _has(execute, table, postgres=postgres):
            mine, owner = _mine(table, pg_owner)
            execute(f"DELETE FROM {table} WHERE {mine} AND {link} IN ({chats})", (*owner, *chat_params))  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, owner = ("client_id = ?", (pg_owner,)) if postgres else ("1 = 1", ())
        execute(
            # A fork that outlives its source keeps its receipt.
            f"{_REDACT_FORKS}{mine} AND COALESCE(child_conversation_id, source_conversation_id) IN ({chats})",
            (*owner, *chat_params),
        )
    if _has(execute, "conversation_clusters", postgres=postgres):
        # A cluster is titled with its chats' topic. Another chat in it, of any owner, keeps it.
        execute(
            "DELETE FROM conversation_clusters WHERE cluster_id IN "
            f"(SELECT cluster_id FROM conversations WHERE id IN ({chats})) AND NOT EXISTS "  # nosec B608 - fixed SQL
            "(SELECT 1 FROM conversations c WHERE c.cluster_id = conversation_clusters.cluster_id "
            f"AND c.id NOT IN ({chats}))",
            (*chat_params, *chat_params),
        )


def erase_unlinked_copies(execute: Callable[..., Any], *, pg_owner: str | None = None) -> None:
    """After an owner's chats are gone, remove copies that name no chat or one deleted earlier."""
    postgres = pg_owner is not None
    for table, link, unlinked in _COPIES:
        if _has(execute, table, postgres=postgres):
            mine, owner = _mine(table, pg_owner)
            gone = f"({link} IS NOT NULL AND {link} NOT IN (SELECT id FROM conversations))"  # nosec B608 - fixed SQL
            execute(f"DELETE FROM {table} WHERE {mine} AND ({gone} OR {unlinked or '1 = 0'})", owner)  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, owner = ("client_id = ?", (pg_owner,)) if postgres else ("1 = 1", ())
        execute(
            f"{_REDACT_FORKS}{mine} AND NOT EXISTS (SELECT 1 FROM conversations c "  # nosec B608 - fixed SQL
            "WHERE c.id = COALESCE(child_conversation_id, source_conversation_id))",
            owner,
        )
    if _has(execute, "persona_session_transcripts", postgres=postgres):
        # The header stays, as when a transcript expires, so an old session cannot publish it again.
        mine, owner = _mine("persona_session_transcripts", pg_owner)
        execute(
            "UPDATE persona_session_transcripts SET turns_json = '[]', turn_count = 0, revision = revision + 1 "
            f"WHERE turn_count > 0 AND {mine}",  # nosec B608 - fixed SQL
            owner,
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


def erase_workspace_copies(execute: Callable[..., Any], workspace_id: str, *, pg_owner: str | None = None) -> None:
    """Remove copies that name a workspace but no chat of it."""
    postgres = pg_owner is not None
    for table in ("chat_macro_runs", "buddy_turns"):
        if _has(execute, table, postgres=postgres):
            mine, owner = _mine(table, pg_owner)
            execute(f"DELETE FROM {table} WHERE {mine} AND workspace_id = ?", (*owner, workspace_id))  # nosec B608
    if _has(execute, "native_chat_operations", postgres=postgres):
        mine, owner = ("client_id = ?", (pg_owner,)) if postgres else ("1 = 1", ())
        execute(f"{_REDACT_FORKS}{mine} AND workspace_id = ?", (*owner, workspace_id))
