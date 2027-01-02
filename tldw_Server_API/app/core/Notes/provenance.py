"""Notes response and local transaction boundaries for independent evidence."""

import sqlite3
from collections.abc import Callable
from typing import Any, overload

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendConnectionWrapper,
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import GuardedProductMutation
from tldw_Server_API.app.core.Sync.v2.notes_provenance_contract import (
    read_notes_provenance,
    retain_notes_provenance,
    strip_notes_provenance,
)

_LoadLocalNoteResult = Callable[[str, sqlite3.Connection | BackendConnectionWrapper], dict[str, Any]]
_LocalNoteFields = dict[str, Any] | Callable[[], dict[str, Any]]


def provenance_response(
    note: dict[str, Any], record: dict[str, Any] | None, *, supported: bool = True, portable: bool = False
) -> dict[str, Any]:
    """Project a retained child without treating editable markers as authority."""
    marker = read_notes_provenance(str(note.get("content") or ""))
    state = (
        "unsupported" if not supported else "absent" if record is None else "deleted" if record["deleted"] else "active"
    )
    payload = record["payload"] if state == "active" and record is not None else None
    note.update(
        knowledge_provenance_state=state,
        knowledge_provenance_version=record["version"] if record else 0 if supported else None,
        knowledge_provenance_hash=record["object_hash"] if record else None,
        knowledge_provenance=payload,
        knowledge_provenance_reconciliation=(
            "canonical_wins" if record and marker is not None and marker != payload else None
        ),
    )
    if portable:
        if state == "active":
            note["content"] = retain_notes_provenance(note["content"], payload)
        elif state == "deleted":
            note["content"] = strip_notes_provenance(note["content"])
    return note


@overload
def save_local_note(
    db: CharactersRAGDB,
    *,
    note_id: str | None,
    fields: _LocalNoteFields,
    expected_note_version: int | None = None,
    provenance: dict[str, Any] | None = None,
    expected_provenance_version: int | None = None,
    receipt_key: str | None = None,
    request_fingerprint: str | None = None,
    load_result: _LoadLocalNoteResult,
    restore: bool = False,
    product_guard: GuardedProductMutation | None = None,
) -> dict[str, Any]: ...


@overload
def save_local_note(
    db: CharactersRAGDB,
    *,
    note_id: str | None,
    fields: dict[str, Any],
    expected_note_version: int | None = None,
    provenance: dict[str, Any] | None = None,
    expected_provenance_version: int | None = None,
    receipt_key: str | None = None,
    request_fingerprint: str | None = None,
    load_result: None = None,
    restore: bool = False,
    product_guard: GuardedProductMutation | None = None,
) -> str: ...


def save_local_note(
    db: CharactersRAGDB,
    *,
    note_id: str | None,
    fields: _LocalNoteFields,
    expected_note_version: int | None = None,
    provenance: dict[str, Any] | None = None,
    expected_provenance_version: int | None = None,
    receipt_key: str | None = None,
    request_fingerprint: str | None = None,
    load_result: _LoadLocalNoteResult | None = None,
    restore: bool = False,
    product_guard: GuardedProductMutation | None = None,
) -> str | dict[str, Any]:
    """Commit the core note, child writes and acknowledgment on one owned checkout."""
    if provenance is None and load_result is None and product_guard is None and not callable(fields):
        if expected_note_version is None:
            created_id = db.add_note(note_id=note_id, **fields)
            if not created_id:
                raise CharactersRAGDBError("Note creation failed to return an ID.")
            return created_id
        if note_id is None or not db.update_note(
            note_id=note_id, update_data=fields, expected_version=expected_note_version
        ):
            raise ConflictError("Note version mismatch")
        return note_id
    result: str | dict[str, Any] | None = None
    try:
        with db._keyword_publication() as conn:
            if receipt_key is not None:
                if request_fingerprint is None or load_result is None:
                    raise ValueError("A local receipt requires a fingerprint and acknowledgment loader")
                replay = db.note_provenance_store.claim_receipt(receipt_key, request_fingerprint, conn)
                if replay is not None:
                    if not isinstance(replay, dict):
                        raise InputError("Invalid Knowledge provenance acknowledgment")
                    result = replay
                    return result
            # A matching receipt wins even if the parent has since changed or been deleted.
            if product_guard is not None:
                product_guard.require_identity("notes.note", note_id or "")
                product_guard.before(conn)
            note_fields = fields() if callable(fields) else fields
            if expected_note_version is None:
                note_id = db.add_note(note_id=note_id, **note_fields, conn=conn)
            elif note_id is None or not db.update_note(note_id, note_fields, expected_note_version, conn=conn):
                raise ConflictError("Note version mismatch")
            if not note_id:
                raise CharactersRAGDBError("Note creation failed to return an ID.")
            if provenance is not None:
                if expected_provenance_version is None:
                    raise InputError("Invalid Knowledge provenance version")
                db.note_provenance_store.put(note_id, provenance, expected_provenance_version, conn=conn, restore=restore)
            if product_guard is not None and product_guard.after is not None:
                product_guard.after(conn, note_id)
            if load_result is None:
                result = note_id
            else:
                response = load_result(note_id, conn)
                if not isinstance(response, dict):
                    raise InputError("Invalid Knowledge provenance acknowledgment")
                if receipt_key is not None and request_fingerprint is not None:
                    db.note_provenance_store.complete_receipt(receipt_key, request_fingerprint, response, conn)
                result = response
            return result
    except KeywordPublicationCommittedCleanupError:
        if result is None:
            raise
        logger.warning("Local Notes save committed but database checkout cleanup failed")
        return result
    except (sqlite3.Error, BackendDatabaseError, CharactersRAGDBError) as exc:
        # ChaCha may wrap driver details; leave semantic conflicts and settlement diagnostics intact.
        if isinstance(exc, CharactersRAGDBError) and (
            isinstance(exc, ConflictError) or not isinstance(exc.__cause__, (sqlite3.Error, BackendDatabaseError))
        ):
            raise
        raise CharactersRAGDBError("Failed to save local note.") from None
