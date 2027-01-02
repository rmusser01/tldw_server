"""
Persona memory integration helpers.

This module wires persona session activity to the per-user personalization DB
when personalization is enabled and the user has opted in.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
)
from tldw_Server_API.app.core.DB_Management.Personalization_DB import (
    PersonalizationDB,
    SemanticMemory,
    UsageEvent,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.feature_flags import is_personalization_enabled

_CUTOVER_RECORD_PREFIX = "pm1_"
_DEFAULT_PERSONA_MEMORY_READ_MODE = "legacy_only"
_DEFAULT_PERSONA_MEMORY_WRITE_MODE = "legacy_only"
_ALLOWED_PERSONA_MEMORY_READ_MODES = {
    "legacy_only",
    "chacha_only",
    "chacha_first_fallback_legacy",
}
_ALLOWED_PERSONA_MEMORY_WRITE_MODES = {
    "legacy_only",
    "chacha_only",
    "dual_write",
}
_DEFAULT_PERSONA_TOOL_OUTCOME_SUMMARY_MAX_CHARS = 2_048
_TRUNCATION_SUFFIX = "... [truncated]"


@dataclass
class RetrievedMemory:
    content: str
    memory_id: str | None = None


@dataclass(frozen=True)
class PersonaTurnWriteResult:
    """Per-destination acknowledgements. None means a write was not requested."""

    turn_id: str
    legacy_ok: bool | None = None
    chacha_ok: bool | None = None

    @property
    def partial(self) -> bool:
        return (self.legacy_ok, self.chacha_ok) in ((True, False), (False, True))

    @property
    def persisted(self) -> bool:
        outcomes = (self.legacy_ok, self.chacha_ok)
        return True in outcomes and False not in outcomes


@dataclass
class PersonaMemoryBackfillResult:
    processed_semantic: int
    inserted_semantic: int
    skipped_semantic: int
    processed_usage_events: int
    inserted_usage_events: int
    skipped_usage_events: int
    next_checkpoint: dict[str, int | list[str]]
    completed: bool


def _normalize_personalization_user_id(user_id: str) -> str:
    raw = str(user_id or "").strip()
    if not raw:
        raise ValueError("user_id is required")
    if raw.isdigit():
        return str(int(raw))
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return str(int.from_bytes(digest, byteorder="big", signed=False))


def _get_db_for_user(user_id: str) -> tuple[PersonalizationDB, str]:
    normalized_user_id = _normalize_personalization_user_id(user_id)
    return PersonalizationDB.for_user(normalized_user_id), normalized_user_id


def _open_chacha_db_for_user(user_id: str) -> tuple[CharactersRAGDB, str]:
    normalized_user_id = _normalize_personalization_user_id(user_id)
    db_path = DatabasePaths.get_chacha_db_path(normalized_user_id)
    return (
        CharactersRAGDB(str(db_path), client_id=normalized_user_id, owner_user_id=normalized_user_id),
        normalized_user_id,
    )


def _is_profile_opted_in(db: PersonalizationDB, normalized_user_id: str) -> bool:
    profile = db.get_or_create_profile(normalized_user_id)
    return bool(profile.get("enabled", 0))


def _coerce_flag_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    candidate = str(value).strip().lower()
    if candidate in {"1", "true", "yes", "on", "enabled"}:
        return True
    if candidate in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _normalize_namespace_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _persistent_scope_fallback_namespace_from_session(session_id: str | None) -> str | None:
    normalized_session_id = _normalize_namespace_value(session_id)
    if not normalized_session_id:
        return None
    digest = hashlib.sha256(normalized_session_id.encode("utf-8")).hexdigest()[:24]
    return f"persistent_fallback_sid_{digest}"


def _legacy_persistent_scope_namespace_for_persona(
    *,
    normalized_user_id: str,
    persona_id: str | None,
) -> str | None:
    normalized_persona_id = _normalize_namespace_value(persona_id)
    if not normalized_persona_id:
        return None
    digest = hashlib.sha256(
        f"{normalized_user_id}:{normalized_persona_id}".encode("utf-8")
    ).hexdigest()[:24]
    return f"persistent_legacy_pid_{digest}"


def _resolve_persona_memory_namespace(
    *,
    runtime_mode: str | None,
    scope_snapshot_id: str | None,
    session_id: str | None,
) -> tuple[str | None, str | None]:
    mode = str(runtime_mode or "").strip().lower()
    normalized_scope_snapshot_id = _normalize_namespace_value(scope_snapshot_id)
    normalized_session_id = _normalize_namespace_value(session_id)
    if mode == "persistent_scoped":
        if normalized_scope_snapshot_id:
            return normalized_scope_snapshot_id, None
        return _persistent_scope_fallback_namespace_from_session(normalized_session_id), None
    if mode == "session_scoped":
        return normalized_scope_snapshot_id, normalized_session_id
    return normalized_scope_snapshot_id, None


def _truncate_text(value: Any, *, max_chars: int) -> str:
    text = str(value or "")
    safe_limit = max(1, int(max_chars))
    if len(text) <= safe_limit:
        return text
    if safe_limit <= len(_TRUNCATION_SUFFIX):
        return text[:safe_limit]
    return f"{text[: safe_limit - len(_TRUNCATION_SUFFIX)]}{_TRUNCATION_SUFFIX}"


def _summarize_retention_value(value: Any) -> tuple[str, int | None, int | None, str]:
    value_type = type(value).__name__
    if value is None:
        return value_type, 0, None, "na"
    if isinstance(value, str):
        digest = hashlib.sha1(value.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, len(value), None, digest
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        digest = hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]
        return value_type, len(raw), None, digest
    if isinstance(value, dict):
        signature = f"dict:{len(value)}"
        digest = hashlib.sha1(signature.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, None, len(value), digest
    if isinstance(value, (list, tuple, set)):
        signature = f"{value_type}:{len(value)}"
        digest = hashlib.sha1(signature.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, None, len(value), digest
    text = str(value)
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return value_type, len(text), None, digest


def _get_persona_tool_outcome_summary_max_chars() -> int:
    try:
        candidate = int(
            settings.get(
                "PERSONA_TOOL_OUTCOME_SUMMARY_MAX_CHARS",
                _DEFAULT_PERSONA_TOOL_OUTCOME_SUMMARY_MAX_CHARS,
            )
        )
    except Exception:
        candidate = _DEFAULT_PERSONA_TOOL_OUTCOME_SUMMARY_MAX_CHARS
    return max(256, min(candidate, 16_384))


def _summarize_tool_outcome_payload(outcome: dict[str, Any]) -> str:
    payload = dict(outcome or {})
    output_value = payload.get("output")
    if "output" not in payload:
        output_value = payload.get("result")
    output_type, output_char_count, output_item_count, output_digest = _summarize_retention_value(output_value)
    error_text = str(payload.get("error") or "").strip()
    error_digest = (
        hashlib.sha1(error_text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        if error_text
        else "na"
    )
    summary = {
        "ok": bool(payload.get("ok", False)),
        "reason_code": str(payload.get("reason_code") or ""),
        "output_type": output_type,
        "output_char_count": output_char_count,
        "output_item_count": output_item_count,
        "output_digest": output_digest,
        "error_present": bool(error_text),
        "error_char_count": len(error_text),
        "error_digest": error_digest,
    }
    serialized = json.dumps(summary, ensure_ascii=True, sort_keys=True)
    return _truncate_text(serialized, max_chars=_get_persona_tool_outcome_summary_max_chars())


def _get_persona_memory_read_mode() -> str:
    try:
        candidate = str(settings.get("PERSONA_MEMORY_READ_MODE", _DEFAULT_PERSONA_MEMORY_READ_MODE)).strip().lower()
    except Exception:
        candidate = _DEFAULT_PERSONA_MEMORY_READ_MODE
    if candidate in _ALLOWED_PERSONA_MEMORY_READ_MODES:
        return candidate
    return _DEFAULT_PERSONA_MEMORY_READ_MODE


def _get_persona_memory_write_mode() -> str:
    try:
        candidate = str(settings.get("PERSONA_MEMORY_WRITE_MODE", _DEFAULT_PERSONA_MEMORY_WRITE_MODE)).strip().lower()
    except Exception:
        candidate = _DEFAULT_PERSONA_MEMORY_WRITE_MODE
    if candidate in _ALLOWED_PERSONA_MEMORY_WRITE_MODES:
        return candidate
    return _DEFAULT_PERSONA_MEMORY_WRITE_MODE


def _ensure_persona_profile_for_memory(
    chacha_db: CharactersRAGDB,
    *,
    user_id: str,
    persona_id: str,
) -> bool:
    profile = chacha_db.get_persona_profile(persona_id, user_id=user_id, include_deleted=False)
    if profile is not None:
        return True
    try:
        _ = chacha_db.create_persona_profile(
            {
                "id": str(persona_id),
                "user_id": str(user_id),
                "name": f"Persona {persona_id}",
                "mode": "session_scoped",
                "system_prompt": "",
                "is_active": True,
            }
        )
        return True
    except ConflictError:
        profile = chacha_db.get_persona_profile(persona_id, user_id=user_id, include_deleted=False)
        return profile is not None
    except (CharactersRAGDBError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("persona memory profile ensure skipped: {}", exc)
        return False


def _write_legacy_persona_turn(
    *, db: PersonalizationDB, user_id: str, payload: dict[str, Any], summary: str, record_id: str | None
) -> bool:
    tags = ["persona", payload["role"]]
    metadata = dict(payload["metadata"])
    for key in ("persona_id", "turn_type", "content_length"):
        metadata[key] = payload[key]
    if record_id:
        # Keep enough provenance to recover the original namespace on a later backfill.
        metadata["_persona_cutover"] = payload
    event = UsageEvent(
        user_id=user_id, type="persona.turn", resource_id=payload["session_id"], tags=tags, metadata=metadata
    )
    memory = None
    if summary:
        memory = SemanticMemory(user_id=user_id, content=summary, tags=[*tags, payload["persona_id"]])
    if record_id:
        return db.write_persona_turn_once(record_id, event, memory)
    db.insert_usage_event(event)
    if memory:
        db.add_semantic_memory(memory)
    return True


def _turn_entry(
    user_id: str, payload: dict[str, Any], record_id: str | None, *, summary: str | None = None
) -> dict[str, Any]:
    """Use the same identity and representation for live delivery and backfill."""
    entry = {
        "persona_id": payload["persona_id"],
        "user_id": user_id,
        "memory_type": "summary" if summary else "usage_event",
        "content": summary or json.dumps(payload, ensure_ascii=True, sort_keys=True),
        "scope_snapshot_id": payload["scope_snapshot_id"] or None,
        "session_id": payload["namespace_session_id"] or None,
        "salience": 0.5 if summary else 0.0,
    }
    if record_id:
        source = "legacy_semantic" if summary else "legacy_usage_event"
        entry["id"] = _deterministic_backfill_entry_id(source, user_id, payload["persona_id"], record_id)
    return entry


def _missing_turn_entries(db: CharactersRAGDB, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept only matching owned copies. Never overwrite edits or resurrect deleted memories."""
    missing = []
    for entry in entries:
        existing = db.persona_state_store.get_persona_memory_entry_by_id(
            entry_id=entry["id"], user_id=entry["user_id"], persona_id=entry["persona_id"], include_deleted=True
        )
        if existing is None:
            missing.append(entry)
        elif any(existing[key] != entry[key] for key in ("memory_type", "content", "scope_snapshot_id", "session_id")):
            raise ValueError("Persona turn differs from the stored copy")
    return missing


def _write_chacha_persona_turn(
    *, user_id: str, normalized_user_id: str, payload: dict[str, Any], summary: str, record_id: str | None
) -> bool:
    chacha_db, _ = _open_chacha_db_for_user(user_id)
    try:
        if not _ensure_persona_profile_for_memory(
            chacha_db, user_id=normalized_user_id, persona_id=payload["persona_id"]
        ):
            return False
        entries = [_turn_entry(normalized_user_id, payload, record_id)]
        if summary:
            entries.append(_turn_entry(normalized_user_id, payload, record_id, summary=summary))
        if not record_id:
            for entry in entries:
                chacha_db.add_persona_memory_entry(entry)
            return True

        missing = _missing_turn_entries(chacha_db, entries)
        if missing:
            try:
                chacha_db.persona_state_store.add_persona_memory_entries(missing)
            except Exception as exc:
                # A concurrent replay may have committed since our read.
                if not _is_unique_entry_conflict(exc) or _missing_turn_entries(chacha_db, entries):
                    raise
        return True
    finally:
        try:
            chacha_db.close_all_connections()
            chacha_db.close_connection()
        except Exception:
            logger.debug("persona chacha memory close skipped")


def _read_legacy_memories(
    *,
    user_id: str,
    normalized_user_id: str,
    query_text: str,
    top_k: int,
) -> list[RetrievedMemory]:
    db = PersonalizationDB.for_user(normalized_user_id)
    safe_top_k = max(1, min(int(top_k), 10))
    query = str(query_text or "").strip() or None
    items, _ = db.list_semantic_memories(
        user_id=normalized_user_id,
        q=query,
        limit=safe_top_k,
        offset=0,
    )
    if not items and query:
        items, _ = db.list_semantic_memories(
            user_id=normalized_user_id,
            q=None,
            limit=safe_top_k,
            offset=0,
        )
    out: list[RetrievedMemory] = []
    for item in items:
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        memory_id = item.get("id")
        out.append(
            RetrievedMemory(
                content=content,
                memory_id=(str(memory_id) if memory_id is not None else None),
            )
        )
    return out


def _read_chacha_memories(
    *,
    user_id: str,
    normalized_user_id: str,
    persona_id: str | None,
    query_text: str,
    top_k: int,
    runtime_mode: str | None,
    scope_snapshot_id: str | None,
    session_id: str | None,
) -> list[RetrievedMemory]:
    chacha_db = None
    try:
        chacha_db, _ = _open_chacha_db_for_user(user_id)
        normalized_runtime_mode = str(runtime_mode or "").strip().lower()
        normalized_persona_id = str(persona_id).strip() if persona_id else None
        missing_scope_requested = (
            normalized_runtime_mode == "persistent_scoped"
            and _normalize_namespace_value(scope_snapshot_id) is None
        )
        namespace_scope_snapshot_id, namespace_session_id = _resolve_persona_memory_namespace(
            runtime_mode=normalized_runtime_mode,
            scope_snapshot_id=scope_snapshot_id,
            session_id=session_id,
        )
        if normalized_runtime_mode == "persistent_scoped" and not namespace_scope_snapshot_id:
            return []
        if normalized_runtime_mode == "session_scoped" and not namespace_session_id:
            return []

        namespaces = [(namespace_scope_snapshot_id, namespace_session_id)]
        if missing_scope_requested and normalized_persona_id:
            legacy_scope = _legacy_persistent_scope_namespace_for_persona(
                normalized_user_id=normalized_user_id, persona_id=normalized_persona_id
            )
            if legacy_scope:
                if not chacha_db.persona_state_store.list_persona_memory_entries(
                    user_id=normalized_user_id,
                    persona_id=normalized_persona_id,
                    scope_snapshot_id=legacy_scope,
                    limit=1,
                ):
                    chacha_db.persona_state_store.backfill_persona_memory_scope_namespace(
                        user_id=normalized_user_id,
                        persona_id=normalized_persona_id,
                        scope_snapshot_id=legacy_scope,
                        require_missing_session_id=True,
                    )
                namespaces.append((legacy_scope, None))

        limit = max(1, min(int(top_k), 10))
        query = str(query_text or "").strip()
        # Try all namespaces for a literal match before falling back to recent memories.
        for term in (query, None) if query else (None,):
            rows: list[dict[str, Any]] = []
            for scope, session in namespaces:
                rows.extend(
                    chacha_db.persona_state_store.list_persona_memory_entries(
                        user_id=normalized_user_id,
                        persona_id=normalized_persona_id,
                        scope_snapshot_id=scope,
                        session_id=session,
                        retrievable_only=True,
                        content_query=term,
                        limit=limit - len(rows),
                    )
                )
                if len(rows) >= limit:
                    break
            if rows:
                return [RetrievedMemory(content=row["content"].strip(), memory_id=row["id"]) for row in rows]
        return []
    except (CharactersRAGDBError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("persona chacha memory retrieval skipped: {}", exc)
        return []
    finally:
        if chacha_db is not None:
            try:
                chacha_db.close_all_connections()
                chacha_db.close_connection()
            except Exception as close_exc:
                logger.debug("persona chacha memory close skipped: {}", close_exc)


def _deterministic_backfill_entry_id(*parts: str) -> str:
    joined = "|".join(str(part or "") for part in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return f"persona_mem_{digest[:24]}"


class _PersonaMemoryBackfillError(RuntimeError):
    """Domain error with a safe, explicit backfill failure message."""


def _is_unique_entry_conflict(exc: Exception) -> bool:
    if isinstance(exc, UniqueConstraintError) or isinstance(exc.__cause__, UniqueConstraintError):
        return True
    message = str(exc).strip().lower()
    if "unique constraint failed" in message:
        return True
    if "duplicate key value violates unique constraint" in message:
        return True
    return False


def _reconcile_existing_backfill(
    db: CharactersRAGDB, entry_id: str, user_id: str, persona_id: str, *, hidden: bool
) -> bool:
    """Confirm the owned copy and apply a legacy hide without disturbing other edits."""
    scope = {"entry_id": entry_id, "user_id": user_id, "persona_id": persona_id}
    # Own the read and the optional archive together. Otherwise PostgreSQL opens
    # an implicit transaction on the SELECT and the archive only releases its savepoint.
    with db.transaction():
        existing = db.persona_state_store.get_persona_memory_entry_by_id(**scope, include_deleted=True)
        if existing is None:
            return False
        if hidden and not existing["archived"] and not existing["deleted"]:
            if not db.set_persona_memory_archived(**scope, archived=True):
                raise _PersonaMemoryBackfillError("Could not archive the existing destination memory for backfill")
        return True


def _insert_backfill_entry(db: CharactersRAGDB, entry: dict[str, Any]) -> bool:
    """Return whether this batch created the row, verifying identity on replay."""
    try:
        db.add_persona_memory_entry(entry)
    except Exception as exc:
        if not _is_unique_entry_conflict(exc) or not _reconcile_existing_backfill(
            db,
            entry["id"],
            entry["user_id"],
            entry["persona_id"],
            hidden=entry["memory_type"] in {"legacy_semantic", "summary"} and entry["archived"],
        ):
            raise
        return False
    return True


def _backfill_position(checkpoint: dict[str, Any], stream: str) -> tuple[int, tuple[str, str]]:
    """Offset-only checkpoints predate stable ordering and must replay from the beginning."""
    after = checkpoint.get(f"{stream}_after")
    if not isinstance(after, (list, tuple)) or len(after) != 2 or not all(isinstance(v, str) for v in after):
        return 0, ("", "")
    try:
        count = max(0, int(checkpoint.get(f"{stream}_offset", 0)))
    except (TypeError, ValueError, OverflowError):
        count = 0
    return count, (after[0], after[1])


def retrieve_top_memories(
    *,
    user_id: str | None,
    query_text: str,
    top_k: int = 3,
    persona_id: str | None = None,
    runtime_mode: str | None = None,
    scope_snapshot_id: str | None = None,
    session_id: str | None = None,
) -> list[RetrievedMemory]:
    if not user_id or not is_personalization_enabled():
        return []
    try:
        legacy_db, normalized_user_id = _get_db_for_user(user_id)
        if not _is_profile_opted_in(legacy_db, normalized_user_id):
            return []

        read_mode = _get_persona_memory_read_mode()
        if read_mode in {"chacha_only", "chacha_first_fallback_legacy"}:
            chacha_result = _read_chacha_memories(
                user_id=user_id,
                normalized_user_id=normalized_user_id,
                persona_id=persona_id,
                query_text=query_text,
                top_k=top_k,
                runtime_mode=runtime_mode,
                scope_snapshot_id=scope_snapshot_id,
                session_id=session_id,
            )
            # Legacy semantic search is owner-wide and cannot enforce a namespace.
            scoped = str(runtime_mode or "").strip().lower() in {"persistent_scoped", "session_scoped"}
            if chacha_result or read_mode == "chacha_only" or scoped or _normalize_namespace_value(scope_snapshot_id):
                return chacha_result
        return _read_legacy_memories(
            user_id=user_id,
            normalized_user_id=normalized_user_id,
            query_text=query_text,
            top_k=top_k,
        )
    except Exception:
        logger.debug("persona memory retrieval skipped")
        return []


def persist_persona_turn(
    *,
    user_id: str | None,
    session_id: str,
    persona_id: str,
    role: str,
    content: str,
    turn_type: str,
    metadata: dict[str, Any] | None = None,
    store_as_memory: bool = False,
    runtime_mode: str | None = None,
    scope_snapshot_id: str | None = None,
    turn_id: str | None = None,
) -> bool:
    """Report persistence only if every configured store acknowledged this turn."""
    return persist_persona_turn_result(
        user_id=user_id,
        session_id=session_id,
        persona_id=persona_id,
        role=role,
        content=content,
        turn_type=turn_type,
        metadata=metadata,
        store_as_memory=store_as_memory,
        runtime_mode=runtime_mode,
        scope_snapshot_id=scope_snapshot_id,
        turn_id=turn_id,
    ).persisted


def persist_persona_turn_result(
    *,
    user_id: str | None,
    session_id: str,
    persona_id: str,
    role: str,
    content: str,
    turn_type: str,
    metadata: dict[str, Any] | None = None,
    store_as_memory: bool = False,
    runtime_mode: str | None = None,
    scope_snapshot_id: str | None = None,
    turn_id: str | None = None,
) -> PersonaTurnWriteResult:
    """Return the identity to reuse with the same inputs for dual-write recovery."""
    key = turn_id or uuid4().hex
    if not user_id or not is_personalization_enabled():
        return PersonaTurnWriteResult(key)
    try:
        legacy_db, normalized_user_id = _get_db_for_user(user_id)
        if not _is_profile_opted_in(legacy_db, normalized_user_id):
            return PersonaTurnWriteResult(key)
        mode = _get_persona_memory_write_mode()
        scope, session = _resolve_persona_memory_namespace(
            runtime_mode=runtime_mode, scope_snapshot_id=scope_snapshot_id, session_id=session_id
        )
        payload = {
            "role": str(role or "unknown"),
            "turn_type": str(turn_type or "text"),
            "session_id": str(session_id or ""),
            "namespace_session_id": session or "",
            "scope_snapshot_id": scope or "",
            "persona_id": str(persona_id or ""),
            "content_length": len(str(content or "")),
            "metadata": dict(metadata or {}),
        }
        summary = str(content or "").strip()[:1024] if store_as_memory else ""
        record_id = None
        if mode == "dual_write":
            summary = summary.rstrip()
            identity = json.dumps([normalized_user_id, persona_id, session_id, scope, session, key])
            record_id = _CUTOVER_RECORD_PREFIX + hashlib.sha256(identity.encode()).hexdigest()[:32]
    except Exception:
        logger.debug("persona turn persistence skipped")
        return PersonaTurnWriteResult(key)

    legacy_ok = chacha_ok = None
    if mode in {"legacy_only", "dual_write"}:
        try:
            legacy_ok = _write_legacy_persona_turn(
                db=legacy_db, user_id=normalized_user_id, payload=payload, summary=summary, record_id=record_id
            )
        except Exception:
            legacy_ok = False
            logger.debug("persona legacy memory write skipped")
    if mode in {"chacha_only", "dual_write"}:
        try:
            chacha_ok = _write_chacha_persona_turn(
                user_id=user_id,
                normalized_user_id=normalized_user_id,
                payload=payload,
                summary=summary,
                record_id=record_id,
            )
        except Exception:
            chacha_ok = False
            logger.debug("persona chacha memory write skipped")
    result = PersonaTurnWriteResult(key, legacy_ok, chacha_ok)
    if mode == "dual_write" and not result.persisted:
        logger.bind(
            record_id=record_id, legacy_ok=legacy_ok, chacha_ok=chacha_ok, generated_turn_id=None if turn_id else key
        ).warning("Persona memory dual write incomplete")
    return result


def persist_tool_outcome(
    *,
    user_id: str | None,
    session_id: str,
    persona_id: str,
    tool_name: str,
    step_idx: int,
    outcome: dict[str, Any],
    store_as_memory: bool = True,
    runtime_mode: str | None = None,
    scope_snapshot_id: str | None = None,
    turn_id: str | None = None,
) -> bool:
    safe_outcome = dict(outcome or {}) if isinstance(outcome, dict) else {"value": str(outcome)}
    serialized_summary = _summarize_tool_outcome_payload(safe_outcome)
    tool_summary = f"Tool={tool_name} step={step_idx} outcome={serialized_summary}"
    tool_summary = _truncate_text(tool_summary, max_chars=_get_persona_tool_outcome_summary_max_chars())
    return persist_persona_turn(
        user_id=user_id,
        session_id=session_id,
        persona_id=persona_id,
        role="tool",
        turn_id=turn_id,
        content=tool_summary,
        turn_type="tool_result",
        metadata={"tool_name": str(tool_name or ""), "step_idx": int(step_idx)},
        store_as_memory=bool(store_as_memory),
        runtime_mode=runtime_mode,
        scope_snapshot_id=scope_snapshot_id,
    )


def _cutover_payload(item: dict[str, Any]) -> dict[str, Any]:
    """Missing provenance must never turn a scoped summary into a global one."""
    raw = item.get("turn_metadata")
    if isinstance(raw, dict):
        metadata: Any = raw
    else:
        try:
            metadata = json.loads(raw or "{}")
        except (TypeError, ValueError, RecursionError):
            return {}
    if not isinstance(metadata, dict):
        return {}
    cutover = metadata.get("_persona_cutover")
    return cutover if isinstance(cutover, dict) else {}


def backfill_persona_memory_from_legacy(
    *,
    user_id: str | None,
    persona_id: str,
    batch_size: int = 100,
    checkpoint: dict[str, Any] | None = None,
    include_usage_events: bool = True,
) -> PersonaMemoryBackfillResult:
    """
    Backfill legacy personalization data to ChaCha persona memory entries.

    Hidden source memories remain archived. A failed batch raises and can be
    retried from the last successful checkpoint using the same deterministic IDs.
    Users who opted out are skipped.
    """
    empty_result = PersonaMemoryBackfillResult(
        processed_semantic=0,
        inserted_semantic=0,
        skipped_semantic=0,
        processed_usage_events=0,
        inserted_usage_events=0,
        skipped_usage_events=0,
        next_checkpoint={"semantic_offset": 0, "events_offset": 0},
        completed=True,
    )
    if not user_id or not is_personalization_enabled():
        return empty_result

    safe_batch = max(1, min(int(batch_size), 1000))
    saved = checkpoint if isinstance(checkpoint, dict) else {}
    semantic_offset, semantic_after = _backfill_position(saved, "semantic")
    events_offset, events_after = _backfill_position(saved, "events")

    chacha_db = None
    normalized_user_id: str | None = None
    try:
        legacy_db, normalized_user_id = _get_db_for_user(user_id)
        if not _is_profile_opted_in(legacy_db, normalized_user_id):
            return empty_result
        chacha_db, _ = _open_chacha_db_for_user(user_id)
        if not _ensure_persona_profile_for_memory(chacha_db, user_id=normalized_user_id, persona_id=persona_id):
            raise _PersonaMemoryBackfillError("Destination persona profile is unavailable for backfill")

        processed_semantic = 0
        inserted_semantic = 0
        skipped_semantic = 0

        semantic_items = legacy_db.list_persona_backfill_page(
            normalized_user_id, "semantic", after=semantic_after, limit=safe_batch
        )
        for item in semantic_items:
            processed_semantic += 1
            legacy_memory_id = str(item.get("id") or "")
            entry_id = _deterministic_backfill_entry_id(
                "legacy_semantic",
                normalized_user_id,
                persona_id,
                legacy_memory_id,
            )
            hidden = bool(item.get("hidden"))
            content = str(item.get("content") or "").strip()
            if not content:
                if hidden:
                    _reconcile_existing_backfill(chacha_db, entry_id, normalized_user_id, persona_id, hidden=True)
                skipped_semantic += 1
                continue
            entry = {
                "id": entry_id,
                "persona_id": str(persona_id),
                "user_id": normalized_user_id,
                "memory_type": "legacy_semantic",
                "content": content[:1024],
                "salience": 0.8 if bool(item.get("pinned")) else 0.4,
                "archived": hidden,
            }
            if legacy_memory_id.startswith(_CUTOVER_RECORD_PREFIX):
                turn = _cutover_payload(item)
                if turn.get("persona_id") != persona_id:
                    skipped_semantic += 1
                    continue
                entry = _turn_entry(normalized_user_id, turn, legacy_memory_id, summary=content[:1024].rstrip())
                entry["archived"] = hidden
            if _insert_backfill_entry(chacha_db, entry):
                inserted_semantic += 1
            else:
                skipped_semantic += 1

        processed_usage_events = 0
        inserted_usage_events = 0
        skipped_usage_events = 0
        usage_batch: list[dict[str, Any]] = []
        if include_usage_events and len(semantic_items) < safe_batch:
            usage_batch = legacy_db.list_persona_backfill_page(
                normalized_user_id, "events", after=events_after, limit=safe_batch
            )
            for event in usage_batch:
                processed_usage_events += 1
                legacy_event_id = str(event.get("id") or "")
                entry_id = _deterministic_backfill_entry_id(
                    "legacy_usage_event",
                    normalized_user_id,
                    persona_id,
                    legacy_event_id,
                )
                payload = {
                    "id": legacy_event_id,
                    "timestamp": event.get("timestamp"),
                    "type": event.get("type"),
                    "resource_id": event.get("resource_id"),
                    "tags": event.get("tags") or [],
                }
                entry = {
                    "id": entry_id,
                    "persona_id": str(persona_id),
                    "user_id": normalized_user_id,
                    "memory_type": "legacy_usage_event",
                    "content": json.dumps(payload, ensure_ascii=True, sort_keys=True),
                    "salience": 0.0,
                    "archived": True,
                }
                if legacy_event_id.startswith(_CUTOVER_RECORD_PREFIX):
                    turn = _cutover_payload(event)
                    if turn.get("persona_id") != persona_id:
                        skipped_usage_events += 1
                        continue
                    entry = _turn_entry(normalized_user_id, turn, legacy_event_id)
                if _insert_backfill_entry(chacha_db, entry):
                    inserted_usage_events += 1
                else:
                    skipped_usage_events += 1

        next_checkpoint: dict[str, int | list[str]] = {
            "semantic_offset": semantic_offset + processed_semantic,
            "events_offset": events_offset + processed_usage_events,
        }
        for stream, rows, prior in (("semantic", semantic_items, semantic_after), ("events", usage_batch, events_after)):
            if rows:
                next_checkpoint[f"{stream}_after"] = [rows[-1]["timestamp"], rows[-1]["id"]]
            elif prior != ("", ""):
                next_checkpoint[f"{stream}_after"] = list(prior)
        completed = (
            len(semantic_items) < safe_batch
            and (
                not include_usage_events
                or len(usage_batch) < safe_batch
            )
        )
        return PersonaMemoryBackfillResult(
            processed_semantic=processed_semantic,
            inserted_semantic=inserted_semantic,
            skipped_semantic=skipped_semantic,
            processed_usage_events=processed_usage_events,
            inserted_usage_events=inserted_usage_events,
            skipped_usage_events=skipped_usage_events,
            next_checkpoint=next_checkpoint,
            completed=completed,
        )
    except Exception as exc:
        logger.bind(
            exception_type=type(exc).__name__,
            user_id=normalized_user_id,
            persona_id=persona_id,
        ).warning("Persona memory backfill failed")
        if isinstance(exc, _PersonaMemoryBackfillError):
            raise
        raise RuntimeError(
            f"Persona memory backfill failed ({type(exc).__name__}). Retry from the last successful checkpoint."
        ) from None
    finally:
        if chacha_db is not None:
            try:
                chacha_db.close_all_connections()
                chacha_db.close_connection()
            except Exception as close_exc:
                logger.debug("persona memory backfill close skipped: {}", close_exc)
