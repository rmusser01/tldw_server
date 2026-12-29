"""Shared Persona session materialization helpers for REST and live control."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
)
from tldw_Server_API.app.core.Persona.live_claims import LIVE_CONTROL_PREFS_KEY, creation_claims
from tldw_Server_API.app.core.Persona.policy_evaluator import normalize_policy_rules
from tldw_Server_API.app.core.Persona.session_manager import SessionManager
from tldw_Server_API.app.core.Personalization.companion_activity import normalize_persona_activity_surface

DEFAULT_PERSONA_ID = "research_assistant"
DEFAULT_PERSONA_NAME = "Research Assistant"
DEFAULT_PERSONA_DESCRIPTION = "Helps ingest, search, and summarize content"
DEFAULT_PERSONA_POLICY_RULES: list[dict[str, Any]] = [
    {"rule_kind": "mcp_tool", "rule_name": "media.search", "allowed": True, "require_confirmation": False},
    {"rule_kind": "mcp_tool", "rule_name": "chats.search", "allowed": True, "require_confirmation": False},
    {"rule_kind": "mcp_tool", "rule_name": "notes.search", "allowed": True, "require_confirmation": False},
    {"rule_kind": "mcp_tool", "rule_name": "notes.create", "allowed": True, "require_confirmation": True},
]
EXPLICIT_SCOPE_RULE_TYPES = {"conversation_id", "character_id", "media_id", "note_id"}
PERSONA_RUNTIME_MODES = {"session_scoped", "persistent_scoped"}


@dataclass(frozen=True)
class MaterializedPersonaSession:
    session_id: str
    persona_id: str
    profile: dict[str, Any]
    session_row: dict[str, Any]
    created_new_session: bool
    scope_audit: dict[str, object]
    activity_surface: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on", "enabled"}:
            return True
        if normalized in {"false", "0", "no", "off", "disabled"}:
            return False
    return default


def _get_persona_memory_top_k() -> int:
    try:
        from tldw_Server_API.app.core.config import settings as app_settings

        get_setting = getattr(app_settings, "get", None)
        raw_value = (
            get_setting("PERSONA_MEMORY_TOP_K", 3)
            if callable(get_setting)
            else getattr(app_settings, "PERSONA_MEMORY_TOP_K", 3)
        )
        value = int(raw_value)
    except (AttributeError, ImportError, TypeError, ValueError):
        value = 3
    return max(1, min(value, 10))


def scope_audit_from_snapshot(scope_snapshot: Any) -> dict[str, object]:
    if not isinstance(scope_snapshot, dict):
        return {}
    audit = scope_snapshot.get("audit")
    if isinstance(audit, dict):
        return {str(k): v for k, v in audit.items()}
    return {}


def scope_snapshot_id_from_snapshot(scope_snapshot: Any) -> str | None:
    if not isinstance(scope_snapshot, dict):
        return None
    candidate = str(scope_snapshot.get("scope_snapshot_id") or "").strip()
    if candidate:
        return candidate
    audit = scope_audit_from_snapshot(scope_snapshot)
    fallback = str(audit.get("scope_snapshot_id") or "").strip()
    return fallback or None


def ensure_default_persona_profile(db: CharactersRAGDB, *, user_id: str) -> dict[str, Any]:
    default_id = DEFAULT_PERSONA_ID
    if (
        getattr(db, "backend_type", None) == BackendType.POSTGRESQL
        and db.get_persona_profile(DEFAULT_PERSONA_ID, user_id=user_id, include_deleted=True) is None
    ):
        # PostgreSQL shares the primary-key namespace. Keep owned legacy IDs,
        # including tombstones, while assigning each new owner a stable default.
        default_id = f"{DEFAULT_PERSONA_ID}:{user_id}"
    profile = db.get_persona_profile(default_id, user_id=user_id, include_deleted=False)
    if profile is None:
        try:
            _ = db.create_persona_profile(
                {
                    "id": default_id,
                    "user_id": user_id,
                    "name": DEFAULT_PERSONA_NAME,
                    "mode": "session_scoped",
                    "system_prompt": DEFAULT_PERSONA_DESCRIPTION,
                    "is_active": True,
                }
            )
        except ConflictError:
            pass
        profile = db.get_persona_profile(default_id, user_id=user_id, include_deleted=False)
    if profile is None:
        profiles = db.list_persona_profiles(user_id=user_id, active_only=True, limit=1)
        if not profiles:
            raise ConflictError(
                "Unable to resolve a default persona profile for user.",
                entity="persona_profiles",
                entity_id=default_id,
            )
        profile = profiles[0]

    if str(profile.get("id") or "") == default_id:
        try:
            existing = db.list_persona_policy_rules(persona_id=default_id, user_id=user_id)
            if not existing:
                _ = db.replace_persona_policy_rules(
                    persona_id=default_id,
                    user_id=user_id,
                    rules=DEFAULT_PERSONA_POLICY_RULES,
                )
        except CharactersRAGDBError as exc:
            logger.warning("Failed to ensure default persona policy rules: {}", exc)
    return profile


def build_scope_snapshot(rules: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, object]]:
    scope_snapshot_id = uuid.uuid4().hex
    materialized_at = _utc_now_iso()
    include_counts: dict[str, int] = {}
    explicit_ids: dict[str, list[str]] = {}
    selector_values: dict[str, list[str]] = {}
    include_rule_count = 0
    exclude_rule_count = 0
    explicit_id_rule_count = 0
    selector_rule_count = 0

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        rule_type = str(rule.get("rule_type") or "").strip().lower()
        rule_value = str(rule.get("rule_value") or "").strip()
        include = bool(rule.get("include", True))
        if not rule_type:
            continue
        include_counts[rule_type] = include_counts.get(rule_type, 0) + 1
        if not include:
            exclude_rule_count += 1
            continue
        include_rule_count += 1
        if rule_type in EXPLICIT_SCOPE_RULE_TYPES:
            if rule_value:
                explicit_ids.setdefault(rule_type, []).append(rule_value)
                explicit_id_rule_count += 1
        elif rule_value:
            selector_values.setdefault(rule_type, []).append(rule_value)
            selector_rule_count += 1

    for values in explicit_ids.values():
        values[:] = sorted(set(values))
    for values in selector_values.values():
        values[:] = sorted(set(values))

    audit: dict[str, object] = {
        "scope_snapshot_id": scope_snapshot_id,
        "materialized_at": materialized_at,
        "source_rule_count": len(rules),
        "include_rule_count": include_rule_count,
        "exclude_rule_count": exclude_rule_count,
        "source_rule_type_counts": include_counts,
        "explicit_id_rule_count": explicit_id_rule_count,
        "selector_rule_count": selector_rule_count,
        "selector_rule_types": sorted(selector_values.keys()),
    }
    snapshot = {
        "scope_snapshot_id": scope_snapshot_id,
        "materialized_at": materialized_at,
        "materialized_scope": {
            "explicit_ids": explicit_ids,
            "selectors": selector_values,
        },
        "audit": audit,
    }
    return snapshot, audit


def normalize_persisted_persona_session_preferences(
    preferences: Any, *, get_memory_top_k: Callable[[], int] | None = None
) -> dict[str, Any]:
    """Keep only persisted session options. Consult the caller's setting only for an invalid top-k."""
    if not isinstance(preferences, dict):
        return {}
    normalized: dict[str, Any] = {}
    if "use_memory_context" in preferences:
        normalized["use_memory_context"] = _coerce_bool(preferences.get("use_memory_context"), default=True)
    if "use_companion_context" in preferences:
        normalized["use_companion_context"] = _coerce_bool(preferences.get("use_companion_context"), default=True)
    if "use_persona_state_context" in preferences:
        normalized["use_persona_state_context"] = _coerce_bool(
            preferences.get("use_persona_state_context"),
            default=True,
        )
    if "memory_top_k" in preferences:
        try:
            normalized_top_k = int(preferences.get("memory_top_k"))
        except (TypeError, ValueError):
            normalized_top_k = (get_memory_top_k or _get_persona_memory_top_k)()
        normalized["memory_top_k"] = max(1, normalized_top_k)
    if "session_policy_rules" in preferences:
        normalized["session_policy_rules"] = normalize_policy_rules(preferences.get("session_policy_rules"))
    return normalized


def merge_persisted_persona_session_preferences(
    *payloads: Any, normalize: Callable[[Any], dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Apply recognized fields in order, with later payloads winning."""
    normalize = normalize or normalize_persisted_persona_session_preferences
    merged: dict[str, Any] = {}
    for payload in payloads:
        merged.update(normalize(payload))
    return merged


def default_persisted_persona_session_preferences(
    profile: dict[str, Any] | None,
    *,
    activity_surface: str | None = None,
    get_memory_top_k: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Build defaults without storing the separately tracked activity surface."""
    payload: dict[str, Any] = {
        "use_memory_context": True,
        "use_companion_context": True,
        "use_persona_state_context": _coerce_bool(
            (profile or {}).get("use_persona_state_context_default"),
            default=True,
        ),
        "memory_top_k": (get_memory_top_k or _get_persona_memory_top_k)(),
    }
    return normalize_persisted_persona_session_preferences(
        payload,
        get_memory_top_k=get_memory_top_k,
    )


def get_session_preferences_with_activity_surface(
    *,
    session_manager: Any,
    session_id: str,
    user_id: str,
    persisted_preferences: Any = None,
    persisted_activity_surface: Any = None,
    normalize: Callable[[Any], dict[str, Any]] | None = None,
    log_sync_failure: bool = True,
) -> tuple[dict[str, Any], str]:
    """Overlay persisted options while retaining the runtime's current activity surface."""
    normalize = normalize or normalize_persisted_persona_session_preferences
    runtime_preferences = dict(
        session_manager.get_preferences(
            session_id=session_id,
            user_id=user_id,
        )
    )
    merged_preferences = dict(runtime_preferences)
    merged_preferences.update(normalize(persisted_preferences))
    activity_surface = normalize_persona_activity_surface(
        runtime_preferences.get("companion_activity_surface", persisted_activity_surface)
    )
    merged_preferences["companion_activity_surface"] = activity_surface
    if merged_preferences == runtime_preferences:
        return merged_preferences, activity_surface

    updated_preferences = merged_preferences
    try:
        updated_preferences = session_manager.update_preferences(
            session_id=session_id,
            user_id=user_id,
            preferences=merged_preferences,
        )
    except Exception as exc:
        if log_sync_failure:
            logger.debug(
                "Persona session preference sync skipped for session {}: {}",
                session_id,
                exc,
            )
    return dict(updated_preferences), activity_surface


def persona_session_transcript_snapshot(
    db: CharactersRAGDB,
    *,
    session_manager: SessionManager,
    session_id: str,
    user_id: str,
    limit_turns: int | None = None,
    renew: bool = False,
) -> dict[str, Any] | None:
    """Prefer durable authority, including retired headers, over a local snapshot."""
    local = session_manager.get_session_snapshot(session_id=session_id, user_id=user_id)
    durable = db.persona_transcript_store.get_persona_transcript(session_id, user_id=user_id, renew=renew)
    if durable is None:
        snapshot = local
    else:
        session_manager.publish_transcript(user_id=user_id, snapshot=durable, touch=renew and not durable["retired"])
        snapshot = {**(local or {}), **durable}
    if snapshot is None:
        return None
    if limit_turns is not None and limit_turns > 0:
        snapshot["turns"] = snapshot["turns"][-limit_turns:]
    return snapshot


def materialize_persona_session(
    db: CharactersRAGDB,
    *,
    session_manager: SessionManager,
    user_id: str,
    persona_id: str | None,
    resume_session_id: str | None = None,
    project_id: str | None = None,
    surface: str | None = None,
) -> MaterializedPersonaSession:
    """Persist the owned row, then attach runtime state after the database commit."""
    with db.persona_state_store.live_control_transaction(user_id):
        materialized = persist_persona_session(
            db, session_manager=session_manager, user_id=user_id, persona_id=persona_id,
            resume_session_id=resume_session_id, project_id=project_id, surface=surface,
        )
    return activate_persona_session(
        db, session_manager=session_manager, user_id=user_id, materialized=materialized, surface=surface,
    )


def persist_persona_session(
    db: CharactersRAGDB,
    *,
    session_manager: SessionManager,
    user_id: str,
    persona_id: str | None,
    resume_session_id: str | None = None,
    project_id: str | None = None,
    surface: str | None = None,
) -> MaterializedPersonaSession:
    """Resolve or create the session in the caller's owner-scoped transaction."""
    requested_persona_id = str(persona_id or "").strip() or DEFAULT_PERSONA_ID
    requested_activity_surface = normalize_persona_activity_surface(surface)
    local_session = None
    session_row: dict[str, Any] | None = None
    if resume_session_id:
        local_session = session_manager.get(resume_session_id)
        if local_session is not None and str(local_session.user_id) != user_id:
            raise PermissionError("session ownership mismatch")
        session_row = db.get_persona_session(resume_session_id, user_id=user_id, include_deleted=False)
        # Only an existing owned temporary runtime may acquire its first durable parent.
        if session_row is None and (local_session is None or local_session.persisted):
            raise PermissionError("session ownership mismatch")

    profile = db.get_persona_profile(requested_persona_id, user_id=user_id, include_deleted=False)
    if profile is None:
        logger.info(
            "Unknown persona_id requested in API: {}; defaulting to {}",
            requested_persona_id,
            DEFAULT_PERSONA_ID,
        )
        profile = ensure_default_persona_profile(db, user_id=user_id)
    resolved_persona_id = str(profile.get("id") or DEFAULT_PERSONA_ID)

    if resume_session_id:
        if local_session is not None:
            if str(local_session.persona_id) != resolved_persona_id:
                raise ConflictError(
                    "resume_session_id is bound to a different persona_id.",
                    entity="persona_sessions",
                    entity_id=str(resume_session_id),
                )

    if resume_session_id:
        if session_row is not None:
            bound_persona_id = str(session_row.get("persona_id") or "").strip()
            if bound_persona_id and bound_persona_id != resolved_persona_id:
                raise ConflictError(
                    "resume_session_id is bound to a different persona_id.",
                    entity="persona_sessions",
                    entity_id=str(resume_session_id),
                )

    created_new_session = session_row is None
    if session_row is None:
        scope_rules = db.list_persona_scope_rules(
            persona_id=resolved_persona_id,
            user_id=user_id,
            include_deleted=False,
        )
        scope_snapshot, _ = build_scope_snapshot(scope_rules)
        create_data: dict[str, Any] = {
            "persona_id": resolved_persona_id,
            "user_id": user_id,
            "conversation_id": project_id,
            "mode": str(profile.get("mode") or "session_scoped"),
            "scope_snapshot_json": scope_snapshot,
            "preferences_json": default_persisted_persona_session_preferences(
                profile,
                activity_surface=requested_activity_surface,
            ),
            "activity_surface": requested_activity_surface,
        }
        if resume_session_id:
            create_data["id"] = str(resume_session_id)
        session_id = db.create_persona_session(create_data)
        session_row = db.get_persona_session(session_id, user_id=user_id, include_deleted=False)
        if session_row is None:
            raise RuntimeError("Failed to load created persona session")
    elif surface is not None:
        current_surface = normalize_persona_activity_surface(session_row.get("activity_surface"))
        if current_surface != requested_activity_surface:
            changes: dict[str, Any] = {"activity_surface": requested_activity_surface}
            preferences = dict(session_row.get("preferences") or {})
            live = preferences.get(LIVE_CONTROL_PREFS_KEY)
            if isinstance(live, dict) and live.get("create_idempotency_key") and "create_key_digests" not in live:
                preferences[LIVE_CONTROL_PREFS_KEY] = {
                    **live, "create_key_digests": sorted(creation_claims(live, current_surface)),
                }
                changes["preferences_json"] = preferences
            session_id = str(session_row["id"])
            updated = db.update_persona_session(
                session_id=session_id,
                user_id=user_id,
                update_data=changes,
                expected_version=session_row["version"],
            )
            refreshed_row = db.get_persona_session(session_id, user_id=user_id, include_deleted=False)
            if not updated or refreshed_row is None:
                raise ConflictError("Persona session changed during resume.", entity="persona_sessions", entity_id=session_id)
            session_row = refreshed_row

    session_id = str(session_row.get("id") or resume_session_id or "").strip()
    if not session_id:
        raise RuntimeError("Persona session missing session_id")

    return MaterializedPersonaSession(
        session_id=session_id,
        persona_id=resolved_persona_id,
        profile=dict(profile),
        session_row=session_row,
        created_new_session=created_new_session,
        scope_audit=scope_audit_from_snapshot(session_row.get("scope_snapshot") or {}),
        activity_surface=normalize_persona_activity_surface(session_row.get("activity_surface")),
    )


def activate_persona_session(
    db: CharactersRAGDB, *, session_manager: SessionManager, user_id: str,
    materialized: MaterializedPersonaSession, surface: str | None,
) -> MaterializedPersonaSession:
    """Refresh process-local state only for a successfully persisted session."""
    session_id = materialized.session_id
    session_row = materialized.session_row
    try:
        _ = session_manager.create(
            user_id=user_id,
            persona_id=materialized.persona_id,
            resume_session_id=session_id,
            persisted=True,
        )
        persona_session_transcript_snapshot(
            db, session_manager=session_manager, session_id=session_id, user_id=user_id, renew=True,
        )
        if materialized.created_new_session or surface is not None:
            session_manager.update_preferences(
                session_id=session_id,
                user_id=user_id,
                preferences={"companion_activity_surface": materialized.activity_surface},
            )
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc

    _session_preferences, activity_surface = get_session_preferences_with_activity_surface(
        session_manager=session_manager,
        session_id=session_id,
        user_id=user_id,
        persisted_preferences=session_row.get("preferences"),
        persisted_activity_surface=session_row.get("activity_surface"),
    )
    return replace(materialized, activity_surface=activity_surface)
