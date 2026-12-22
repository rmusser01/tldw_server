"""ACP branch capability and fallback decisions for chat macros."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .context_snapshot import MacroContextSnapshot
from .exceptions import MacroValidationError

BranchStrategy = Literal["auto", "chat_native", "acp_fork"]
ResolvedBranchStrategy = Literal["chat_native", "acp_fork", "failed"]

# Privacy/storage denials must never silently bypass into chat-native execution.
_NO_AUTO_FALLBACK_REASONS = frozenset(
    {
        "retention_capacity_exceeded",
        "runtime_capacity_exceeded",
        "history_expired",
        "history_not_restorable",
    }
)


class AcpBranchCapability(BaseModel):
    """ACP fork capability derived from a macro context snapshot."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    resumable: bool
    session_id: str | None = None
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BranchStrategyDecision(BaseModel):
    """Execution strategy selected for one branch prompt."""

    model_config = ConfigDict(extra="forbid")

    strategy: ResolvedBranchStrategy
    fallback: bool = False
    required_failed: bool = False
    error_code: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def resolve_acp_branch_capability(
    snapshot: MacroContextSnapshot,
    *,
    runtime_eligible: bool | None = None,
    require_source_cut: bool = False,
) -> AcpBranchCapability:
    """Return whether server-verified context and runtime eligibility permit ACP fork execution."""
    acp = dict(snapshot.acp or {})
    metadata = {key: value for key, value in acp.items() if key not in {"forkable", "resumable"}}
    forkable = bool(acp.get("forkable"))
    resumable = bool(acp.get("resumable"))

    if not snapshot.acp_session_id:
        return AcpBranchCapability(
            available=False,
            resumable=resumable,
            session_id=None,
            reason="acp_unavailable",
            metadata=metadata,
        )
    source_cut_error = acp.get("source_cut_error")
    if source_cut_error and str(source_cut_error) != "source_cut_unavailable":
        # Privacy/storage denials must fail closed even when runtime_eligible=False.
        return AcpBranchCapability(
            available=False,
            resumable=resumable,
            session_id=snapshot.acp_session_id,
            reason=str(source_cut_error),
            metadata=metadata,
        )
    if runtime_eligible is False:
        return AcpBranchCapability(
            available=False,
            resumable=resumable,
            session_id=snapshot.acp_session_id,
            reason="runtime_unavailable",
            metadata=metadata,
        )
    if source_cut_error:
        return AcpBranchCapability(
            available=False,
            resumable=resumable,
            session_id=snapshot.acp_session_id,
            reason=str(source_cut_error),
            metadata=metadata,
        )
    if require_source_cut and snapshot.source_cut is None:
        return AcpBranchCapability(
            available=False,
            resumable=resumable,
            session_id=snapshot.acp_session_id,
            reason="source_cut_unavailable",
            metadata=metadata,
        )
    if (snapshot.source_cut is not None and runtime_eligible is True) or (
        runtime_eligible is None and not require_source_cut and forkable and resumable
    ):
        return AcpBranchCapability(
            available=True,
            resumable=True,
            session_id=snapshot.acp_session_id,
            metadata=metadata,
        )
    reason = "acp_not_resumable" if not resumable else "acp_not_forkable"
    return AcpBranchCapability(
        available=False,
        resumable=resumable,
        session_id=snapshot.acp_session_id,
        reason=reason,
        metadata=metadata,
    )


def select_branch_strategy(
    *,
    step_strategy: BranchStrategy | None,
    macro_strategy: BranchStrategy | None,
    capability: AcpBranchCapability,
) -> BranchStrategyDecision:
    """Select chat-native, ACP fork, or required/policy failure for one branch."""
    requested = (step_strategy or macro_strategy or "auto").strip().lower()
    if requested == "chat_native":
        return BranchStrategyDecision(
            strategy="chat_native",
            metadata={"requested": requested, "reason": "chat_native_requested"},
        )
    if requested == "acp_fork":
        if capability.available:
            return BranchStrategyDecision(
                strategy="acp_fork",
                metadata={"requested": requested, "session_id": capability.session_id},
            )
        error_code = capability.reason or "acp_unavailable"
        return BranchStrategyDecision(
            strategy="failed",
            required_failed=True,
            error_code=error_code,
            metadata={
                "requested": requested,
                "reason": error_code,
                "session_id": capability.session_id,
            },
        )
    if capability.available:
        return BranchStrategyDecision(
            strategy="acp_fork",
            fallback=False,
            metadata={
                "requested": requested or "auto",
                "reason": "acp_available",
                "session_id": capability.session_id,
            },
        )
    reason = capability.reason or "acp_unavailable"
    if reason in _NO_AUTO_FALLBACK_REASONS:
        return BranchStrategyDecision(
            strategy="failed",
            required_failed=True,
            error_code=reason,
            metadata={
                "requested": requested or "auto",
                "reason": reason,
                "session_id": capability.session_id,
            },
        )
    return BranchStrategyDecision(
        strategy="chat_native",
        fallback=True,
        metadata={
            "requested": requested or "auto",
            "reason": reason,
            "session_id": capability.session_id,
        },
    )


def normalize_admission_acp_session_id(raw: Any) -> str | None:
    """Validate and trim an admission acp_session_id; blank values normalize to None."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise MacroValidationError("acp_session_id must be a string")
    stripped = raw.strip()
    if not stripped:
        return None
    if len(stripped) > 128:
        raise MacroValidationError("acp_session_id exceeds maximum length")
    return stripped


def capture_source_cut_for_admission(
    *,
    user_id: str | int,
    acp_session_id: str | None,
    acp_linked_store: Any | None = None,
    retention_days: int | None = None,
    max_context_bytes: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Capture a verified SourceCut at macro admission, returning (source_cut, error_code)."""
    if not acp_session_id:
        return None, None
    try:
        owner_id = int(user_id)
    except (TypeError, ValueError):
        return None, "invalid_owner_id"
    if isinstance(user_id, bool) or owner_id < 0:
        return None, "invalid_owner_id"

    import os
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
    from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB

    effective_retention = retention_days
    opened_db: ACPSessionsDB | None = None
    store = acp_linked_store
    try:
        from tldw_Server_API.app.services import admin_acp_sessions_service

        existing_store = admin_acp_sessions_service._store
        if effective_retention is None and existing_store is not None:
            effective_retention = int(existing_store._session_retention_days)
        if store is None:
            if existing_store is not None:
                store = ACPLinkedStore(existing_store.get_db())
            else:
                env_path = str(os.getenv("ACP_SESSIONS_DB_PATH") or "").strip()
                default_path = os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "..",
                    "..",
                    "Databases",
                    "acp_sessions.db",
                )
                db_path = os.path.abspath(env_path or default_path)
                if not os.path.isfile(db_path):
                    return None, "source_cut_unavailable"
                opened_db = ACPSessionsDB(db_path=db_path)
                store = ACPLinkedStore(opened_db)
        if effective_retention is None:
            try:
                from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config

                effective_retention = int(load_acp_sandbox_config().session_retention_days)
            except Exception:  # noqa: BLE001 - fall back to ACP default window when config unavailable
                effective_retention = 30
        cut = store.capture_source_cut(
            owner_id,
            acp_session_id,
            now=datetime.now(timezone.utc),
            retention_days=effective_retention,
            max_context_bytes=max_context_bytes,
        )
        return cut.model_dump(mode="json"), None
    except LinkedACPError as exc:
        return None, exc.code
    except Exception:  # noqa: BLE001 - fail closed without trusting browser hints
        return None, "source_cut_unavailable"
    finally:
        if opened_db is not None:
            opened_db.close()
