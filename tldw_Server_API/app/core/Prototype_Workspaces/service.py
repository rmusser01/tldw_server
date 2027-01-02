"""Orchestration service for prototype workspace runtime and promotion flows."""
from __future__ import annotations

import inspect
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import (
    PrototypeWorkspacesRepo,
)
from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError

from .models import (
    PrototypePromotionResult,
    PrototypeRuntimeStatus,
)
from .preview_broker import PrototypePreviewBroker


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _normalize_promoter_ids(raw: Any) -> set[int]:
    if not isinstance(raw, list):
        return set()
    out: set[int] = set()
    for item in raw:
        try:
            out.add(int(item))
        except (TypeError, ValueError):
            continue
    return out


class PrototypeWorkspaceService:
    """Coordinate branch sessions, snapshots, previews, and promotions."""

    def __init__(
        self,
        *,
        repo: PrototypeWorkspacesRepo,
        preview_broker: PrototypePreviewBroker | None = None,
        publish_validator: Any | None = None,
    ) -> None:
        self._repo = repo
        self._preview_broker = preview_broker or PrototypePreviewBroker(repo=repo)
        self._publish_validator = publish_validator

    async def create_workspace(
        self,
        *,
        owner_user_id: int,
        title: str,
        creation_source: str,
        description: str | None = None,
        prompt: str | None = None,
        preview_policy: dict[str, Any] | None = None,
        share_policy: dict[str, Any] | None = None,
        runtime_policy: dict[str, Any] | None = None,
        designated_promoter_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        async with self._repo.transaction() as repo:
            workspace = await repo.create_workspace(
                owner_user_id=int(owner_user_id),
                title=title,
                description=description,
                creation_source=creation_source,
                preview_policy=preview_policy,
                share_policy=share_policy,
                runtime_policy=runtime_policy,
                designated_promoter_ids=designated_promoter_ids,
            )
            seed_snapshot = await repo.create_snapshot(
                prototype_workspace_id=workspace["id"],
                snapshot_id=f"psnap_{uuid.uuid4().hex}",
                created_by_user_id=int(owner_user_id),
                storage_ref="prototype://seed",
                prompt_summary=prompt,
                diff_summary={"creation_source": creation_source},
            )
            updated = await repo.update_workspace_state(
                workspace["id"],
                canonical_snapshot_id=seed_snapshot["snapshot_id"],
                last_known_good_snapshot_id=seed_snapshot["snapshot_id"],
                canonical_preview_status="uninitialized",
                publish_validation_status="pending",
            )
            if not updated or updated.get("canonical_snapshot_id") != seed_snapshot["snapshot_id"]:
                raise RuntimeError("failed to persist prototype workspace seed snapshot")
            return updated

    async def create_or_reuse_branch_session(
        self,
        *,
        prototype_workspace_id: str,
        actor_type: str,
        actor_user_id: int | None = None,
        actor_shared_actor_id: str | None = None,
        request_nonce: str | None = None,
        share_link_id: int | None = None,
        expires_at: str | None = None,
        base_snapshot_id: str | None = None,
        prototype_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Claim one active branch, or verify an exact session for a queued bootstrap."""
        if prototype_session_id is not None and (
            not prototype_session_id.strip() or not str(base_snapshot_id or "").strip()
        ):
            raise PrototypeTerminalRuntimeError("pinned bootstrap requires a session and base snapshot")

        async with self._repo.branch_transaction(prototype_workspace_id) as writer:
            workspace = await writer.get_workspace(prototype_workspace_id)
            if not workspace:
                raise PrototypeTerminalRuntimeError("prototype workspace not found")
            if workspace.get("is_archived"):
                raise PrototypeTerminalRuntimeError("archived workspaces cannot create branch sessions")

            resolved_base_snapshot_id = str(
                base_snapshot_id
                or workspace.get("canonical_snapshot_id")
                or workspace.get("last_known_good_snapshot_id")
                or ""
            ).strip()
            if not resolved_base_snapshot_id:
                raise PrototypeTerminalRuntimeError("prototype workspace does not have a canonical snapshot")
            await self._assert_branch_actor_active(
                repo=writer,
                actor_type=actor_type,
                actor_shared_actor_id=actor_shared_actor_id,
            )

            existing = await writer.find_active_session(
                prototype_session_id=prototype_session_id,
                prototype_workspace_id=prototype_workspace_id,
                base_snapshot_id=resolved_base_snapshot_id,
                actor_type=actor_type,
                actor_user_id=actor_user_id,
                actor_shared_actor_id=actor_shared_actor_id,
                share_link_id=share_link_id,
            )
            if existing:
                return {
                    "created": False,
                    "request_nonce": request_nonce,
                    "session": existing,
                }

            if prototype_session_id is not None:
                raise PrototypeTerminalRuntimeError("pinned prototype session is missing, inactive or mismatched")

            session = await writer.create_session(
                prototype_workspace_id=prototype_workspace_id,
                base_snapshot_id=resolved_base_snapshot_id,
                actor_type=actor_type,
                actor_user_id=actor_user_id,
                actor_shared_actor_id=actor_shared_actor_id,
                share_link_id=share_link_id,
                expires_at=expires_at,
            )
            updated = await writer.update_session_state(
                session["id"],
                require_active=True,
                runtime_status=PrototypeRuntimeStatus.QUEUED.value,
                last_activity_at=_utc_now(),
            )
            if updated is None:
                raise PrototypeTerminalRuntimeError("prototype session is missing or inactive")
            return {
                "created": True,
                "request_nonce": request_nonce,
                "session": updated,
            }

    async def boot_preview(
        self,
        *,
        prototype_workspace_id: str,
        snapshot_id: str,
        runtime_target_url: str,
        prototype_session_id: str | None = None,
        runtime_policy_profile: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._preview_broker.issue_preview_grant(
            prototype_workspace_id=prototype_workspace_id,
            prototype_session_id=prototype_session_id,
            snapshot_id=snapshot_id,
            runtime_target_url=runtime_target_url,
            runtime_policy_profile=runtime_policy_profile,
            metadata=metadata,
        )

    async def renew_preview_grant(self, *, preview_handle: str) -> dict[str, Any]:
        return await self._preview_broker.renew_preview_grant(preview_handle)

    async def save_session_snapshot(
        self,
        *,
        prototype_session_id: str,
        snapshot_id: str | None = None,
        storage_ref: str | None = None,
        diff_summary: dict[str, Any] | None = None,
        prompt_summary: str | None = None,
        preview_health: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with self._repo.transaction() as repo:
            session = await repo.get_session(prototype_session_id)
            if not session:
                raise PrototypeTerminalRuntimeError("prototype session not found")
            workspace = await repo.get_workspace(str(session["prototype_workspace_id"]))
            if not workspace:
                raise PrototypeTerminalRuntimeError("prototype workspace not found")

            new_snapshot_id = str(snapshot_id or f"psnap_{uuid.uuid4().hex}")
            existing_snapshot = await repo.get_snapshot(new_snapshot_id) if snapshot_id else None
            if existing_snapshot:
                if (
                    existing_snapshot.get("prototype_workspace_id") != session.get("prototype_workspace_id")
                    or existing_snapshot.get("created_from_session_id") != prototype_session_id
                ):
                    raise ValueError("snapshot_id already belongs to a different prototype save")
                # A completed save can be redelivered after the branch has advanced or closed.
                return existing_snapshot

            if workspace.get("is_archived"):
                raise PrototypeTerminalRuntimeError("archived workspaces cannot save snapshots")
            await self._assert_session_is_active(session, repo=repo)

            snapshot = await repo.create_snapshot(
                prototype_workspace_id=str(session["prototype_workspace_id"]),
                snapshot_id=new_snapshot_id,
                created_by_user_id=session.get("actor_user_id"),
                created_by_shared_actor_id=session.get("actor_shared_actor_id"),
                parent_snapshot_id=str(
                    session.get("last_saved_snapshot_id")
                    or session.get("base_snapshot_id")
                    or ""
                ).strip()
                or None,
                created_from_session_id=prototype_session_id,
                storage_ref=storage_ref,
                diff_summary=diff_summary,
                prompt_summary=prompt_summary,
                preview_health=preview_health,
            )
            updated_session = await repo.update_session_state(
                prototype_session_id,
                require_active=True,
                last_saved_snapshot_id=snapshot["snapshot_id"],
                last_activity_at=_utc_now(),
            )
            if updated_session is None:
                raise PrototypeTerminalRuntimeError(
                    "failed to persist session snapshot state: session is missing or inactive"
                )
            if updated_session.get("last_saved_snapshot_id") != snapshot["snapshot_id"]:
                raise RuntimeError("failed to persist session snapshot state")
            return snapshot

    async def promote_candidate(
        self,
        *,
        prototype_workspace_id: str,
        candidate_snapshot_id: str,
        reviewer_user_id: int,
        review_baseline_snapshot_id: str | None = None,
        promotion_request_id: str | None = None,
        review_notes: str | None = None,
    ) -> dict[str, Any]:
        workspace = await self._repo.get_workspace(prototype_workspace_id)
        if not workspace:
            raise PrototypeTerminalRuntimeError("prototype workspace not found")

        reviewer_id = int(reviewer_user_id)
        if not self._is_promoter(workspace, reviewer_id):
            raise PermissionError("reviewer does not have prototype.promote permission")

        candidate = await self._repo.get_snapshot(candidate_snapshot_id)
        if not candidate or candidate.get("prototype_workspace_id") != prototype_workspace_id:
            raise PrototypeTerminalRuntimeError("candidate snapshot not found in prototype workspace")

        promotion_request = None
        if promotion_request_id:
            promotion_request = await self._repo.get_promotion_request(promotion_request_id)
            if not promotion_request:
                raise PrototypeTerminalRuntimeError("promotion request not found")
            if promotion_request.get("prototype_workspace_id") != prototype_workspace_id:
                raise PrototypeTerminalRuntimeError("promotion request does not belong to prototype workspace")
            if promotion_request.get("candidate_snapshot_id") != candidate_snapshot_id:
                raise PrototypeTerminalRuntimeError("promotion request candidate does not match requested candidate")

            self._require_pending(promotion_request)

        baseline = str(workspace.get("canonical_snapshot_id") or "").strip()
        supplied = str(review_baseline_snapshot_id or "").strip()
        stale = bool(supplied and supplied != baseline) or await self._detect_stale_candidate(
            candidate=candidate,
            review_baseline_snapshot_id=baseline,
        )
        # Run potentially slow validation before taking either database lock.
        validation = (
            {}
            if stale
            else await self._run_publish_validator(
                workspace=workspace,
                candidate=deepcopy(candidate),
                reviewer_user_id=reviewer_id,
                canonical_snapshot_id=baseline or None,
                review_baseline_snapshot_id=baseline or None,
                promotion_request=promotion_request,
            )
        )

        async with self._repo.promotion_transaction(prototype_workspace_id, promotion_request_id) as writer:
            current = await writer.get_workspace(prototype_workspace_id)
            if not current or current.get("is_archived"):
                raise PrototypeTerminalRuntimeError("prototype workspace is missing or archived")
            if not self._is_promoter(current, reviewer_id):
                raise PermissionError("reviewer does not have prototype.promote permission")
            if promotion_request_id:
                self._require_pending(await writer.get_promotion_request(promotion_request_id))

            canonical = str(current.get("canonical_snapshot_id") or "").strip()
            # Queued promotions need not have a request pinning the candidate.
            # A snapshot deleted and recreated during validation can have the same ID.
            if (
                stale
                or canonical != baseline
                or await writer.get_snapshot(candidate_snapshot_id, for_share=True) != candidate
            ):
                await self._record_decision(
                    writer,
                    promotion_request_id,
                    "stale",
                    reviewer_id,
                    review_notes or "Candidate is stale against the canonical snapshot",
                )
                return PrototypePromotionResult(
                    status="stale",
                    failure_code="stale_candidate",
                    prototype_workspace_id=prototype_workspace_id,
                    candidate_snapshot_id=candidate_snapshot_id,
                    canonical_snapshot_id=canonical or None,
                ).to_dict()

            if not validation.get("ok"):
                reason = str(validation.get("reason") or validation.get("failure_code") or "publish validation failed")
                updated = await writer.update_workspace_state(
                    prototype_workspace_id, publish_validation_status="failed"
                )
                if not updated or updated.get("publish_validation_status") != "failed":
                    raise RuntimeError("failed to persist validation status")
                await self._record_decision(
                    writer, promotion_request_id, "rejected", reviewer_id, review_notes or reason
                )
                return PrototypePromotionResult(
                    status="failed",
                    failure_code="publish_validation_failed",
                    prototype_workspace_id=prototype_workspace_id,
                    candidate_snapshot_id=candidate_snapshot_id,
                    canonical_snapshot_id=canonical or None,
                    details={"reason": reason},
                ).to_dict()

            target = validation.get(
                "runtime_target_url", f"runtime://canonical/{prototype_workspace_id}/{candidate_snapshot_id}"
            )
            if not isinstance(target, str):
                raise ValueError("runtime_target_url is required")
            record, preview_grant = await self._preview_broker.stage_canonical_preview(
                writer,
                workspace_id=prototype_workspace_id,
                snapshot_id=candidate_snapshot_id,
                profile="canonical_preview",
                metadata={"candidate_snapshot_id": candidate_snapshot_id, "validation_mode": "publish"},
                target=target,
            )
            updated = await writer.update_workspace_state(
                prototype_workspace_id,
                canonical_snapshot_id=candidate_snapshot_id,
                last_known_good_snapshot_id=candidate_snapshot_id,
                canonical_preview_status="ready",
                publish_validation_status="validated",
            )
            if not updated or updated.get("canonical_snapshot_id") != candidate_snapshot_id:
                raise RuntimeError("failed to persist canonical workspace update")
            await self._record_decision(writer, promotion_request_id, "promoted", reviewer_id, review_notes)

        self._preview_broker.cache_committed_preview(record)
        return PrototypePromotionResult(
            status="promoted",
            prototype_workspace_id=prototype_workspace_id,
            candidate_snapshot_id=candidate_snapshot_id,
            canonical_snapshot_id=candidate_snapshot_id,
            preview_handle=preview_grant["preview_handle"],
            details={"preview_url": preview_grant["preview_url"]},
        ).to_dict()

    @staticmethod
    def _require_pending(request: dict[str, Any] | None) -> None:
        """Refuse repeated decisions, including ones made while validation ran."""
        if not request:
            raise ValueError("Prototype promotion request not found")
        status = request.get("status")
        if status != "pending":
            raise ValueError(f"Prototype promotion request is not pending: {status}")

    @staticmethod
    async def _record_decision(
        writer: PrototypeWorkspacesRepo,
        request_id: str | None,
        status: str,
        reviewer_id: int,
        notes: str | None,
    ) -> None:
        """Abort all staged changes if the request decision was not saved."""
        if request_id:
            updated = await writer.update_promotion_request(
                request_id,
                status=status,
                reviewed_by_user_id=reviewer_id,
                review_notes=notes,
            )
            if not updated or updated.get("status") != status:
                raise RuntimeError("failed to persist promotion request update")

    async def review_promotion_request(
        self,
        *,
        promotion_request_id: str,
        reviewer_user_id: int,
        decision: str,
        review_notes: str | None = None,
        review_baseline_snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Review a promotion request through one service-owned boundary."""
        promotion_request = await self._repo.get_promotion_request(promotion_request_id)
        if not promotion_request:
            raise ValueError("Prototype promotion request not found")

        workspace_id = str(promotion_request.get("prototype_workspace_id") or "")
        workspace = await self._repo.get_workspace(workspace_id)
        if not workspace:
            raise ValueError("Prototype workspace not found")

        reviewer_id = int(reviewer_user_id)
        if not self._is_promoter(workspace, reviewer_id):
            raise PermissionError("reviewer does not have prototype.promote permission")

        normalized_decision = str(decision or "").strip().lower()
        self._require_pending(promotion_request)
        candidate_snapshot_id = str(promotion_request.get("candidate_snapshot_id") or "")
        if normalized_decision == "reject":
            async with self._repo.promotion_transaction(workspace_id, promotion_request_id) as writer:
                current = await writer.get_workspace(workspace_id)
                if not current:
                    raise ValueError("Prototype workspace not found")
                if not self._is_promoter(current, reviewer_id):
                    raise PermissionError("reviewer does not have prototype.promote permission")
                pending = await writer.get_promotion_request(promotion_request_id)
                self._require_pending(pending)
                await self._record_decision(writer, promotion_request_id, "rejected", reviewer_id, review_notes)
            return {
                "status": "rejected",
                "prototype_workspace_id": workspace_id,
                "candidate_snapshot_id": candidate_snapshot_id,
                "canonical_snapshot_id": current.get("canonical_snapshot_id"),
                "details": {"review_notes": review_notes},
            }

        if normalized_decision == "approve":
            return await self.promote_candidate(
                prototype_workspace_id=workspace_id,
                candidate_snapshot_id=candidate_snapshot_id,
                reviewer_user_id=reviewer_id,
                review_baseline_snapshot_id=review_baseline_snapshot_id,
                promotion_request_id=promotion_request_id,
                review_notes=review_notes,
            )

        raise ValueError(f"Unsupported promotion review decision: {decision}")

    async def _detect_stale_candidate(
        self,
        *,
        candidate: dict[str, Any],
        review_baseline_snapshot_id: str,
    ) -> bool:
        if not review_baseline_snapshot_id:
            return False

        session_id = str(candidate.get("created_from_session_id") or "").strip()
        if session_id:
            session = await self._repo.get_session(session_id)
            if not session:
                return True
            return str(session.get("base_snapshot_id") or "").strip() != review_baseline_snapshot_id

        parent_snapshot_id = str(candidate.get("parent_snapshot_id") or "").strip()
        if parent_snapshot_id:
            return parent_snapshot_id != review_baseline_snapshot_id
        return False

    async def _run_publish_validator(self, **kwargs: Any) -> dict[str, Any]:
        validator = self._publish_validator
        if validator is None:
            return {"ok": True}

        candidate = None
        if hasattr(validator, "validate_publish_candidate"):
            candidate = validator.validate_publish_candidate(**kwargs)
        elif hasattr(validator, "validate"):
            candidate = validator.validate(**kwargs)
        elif callable(validator):
            candidate = validator(**kwargs)
        else:
            return {"ok": False, "reason": "publish validator is not callable"}

        if inspect.isawaitable(candidate):
            candidate = await candidate

        if isinstance(candidate, bool):
            return {"ok": bool(candidate)}
        if isinstance(candidate, dict):
            return dict(candidate)
        return {"ok": bool(candidate)}

    @staticmethod
    def _is_promoter(workspace: dict[str, Any], reviewer_user_id: int) -> bool:
        owner_user_id = int(workspace.get("owner_user_id"))
        if reviewer_user_id == owner_user_id:
            return True
        return reviewer_user_id in _normalize_promoter_ids(workspace.get("designated_promoter_ids"))

    @staticmethod
    async def _assert_branch_actor_active(
        *,
        repo: PrototypeWorkspacesRepo,
        actor_type: str,
        actor_shared_actor_id: str | None,
    ) -> None:
        if str(actor_type or "").strip().lower() != "external_collaborator":
            return
        actor = await repo.get_shared_actor(str(actor_shared_actor_id or ""))
        if not actor or actor.get("is_revoked") or actor.get("revoked_at"):
            raise PrototypeTerminalRuntimeError("revoked shared actor cannot create or reuse branch sessions")
        expires_at = _normalize_datetime(actor.get("expires_at"))
        if expires_at and expires_at <= datetime.now(timezone.utc):
            raise PrototypeTerminalRuntimeError("expired shared actor cannot create or reuse branch sessions")

    async def _assert_session_is_active(
        self,
        session: dict[str, Any],
        *,
        repo: PrototypeWorkspacesRepo | None = None,
    ) -> None:
        if session.get("is_revoked") or session.get("revoked_at"):
            raise PrototypeTerminalRuntimeError("revoked session cannot save snapshots")
        expires_at = _normalize_datetime(session.get("expires_at"))
        if expires_at and expires_at <= datetime.now(timezone.utc):
            raise PrototypeTerminalRuntimeError("expired session cannot save snapshots")
        actor_type = str(session.get("actor_type") or "").strip().lower()
        if actor_type != "external_collaborator":
            return
        actor_repo = repo or self._repo
        actor = await actor_repo.get_shared_actor(str(session.get("actor_shared_actor_id") or ""))
        if not actor or actor.get("is_revoked") or actor.get("revoked_at"):
            raise PrototypeTerminalRuntimeError("revoked shared actor cannot save snapshots")
        actor_expires_at = _normalize_datetime(actor.get("expires_at"))
        if actor_expires_at and actor_expires_at <= datetime.now(timezone.utc):
            raise PrototypeTerminalRuntimeError("expired shared actor cannot save snapshots")


class PrototypePromotionService(PrototypeWorkspaceService):
    """Compatibility alias for tests and future focused promotion entrypoints."""
