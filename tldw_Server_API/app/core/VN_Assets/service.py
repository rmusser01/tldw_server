"""Service orchestration for VN asset pack metadata."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    ASSET_TYPE_BACKGROUND,
    ASSET_TYPE_DEPTH_COMPANION,
    DEFAULT_VN_ASSET_PACK_ITEM_LIMIT,
    DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    ERROR_ITEM_LIMIT_EXCEEDED,
    ERROR_SLOT_VARIANT_LIMIT_EXCEEDED,
    ITEM_REVIEW_STATUS_APPROVED,
    SLOT_STATUS_APPROVED,
    SLOT_STATUS_CANCELLED,
    SLOT_STATUS_FAILED,
    SLOT_STATUS_REVIEWING,
    SLOT_STATUS_SKIPPED,
    WARNING_DEPTH_UNAVAILABLE,
)
from tldw_Server_API.app.core.DB_Management.vn_asset_contracts import VNAssetApprovalFile
from tldw_Server_API.app.core.DB_Management.vn_asset_slot_state import derive_slot_status
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.exceptions import VNAssetGenerationError
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.core.VN_Assets import derived
from tldw_Server_API.app.core.VN_Assets.cast import read_cast, slot_actor
from tldw_Server_API.app.core.VN_Assets.cleanup_audit import CleanupAudit
from tldw_Server_API.app.core.VN_Assets.jobs import (
    VN_ASSETS_DOMAIN,
    build_legacy_activity_reader,
    create_enqueue_batch_job,
    recover_enqueue_batch_job,
    vn_asset_batch_group,
)
from tldw_Server_API.app.core.VN_Assets.manifest import build_manifest as build_core_manifest
from tldw_Server_API.app.core.VN_Assets.matrix import expand_starter_matrix
from tldw_Server_API.app.core.VN_Assets.models import (
    SlotReadiness,
    VNAssetItem,
    VNAssetPack,
    VNAssetSlot,
)
from tldw_Server_API.app.core.VN_Assets.prompts import PromptBudgets, build_prompt_preview
from tldw_Server_API.app.core.VN_Assets.recipe import (
    build_authored_recipe,
    load_execution_recipe,
    load_recipe,
    slot_recipe,
)
from tldw_Server_API.app.core.VN_Assets.runtime_integrity import (
    VNAssetRuntimeFileLoader,
    VNAssetRuntimeReference,
    inspect_runtime_assets,
    manifest_runtime_references,
)
from tldw_Server_API.app.core.VN_Assets.state import derive_pack_readiness
from tldw_Server_API.app.core.VN_Assets.storage import (
    detect_image_dimensions,
    generated_file_matches_vn_asset,
    generated_file_size_bytes,
    image_format_from_mime_type,
    resolve_vn_asset_storage_path,
    unlink_vn_asset_storage_file,
)
from tldw_Server_API.app.core.VN_Assets.storage_inventory import (
    VN_RETENTION_DAYS,
    retention_has_elapsed,
    storage_work_is_active,
)
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import (
    VALID_REVIEW_STATUSES,
    VNAssetBulkReviewRequest,
    VNAssetCleanupFailure,
    VNAssetCleanupFile,
    VNAssetCleanupRequest,
    VNAssetCleanupResponse,
    VNAssetCleanupStage,
    VNAssetGenerationRequest,
    VNAssetGenerationStatusResponse,
    VNAssetItemResponse,
    VNAssetManifestResponse,
    VNAssetPackCreate,
    VNAssetPackResponse,
    VNAssetPackUpdate,
    VNAssetPromptPreviewRequest,
    VNAssetPromptPreviewResponse,
    VNAssetReadinessResponse,
    VNAssetReviewRequest,
    VNAssetSlotCreate,
    VNAssetSlotResponse,
    VNAssetSlotUpdate,
)
from tldw_Server_API.app.core.VN_Assets.worker import authored_variant_recipe

VN_ASSET_APPROVED_CLEANUP_CONFIRMATION = "DELETE APPROVED VN ASSETS"


class VNAssetPackService:
    """Pure service/repository orchestration for VN asset packs."""

    def __init__(
        self,
        db: CharactersRAGDB,
        *,
        owner_user_id: int,
        item_limit: int = DEFAULT_VN_ASSET_PACK_ITEM_LIMIT,
        jobs_manager: Any | None = None,
    ) -> None:
        self.repo = VNAssetPacksRepository.initialized(db)
        self.owner_user_id = owner_user_id
        self.item_limit = item_limit
        self.jobs_manager = jobs_manager
        if jobs_manager is not None:
            self.repo.legacy_activity_reader = build_legacy_activity_reader(jobs_manager)

    def claim_or_replay_idempotency(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str | None,
        payload_hash: str,
        storage_token: str | None = None,
        generation_pack_id: int | None = None,
        jobs_manager: Any | None = None,
    ) -> dict[str, Any] | None:
        """Claim an operation or return its persisted/recovered JSON response.

        None admits new work (or an operation without a key). Unfinished
        linked generation receipts recover only when a pack is supplied;
        other pending receipts raise the stable in-progress code.
        """
        if not idempotency_key:
            return None
        record, claimed = self.repo.claim_idempotency_record(
            owner_user_id=owner_user_id,
            scope=scope,
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            storage_token=storage_token,
        )
        if claimed:
            return None
        if str(record.get("status") or "completed") == "completed":
            return json.loads(str(record["response_json"]))
        if generation_pack_id is None or record.get("batch_id") is None:
            raise VNAssetGenerationError(
                "idempotency_key_in_progress",
                retryable=True,
                operation="claim_or_replay_idempotency",
            )
        with self.repo.generation_transaction():
            # Another client may have completed the receipt after our claim.
            current = self.repo.get_idempotency_record(
                owner_user_id=owner_user_id,
                scope=scope,
                resource_id=resource_id,
                idempotency_key=idempotency_key,
            )
            if current is not None and current["status"] == "completed":
                return json.loads(str(current["response_json"]))
            try:
                response = self._recover_generation_receipt_data(
                    current or record,
                    pack_id=generation_pack_id,
                    jobs_manager=jobs_manager,
                )
            except VNAssetGenerationError:
                raise
            except ValueError as exc:
                raise VNAssetGenerationError(
                    str(exc),
                    pack_id=generation_pack_id,
                    operation="recover_generation_receipt",
                ) from exc
            self.complete_idempotency_response(
                owner_user_id=owner_user_id,
                scope=scope,
                resource_id=resource_id,
                idempotency_key=idempotency_key,
                payload_hash=payload_hash,
                response=response,
            )
            return response

    def complete_idempotency_response(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str | None,
        payload_hash: str,
        response: Mapping[str, Any],
    ) -> None:
        """Persist an operation's JSON response without transport models."""
        if not idempotency_key:
            return
        self.repo.complete_idempotency_record(
            owner_user_id=owner_user_id,
            scope=scope,
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=response,
        )

    def create_pack(self, request: VNAssetPackCreate) -> VNAssetPackResponse:
        requested_planned_count = _planned_output_count_from_budget(request.generation_budget)
        if requested_planned_count is not None:
            self._enforce_item_limit(requested_planned_count)

        cast = None
        if request.cast is not None:
            cast = read_cast({"cast_json": json.dumps(request.cast), "primary_character_id": request.primary_character_id})
            if any(self.repo.get_character(cid) is None for cid in request.cast.values()):
                raise ValueError("cast_character_not_found")
        if request.apply_starter_matrix:
            if self.repo.get_character(request.primary_character_id) is None:
                raise ValueError("primary_character_not_found")
            expand_starter_matrix(
                primary_character_id=request.primary_character_id,
                variant_count=request.starter_matrix_variant_count,
                cast=cast,
                max_items=self.item_limit,
            )

        pack = self.repo.create_pack(
            owner_user_id=self.owner_user_id,
            primary_character_id=request.primary_character_id,
            title=request.title,
            description=request.description,
            content_rating=request.content_rating,
            source_world_book_ids=request.source_world_book_ids,
            scenario_notes=request.scenario_notes,
            style_prompt=request.style_prompt,
            negative_prompt=request.negative_prompt,
            default_backend=request.default_backend,
            default_model=request.default_model,
            default_dimensions=request.default_dimensions,
            style_lock=request.style_lock,
            generation_budget=request.generation_budget,
            cast=cast,
        )
        response = self._pack_response(pack)
        if request.apply_starter_matrix:
            self.apply_matrix(
                response.id,
                "starter",
                {"variant_count": request.starter_matrix_variant_count},
            )
            return self.get_pack(response.id)
        return response

    def list_packs(self) -> list[VNAssetPackResponse]:
        packs = self.repo.list_packs(owner_user_id=self.owner_user_id)
        counts = self.repo.planned_output_counts(owner_user_id=self.owner_user_id)
        return [self._pack_response(pack, planned_output_count=counts.get(pack["id"], 0)) for pack in packs]

    def list_packs_for_setup(
        self,
        *,
        query: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[VNAssetPackResponse], bool]:
        rows, has_more = self.repo.list_packs_for_setup(
            owner_user_id=self.owner_user_id,
            query=query,
            limit=limit,
            offset=offset,
        )
        return [
            self._pack_response(pack, planned_output_count=0)
            for pack in rows
        ], has_more

    def get_pack(self, pack_id: int) -> VNAssetPackResponse:
        return self._pack_response(self._require_pack(pack_id))

    def update_pack(self, pack_id: int, request: VNAssetPackUpdate) -> VNAssetPackResponse:
        self._require_pack(pack_id)
        fields = request.model_dump(exclude_unset=True)
        requested_planned_count = _planned_output_count_from_budget(fields.get("generation_budget"))
        if requested_planned_count is not None:
            self._enforce_item_limit(requested_planned_count)
        updated = self.repo.update_pack(pack_id, fields)
        if updated is None:
            raise ValueError("pack_not_found")
        self._enforce_pack_item_limit(pack_id)
        return self._pack_response(updated)

    def soft_delete_pack(self, pack_id: int) -> None:
        self._require_pack(pack_id)
        self.repo.soft_delete_pack(pack_id)

    def apply_matrix(
        self,
        pack_id: int,
        matrix_key: str,
        overrides: dict[str, Any],
    ) -> list[VNAssetSlotResponse]:
        pack = self._require_pack(pack_id)
        if matrix_key != "starter":
            raise ValueError("unknown_matrix")

        variant_count = _matrix_variant_count_from_overrides(overrides)
        if variant_count > DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT:
            raise ValueError(ERROR_SLOT_VARIANT_LIMIT_EXCEEDED)
        matrix_slots = expand_starter_matrix(
            primary_character_id=int(pack["primary_character_id"]),
            variant_count=variant_count,
            cast=read_cast(pack),
            max_items=self.item_limit,
        )
        created_rows = self.repo.create_slots_for_matrix(
            item_limit=self.item_limit,
            pack_id=pack_id,
            slot_specs=[_slot_create_spec(slot) for slot in matrix_slots],
        )
        return [self._slot_response(row) for row in created_rows]

    def list_slots(self, pack_id: int) -> list[VNAssetSlotResponse]:
        self._require_pack(pack_id)
        return [self._slot_response(row) for row in self.repo.list_slots(pack_id)]

    def create_slot(self, pack_id: int, request: VNAssetSlotCreate) -> VNAssetSlotResponse:
        pack = self._require_pack(pack_id)
        if read_cast(pack):
            if request.asset_type != "sprite" and "member_key" in request.labels:
                raise ValueError("invalid_cast_member")
            member, _ = slot_actor(pack, {"asset_type": request.asset_type, "labels_json": json.dumps(request.labels)})
            neutral = (
                member is not None and request.labels.get("emotion") == "neutral"
                and request.labels.get("pose") == "standing" and request.labels.get("action") is None
            )
            if neutral or request.slot_key in {"sprite.lead.neutral", "sprite.guest.neutral"}:
                if not neutral or request.slot_key != f"sprite.{member}.neutral" or not request.required_for_runtime:
                    raise ValueError("invalid_cast_neutral_slot")
        if request.depends_on_slot_id is not None:
            self._require_slot_in_pack(pack_id, request.depends_on_slot_id)
        try:
            created = self.repo.create_slot(
                item_limit=self.item_limit,
                pack_id=pack_id,
                asset_type=request.asset_type,
                slot_key=request.slot_key,
                labels=request.labels,
                prompt_template=request.prompt_template,
                negative_prompt_template=request.negative_prompt_template,
                variant_count=request.variant_count,
                width=request.width,
                height=request.height,
                backend_override=request.backend_override,
                model_override=request.model_override,
                seed_policy=request.seed_policy,
                requires_review=request.requires_review,
                required_for_runtime=request.required_for_runtime,
                depends_on_slot_id=request.depends_on_slot_id,
                status=request.status,
                last_error=request.last_error,
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("slot_already_exists") from exc
        return self._slot_response(created)

    def update_slot_for_pack(
        self,
        pack_id: int,
        slot_id: int,
        request: VNAssetSlotUpdate,
    ) -> VNAssetSlotResponse:
        self._require_slot_in_pack(pack_id, slot_id)
        if request.depends_on_slot_id is not None:
            self._validate_slot_dependency(pack_id, slot_id, request.depends_on_slot_id)
        return self.update_slot(slot_id, request)

    def update_slot(self, slot_id: int, request: VNAssetSlotUpdate) -> VNAssetSlotResponse:
        slot = self._require_owned_slot(slot_id)
        fields = request.model_dump(exclude_unset=True)
        pack_id = int(slot["pack_id"])
        if {"labels", "asset_type", "slot_key", "required_for_runtime"} & fields.keys() and read_cast(self._require_pack(pack_id)):
            if slot["required_for_runtime"] and not fields.get("required_for_runtime", True):
                raise ValueError("required_cast_slot")
            if fields.get("asset_type", slot["asset_type"]) != slot["asset_type"]:
                raise ValueError("immutable_cast_slot")
            if slot["asset_type"] != "sprite" and "member_key" in (fields.get("labels") or {}):
                raise ValueError("invalid_cast_member")
            if slot["asset_type"] != "sprite" and fields.get("slot_key") in {"sprite.lead.neutral", "sprite.guest.neutral"}:
                raise ValueError("invalid_cast_neutral_slot")
            if slot["asset_type"] == "sprite" and (
                fields.get("labels", json.loads(slot["labels_json"])) != json.loads(slot["labels_json"])
                or fields.get("slot_key", slot["slot_key"]) != slot["slot_key"]
            ):
                raise ValueError("immutable_cast_slot")
        if "depends_on_slot_id" in fields and fields["depends_on_slot_id"] is not None:
            self._validate_slot_dependency(
                pack_id,
                slot_id,
                int(fields["depends_on_slot_id"]),
            )
        if "slot_key" in fields and any(
            int(row["id"]) != slot_id and str(row["slot_key"]) == str(fields["slot_key"])
            for row in self.repo.list_slots(pack_id)
        ):
            raise ValueError("slot_already_exists")
        try:
            updated = self.repo.update_slot(slot_id, fields, item_limit=self.item_limit)
        except sqlite3.IntegrityError as exc:
            raise ValueError("slot_already_exists") from exc
        if updated is None:
            raise ValueError("slot_not_found")
        return self._slot_response(updated)

    def delete_slot(self, pack_id: int, slot_id: int) -> None:
        slot = self._require_slot_in_pack(pack_id, slot_id)
        if slot["required_for_runtime"] and read_cast(self._require_pack(pack_id)):
            raise ValueError("required_cast_slot")
        if any(
            int(row["depends_on_slot_id"] or 0) == slot_id
            for row in self.repo.list_slots(pack_id)
        ):
            raise ValueError("slot_has_dependents")
        try:
            self.repo.delete_slot(slot_id)
        except sqlite3.IntegrityError as exc:
            raise ValueError("slot_has_dependents") from exc

    def list_items(self, pack_id: int) -> list[VNAssetItemResponse]:
        """List published candidates while preserving legacy hidden-item visibility."""
        self._require_pack(pack_id)
        return [
            self._item_response(row)
            for row in self.repo.list_items(pack_id)
            if not self.repo.item_is_unpublished(int(row["id"]))
            and (row["review_status"] != "hidden" or row["generated_file_id"] is not None)
        ]

    def get_item_for_pack(self, pack_id: int, item_id: int) -> VNAssetItemResponse:
        return self._item_response(self._require_item_in_pack(pack_id, item_id))

    async def cleanup_pack(
        self,
        pack_id: int,
        request: VNAssetCleanupRequest,
        *,
        files_repo: Any,
        unregister_generated_file: Any | None = None,
        blocker_provider: Any | None = None,
        audit: CleanupAudit | None = None,
    ) -> VNAssetCleanupResponse:
        """Preview cleanup or checkpoint the confirmed effects of its execution."""
        prior = audit.resume() if audit else None
        targets = audit.progress.get("targets") if audit else None
        if prior:
            if prior.failed_step:
                return prior
            if targets is not None:
                finished = set(prior.skipped_file_ids) | set(prior.unregistered_file_ids)
                targets = {key: value for key, value in targets.items() if value not in finished}
                if not targets:
                    return prior
        await self.repo.run_pack_operation(self._require_pack, pack_id)
        statuses = set(request.effective_statuses)
        if invalid_statuses := sorted(statuses - VALID_REVIEW_STATUSES):
            raise ValueError(f"invalid_review_status:{','.join(invalid_statuses)}")

        retention_now = None
        if request.retention_only:
            if not request.dry_run:
                raise ValueError("retention_preview_requires_dry_run")
            if await storage_work_is_active(
                self.repo, owner_user_id=self.owner_user_id, pack_id=pack_id, jobs_manager=self.jobs_manager,
            ):
                return VNAssetCleanupResponse(dry_run=True, retention_deferred=True)
            statuses.intersection_update(VN_RETENTION_DAYS)
            retention_now = datetime.now(timezone.utc)

        includes_approved = ITEM_REVIEW_STATUS_APPROVED in statuses
        if includes_approved and not request.include_approved:
            raise ValueError("cleanup_approved_requires_include_approved")
        if includes_approved and not _approved_cleanup_confirmed(request):
            raise ValueError("cleanup_confirmation_required")

        item_ids = set(request.item_ids or [])

        def select_candidates() -> tuple[list[int], list[dict[str, Any]]]:
            """Read item references together on one SQLite worker."""
            skipped_file_ids: list[int] = []
            candidate_items: list[dict[str, Any]] = []

            for item in self.repo.list_items(pack_id):
                item_id = int(item["id"])
                if item_ids and item_id not in item_ids:
                    continue
                if str(item["review_status"]) not in statuses:
                    continue
                if retention_now is not None and not retention_has_elapsed(item, now=retention_now):
                    continue
                raw_file_id = item["generated_file_id"]
                if raw_file_id is None:
                    continue
                file_id = int(raw_file_id)
                if targets is not None and targets.get(str(item_id)) != file_id:
                    continue
                if self.repo.count_items_referencing_generated_file(file_id, exclude_item_id=item_id) > 0:
                    skipped_file_ids.append(file_id)
                    continue
                candidate_items.append(item)
            return skipped_file_ids, candidate_items

        skipped_file_ids, candidate_items = await self.repo.run_pack_operation(select_candidates)
        blockers_by_file_id = await _cleanup_blockers_for_items(
            blocker_provider,
            repo=self.repo,
            pack_id=pack_id,
            owner_user_id=self.owner_user_id,
            candidates=candidate_items,
        )
        cleanup_blocked: list[dict[str, Any]] = []
        if blockers_by_file_id:
            unblocked_items: list[dict[str, Any]] = []
            for item in candidate_items:
                file_id = int(item["generated_file_id"])
                blockers = blockers_by_file_id.get(file_id)
                if blockers:
                    skipped_file_ids.append(file_id)
                    cleanup_blocked.append(
                        {
                            "item_id": int(item["id"]),
                            "file_id": file_id,
                            "blockers": blockers,
                        }
                    )
                    continue
                unblocked_items.append(item)
            candidate_items = unblocked_items

        candidate_results = await asyncio.gather(
            *(
                _cleanup_candidate_for_item(
                    item,
                    files_repo=files_repo,
                    owner_user_id=self.owner_user_id,
                )
                for item in candidate_items
            )
        )
        candidates = [
            candidate
            for candidate in candidate_results
            if candidate is not None
        ]
        candidate_reclaimed_bytes = sum(byte_count for _, _, byte_count in candidates)

        files_would_delete = len(candidates)
        if request.dry_run:
            if request.retention_only and await storage_work_is_active(
                self.repo, owner_user_id=self.owner_user_id, pack_id=pack_id, jobs_manager=self.jobs_manager,
            ):
                return VNAssetCleanupResponse(dry_run=True, retention_deferred=True)
            return VNAssetCleanupResponse(
                dry_run=True,
                removed_item_ids=[],
                removed_file_count=0,
                files_would_delete=files_would_delete,
                files_deleted=0,
                skipped_file_ids=skipped_file_ids,
                blocked_count=len(cleanup_blocked),
                cleanup_blocked=cleanup_blocked,
                reclaimed_bytes=candidate_reclaimed_bytes,
                candidate_item_ids=[int(item["id"]) for item, _, _ in candidates],
            )

        result = VNAssetCleanupResponse(
            dry_run=False,
            files_would_delete=files_would_delete,
            skipped_file_ids=skipped_file_ids,
            blocked_count=len(cleanup_blocked),
            cleanup_blocked=cleanup_blocked,
        )
        if audit is not None:
            if prior:
                result = prior
                if targets is not None:
                    eligible = {int(record["id"]) for _, record, _ in candidates}
                    result.skipped_file_ids.extend(file_id for file_id in targets.values() if file_id not in eligible)
                    result.cleanup_blocked.extend(cleanup_blocked)
                    result.blocked_count = len(result.cleanup_blocked)
            audit.progress["targets"] = {str(item["id"]): int(record["id"]) for item, record, _ in candidates}
            await audit.save(result, None)

        for item, record, byte_count in candidates:
            item_id = int(item["id"])
            file_id = int(record["id"])
            storage_path = str(record.get("storage_path") or "")
            target = VNAssetCleanupFile(item_id=item_id, file_id=file_id)
            if audit is not None:
                await audit.save(result, target)
            stage: VNAssetCleanupStage = "resolve_path"
            try:
                if storage_path:
                    try:
                        await asyncio.to_thread(
                            resolve_vn_asset_storage_path, user_id=self.owner_user_id, storage_path=storage_path,
                        )
                    except ValueError:
                        logger.warning(
                            "Skipping VN asset cleanup with invalid storage path: pack_id={} item_id={} file_id={}",
                            pack_id,
                            item_id,
                            file_id,
                        )
                        result.skipped_file_ids.append(file_id)
                        if audit:
                            await self.repo.run_pack_operation(audit.confirm, result)
                        continue

                stage = "unregister"
                if not await _hard_delete_generated_file(
                    files_repo,
                    file_id,
                    unregister_generated_file=unregister_generated_file,
                ):
                    result.skipped_file_ids.append(file_id)
                    if audit:
                        await self.repo.run_pack_operation(audit.confirm, result)
                    continue

                result.files_deleted += 1
                result.removed_file_count += 1
                result.reclaimed_bytes += byte_count
                result.unregistered_file_ids.append(file_id)
                stage = "remove_item"
                if audit is not None:
                    await self.repo.run_pack_operation(audit.remove_item, result, target)
                elif await self.repo.run_pack_operation(self.repo.delete_item, item_id):
                    result.removed_item_ids.append(item_id)
                stage = "unlink"
                if storage_path and await asyncio.to_thread(
                    unlink_vn_asset_storage_file, user_id=self.owner_user_id, storage_path=storage_path,
                ):
                    result.unlinked_file_ids.append(file_id)
            except Exception as exc:
                if audit is None:
                    raise
                logger.warning(
                    "VN asset cleanup stopped at {} for pack_id={} item_id={} file_id={} ({})",
                    stage,
                    pack_id,
                    item_id,
                    file_id,
                    type(exc).__name__,
                )
                result.failed_step = VNAssetCleanupFailure(item_id=item_id, file_id=file_id, stage=stage)
            # Cancellation leaves the uncertain step intact. A finally block
            # would erase the only evidence of a possibly committed deletion.
            if audit is not None:
                await self.repo.run_pack_operation(audit.confirm, result)
            if result.failed_step:
                break

        return result

    def _depth_parent(self, pack_id: int, slot: Mapping[str, Any], parent_id: int) -> dict[str, Any]:
        """Require an approved background in the configured dependency slot."""
        parent = self._require_item_in_pack(pack_id, parent_id)
        background = self._require_slot_in_pack(pack_id, parent["slot_id"])
        if (
            slot["asset_type"] != ASSET_TYPE_DEPTH_COMPANION
            or background["asset_type"] != ASSET_TYPE_BACKGROUND
            or slot["depends_on_slot_id"] not in (None, parent["slot_id"])
            or parent["review_status"] != ITEM_REVIEW_STATUS_APPROVED
        ):
            raise ValueError("vn_asset_invalid_depth_parent")
        return parent

    async def upload_item(
        self,
        pack_id: int,
        *,
        slot_id: int,
        image_bytes: bytes,
        mime_type: str,
        variant_index: int = 0,
        storage_token: str | None = None,
        parent_item_id: int | None = None,
        sprite_cutout: bool = False,
    ) -> VNAssetItemResponse:
        def transaction():
            """Keep external storage outside both fenced metadata transactions."""
            if storage_token is None:
                return nullcontext({})
            return self.repo.storage_transaction(
                owner_user_id=self.owner_user_id,
                scope="vn_asset_item_upload",
                resource_id=f"pack:{pack_id}:slot:{slot_id}",
                storage_token=storage_token,
            )

        def reserve_item(image_bytes: bytes) -> tuple[dict[str, Any], dict[str, Any], str, int, int, bytes]:
            """Validate and transform the image before reserving a reusable hidden item."""
            self._require_pack(pack_id)
            slot = self._require_slot_in_pack(pack_id, slot_id)
            _validate_variant_index(slot, variant_index)
            image_format = image_format_from_mime_type(mime_type)
            width, height = detect_image_dimensions(image_bytes, mime_type)

            crop = None
            if sprite_cutout:
                if slot["asset_type"] != "sprite" or parent_item_id is not None:
                    raise ValueError("vn_sprite_slot_required")
                image_bytes, crop = derived.sprite_cutout(image_bytes)
                width, height = crop["width"], crop["height"]
                image_format = "png"
            elif parent_item_id is not None:
                parent = self._depth_parent(pack_id, slot, parent_item_id)
                width, height = derived.depth_size(image_bytes, parent["width"], parent["height"])
            elif slot["asset_type"] == ASSET_TYPE_DEPTH_COMPANION:
                raise ValueError("vn_asset_depth_parent_required")

            direct_hash = None
            if storage_token is None:
                direct_hash = f"{mime_type}:{parent_item_id}:{sprite_cutout}:{hashlib.sha256(image_bytes).hexdigest()}"
            with transaction() as progress:
                item = self.repo.reserve_upload_item(
                    pack_id=pack_id,
                    capacity_limit=self.item_limit,
                    slot_id=slot_id,
                    variant_index=variant_index,
                    mime_type="image/png" if crop else mime_type,
                    width=width,
                    height=height,
                    bytes=len(image_bytes),
                    parent_item_id=parent_item_id,
                    depth_kind="uploaded" if parent_item_id else None,
                    has_alpha=True if crop else None,
                    crop_box=crop,
                    trim_status="processed" if crop else "unknown",
                    progress=progress,
                    direct_hash=direct_hash,
                )
            return item, slot, image_format, width, height, image_bytes

        item, slot, image_format, width, height, image_bytes = await self.repo.run_pack_operation(
            reserve_item, image_bytes,
        )
        item_id = int(item["id"])
        # AuthNZ returns the existing registration for this owner/item pair
        # after a crash between its commit and the local attachment.
        try:
            record = await generated_file_helpers.save_and_register_vn_asset_image(
                user_id=self.owner_user_id,
                image_bytes=image_bytes,
                image_format=image_format,
                pack_id=pack_id,
                item_id=item_id,
                asset_type=str(slot["asset_type"]),
                labels=_loads_json(slot["labels_json"], {}),
            )
        except Exception:
            if storage_token is None:
                await self.repo.run_pack_operation(self.repo.delete_item, item_id)
            raise

        def attach() -> VNAssetItemResponse:
            """Publish storage and the replay response together on one connection."""
            try:
                with transaction() as progress, self.repo.generation_transaction():
                    updated_item = self.repo.attach_registered_item(
                        item_id,
                        generated_file_id=int(record["id"]),
                        storage_ref=record.get("storage_path"),
                        mime_type=str(record.get("mime_type") or item["mime_type"]),
                        width=width,
                        height=height,
                        bytes=len(image_bytes),
                        backend_metadata={
                            "upload": {
                                "original_mime_type": mime_type,
                                "image_format": image_format,
                            }
                        },
                    )
                    response = self._item_response(updated_item)
                    progress["uploaded"] = response.model_dump(mode="json")
            except VNAssetGenerationError as exc:
                if storage_token is not None and exc.code == "vn_asset_storage_handoff_retryable":
                    self.repo.retry_upload_attachment(
                        owner_user_id=self.owner_user_id,
                        resource_id=f"pack:{pack_id}:slot:{slot_id}",
                        storage_token=storage_token,
                    )
                raise
            return response

        return await self.repo.run_pack_operation(attach)

    def review_item_for_pack(
        self,
        pack_id: int,
        item_id: int,
        request: VNAssetReviewRequest,
        *,
        verified_file: VNAssetApprovalFile | None = None,
    ) -> VNAssetItemResponse:
        self._require_item_in_pack(pack_id, item_id)
        return self.review_item(item_id, request, verified_file=verified_file)

    def review_item(
        self,
        item_id: int,
        request: VNAssetReviewRequest,
        *,
        verified_file: VNAssetApprovalFile | None = None,
    ) -> VNAssetItemResponse:
        if request.review_status not in VALID_REVIEW_STATUSES:
            raise ValueError("invalid_review_status")
        if request.preferred and request.review_status != ITEM_REVIEW_STATUS_APPROVED:
            raise ValueError("preferred_item_must_be_approved")
        self._require_owned_item(item_id)
        item = self.repo.update_item_review(
            item_id,
            review_status=request.review_status,
            preferred=request.preferred,
            verified_file=verified_file,
        )
        if item is None:
            raise ValueError("item_not_found")
        if str(item["review_status"]) == ITEM_REVIEW_STATUS_APPROVED:
            self._maybe_enqueue_lazy_depth_companion(item)
        return self._item_response(item)

    def bulk_review_items(
        self,
        request: VNAssetBulkReviewRequest,
        *,
        verified_files: Mapping[int, VNAssetApprovalFile] | None = None,
    ) -> list[VNAssetItemResponse]:
        if request.review_status not in VALID_REVIEW_STATUSES:
            raise ValueError("invalid_review_status")
        for item_id in request.item_ids:
            self._require_owned_item(item_id)

        updated_items = self.repo.bulk_update_item_review(
            request.item_ids,
            review_status=request.review_status,
            verified_files=verified_files,
        )
        if request.review_status == ITEM_REVIEW_STATUS_APPROVED:
            for item in updated_items:
                self._maybe_enqueue_lazy_depth_companion(item)
        return [self._item_response(item) for item in updated_items]

    def bulk_review_items_for_pack(
        self,
        pack_id: int,
        request: VNAssetBulkReviewRequest,
        *,
        verified_files: Mapping[int, VNAssetApprovalFile] | None = None,
    ) -> list[VNAssetItemResponse]:
        self._require_pack(pack_id)
        for item_id in request.item_ids:
            self._require_item_in_pack(pack_id, item_id)
        return self.bulk_review_items(request, verified_files=verified_files)

    def set_preferred_item(self, pack_id: int, item_id: int) -> VNAssetItemResponse:
        item = self._require_item_in_pack(pack_id, item_id)
        return self.review_item(
            item_id,
            VNAssetReviewRequest(review_status=str(item["review_status"]), preferred=True),
        )

    def get_readiness(self, pack_id: int) -> VNAssetReadinessResponse:
        """Derive readiness for callers that already manage file availability."""
        pack = self._require_pack(pack_id)
        slots = [self._slot_model(row) for row in self.repo.list_slots(pack_id)]
        return self._readiness_for_metadata(slots, self._items_by_slot_id(pack_id), cast=read_cast(pack))

    async def get_runtime_readiness(
        self, pack_id: int, *, load_file_records: VNAssetRuntimeFileLoader,
    ) -> VNAssetReadinessResponse:
        """Check emitted assets and required slots against the same pack metadata."""
        def snapshot() -> tuple[list[VNAssetSlot], dict[int, list[VNAssetItem]], set[int], list[VNAssetRuntimeReference], dict[str, int] | None]:
            """Freeze emitted assets and required slots before asynchronous file inspection."""
            pack = self._pack_model(self._require_pack(pack_id))
            slots = [self._slot_model(row) for row in self.repo.list_slots(pack_id)]
            items_by_slot_id = self._items_by_slot_id(pack_id)
            assets = build_core_manifest(
                pack=pack, slots=slots, items=(item for group in items_by_slot_id.values() for item in group),
            )["assets"]
            runtime_slot_ids = {asset["slot_id"] for collection in assets.values() for asset in collection}
            return slots, items_by_slot_id, runtime_slot_ids, manifest_runtime_references(assets), pack.cast

        slots, items_by_slot_id, runtime_slot_ids, references, cast = await self.repo.run_pack_operation(snapshot)
        issues = await inspect_runtime_assets(
            references,
            user_id=self.owner_user_id,
            load_file_records=load_file_records,
        )
        return self._readiness_for_metadata(
            slots,
            items_by_slot_id,
            runtime_slot_ids=runtime_slot_ids,
            cast=cast,
            approved_item_errors=(f"{issue['code']}:{issue['item_id']}" for issue in issues),
        )

    def _readiness_for_metadata(
        self,
        slots: list[VNAssetSlot],
        items_by_slot_id: dict[int, list[VNAssetItem]],
        *,
        runtime_slot_ids: set[int] | None = None,
        cast: dict[str, int] | None = None,
        approved_item_errors: Iterable[str] = (),
    ) -> VNAssetReadinessResponse:
        required: list[SlotReadiness] = []
        optional: list[SlotReadiness] = []

        for slot in slots:
            review_statuses = [
                item.review_status
                for item in items_by_slot_id.get(slot.id or 0, [])
            ]
            status = self._derived_slot_status(slot, review_statuses)
            if status == SLOT_STATUS_APPROVED and runtime_slot_ids is not None and slot.id not in runtime_slot_ids:
                status = SLOT_STATUS_REVIEWING
            warnings = self._slot_warnings(slot, status)
            readiness = SlotReadiness(
                slot_id=slot.id or 0,
                status=status,
                warnings=tuple(warnings),
            )
            if slot.required_for_runtime:
                required.append(readiness)
            else:
                optional.append(readiness)

        errors = list(approved_item_errors)
        if cast:
            for member in cast:
                key = f"sprite.{member}.neutral"
                if not any(
                    slot.slot_key == key and slot.asset_type == "sprite" and slot.labels.get("member_key") == member
                    and slot.required_for_runtime for slot in slots
                ):
                    errors.append(f"missing_cast_slot:{member}:{key}")
        readiness = derive_pack_readiness(
            required_slots=required,
            optional_slots=optional,
            active_jobs=sum(1 for slot in slots if slot.status == "generating"),
            approved_item_errors=errors,
        )
        return VNAssetReadinessResponse(
            ready=readiness.ready,
            status=readiness.status,
            warnings=list(readiness.warnings),
            errors=list(readiness.errors),
        )

    def _pin_depth_parents(
        self,
        pack_id: int,
        slots: list[dict[str, Any]],
        recipe: dict[str, Any],
        triggered_by: int | None,
    ) -> None:
        """Freeze a reviewed parent when approval or an unambiguous slot identifies one."""
        by_slot: dict[int, list[dict[str, Any]]] | None = None
        for slot, entry in zip(slots, recipe["slots"], strict=True):
            if slot["asset_type"] != ASSET_TYPE_DEPTH_COMPANION or not entry["variant_count"]:
                continue
            parent_id = triggered_by
            if parent_id is None:
                if by_slot is None:
                    by_slot = {}
                    for item in self.repo.list_items(pack_id):
                        if item["review_status"] == ITEM_REVIEW_STATUS_APPROVED:
                            by_slot.setdefault(item["slot_id"], []).append(item)
                candidates = by_slot.get(slot["depends_on_slot_id"], [])
                preferred = [item for item in candidates if item["preferred"]]
                choices = preferred or candidates
                if len(choices) != 1:
                    continue
                parent_id = choices[0]["id"]
            parent = self._depth_parent(pack_id, slot, parent_id)
            entry["parent_item_id"] = parent_id
            for field in ("width", "height"):
                if parent[field]:
                    entry[field] = parent[field]

    def start_generation(
        self,
        pack_id: int,
        request: VNAssetGenerationRequest | None = None,
        *,
        user_id: int | None = None,
        depth_parent_id: int | None = None,
        jobs_manager: Any | None = None,
        idempotency_receipt: Mapping[str, str] | None = None,
    ) -> VNAssetGenerationStatusResponse:
        request = request or VNAssetGenerationRequest()
        if request.source_batch_id is not None:
            raise ValueError("vn_asset_retry_override_conflict")
        requested_by_user_id = self.owner_user_id if user_id is None else int(user_id)
        if requested_by_user_id != self.owner_user_id:
            raise VNAssetGenerationError("vn_asset_job_owner_mismatch", pack_id=pack_id)
        selected_slot_ids = set(request.slot_ids)
        with self.repo.generation_transaction():
            pack = self._require_pack(pack_id)
            slots = self.repo.list_slots(pack_id)
            if selected_slot_ids:
                slots = [slot for slot in slots if int(slot["id"]) in selected_slot_ids]
                if len(slots) != len(selected_slot_ids):
                    raise ValueError("slot_not_found")
            if not slots:
                raise VNAssetGenerationError("vn_asset_generation_no_slots", pack_id=pack_id)

            variant_count = request.variant_count
            total_variants = sum(int(variant_count or slot["variant_count"]) for slot in slots)
            if total_variants:
                self._enforce_item_limit(self.repo.generation_capacity_used(pack_id) + total_variants)

            options = dict(request.options)
            if selected_slot_ids:
                options["slot_ids"] = sorted(selected_slot_ids)
            if variant_count is not None:
                options["variant_count"] = int(variant_count)

            recipe = build_authored_recipe(
                self.repo, pack, slots,
                owner_user_id=requested_by_user_id,
                variant_count=variant_count,
            )
            self._pin_depth_parents(pack_id, slots, recipe, depth_parent_id)
            recipes: list[Mapping[str, Any]] = [
                {
                    "slot_id": int(entry["slot_id"]),
                    "variant_index": index,
                    "recipe": authored_variant_recipe(recipe, entry, index),
                }
                for entry in recipe["slots"]
                for index in range(int(entry["variant_count"]))
            ]
            batch = self.repo.create_batch(
                pack_id=pack_id,
                requested_by_user_id=requested_by_user_id,
                status="queued",
                total_slots=len(slots),
                total_variants=total_variants,
                planned_count=total_variants,
                options=options,
                recipes=recipes or None,
                recipe=recipe,
                idempotency_receipt=idempotency_receipt,
            )
        return self._enqueue_generation_batch(
            batch, pack_id=pack_id, user_id=requested_by_user_id, jobs_manager=jobs_manager,
        )

    def _enqueue_generation_batch(
        self,
        batch: Mapping[str, Any],
        *,
        pack_id: int,
        user_id: int,
        jobs_manager: Any | None,
    ) -> VNAssetGenerationStatusResponse:
        try:
            job = create_enqueue_batch_job(
                jobs_manager or self._require_jobs_manager(),
                pack_id=pack_id,
                batch_id=int(batch["id"]),
                user_id=user_id,
            )
        except Exception as exc:
            if int(batch.get("recipe_version") or 0) == 1:
                self.repo.update_batch(int(batch["id"]), {"enqueue_error": str(exc)})
            else:
                self.repo.fail_batch_enqueue(int(batch["id"]), str(exc))
            raise
        job_batch_id = str(job.get("id") or job.get("uuid") or "")
        if job_batch_id:
            batch = self.repo.update_batch(int(batch["id"]), {"job_batch_id": job_batch_id}) or batch

        return self._generation_status_response(batch)

    def recover_generation_receipt(
        self,
        record: Mapping[str, Any],
        *,
        pack_id: int,
        jobs_manager: Any | None = None,
    ) -> VNAssetGenerationStatusResponse:
        """Return generation status for record's batch belonging to pack_id.

        jobs_manager optionally overrides the queue backend. An unhealthy parent
        is recovered only for active, incomplete fanout. Raises VNAssetGenerationError
        for receipt ownership/link errors; Jobs/database failures propagate.
        """
        with self.repo.generation_transaction():
            return VNAssetGenerationStatusResponse(
                **self._recover_generation_receipt_data(record, pack_id=pack_id, jobs_manager=jobs_manager)
            )

    def _recover_generation_receipt_data(
        self,
        record: Mapping[str, Any],
        *,
        pack_id: int,
        jobs_manager: Any | None = None,
    ) -> dict[str, Any]:
        """Recover the owned batch's parent Job and return transport-neutral data."""
        self._require_pack(pack_id)
        if int(record.get("owner_user_id") or 0) != self.owner_user_id:
            raise VNAssetGenerationError("vn_asset_generation_receipt_not_found", pack_id=pack_id)
        batch_id = int(record.get("batch_id") or 0)
        batch = self.repo.get_batch(batch_id) if batch_id else None
        if (
            batch is None
            or int(batch["pack_id"]) != pack_id
            or int(batch["requested_by_user_id"]) != self.owner_user_id
        ):
            raise VNAssetGenerationError("vn_asset_generation_receipt_not_found", pack_id=pack_id, batch_id=batch_id)
        if batch["status"] in {"queued", "enqueued", "processing"}:
            planned_count = int(
                batch["planned_count"] if int(batch.get("recipe_version") or 0) == 1 else batch["total_variants"]
            )
            job = recover_enqueue_batch_job(
                jobs_manager or self._require_jobs_manager(),
                job_batch_id=batch["job_batch_id"],
                pack_id=pack_id,
                batch_id=batch_id,
                user_id=self.owner_user_id,
                fanout_complete=planned_count > 0 and int(batch["enqueued_count"]) >= planned_count,
            )
            job_batch_id = str(job["id"])
            batch = self.repo.update_batch(
                batch_id, {"job_batch_id": job_batch_id, "enqueue_error": None}
            ) or batch
        return self._generation_status_data(batch)

    def get_generation_status(self, pack_id: int) -> VNAssetGenerationStatusResponse:
        self._require_pack(pack_id)
        batches = self.repo.list_batches(pack_id)
        if not batches:
            return VNAssetGenerationStatusResponse(status="idle")
        return self._generation_status_response(batches[0])

    def cancel_generation(self, pack_id: int) -> VNAssetGenerationStatusResponse:
        self._require_pack(pack_id)
        batches = self.repo.list_batches(pack_id)
        if not batches:
            return VNAssetGenerationStatusResponse(status="idle")
        batch = self.repo.cancel_batch(int(batches[0]["id"])) or batches[0]
        return self._generation_status_response(batch)

    def retry_slot(
        self,
        pack_id: int,
        slot_id: int,
        request: VNAssetGenerationRequest | None = None,
        *,
        user_id: int | None = None,
        jobs_manager: Any | None = None,
        idempotency_receipt: Mapping[str, str] | None = None,
    ) -> VNAssetGenerationStatusResponse:
        with self.repo.generation_transaction():
            slot = self._require_slot_in_pack(pack_id, slot_id)
            request = request or VNAssetGenerationRequest()
            owner_user_id = self.owner_user_id if user_id is None else int(user_id)
            if request.slot_ids and request.slot_ids != [slot_id]:
                raise ValueError("vn_asset_retry_override_conflict")
            if request.options:
                raise ValueError("vn_asset_retry_override_conflict")
            recorded_failure_id = slot.get("last_failed_batch_id")
            if request.source_batch_id is not None:
                source = self.repo.get_batch(request.source_batch_id)
            elif recorded_failure_id is not None:
                source = self.repo.get_batch(int(recorded_failure_id))
            else:
                source = next(
                    (
                        batch for batch in self.repo.list_batches(pack_id)
                        if batch["status"] == "failed"
                        and _batch_targets_slot(batch, slot_id)
                        and (batch["enqueue_error"] is not None or batch["recipe_json"] is None)
                    ),
                    None,
                )
            if (
                source is None
                or int(source["pack_id"]) != pack_id
                or int(source["requested_by_user_id"]) != owner_user_id
                or source["status"] != "failed"
                or (recorded_failure_id is not None and int(source["id"]) != int(recorded_failure_id))
                or (
                    recorded_failure_id is None
                    and source["recipe_json"] is not None
                    and source["enqueue_error"] is None
                )
            ):
                raise ValueError("vn_asset_retry_source_unavailable")
            try:
                recipe = load_recipe(source["recipe_json"], pack_id=pack_id, owner_user_id=owner_user_id)
                authored_slot = slot_recipe(recipe, slot_id)
            except ValueError as exc:
                logger.warning(
                    "VN asset Retry recipe rejected: batch_id={} pack_id={} slot_id={} owner_user_id={} code={}",
                    source["id"], pack_id, slot_id, owner_user_id, str(exc),
                )
                raise
            count = int(authored_slot["variant_count"])
            if count == 0:
                raise ValueError("vn_asset_retry_source_unavailable")
            if request.variant_count is not None and request.variant_count != count:
                raise ValueError("vn_asset_retry_override_conflict")
            self._enforce_item_limit(self.repo.generation_capacity_used(pack_id) + count)
            retry_recipe = {**recipe, "slots": [authored_slot]}
            execution_recipe = None
            if source["execution_recipe_json"] is not None:
                execution = load_execution_recipe(source["execution_recipe_json"])
                try:
                    execution_slot = slot_recipe(execution, slot_id)
                except ValueError as exc:
                    raise ValueError("vn_asset_execution_recipe_invalid") from exc
                execution_recipe = {**execution, "slots": [execution_slot]}
            if source["enqueue_error"] is not None and int(source["failed_count"] or 0) == 0:
                manager = jobs_manager or self._require_jobs_manager()
                source_jobs = manager.list_jobs(
                    domain=VN_ASSETS_DOMAIN,
                    owner_user_id=str(owner_user_id),
                    batch_group=vn_asset_batch_group(
                        user_id=owner_user_id, pack_id=pack_id, batch_id=int(source["id"]),
                    ),
                    # One parent plus one idempotent job per recorded variant, across both queues.
                    limit=1 + sum(int(entry["variant_count"]) for entry in recipe["slots"]),
                )
                if any(job["status"] in {"queued", "processing"} for job in source_jobs):
                    raise ValueError("vn_asset_retry_source_active")
            batch = self.repo.create_batch(
                pack_id=pack_id,
                requested_by_user_id=owner_user_id,
                status="queued",
                total_slots=1,
                total_variants=count,
                planned_count=count,
                options={"slot_ids": [slot_id], "variant_count": count},
                recipe=retry_recipe,
                recipes=[
                    {"slot_id": slot_id, "variant_index": index,
                     "recipe": authored_variant_recipe(retry_recipe, authored_slot, index)}
                    for index in range(count)
                ],
                idempotency_receipt=idempotency_receipt,
                execution_recipe=execution_recipe,
                source_batch_id=int(source["id"]),
            )
        return self._enqueue_generation_batch(
            batch, pack_id=pack_id, user_id=owner_user_id, jobs_manager=jobs_manager,
        )

    def regenerate_item(
        self,
        pack_id: int,
        item_id: int,
        request: VNAssetGenerationRequest | None = None,
        *,
        user_id: int | None = None,
        jobs_manager: Any | None = None,
        idempotency_receipt: Mapping[str, str] | None = None,
    ) -> VNAssetGenerationStatusResponse:
        item = self._require_item_in_pack(pack_id, item_id)
        request = request or VNAssetGenerationRequest()
        request = request.model_copy(update={"slot_ids": [int(item["slot_id"])]})
        return self.start_generation(
            pack_id, request, user_id=user_id, jobs_manager=jobs_manager,
            idempotency_receipt=idempotency_receipt,
        )

    def _maybe_enqueue_lazy_depth_companion(self, item: Mapping[str, Any]) -> None:
        if self.jobs_manager is None:
            return
        pack_id = int(item["pack_id"])
        slot_id = int(item["slot_id"])
        slot = self.repo.get_slot(slot_id)
        if slot is None or str(slot["asset_type"]) != ASSET_TYPE_BACKGROUND:
            return

        approved_depth_slot_ids: set[int] = set()
        for existing in self.repo.list_items(pack_id):
            if existing["parent_item_id"] != item["id"] or existing["review_status"] != ITEM_REVIEW_STATUS_APPROVED:
                continue
            existing_slot = self.repo.get_slot(int(existing["slot_id"]))
            if existing_slot is not None and str(existing_slot["asset_type"]) == ASSET_TYPE_DEPTH_COMPANION:
                approved_depth_slot_ids.add(int(existing["slot_id"]))
        for candidate in self.repo.list_slots(pack_id):
            if str(candidate["asset_type"]) != ASSET_TYPE_DEPTH_COMPANION:
                continue
            if candidate["depends_on_slot_id"] is None or int(candidate["depends_on_slot_id"]) != slot_id:
                continue
            depth_slot_id = int(candidate["id"])
            if depth_slot_id in approved_depth_slot_ids:
                continue
            if self._has_active_depth_generation_batch(pack_id, depth_slot_id):
                continue
            try:
                self.start_generation(
                    pack_id,
                    VNAssetGenerationRequest(slot_ids=[depth_slot_id], variant_count=1),
                    depth_parent_id=int(item["id"]),
                    user_id=self.owner_user_id,
                    jobs_manager=self.jobs_manager,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to enqueue lazy VN depth companion: pack_id={} slot_id={} depth_slot_id={} error={}",
                    pack_id,
                    slot_id,
                    depth_slot_id,
                    exc,
                )

    def _has_active_depth_generation_batch(self, pack_id: int, depth_slot_id: int) -> bool:
        active_statuses = {"queued", "enqueued", "processing"}
        for batch in self.repo.list_batches(pack_id):
            if str(batch["status"]) not in active_statuses:
                continue
            options = _loads_json(batch["options_json"], {})
            slot_ids = options.get("slot_ids") if isinstance(options, dict) else None
            if slot_ids is None:
                return True
            if not isinstance(slot_ids, list):
                continue
            if depth_slot_id in {int(slot_id) for slot_id in slot_ids}:
                return True
        return False

    def build_manifest(self, pack_id: int) -> VNAssetManifestResponse:
        pack_row = self._require_pack(pack_id)
        manifest = build_core_manifest(
            pack=self._pack_model(pack_row),
            slots=[self._slot_model(row) for row in self.repo.list_slots(pack_id)],
            items=[self._item_model(row) for row in self.repo.list_items(pack_id)],
        )
        return VNAssetManifestResponse(**manifest)

    def preview_prompt(
        self,
        pack_id: int,
        request: VNAssetPromptPreviewRequest,
    ) -> VNAssetPromptPreviewResponse:
        pack = self._require_pack(pack_id)
        slot = self._require_slot_in_pack(pack_id, request.slot_id)
        _, character_id = slot_actor(pack, slot)
        character = self.repo.get_character(character_id)
        if character is None:
            raise ValueError("primary_character_not_found")
        budgets = _prompt_budgets_from_request(request.budgets)
        negative_prompt = _join_prompt_parts(
            pack["negative_prompt"],
            slot["negative_prompt_template"],
        )
        preview = build_prompt_preview(
            character=character,
            pack_style=pack["style_prompt"],
            pack_scenario=pack["scenario_notes"],
            negative_prompt=negative_prompt,
            style_lock=_loads_optional_json(pack["style_lock_json"]),
            slot_template=slot["prompt_template"],
            labels=_loads_json(slot["labels_json"], {}),
            budgets=budgets,
        )
        return VNAssetPromptPreviewResponse(
            prompt=preview.prompt,
            negative_prompt=preview.negative_prompt,
            omitted_source_counts=preview.omitted_source_counts,
            token_estimates=preview.token_estimates,
            warnings=list(preview.warnings),
        )

    def _require_pack(self, pack_id: int) -> dict[str, Any]:
        pack = self.repo.get_pack(pack_id)
        if (
            pack is None
            or bool(pack["deleted"])
            or int(pack["owner_user_id"]) != self.owner_user_id
            or pack_id in self.repo.import_staging_ids(pack_id=pack_id)["packs"]
        ):
            raise ValueError("pack_not_found")
        return pack

    def _require_owned_slot(self, slot_id: int) -> dict[str, Any]:
        slot = self.repo.get_slot(slot_id)
        if slot is None or slot_id in self.repo.import_staging_ids(pack_id=int(slot["pack_id"]))["slots"]:
            raise ValueError("slot_not_found")
        try:
            self._require_pack(int(slot["pack_id"]))
        except ValueError as exc:
            raise ValueError("slot_not_found") from exc
        return slot

    def _require_slot_in_pack(self, pack_id: int, slot_id: int) -> dict[str, Any]:
        self._require_pack(pack_id)
        slot = self._require_owned_slot(slot_id)
        if int(slot["pack_id"]) != pack_id:
            raise ValueError("slot_not_found")
        return slot

    def _require_owned_item(self, item_id: int) -> dict[str, Any]:
        item = self.repo.get_item(item_id)
        if item is None or self.repo.item_is_unpublished(item_id):
            raise ValueError("item_not_found")
        try:
            self._require_pack(int(item["pack_id"]))
        except ValueError as exc:
            raise ValueError("item_not_found") from exc
        return item

    def _require_item_in_pack(self, pack_id: int, item_id: int) -> dict[str, Any]:
        self._require_pack(pack_id)
        item = self._require_owned_item(item_id)
        if int(item["pack_id"]) != pack_id:
            raise ValueError("item_not_found")
        return item

    def _validate_slot_dependency(
        self,
        pack_id: int,
        slot_id: int,
        depends_on_slot_id: int,
    ) -> None:
        if depends_on_slot_id == slot_id:
            raise ValueError("slot_dependency_self")

        current_id: int | None = depends_on_slot_id
        seen: set[int] = set()
        while current_id is not None:
            if current_id == slot_id or current_id in seen:
                raise ValueError("slot_dependency_cycle")
            seen.add(current_id)
            current_slot = self._require_slot_in_pack(pack_id, current_id)
            current_id = current_slot["depends_on_slot_id"]

    def _pack_response(
        self,
        row: Mapping[str, Any],
        *,
        planned_output_count: int | None = None,
    ) -> VNAssetPackResponse:
        pack_id = int(row["id"])
        return VNAssetPackResponse(
            id=pack_id,
            owner_user_id=int(row["owner_user_id"]),
            title=str(row["title"]),
            primary_character_id=int(row["primary_character_id"]),
            cast=read_cast(row),
            description=row["description"],
            status=str(row["status"]),
            content_rating=str(row["content_rating"]),
            source_world_book_ids=_loads_json(row["source_world_book_ids_json"], []),
            scenario_notes=row["scenario_notes"],
            style_prompt=row["style_prompt"],
            negative_prompt=row["negative_prompt"],
            default_backend=row["default_backend"],
            default_model=row["default_model"],
            default_dimensions=_loads_optional_json(row["default_dimensions_json"]),
            style_lock=_loads_optional_json(row["style_lock_json"]),
            generation_budget=_loads_optional_json(row["generation_budget_json"]),
            planned_output_count=(
                self._planned_output_count(pack_id) if planned_output_count is None else planned_output_count
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=int(row["version"]),
            deleted=bool(row["deleted"]),
        )

    def _generation_status_response(self, row: Mapping[str, Any]) -> VNAssetGenerationStatusResponse:
        failed_slot_batch_ids = {
            int(slot["id"]): int(slot["last_failed_batch_id"])
            for slot in self.repo.list_slots(int(row["pack_id"]))
            if slot.get("last_failed_batch_id") is not None
            and (slot.get("last_error") or slot.get("status") == SLOT_STATUS_FAILED)
        }
        source_batches = {
            batch_id: self.repo.get_batch(batch_id)
            for batch_id in set(failed_slot_batch_ids.values())
        }
        return VNAssetGenerationStatusResponse(
            **self._generation_status_data(row),
            failed_slot_batch_ids=failed_slot_batch_ids,
            failed_slot_recipe_available={
                slot_id: bool(
                    (source := source_batches[batch_id])
                    and int(source["pack_id"]) == int(row["pack_id"])
                    and source["status"] == "failed"
                    and int(source["requested_by_user_id"]) == self.owner_user_id
                    and source["recipe_json"] is not None
                )
                for slot_id, batch_id in failed_slot_batch_ids.items()
            },
        )

    def _generation_status_data(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Project the batch's stable response fields for receipt persistence."""
        return {
            "batch_id": int(row["id"]),
            "job_batch_id": row["job_batch_id"],
            "status": str(row["status"]),
            "total_slots": int(row["total_slots"] or 0),
            "total_variants": int(row["total_variants"] or 0),
            "planned_count": int(row["planned_count"] or 0),
            "enqueued_count": int(row["enqueued_count"] or 0),
            "completed_count": int(row["completed_count"] or 0),
            "failed_count": int(row["failed_count"] or 0),
            "cancelled_count": int(row["cancelled_count"] or 0),
            "enqueue_error": row["enqueue_error"],
            "source_batch_id": row.get("source_batch_id"),
            "recipe_available": row.get("recipe_json") is not None,
            "selected_slot_ids": _batch_selected_slot_ids(row),
        }

    def _slot_response(self, row: Mapping[str, Any]) -> VNAssetSlotResponse:
        return VNAssetSlotResponse(
            id=int(row["id"]),
            pack_id=int(row["pack_id"]),
            asset_type=str(row["asset_type"]),
            slot_key=str(row["slot_key"]),
            labels=_loads_json(row["labels_json"], {}),
            prompt_template=row["prompt_template"],
            negative_prompt_template=row["negative_prompt_template"],
            variant_count=int(row["variant_count"]),
            width=row["width"],
            height=row["height"],
            backend_override=row["backend_override"],
            model_override=row["model_override"],
            seed_policy=_loads_optional_json(row["seed_policy_json"]),
            requires_review=bool(row["requires_review"]),
            required_for_runtime=bool(row["required_for_runtime"]),
            depends_on_slot_id=row["depends_on_slot_id"],
            status=str(row["status"]),
            last_error=row["last_error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _item_response(self, row: Mapping[str, Any]) -> VNAssetItemResponse:
        return VNAssetItemResponse(
            id=int(row["id"]),
            pack_id=int(row["pack_id"]),
            slot_id=int(row["slot_id"]),
            variant_index=int(row["variant_index"]),
            file_artifact_id=row["file_artifact_id"],
            generated_file_id=row["generated_file_id"],
            storage_ref=row["storage_ref"],
            mime_type=row["mime_type"],
            width=row["width"],
            height=row["height"],
            bytes=row["bytes"],
            review_status=str(row["review_status"]),
            preferred=bool(row["preferred"]),
            source=str(row["source"]),
            generation_job_id=row["generation_job_id"],
            depth_kind=row["depth_kind"],
            parent_item_id=row["parent_item_id"],
            has_alpha=None if row["has_alpha"] is None else bool(row["has_alpha"]),
            crop_box=_loads_optional_json(row["crop_box_json"]),
            anchor=_loads_optional_json(row["anchor_json"]),
            scale_hint=row["scale_hint"],
            trim_status=str(row["trim_status"]),
            quality_flags=_loads_json(row["quality_flags_json"], []),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _pack_model(self, row: Mapping[str, Any]) -> VNAssetPack:
        return VNAssetPack(
            id=int(row["id"]),
            owner_user_id=int(row["owner_user_id"]),
            title=str(row["title"]),
            primary_character_id=int(row["primary_character_id"]),
            cast=read_cast(row),
            description=row["description"],
            status=str(row["status"]),
            content_rating=str(row["content_rating"]),
        )

    def _slot_model(self, row: Mapping[str, Any]) -> VNAssetSlot:
        return VNAssetSlot(
            id=int(row["id"]),
            pack_id=int(row["pack_id"]),
            asset_type=str(row["asset_type"]),
            slot_key=str(row["slot_key"]),
            labels=_loads_json(row["labels_json"], {}),
            prompt_template=row["prompt_template"],
            negative_prompt_template=row["negative_prompt_template"],
            variant_count=int(row["variant_count"]),
            width=row["width"],
            height=row["height"],
            requires_review=bool(row["requires_review"]),
            required_for_runtime=bool(row["required_for_runtime"]),
            depends_on_slot_id=row["depends_on_slot_id"],
            status=str(row["status"]),
            last_error=row["last_error"],
        )

    def _item_model(self, row: Mapping[str, Any]) -> VNAssetItem:
        return VNAssetItem(
            id=int(row["id"]),
            pack_id=int(row["pack_id"]),
            slot_id=int(row["slot_id"]),
            variant_index=int(row["variant_index"]),
            review_status=str(row["review_status"]),
            generated_file_id=row["generated_file_id"],
            file_artifact_id=row["file_artifact_id"],
            storage_ref=row["storage_ref"],
            mime_type=row["mime_type"],
            width=row["width"],
            height=row["height"],
            preferred=bool(row["preferred"]),
            source=str(row["source"]),
            depth_kind=row["depth_kind"],
            parent_item_id=row["parent_item_id"],
            has_alpha=None if row["has_alpha"] is None else bool(row["has_alpha"]),
            crop_box=_loads_optional_json(row["crop_box_json"]),
            anchor=_loads_optional_json(row["anchor_json"]),
            scale_hint=row["scale_hint"],
            trim_status=str(row["trim_status"]),
            quality_flags=_loads_json(row["quality_flags_json"], []),
        )

    def _planned_output_count(self, pack_id: int) -> int:
        counts = self.repo.planned_output_counts(owner_user_id=self.owner_user_id, pack_id=pack_id)
        return counts.get(pack_id, 0)

    def _enforce_pack_item_limit(self, pack_id: int) -> None:
        self._enforce_item_limit(self._planned_output_count(pack_id))

    def _enforce_item_limit(self, planned_output_count: int) -> None:
        if planned_output_count > self.item_limit:
            raise ValueError(ERROR_ITEM_LIMIT_EXCEEDED)

    def _require_jobs_manager(self) -> Any:
        if self.jobs_manager is not None:
            return self.jobs_manager
        from tldw_Server_API.app.core.Jobs.manager import JobManager

        self.jobs_manager = JobManager()
        self.repo.legacy_activity_reader = build_legacy_activity_reader(self.jobs_manager)
        return self.jobs_manager

    def _items_by_slot_id(self, pack_id: int) -> dict[int, list[VNAssetItem]]:
        grouped: dict[int, list[VNAssetItem]] = {}
        for row in self.repo.list_items(pack_id):
            item = self._item_model(row)
            grouped.setdefault(item.slot_id, []).append(item)
        return grouped

    def _derived_slot_status(self, slot: VNAssetSlot, review_statuses: list[str]) -> str:
        requested_variants = max(slot.variant_count, 1) if slot.status == SLOT_STATUS_FAILED else slot.variant_count
        return derive_slot_status(
            has_active_job=slot.status == "generating",
            has_queued_job=slot.status == "queued",
            is_skipped=slot.status == SLOT_STATUS_SKIPPED,
            is_cancelled=slot.status == SLOT_STATUS_CANCELLED,
            requested_variants=requested_variants,
            failed_variants=requested_variants if slot.status == SLOT_STATUS_FAILED else 0,
            review_statuses=review_statuses,
            required_for_runtime=slot.required_for_runtime,
        )

    def _slot_warnings(self, slot: VNAssetSlot, status: str) -> list[str]:
        warnings: list[str] = []
        if not slot.required_for_runtime and status == SLOT_STATUS_FAILED:
            warnings.append(f"optional_slot_failed:{slot.id}")
            if slot.asset_type == "depth_companion":
                warnings.append(WARNING_DEPTH_UNAVAILABLE)
        if slot.last_error and not slot.required_for_runtime:
            warnings.append(f"optional_slot_error:{slot.id}:{slot.last_error}")
        return warnings


def _planned_output_count_from_budget(value: Any) -> int | None:
    if not isinstance(value, Mapping):
        return None
    planned = value.get("planned_output_count")
    if planned is None:
        return None
    return _strict_int_count(planned, "invalid_generation_budget")


def _validate_variant_index(slot: Mapping[str, Any], variant_index: int) -> None:
    if variant_index < 0:
        raise ValueError("invalid_variant_index")
    slot_variant_count = int(slot["variant_count"] or 0)
    if slot_variant_count > 0 and variant_index >= slot_variant_count:
        raise ValueError("invalid_variant_index")


def _approved_cleanup_confirmed(request: VNAssetCleanupRequest) -> bool:
    return (
        request.confirmation_text == VN_ASSET_APPROVED_CLEANUP_CONFIRMATION
        or request.confirmation_token == VN_ASSET_APPROVED_CLEANUP_CONFIRMATION
    )


async def _get_generated_file(files_repo: Any, file_id: int) -> dict[str, Any] | None:
    get_file_by_id = getattr(files_repo, "get_file_by_id", None)
    if not callable(get_file_by_id):
        raise ValueError("generated_files_repo_unavailable")
    result = get_file_by_id(file_id)
    record = await result if inspect.isawaitable(result) else result
    return dict(record) if record is not None else None


async def _cleanup_candidate_for_item(
    item: dict[str, Any],
    *,
    files_repo: Any,
    owner_user_id: int,
) -> tuple[dict[str, Any], dict[str, Any], int] | None:
    item_id = int(item["id"])
    file_id = int(item["generated_file_id"])
    record = await _get_generated_file(files_repo, file_id)
    if not record or not generated_file_matches_vn_asset(
        record,
        user_id=owner_user_id,
        item_id=item_id,
    ):
        return None
    byte_count = generated_file_size_bytes(record, fallback=item.get("bytes"))
    return item, record, byte_count


async def _cleanup_blockers_for_items(
    blocker_provider: Any | None,
    *,
    repo: VNAssetPacksRepository,
    pack_id: int,
    owner_user_id: int,
    candidates: list[dict[str, Any]],
) -> dict[int, list[dict[str, str]]]:
    if blocker_provider is None or not candidates:
        return {}
    find_blockers = getattr(blocker_provider, "find_blockers", None)
    if not callable(find_blockers):
        return {}
    kwargs = {"pack_id": pack_id, "owner_user_id": owner_user_id, "candidates": candidates}
    if inspect.iscoroutinefunction(find_blockers):
        result = find_blockers(**kwargs)
    else:
        result = await repo.run_pack_operation(find_blockers, **kwargs)
    raw_blockers = await result if inspect.isawaitable(result) else result
    if not isinstance(raw_blockers, Mapping):
        return {}

    normalized: dict[int, list[dict[str, str]]] = {}
    for raw_file_id, blockers in raw_blockers.items():
        try:
            file_id = int(raw_file_id)
        except (TypeError, ValueError):
            continue
        if not isinstance(blockers, list):
            continue
        normalized_blockers: list[dict[str, str]] = []
        for blocker in blockers:
            if not isinstance(blocker, Mapping):
                continue
            code = _first_text(blocker.get("code"), "blocked") or "blocked"
            message = _first_text(blocker.get("message"), code) or code
            normalized_blockers.append({"code": code, "message": message})
        if normalized_blockers:
            normalized[file_id] = normalized_blockers
    return normalized


async def _hard_delete_generated_file(
    files_repo: Any,
    file_id: int,
    *,
    unregister_generated_file: Any | None = None,
) -> bool:
    if callable(unregister_generated_file):
        result = unregister_generated_file(file_id, hard_delete=True)
        deleted = await result if inspect.isawaitable(result) else result
        return bool(deleted)

    hard_delete_file = getattr(files_repo, "hard_delete_file", None)
    if not callable(hard_delete_file):
        raise ValueError("generated_files_repo_unavailable")
    result = hard_delete_file(file_id)
    deleted = await result if inspect.isawaitable(result) else result
    return bool(deleted)


def _matrix_variant_count_from_overrides(overrides: Mapping[str, Any]) -> int:
    raw_variant_count = overrides.get("variant_count", 1)
    return _strict_int_count(raw_variant_count, "invalid_matrix_variant_count")


def _strict_int_count(value: Any, error_code: str) -> int:
    if type(value) is not int:
        raise ValueError(error_code)
    return value


_PROMPT_BUDGET_FIELDS = {"character", "world_book", "pack", "slot", "total"}


def _prompt_budgets_from_request(value: Mapping[str, int] | None) -> PromptBudgets | None:
    if value is None:
        return None
    unknown_fields = set(value) - _PROMPT_BUDGET_FIELDS
    if unknown_fields:
        raise ValueError("invalid_prompt_budget")
    if any(type(budget) is not int for budget in value.values()):
        raise ValueError("invalid_prompt_budget")
    try:
        return PromptBudgets(**value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_prompt_budget") from exc


def _slot_create_spec(slot: VNAssetSlot) -> dict[str, Any]:
    return {
        "asset_type": slot.asset_type,
        "slot_key": slot.slot_key,
        "labels": slot.labels,
        "prompt_template": slot.prompt_template,
        "negative_prompt_template": slot.negative_prompt_template,
        "variant_count": slot.variant_count,
        "width": slot.width,
        "height": slot.height,
        "requires_review": slot.requires_review,
        "required_for_runtime": slot.required_for_runtime,
        "depends_on_slot_key": slot.depends_on_slot_key,
        "status": slot.status,
    }


def _first_text(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _join_prompt_parts(*values: Any) -> str | None:
    parts = [_first_text(value) for value in values]
    joined = "\n".join(part for part in parts if part)
    return joined or None


def _batch_targets_slot(batch: Mapping[str, Any], slot_id: int) -> bool:
    if batch.get("recipe_json") is not None:
        try:
            recipe = json.loads(batch["recipe_json"])
        except (TypeError, ValueError):
            return False
        return isinstance(recipe, dict) and any(
            isinstance(slot, dict) and slot.get("slot_id") == slot_id
            for slot in recipe.get("slots", [])
        )
    options = _loads_json(batch.get("options_json"), {})
    selected = options.get("slot_ids") if isinstance(options, dict) else None
    return selected is None or slot_id in selected


def _batch_selected_slot_ids(batch: Mapping[str, Any]) -> list[int]:
    if batch.get("recipe_json") is not None:
        try:
            recipe = json.loads(batch["recipe_json"])
        except (TypeError, ValueError):
            return []
        if not isinstance(recipe, dict) or not isinstance(recipe.get("slots"), list):
            return []
        return [
            int(slot["slot_id"])
            for slot in recipe["slots"]
            if isinstance(slot, dict) and type(slot.get("slot_id")) is int
        ]
    options = _loads_json(batch.get("options_json"), {})
    selected = options.get("slot_ids") if isinstance(options, dict) else None
    return [slot_id for slot_id in selected if type(slot_id) is int] if isinstance(selected, list) else []


def _loads_json(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    return json.loads(value)


def _loads_optional_json(value: Any) -> dict[str, Any] | None:
    if value in (None, ""):
        return None
    loaded = json.loads(value)
    return loaded if isinstance(loaded, dict) else None
