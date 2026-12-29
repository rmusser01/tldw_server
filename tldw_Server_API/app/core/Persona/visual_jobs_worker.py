from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore
from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import (
    PersonaVisualPortabilityRepository,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Image_Generation.adapter_registry import get_registry
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env as _jobs_manager
from tldw_Server_API.app.core.Persona.visual_candidate_provenance import (
    build_persona_visual_candidate_provenance,
)
from tldw_Server_API.app.core.Persona.visual_conversion_worker import (
    VIDEO_EXPIRY_JOB_TYPE,
    VIDEO_JOB_TYPES,
    clean_video_source,
    execute_video_job,
)
from tldw_Server_API.app.core.Persona.visual_jobs import (
    PERSONA_VISUAL_GENERATE_CANDIDATE_JOB_TYPE,
    PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE,
    PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE,
    PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE,
    PERSONA_VISUALS_DOMAIN,
    persona_visual_generation_queue,
    persona_visual_portability_queue,
)
from tldw_Server_API.app.core.Persona.visual_portability.exporter import (
    PersonaVisualPackExporter,
)
from tldw_Server_API.app.core.Persona.visual_portability.importer import (
    PersonaVisualPackImporter,
)
from tldw_Server_API.app.core.Persona.visual_portability.models import (
    PersonaVisualPackExportOptions,
)
from tldw_Server_API.app.core.Persona.visual_portability.preview import (
    PersonaVisualPackImportPreviewer,
    iter_target_packs,
)
from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService


class PersonaVisualGenerationWorker:
    """Create review-gated persona visual candidates from Jobs payloads."""

    def __init__(self, *, db: CharactersRAGDB, image_registry: Any | None = None) -> None:
        self._db = db
        self._image_registry = image_registry or get_registry()

    async def handle_job_async(self, job: dict[str, Any]) -> dict[str, Any]:
        job_type = str(job.get("job_type") or "")
        if job_type != PERSONA_VISUAL_GENERATE_CANDIDATE_JOB_TYPE:
            raise ValueError(f"unsupported_persona_visual_job_type:{job_type}")

        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        user_id = str(payload.get("user_id") or "").strip()
        persona_id = str(payload.get("persona_id") or "").strip()
        pack_id = str(payload.get("pack_id") or "").strip()
        prompt = str(payload.get("prompt") or "").strip()
        target_state = str(payload.get("target_state") or "").strip() or None
        requested_backend = str(payload.get("backend") or "").strip() or None
        request_id = str(payload.get("request_id") or "").strip()
        recipe_intent_payload = payload.get("recipe_intent")
        recipe_intent = (
            recipe_intent_payload
            if isinstance(recipe_intent_payload, dict)
            else None
        )
        if not user_id or not persona_id or not pack_id or not prompt:
            raise ValueError("invalid_persona_visual_generation_payload")

        pack = await asyncio.to_thread(
            self._db.get_persona_visual_pack,
            pack_id=pack_id,
            persona_id=persona_id,
            user_id=user_id,
        )
        if not pack:
            raise ValueError("persona_visual_pack_not_found")

        job_id = str(job.get("id") or "").strip()
        scope = {"user_id": user_id, "persona_id": persona_id, "pack_id": pack_id, "job_id": job_id}
        if job_id:
            previous = await asyncio.to_thread(self._db.persona_state_store.get_generated_candidate_for_job, **scope)
            if previous is not None:
                return self._candidate_result(previous)

        backend = self._image_registry.resolve_backend(requested_backend)
        if not backend:
            raise ValueError("image_backend_unavailable")
        adapter = self._image_registry.get_adapter(backend)
        if adapter is None:
            raise ValueError("image_adapter_unavailable")

        request = ImageGenRequest(
            backend=backend,
            prompt=prompt,
            negative_prompt=None,
            width=1024,
            height=1024,
            steps=None,
            cfg_scale=None,
            seed=None,
            sampler=None,
            model=None,
            format="png",
            extra_params={},
            request_id=f"persona_visuals:{persona_id}:{pack_id}:{request_id or job_id}",
        )
        result = await asyncio.to_thread(adapter.generate, request)
        generation_provenance = build_persona_visual_candidate_provenance(
            request_id=request_id or None,
            job_id=job_id or None,
            backend=backend,
            target_state=target_state,
            recipe_intent=recipe_intent,
        )

        candidate = await asyncio.to_thread(
            self._persist_generated_candidate,
            persona_id=persona_id,
            user_id=user_id,
            pack_id=pack_id,
            content=result.content,
            mime_type=result.content_type or "image/png",
            original_filename=f"generated-{target_state or 'candidate'}-{job_id or 'job'}.png",
            target_state=target_state,
            job_id=job_id,
            prompt=prompt,
            generation_provenance=generation_provenance,
        )
        if recipe_intent:
            logger.bind(
                request_id=request_id or None,
                correlation_id=str(recipe_intent.get("correlation_id") or request_id or ""),
                job_id=job_id,
                candidate_id=str(candidate["id"]),
                persona_id=persona_id,
                pack_id=pack_id,
            ).info("persona_visual.recipe_generation.candidate_created")
        return self._candidate_result(candidate)

    @staticmethod
    def _candidate_result(candidate: dict[str, Any]) -> dict[str, Any]:
        """Return the same result after the original delivery or a lost acknowledgement."""
        assets = candidate["generated_asset_ids"]
        if not assets:
            raise ValueError("persona_visual_candidate_missing_asset")
        return {
            "status": "candidate_created",
            "candidate_id": str(candidate["id"]),
            "asset_id": str(assets[0]),
            "pack_id": candidate["pack_id"],
            "persona_id": candidate["persona_id"],
        }

    def _persist_generated_candidate(
        self,
        *,
        persona_id: str,
        user_id: str,
        pack_id: str,
        content: bytes,
        mime_type: str,
        original_filename: str,
        target_state: str | None,
        job_id: str,
        prompt: str,
        generation_provenance: dict[str, Any],
    ) -> dict[str, Any]:
        """Use the candidate primary key to arbitrate overlapping deliveries."""
        service = PersonaVisualService(self._db)
        scope = {"user_id": user_id, "persona_id": persona_id, "pack_id": pack_id, "job_id": job_id}
        candidate_id = (
            uuid.uuid5(uuid.NAMESPACE_URL, "persona-visual:" + json.dumps(scope, sort_keys=True)).hex
            if job_id
            else None
        )
        asset = None
        try:
            with self._db.transaction():
                asset = service.create_generated_asset(
                    persona_id=persona_id,
                    user_id=user_id,
                    pack_id=pack_id,
                    content=content,
                    mime_type=mime_type,
                    original_filename=original_filename,
                )
                return self._insert_candidate(
                    candidate_id=candidate_id,
                    asset_id=str(asset["id"]),
                    target_state=target_state,
                    generation_provenance=generation_provenance,
                    prompt=prompt,
                    **scope,
                )
        except Exception:
            # On a concurrent insert or ambiguous commit, keep only the winning file.
            winner = self._db.persona_state_store.get_generated_candidate_for_job(**scope) if job_id else None
            if asset and (not winner or asset["id"] not in winner["generated_asset_ids"]):
                Path(asset["storage_path"]).unlink(missing_ok=True)
            if winner is not None:
                return winner
            raise

    def _insert_candidate(
        self,
        *,
        candidate_id: str | None,
        asset_id: str,
        target_state: str | None,
        job_id: str,
        persona_id: str,
        pack_id: str,
        user_id: str,
        generation_provenance: dict[str, Any],
        prompt: str,
    ) -> dict[str, Any]:
        """Link the staged asset to its review item in the caller's transaction."""
        animation_id = f"generated-{target_state or 'candidate'}-{asset_id[:8]}"
        proposed_patch: dict[str, Any] = {
            "states": (
                {target_state: {"animation_id": animation_id}}
                if target_state
                else {}
            ),
            "animations": {
                animation_id: {
                    "asset_ids": [asset_id],
                    "frame_rate": 1,
                    "loop": True,
                    "alignment": {"x": 0.5, "y": 1.0},
                }
            },
            "authored_triggers": [],
        }
        candidate: dict[str, Any] = self._db.create_persona_visual_candidate(
            pack_id=pack_id,
            persona_id=persona_id,
            user_id=user_id,
            job_id=job_id,
            candidate_id=candidate_id,
            proposed_manifest_patch=proposed_patch,
            generated_asset_ids=[asset_id],
            generation_provenance=generation_provenance,
            prompt=prompt,
        )
        return candidate


class PersonaVisualPortabilityWorker:
    """Run persona visual pack export and import-preview Jobs."""

    def __init__(
        self,
        *,
        db: CharactersRAGDB,
        repo: PersonaVisualPortabilityRepository | None = None,
        export_staging_root: Path | None = None,
    ) -> None:
        self._db = db
        self._repo = repo or PersonaVisualPortabilityRepository.initialized(db)
        self._export_staging_root = Path(export_staging_root) if export_staging_root is not None else None

    async def handle_job_async(self, job: dict[str, Any]) -> dict[str, Any]:
        job_type = str(job.get("job_type") or "")
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        if job_type == PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE:
            return await self.handle_export_pack(payload, job=job)
        if job_type == PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE:
            return await self.handle_import_preview(payload, job=job)
        if job_type == PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE:
            return await self.handle_import_commit(payload, job=job)
        raise ValueError(f"unsupported_persona_visual_portability_job_type:{job_type}")

    async def handle_export_pack(
        self,
        payload: dict[str, Any],
        *,
        job: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        user_id = _payload_text(payload, "user_id")
        persona_id = _payload_text(payload, "persona_id")
        pack_id = _payload_text(payload, "pack_id")
        portability_job_id = _payload_text(payload, "portability_job_id", default="")
        if not user_id or not persona_id or not pack_id:
            raise ValueError("invalid_persona_visual_pack_export_payload")

        portability_job = (
            self._repo.get_portability_job(portability_job_id, owner_user_id=user_id)
            if portability_job_id
            else self._repo.get_portability_job_by_job_id(str((job or {}).get("id") or ""), owner_user_id=user_id)
        )
        if (
            portability_job is None
            or str(portability_job.get("operation") or "") != "export"
            or str(portability_job.get("persona_id") or "") != persona_id
            or str(portability_job.get("pack_id") or "") != pack_id
        ):
            raise ValueError("persona_visual_pack_portability_job_not_found")

        raw_job_id = str(job["id"]).strip() if job and job.get("id") is not None else ""
        if raw_job_id:
            portability_job = self._repo.bind_portability_job(
                str(portability_job["id"]), raw_job_id, owner_user_id=user_id
            )
        job_id = str(portability_job["job_id"])
        self._repo.update_portability_job(
            job_id,
            {"status": "processing", "stage": "collecting_metadata", "progress": {"pack_id": pack_id}},
            owner_user_id=user_id,
        )

        def _progress(stage: str, progress: dict[str, Any]) -> None:
            self._repo.update_portability_job(
                job_id,
                {"status": "processing", "stage": stage, "progress": progress},
                owner_user_id=user_id,
            )

        try:
            exporter = PersonaVisualPackExporter(
                db=self._db,
                user_id=user_id,
                staging_root=self._resolve_export_staging_root(user_id),
            )
            result = await asyncio.to_thread(
                lambda: exporter.export_pack(
                    persona_id=persona_id,
                    pack_id=pack_id,
                    options=_export_options(payload.get("options")),
                    progress=_progress,
                )
            )
        except Exception as exc:
            self._repo.update_portability_job(
                job_id,
                {
                    "status": "failed",
                    "stage": "failed",
                    "error_code": "export_failed",
                    "error_message": str(exc),
                },
                owner_user_id=user_id,
            )
            raise

        expires_at = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
        self._repo.update_portability_job(
            job_id,
            {
                "status": "completed",
                "stage": "completed",
                "archive_path": str(result.archive_path),
                "archive_sha256": result.archive_sha256,
                "canonical_payload_fingerprint": result.canonical_payload_fingerprint,
                "warnings": result.warnings,
                "progress": {
                    "file_size_bytes": result.file_size_bytes,
                    **({
                        "source_pack_fingerprint": result.source_pack_fingerprint,
                        "omitted_states": list(result.omitted_states),
                        "omitted_actions": list(result.omitted_actions),
                    } if result.source_pack_fingerprint is not None else {}),
                },
                "expires_at": expires_at,
            },
            owner_user_id=user_id,
        )
        return {
            "status": "exported",
            "persona_id": persona_id,
            "pack_id": pack_id,
            "portability_job_id": str(portability_job["id"]),
            "archive_path": str(result.archive_path),
            "archive_sha256": result.archive_sha256,
            "canonical_payload_fingerprint": result.canonical_payload_fingerprint,
            "file_size_bytes": result.file_size_bytes,
            "warnings": result.warnings,
        }

    async def handle_import_preview(
        self,
        payload: dict[str, Any],
        *,
        job: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        user_id = _payload_text(payload, "user_id")
        preview_id = _payload_text(payload, "preview_id")
        if not user_id or not preview_id:
            raise ValueError("invalid_persona_visual_import_preview_payload")

        preview = self._repo.get_import_preview(preview_id, owner_user_id=user_id)
        if preview is None:
            raise ValueError("persona_visual_pack_import_preview_not_found")

        job_id = str(preview.get("job_id") or (job or {}).get("id") or "")
        operation_id = _payload_text(payload, "portability_job_id", default="")
        portability_job: dict[str, Any] | None
        raw_job_id = str(job["id"]).strip() if job and job.get("id") is not None else ""
        if operation_id:
            operation = self._repo.get_portability_job(operation_id, owner_user_id=user_id)
            if not operation or operation["operation"] != "import_preview" or operation["preview_id"] != preview_id:
                raise ValueError("persona_visual_pack_import_preview_job_not_found")
            if raw_job_id:
                portability_job = self._repo.bind_portability_job(operation_id, raw_job_id, owner_user_id=user_id)
                job_id = str(portability_job["job_id"])
            elif job_id and not job_id.startswith("pending:"):
                portability_job = self._repo.bind_portability_job(operation_id, job_id, owner_user_id=user_id)
                job_id = str(portability_job["job_id"])
            else:
                portability_job = operation
                job_id = str(operation["job_id"])
        else:
            portability_job = self._repo.get_portability_job_by_job_id(job_id, owner_user_id=user_id)
        archive_path = Path(
            _payload_text(payload, "archive_path", default=str(preview.get("archive_path") or ""))
        )
        if not archive_path.is_file():
            raise ValueError("persona_visual_pack_import_archive_not_found")

        self._repo.update_import_preview(
            preview_id,
            {"status": "processing", "stage": "validating_archive", "archive_path": str(archive_path)},
            owner_user_id=user_id,
        )
        if portability_job is not None:
            self._repo.update_portability_job(
                job_id,
                {"status": "processing", "stage": "validating_archive"},
                owner_user_id=user_id,
            )

        def _progress(stage: str, progress: dict[str, Any]) -> None:
            if portability_job is None:
                return
            self._repo.update_portability_job(
                job_id,
                {"status": "processing", "stage": stage, "progress": progress},
                owner_user_id=user_id,
            )

        target_persona_id = _payload_text(
            payload,
            "target_persona_id",
            default=str(preview.get("target_persona_id") or ""),
        ) or None
        try:
            result = await asyncio.to_thread(
                lambda: PersonaVisualPackImportPreviewer().create_preview(
                    archive_path=archive_path,
                    owner_user_id=user_id,
                    target_persona_id=target_persona_id,
                    target_packs=(
                        iter_target_packs(self._db, persona_id=target_persona_id, user_id=user_id)
                        if target_persona_id
                        else ()
                    ),
                    progress=_progress,
                )
            )
        except Exception as exc:
            self._repo.update_import_preview(
                preview_id,
                {
                    "status": "failed",
                    "stage": "failed",
                    "error_code": "import_preview_failed",
                    "error_message": str(exc),
                },
                owner_user_id=user_id,
            )
            if portability_job is not None:
                self._repo.update_portability_job(
                    job_id,
                    {
                        "status": "failed",
                        "stage": "failed",
                        "error_code": "import_preview_failed",
                        "error_message": str(exc),
                    },
                    owner_user_id=user_id,
                )
            raise

        expires_at = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
        self._repo.update_import_preview(
            preview_id,
            {
                "status": str(result.get("status") or "completed"),
                "stage": "completed",
                "archive_sha256": result["archive_sha256"],
                "canonical_payload_fingerprint": result["canonical_payload_fingerprint"],
                "schema_version": result["schema_version"],
                "bundle_summary": result["bundle_summary"],
                "validation_warnings": result["validation_warnings"],
                "conflicts": result["conflicts"],
                "proposed_plan": result["proposed_plan"],
                "quota_estimate": result["quota_estimate"],
                "required_choices": result["required_choices"],
                "target_warnings": result["target_warnings"],
                "expires_at": expires_at,
            },
            owner_user_id=user_id,
        )
        if portability_job is not None:
            self._repo.update_portability_job(
                job_id,
                {
                    "status": "completed",
                    "stage": "completed",
                    "archive_path": str(archive_path),
                    "archive_sha256": result["archive_sha256"],
                    "canonical_payload_fingerprint": result["canonical_payload_fingerprint"],
                    "warnings": result["validation_warnings"],
                    "progress": result["bundle_summary"],
                    "expires_at": expires_at,
                },
                owner_user_id=user_id,
            )
        return {
            **result,
            "status": "previewed",
            "preview_id": preview_id,
            "archive_path": str(archive_path),
        }

    async def handle_import_commit(
        self,
        payload: dict[str, Any],
        *,
        job: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._commit_import, payload, job)

    def _commit_import(
        self,
        payload: dict[str, Any],
        job: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Run preview reads, materialization and result publication on the same database thread."""
        user_id = _payload_text(payload, "user_id")
        preview_id = _payload_text(payload, "preview_id")
        portability_job_id = _payload_text(payload, "portability_job_id", default="")
        target_persona_id = _payload_text(payload, "target_persona_id")
        trust_mode = _payload_text(payload, "trust_mode", default="untrusted_import")
        target_mode = _payload_text(payload, "target_mode", default="create_new")
        target_pack_id = _payload_text(payload, "target_pack_id", default="") or None
        title = _payload_text(payload, "title", default="") or None
        conflict_choice_explicit = bool(payload.get("conflict_choice_explicit"))
        if not user_id or not preview_id or not target_persona_id:
            raise ValueError("invalid_persona_visual_import_commit_payload")

        preview = self._repo.get_import_preview(preview_id, owner_user_id=user_id)
        if preview is None:
            raise ValueError("persona_visual_pack_import_preview_not_found")
        portability_job = (
            self._repo.get_portability_job(portability_job_id, owner_user_id=user_id)
            if portability_job_id
            else self._repo.get_portability_job_by_job_id(str((job or {}).get("id") or ""), owner_user_id=user_id)
        )
        if (
            portability_job is None
            or str(portability_job.get("operation") or "") != "import_commit"
            or str(portability_job.get("preview_id") or "") != preview_id
            or str(portability_job.get("persona_id") or "") != target_persona_id
        ):
            raise ValueError("persona_visual_pack_import_commit_job_not_found")

        raw_job_id = str(job["id"]).strip() if job and job.get("id") is not None else ""
        if raw_job_id:
            portability_job = self._repo.bind_portability_job(
                str(portability_job["id"]), raw_job_id, owner_user_id=user_id
            )
        job_id = str(portability_job["job_id"])
        if job and job.get("id") is not None and str(job["id"]) != job_id:
            raise ValueError("persona_visual_pack_import_commit_job_not_found")

        def update_pending(fields: dict[str, Any]) -> dict[str, Any]:
            # A late progress or failure notification must never erase a committed result.
            with self._db.transaction():
                row = self._repo.get_portability_job_by_job_id(job_id, owner_user_id=user_id)
                if not row:
                    raise ValueError("persona_visual_pack_import_commit_job_not_found")
                if row["pack_id"]:
                    return row
                # A previous worker could publish the pack and its progress callback,
                # then lose the acknowledgement before copying the ID into the job row.
                if row["stage"] == "completed" and preview["status"] == "imported":
                    legacy_id = json.loads(row["progress_json"]).get("pack_id")
                    if legacy_id and self._db.persona_state_store.get_persona_visual_pack(
                        user_id=user_id,
                        persona_id=target_persona_id,
                        pack_id=legacy_id,
                    ):
                        return self._update_import_job(job_id, user_id, {"stage": "imported", "pack_id": legacy_id})
                return self._update_import_job(job_id, user_id, fields)

        def progress(stage: str, values: dict[str, Any]) -> None:
            if stage != "completed":
                update_pending({"status": "processing", "stage": stage, "progress": values})

        def record_result(result: dict[str, Any]) -> None:
            # The importer calls this under the same transaction as the manifest write.
            receipt = {key: value for key, value in result.items() if key != "pack"}
            row = update_pending(
                {
                    "stage": "imported",
                    "pack_id": result["pack_id"],
                    "progress": {
                        "pack_id": result["pack_id"],
                        "asset_count": len(result["created_records"]["asset_ids"]),
                        "_import_receipt": receipt,
                    },
                }
            )
            if row["pack_id"] != result["pack_id"]:
                raise ValueError("persona_visual_import_already_published")

        row = update_pending({"status": "processing", "stage": "revalidating_preview"})
        if not row["pack_id"]:
            try:
                result = PersonaVisualPackImporter(
                    db=self._db,
                    repo=self._repo,
                    user_id=user_id,
                    record_result=record_result,
                ).import_preview(
                    preview_id=preview_id,
                    target_persona_id=target_persona_id,
                    trust_mode=trust_mode,
                    target_mode=target_mode,
                    target_pack_id=target_pack_id,
                    title=title,
                    conflict_choice_explicit=conflict_choice_explicit,
                    progress=progress,
                )
            except Exception as exc:
                row = update_pending(
                    {
                        "status": "failed",
                        "stage": "failed",
                        "error_code": "import_commit_failed",
                        "error_message": str(exc),
                    }
                )
                if not row["pack_id"]:
                    raise
                # Another delivery won publication. Its result owns the job.
                result = self._read_import_result(row, target_mode, target_pack_id)
        else:
            result = self._read_import_result(row, target_mode, target_pack_id)
        if row["status"] != "completed":
            if preview["status"] != "imported":
                saved = self._repo.update_import_preview(
                    preview_id,
                    {"status": "imported", "stage": "imported"},
                    owner_user_id=user_id,
                )
                if not saved or saved["status"] != "imported":
                    raise ValueError("persona_visual_import_preview_update_failed")
            self._update_import_job(
                job_id,
                user_id,
                {
                    "status": "completed",
                    "stage": "completed",
                    "error_code": None,
                    "error_message": None,
                },
            )
        return {**result, "portability_job_id": str(portability_job["id"]), "job_id": job_id}

    def _update_import_job(self, job_id: str, user_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Require a persisted transition before acknowledging the Jobs delivery."""
        row = self._repo.update_portability_job(job_id, fields, owner_user_id=user_id)
        if not row or row["stage"] != fields["stage"]:
            raise ValueError("persona_visual_import_job_update_failed")
        return row

    def _read_import_result(
        self,
        row: dict[str, Any],
        target_mode: str,
        target_pack_id: str | None,
    ) -> dict[str, Any]:
        """Reopen the published pack without reading or validating a consumed archive."""
        scope = {"pack_id": row["pack_id"], "persona_id": row["persona_id"], "user_id": row["owner_user_id"]}
        store = self._db.persona_state_store
        pack = store.get_persona_visual_pack(**scope)
        if pack is None:
            raise ValueError("persona_visual_import_published_pack_missing")
        receipt = json.loads(row["progress_json"]).get("_import_receipt")
        if receipt:
            return {**receipt, "pack": pack}

        # Completed jobs from older workers stored just the resulting pack ID and count.
        assets = store.list_persona_visual_assets(**scope, limit=store.count_persona_visual_pack_assets(**scope))
        return {
            "status": "imported",
            "preview_id": row["preview_id"],
            "pack_id": row["pack_id"],
            "pack": pack,
            "target_mode": target_mode,
            "replaced_pack_id": target_pack_id,
            "id_maps": {"packs": {}, "assets": {}},
            "created_records": {
                "pack_id": row["pack_id"],
                "asset_ids": [a["id"] for a in assets],
                "replaced_pack_id": target_pack_id,
            },
        }

    def _resolve_export_staging_root(self, user_id: str) -> Path:
        if self._export_staging_root is not None:
            return self._export_staging_root
        configured = (os.getenv("PERSONA_VISUAL_PACK_EXPORT_STAGING_ROOT") or "").strip()
        if configured:
            return Path(configured) / str(user_id)
        return DatabasePaths.get_user_temp_outputs_dir(user_id) / "persona_visual_packs"


async def run_persona_visual_generation_worker(stop_event: asyncio.Event | None = None) -> None:
    worker_id = (os.getenv("PERSONA_VISUAL_GENERATION_WORKER_ID") or f"persona-visuals-{os.getpid()}").strip()
    queue = persona_visual_generation_queue()
    lease_seconds = _coerce_int(
        os.getenv("PERSONA_VISUAL_GENERATION_JOBS_LEASE_SECONDS") or os.getenv("JOBS_LEASE_SECONDS"),
        60,
    )
    renew_jitter = _coerce_int(
        os.getenv("PERSONA_VISUAL_GENERATION_JOBS_RENEW_JITTER_SECONDS")
        or os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS"),
        5,
    )
    renew_threshold = _coerce_int(
        os.getenv("PERSONA_VISUAL_GENERATION_JOBS_RENEW_THRESHOLD_SECONDS")
        or os.getenv("JOBS_LEASE_RENEW_THRESHOLD_SECONDS"),
        10,
    )
    cfg = WorkerConfig(
        domain=PERSONA_VISUALS_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        renew_jitter_seconds=renew_jitter,
        renew_threshold_seconds=renew_threshold,
    )
    sdk = WorkerSDK(_jobs_manager(), cfg)
    stop_watcher: asyncio.Task[None] | None = None

    if stop_event is not None:
        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()

        stop_watcher = asyncio.create_task(_watch_stop())

    @owns_chacha_checkouts
    async def _handler(job: dict[str, Any]) -> dict[str, Any]:
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        user_id = str(payload.get("user_id") or "").strip()
        if not user_id:
            raise ValueError("invalid_persona_visual_generation_payload")
        db = CharactersRAGDB(
            DatabasePaths.get_chacha_db_path(user_id),
            client_id="persona-visual-generation-worker",
        )
        try:
            return await PersonaVisualGenerationWorker(db=db).handle_job_async(job)
        finally:
            db.close_connection()

    logger.info("Persona visual generation worker starting: queue={} worker_id={}", queue, worker_id)
    try:
        await sdk.run(handler=_handler)
    finally:
        if stop_watcher is not None and not stop_watcher.done():
            stop_watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_watcher


async def run_persona_visual_portability_worker(stop_event: asyncio.Event | None = None) -> None:
    worker_id = (os.getenv("PERSONA_VISUAL_PORTABILITY_WORKER_ID") or f"persona-visual-portability-{os.getpid()}").strip()
    queue = persona_visual_portability_queue()
    lease_seconds = _coerce_int(
        os.getenv("PERSONA_VISUAL_PORTABILITY_JOBS_LEASE_SECONDS") or os.getenv("JOBS_LEASE_SECONDS"),
        60,
    )
    renew_jitter = _coerce_int(
        os.getenv("PERSONA_VISUAL_PORTABILITY_JOBS_RENEW_JITTER_SECONDS")
        or os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS"),
        5,
    )
    renew_threshold = _coerce_int(
        os.getenv("PERSONA_VISUAL_PORTABILITY_JOBS_RENEW_THRESHOLD_SECONDS")
        or os.getenv("JOBS_LEASE_RENEW_THRESHOLD_SECONDS"),
        10,
    )
    cfg = WorkerConfig(
        domain=PERSONA_VISUALS_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        renew_jitter_seconds=renew_jitter,
        renew_threshold_seconds=renew_threshold,
    )
    manager = _jobs_manager()
    sdk = WorkerSDK(manager, cfg)
    stop_watcher: asyncio.Task[None] | None = None

    if stop_event is not None:
        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()

        stop_watcher = asyncio.create_task(_watch_stop())

    @owns_chacha_checkouts
    def _video_unit(job: dict[str, Any], *, completed: bool = False) -> dict[str, Any]:
        payload = job["payload"]
        owner = str(job["owner_user_id"])
        if owner != payload.get("user_id"):
            raise ValueError("invalid_persona_video_job_owner")
        with scoped_context(user_id=int(owner), is_admin=False):
            db = CharactersRAGDB(DatabasePaths.get_chacha_db_path(owner), client_id=owner, owner_user_id=owner)
            try:
                if completed:
                    store = PersonaVideoStore(db)
                    source = store.get_source(
                        payload["source_id"], persona_id=payload["persona_id"], user_id=owner, include_inactive=True,
                    )
                    if source is not None:
                        clean_video_source(
                            store, source, expired_only=False, preview_key=payload["settings"].get("preview_key"),
                        )
                    return {}
                return execute_video_job(db, manager, job)
            finally:
                db.close_connection()

    async def _after_completion(job: dict[str, Any], result: dict[str, Any]) -> None:
        if job.get("job_type") == VIDEO_JOB_TYPES["publish"] and result.get("pack_id"):
            await asyncio.to_thread(_video_unit, job, completed=True)

    @owns_chacha_checkouts
    async def _handler(job: dict[str, Any]) -> dict[str, Any]:
        if job.get("job_type") in (*VIDEO_JOB_TYPES.values(), VIDEO_EXPIRY_JOB_TYPE):
            return await asyncio.to_thread(_video_unit, job)
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        user_id = str(payload.get("user_id") or "").strip()
        if not user_id:
            raise ValueError("invalid_persona_visual_portability_payload")
        db = CharactersRAGDB(
            DatabasePaths.get_chacha_db_path(user_id),
            client_id="persona-visual-portability-worker",
        )
        try:
            return await PersonaVisualPortabilityWorker(db=db).handle_job_async(job)
        finally:
            db.close_connection()

    logger.info("Persona visual portability worker starting: queue={} worker_id={}", queue, worker_id)
    try:
        await sdk.run(handler=_handler, on_completed=_after_completion)
    finally:
        if stop_watcher is not None and not stop_watcher.done():
            stop_watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_watcher


def _payload_text(payload: dict[str, Any], key: str, *, default: str | None = None) -> str:
    value = payload.get(key, default)
    if value is None:
        return ""
    return str(value).strip()


def _export_options(value: Any) -> PersonaVisualPackExportOptions:
    options = value if isinstance(value, dict) else {}
    return PersonaVisualPackExportOptions(
        strict=_bool_option(options.get("strict"), default=False),
        include_full_provenance=_bool_option(options.get("include_full_provenance"), default=False),
        warn_for_sharing=_bool_option(options.get("warn_for_sharing"), default=True),
        chatbook_fallback=_bool_option(options.get("chatbook_fallback"), default=False),
    )


def _bool_option(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


__all__ = [
    "PersonaVisualGenerationWorker",
    "PersonaVisualPortabilityWorker",
    "run_persona_visual_generation_worker",
    "run_persona_visual_portability_worker",
]
