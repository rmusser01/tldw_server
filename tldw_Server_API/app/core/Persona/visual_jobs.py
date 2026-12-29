from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository


PERSONA_VISUALS_DOMAIN = "persona_visuals"
PERSONA_VISUAL_GENERATE_CANDIDATE_JOB_TYPE = "persona_visual_generate_candidate"
PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE = "persona_visual_pack_export"
PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE = "persona_visual_pack_import_preview"
PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE = "persona_visual_pack_import_commit"


def persona_visual_generation_queue() -> str:
    return (os.getenv("PERSONA_VISUAL_GENERATION_JOBS_QUEUE") or "generation").strip() or "generation"


def persona_visual_portability_queue() -> str:
    return (os.getenv("PERSONA_VISUAL_PORTABILITY_JOBS_QUEUE") or "default").strip() or "default"


def build_generate_candidate_payload(
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    prompt: str,
    target_state: str | None,
    backend: str | None,
    request_id: str | None = None,
    recipe_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "user_id": str(user_id),
        "persona_id": str(persona_id),
        "pack_id": str(pack_id),
        "prompt": str(prompt),
        "target_state": str(target_state).strip() if target_state else None,
        "backend": str(backend).strip() if backend else None,
    }
    if request_id:
        payload["request_id"] = str(request_id).strip()
    if recipe_intent:
        payload["recipe_intent"] = dict(recipe_intent)
    return payload


def build_visual_pack_export_payload(
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    portability_job_id: str,
    request_id: str,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "user_id": str(user_id),
        "persona_id": str(persona_id),
        "pack_id": str(pack_id),
        "portability_job_id": str(portability_job_id),
        "request_id": str(request_id),
        "options": dict(options or {}),
    }


def build_visual_pack_import_preview_payload(
    *,
    user_id: str,
    preview_id: str,
    archive_path: str,
    request_id: str,
    target_persona_id: str | None = None,
) -> dict[str, Any]:
    return {
        "user_id": str(user_id),
        "preview_id": str(preview_id),
        "archive_path": str(archive_path),
        "request_id": str(request_id),
        "target_persona_id": str(target_persona_id).strip() if target_persona_id else None,
    }


def build_visual_pack_import_commit_payload(
    *,
    user_id: str,
    preview_id: str,
    portability_job_id: str,
    request_id: str,
    target_persona_id: str,
    trust_mode: str,
    target_mode: str = "create_new",
    target_pack_id: str | None = None,
    title: str | None = None,
    conflict_choice_explicit: bool = False,
) -> dict[str, Any]:
    payload = {
        "user_id": str(user_id),
        "preview_id": str(preview_id),
        "portability_job_id": str(portability_job_id),
        "request_id": str(request_id),
        "target_persona_id": str(target_persona_id),
        "trust_mode": str(trust_mode),
        "target_mode": str(target_mode or "create_new"),
    }
    if target_pack_id:
        payload["target_pack_id"] = str(target_pack_id).strip()
    if title:
        payload["title"] = str(title).strip()
    if conflict_choice_explicit:
        payload["conflict_choice_explicit"] = True
    return payload


def visual_pack_export_group(
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    request_id: str,
) -> str:
    return (
        f"{PERSONA_VISUALS_DOMAIN}:user:{user_id}:persona:{persona_id}:"
        f"pack:{pack_id}:portability:export:{request_id}"
    )


def visual_pack_import_preview_group(
    *,
    user_id: str,
    preview_id: str,
    request_id: str,
) -> str:
    return (
        f"{PERSONA_VISUALS_DOMAIN}:user:{user_id}:portability:"
        f"import-preview:{preview_id}:{request_id}"
    )


def visual_pack_import_commit_group(
    *,
    user_id: str,
    preview_id: str,
    request_id: str,
) -> str:
    return (
        f"{PERSONA_VISUALS_DOMAIN}:user:{user_id}:portability:"
        f"import-commit:{preview_id}:{request_id}"
    )


def visual_pack_export_idempotency_key(
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    request_id: str,
    options: dict[str, Any] | None = None,
) -> str:
    options_digest = hashlib.sha256(
        json.dumps(
            dict(options or {}),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return (
        f"{visual_pack_export_group(user_id=user_id, persona_id=persona_id, pack_id=pack_id, request_id=request_id)}"
        f":{options_digest}"
    )


def visual_pack_import_preview_idempotency_key(
    *,
    user_id: str,
    preview_id: str,
    archive_path: str,
    request_id: str,
) -> str:
    archive_digest = hashlib.sha256(str(archive_path).encode("utf-8")).hexdigest()[:16]
    return (
        f"{visual_pack_import_preview_group(user_id=user_id, preview_id=preview_id, request_id=request_id)}"
        f":{archive_digest}"
    )


def visual_pack_import_commit_idempotency_key(
    *,
    user_id: str,
    preview_id: str,
    request_id: str,
    trust_mode: str,
    target_mode: str = "create_new",
    target_pack_id: str | None = None,
    title: str | None = None,
    conflict_choice_explicit: bool = False,
) -> str:
    commit_digest = hashlib.sha256(
        json.dumps(
            {
                "conflict_choice_explicit": bool(conflict_choice_explicit),
                "target_mode": str(target_mode or "create_new").strip(),
                "target_pack_id": str(target_pack_id).strip() if target_pack_id else None,
                "title": str(title).strip() if title else None,
                "trust_mode": str(trust_mode).strip(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return (
        f"{visual_pack_import_commit_group(user_id=user_id, preview_id=preview_id, request_id=request_id)}"
        f":{commit_digest}"
    )


def visual_generate_candidate_idempotency_key(
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    prompt: str,
    target_state: str | None = None,
    backend: str | None = None,
    request_id: str | None = None,
    recipe_intent: dict[str, Any] | None = None,
) -> str:
    normalized_target_state = str(target_state).strip() if target_state else None
    normalized_recipe_intent = _recipe_intent_for_idempotency(recipe_intent)
    generation_digest = hashlib.sha256(
        json.dumps(
            {
                "backend": str(backend).strip() if backend else None,
                "prompt": str(prompt or "").strip(),
                "recipe_intent": normalized_recipe_intent,
                "target_state": normalized_target_state,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return (
        f"{PERSONA_VISUALS_DOMAIN}:{user_id}:{persona_id}:{pack_id}:"
        f"{normalized_target_state or 'pack'}:{generation_digest}"
    )


def create_generate_candidate_job(
    jobs_manager: Any,
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    prompt: str,
    target_state: str | None = None,
    backend: str | None = None,
    request_id: str | None = None,
    recipe_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_prompt = str(prompt or "").strip()
    if not normalized_prompt:
        raise ValueError("prompt is required")
    normalized_target_state = str(target_state).strip() if target_state else None
    normalized_request_id = str(request_id).strip() if request_id else None
    normalized_recipe_intent = dict(recipe_intent) if recipe_intent else None
    payload = build_generate_candidate_payload(
        user_id=user_id,
        persona_id=persona_id,
        pack_id=pack_id,
        prompt=normalized_prompt,
        target_state=normalized_target_state,
        backend=backend,
        request_id=normalized_request_id,
        recipe_intent=normalized_recipe_intent,
    )
    return jobs_manager.create_job(
        domain=PERSONA_VISUALS_DOMAIN,
        queue=persona_visual_generation_queue(),
        job_type=PERSONA_VISUAL_GENERATE_CANDIDATE_JOB_TYPE,
        payload=payload,
        owner_user_id=str(user_id),
        idempotency_key=visual_generate_candidate_idempotency_key(
            user_id=user_id,
            persona_id=persona_id,
            pack_id=pack_id,
            prompt=normalized_prompt,
            target_state=normalized_target_state,
            backend=backend,
            request_id=normalized_request_id,
            recipe_intent=normalized_recipe_intent,
        ),
        request_id=normalized_request_id,
        max_retries=1,
    )


def _recipe_intent_for_idempotency(
    recipe_intent: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not recipe_intent:
        return None
    normalized = dict(recipe_intent)
    normalized.pop("correlation_id", None)
    return normalized


def _publish_portability_job(
    jobs_manager: Any,
    repo: PersonaVisualPortabilityRepository | None,
    operation: str,
    metadata: dict[str, Any],
    **submission: Any,
) -> dict[str, Any]:
    """Reserve the domain identity before publishing and reconcile a lost Jobs response."""
    if repo is None:
        # Low-level producers that supply an already registered operation.
        if operation != "import_preview" and not submission["payload"]["portability_job_id"]:
            raise ValueError("persona_visual_portability_job_id_required")
        return jobs_manager.create_job(**submission)

    owner = submission["owner_user_id"]
    payload = submission["payload"]
    key = submission["idempotency_key"]
    operation_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))
    payload["portability_job_id"] = operation_id
    is_preview = operation == "import_preview"
    try:
        row = repo.reserve_portability_job(operation_id, owner_user_id=owner, operation=operation, **metadata)
    except BaseException:
        if is_preview:
            absent = False
            with suppress(Exception):
                absent = repo.get_portability_job(operation_id, owner_user_id=owner) is None
            if absent:
                Path(payload["archive_path"]).unlink(missing_ok=True)
        raise
    if not row["job_id"].startswith("pending:"):
        return row

    try:
        job = jobs_manager.create_job(**submission)
        if not job or not job.get("id"):
            raise ValueError("invalid_persona_visual_portability_job_id")
    except Exception:
        # A worker can already have bound the ID, or Jobs can have accepted
        # the request and lost the response before a worker was dispatched.
        current = repo.get_portability_job(operation_id, owner_user_id=owner)
        if current is not None and not current["job_id"].startswith("pending:"):
            return current
        lookup = getattr(jobs_manager, "get_job_or_archived_by_idempotency_key", None)
        # Only a successful lookup can establish that the worker has no
        # receipt. Leave the reservation and archive intact during an outage.
        if lookup is None:
            raise
        job = lookup(
            idempotency_key=key,
            domain=submission["domain"],
            queue=submission["queue"],
            job_type=submission["job_type"],
            owner_user_id=owner,
        )
        if not job or not job.get("id"):
            if is_preview and repo.discard_unpublished_preview(operation_id, owner_user_id=owner):
                Path(payload["archive_path"]).unlink(missing_ok=True)
            raise
    # After acceptance the worker owns the archive. If this process stops
    # before binding, either worker dispatch or replay performs the same bind.
    return repo.bind_portability_job(operation_id, str(job["id"]), owner_user_id=owner)


def create_visual_pack_export_job(
    jobs_manager: Any,
    *,
    user_id: str,
    persona_id: str,
    pack_id: str,
    portability_job_id: str = "",
    repo: PersonaVisualPortabilityRepository | None = None,
    request_id: str,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _publish_portability_job(
        jobs_manager,
        repo,
        "export",
        {"persona_id": persona_id, "pack_id": pack_id, "progress": {"request_id": request_id}},
        domain=PERSONA_VISUALS_DOMAIN,
        queue=persona_visual_portability_queue(),
        job_type=PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE,
        payload=build_visual_pack_export_payload(
            user_id=user_id,
            persona_id=persona_id,
            pack_id=pack_id,
            portability_job_id=portability_job_id,
            request_id=request_id,
            options=options,
        ),
        owner_user_id=str(user_id),
        batch_group=visual_pack_export_group(
            user_id=user_id,
            persona_id=persona_id,
            pack_id=pack_id,
            request_id=request_id,
        ),
        idempotency_key=visual_pack_export_idempotency_key(
            user_id=user_id,
            persona_id=persona_id,
            pack_id=pack_id,
            request_id=request_id,
            options=options,
        ),
        max_retries=2,
    )


def create_visual_pack_import_preview_job(
    jobs_manager: Any,
    *,
    user_id: str,
    preview_id: str,
    archive_path: str,
    request_id: str,
    target_persona_id: str | None = None,
    repo: PersonaVisualPortabilityRepository | None = None,
    uploaded_bytes: int = 0,
) -> dict[str, Any]:
    return _publish_portability_job(
        jobs_manager,
        repo,
        "import_preview",
        {
            "persona_id": target_persona_id,
            "preview_id": preview_id,
            "archive_path": archive_path,
            "progress": {"request_id": request_id, "uploaded_bytes": uploaded_bytes},
        },
        domain=PERSONA_VISUALS_DOMAIN,
        queue=persona_visual_portability_queue(),
        job_type=PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE,
        payload=build_visual_pack_import_preview_payload(
            user_id=user_id,
            preview_id=preview_id,
            archive_path=archive_path,
            request_id=request_id,
            target_persona_id=target_persona_id,
        ),
        owner_user_id=str(user_id),
        batch_group=visual_pack_import_preview_group(
            user_id=user_id,
            preview_id=preview_id,
            request_id=request_id,
        ),
        idempotency_key=visual_pack_import_preview_idempotency_key(
            user_id=user_id,
            preview_id=preview_id,
            archive_path=archive_path,
            request_id=request_id,
        ),
        max_retries=2,
    )


def create_visual_pack_import_commit_job(
    jobs_manager: Any,
    *,
    user_id: str,
    preview_id: str,
    portability_job_id: str = "",
    repo: PersonaVisualPortabilityRepository | None = None,
    preview: dict[str, Any] | None = None,
    request_id: str,
    target_persona_id: str,
    trust_mode: str,
    target_mode: str = "create_new",
    target_pack_id: str | None = None,
    title: str | None = None,
    conflict_choice_explicit: bool = False,
) -> dict[str, Any]:
    return _publish_portability_job(
        jobs_manager,
        repo,
        "import_commit",
        {
            "persona_id": target_persona_id,
            "preview_id": preview_id,
            "archive_path": (preview or {}).get("archive_path"),
            "archive_sha256": (preview or {}).get("archive_sha256"),
            "canonical_payload_fingerprint": (preview or {}).get("canonical_payload_fingerprint"),
            "progress": {
                "request_id": request_id,
                "trust_mode": trust_mode,
                "target_mode": target_mode,
                "target_pack_id": target_pack_id,
                "title": title,
                "conflict_choice_explicit": conflict_choice_explicit,
            },
        },
        domain=PERSONA_VISUALS_DOMAIN,
        queue=persona_visual_portability_queue(),
        job_type=PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE,
        payload=build_visual_pack_import_commit_payload(
            user_id=user_id,
            preview_id=preview_id,
            portability_job_id=portability_job_id,
            request_id=request_id,
            target_persona_id=target_persona_id,
            trust_mode=trust_mode,
            target_mode=target_mode,
            target_pack_id=target_pack_id,
            title=title,
            conflict_choice_explicit=conflict_choice_explicit,
        ),
        owner_user_id=str(user_id),
        batch_group=visual_pack_import_commit_group(
            user_id=user_id,
            preview_id=preview_id,
            request_id=request_id,
        ),
        idempotency_key=visual_pack_import_commit_idempotency_key(
            user_id=user_id,
            preview_id=preview_id,
            request_id=request_id,
            trust_mode=trust_mode,
            target_mode=target_mode,
            target_pack_id=target_pack_id,
            title=title,
            conflict_choice_explicit=conflict_choice_explicit,
        ),
        max_retries=2,
    )


__all__ = [
    "PERSONA_VISUALS_DOMAIN",
    "PERSONA_VISUAL_GENERATE_CANDIDATE_JOB_TYPE",
    "PERSONA_VISUAL_PACK_EXPORT_JOB_TYPE",
    "PERSONA_VISUAL_PACK_IMPORT_COMMIT_JOB_TYPE",
    "PERSONA_VISUAL_PACK_IMPORT_PREVIEW_JOB_TYPE",
    "build_generate_candidate_payload",
    "build_visual_pack_export_payload",
    "build_visual_pack_import_commit_payload",
    "build_visual_pack_import_preview_payload",
    "create_visual_pack_import_commit_job",
    "create_visual_pack_export_job",
    "create_visual_pack_import_preview_job",
    "create_generate_candidate_job",
    "persona_visual_generation_queue",
    "persona_visual_portability_queue",
    "visual_generate_candidate_idempotency_key",
    "visual_pack_export_group",
    "visual_pack_export_idempotency_key",
    "visual_pack_import_commit_group",
    "visual_pack_import_commit_idempotency_key",
    "visual_pack_import_preview_group",
    "visual_pack_import_preview_idempotency_key",
]
