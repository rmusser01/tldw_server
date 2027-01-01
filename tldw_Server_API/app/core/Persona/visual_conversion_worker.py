"""Owner-scoped Persona video staging, Jobs and atomic publication."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any, BinaryIO
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import (
    PERSONA_VIDEO_SOURCE_TTL_SECONDS,
    PersonaVideoStore,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager, OwnerScopeAdmissionPolicy
from tldw_Server_API.app.core.Jobs.resource_contracts import settings_fingerprint
from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue
from tldw_Server_API.app.core.Persona.visual_media import (
    CONVERTER_VERSION,
    VisualConversionControls,
    VisualMediaInfo,
    convert_visual_source,
    inspect_video,
    inspect_visual_source,
    validate_persona_video_output,
    write_visual_source_preview,
)
from tldw_Server_API.app.core.Persona.visual_portability.dsh_pet import (
    inspect_dsh_pet_archive,
    materialize_dsh_pet_media,
)
from tldw_Server_API.app.core.Persona.visual_portability.fingerprints import sha256_file
from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService, PersonaVisualServiceError
from tldw_Server_API.app.core.Persona.visual_video import MAX_VISUAL_VIDEO_BYTES, MAX_VISUAL_VIDEO_DIMENSION
from tldw_Server_API.app.core.Persona.visuals import VISUAL_STATE_IDS

VIDEO_JOB_TYPES = {
    "analyze": "persona_visual_analyze_source",
    "preview": "persona_visual_preview_conversion",
    "publish": "persona_visual_convert_publish",
    "review": "persona_visual_review_video_pack",
}
VIDEO_EXPIRY_JOB_TYPE = "persona_visual_expire_video_source"
VIDEO_RETRYABLE_STATUSES = frozenset({"failed", "cancelled", "quarantined"})
_SOURCE_ID = re.compile(r"[a-f0-9]{32}\Z")
_MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
_SIZE_CHUNK = 1024 * 1024
_PREVIEW_FILES = {"before": "before.png", "after": "after.png", "clip": "clip.webm"}


def video_stage_directory(user_id: str, source_id: str) -> Path:
    """Resolve a server-issued staging ID inside the owner's private visual directory."""
    if not _SOURCE_ID.fullmatch(source_id):
        raise ValueError("invalid_video_source_id")
    base = DatabasePaths.get_user_persona_visuals_dir(user_id).resolve()
    root = (base / ".conversion" / source_id).resolve()
    if root != base / ".conversion" / source_id:
        raise ValueError("invalid_video_staging_directory")
    return root


@contextmanager
def _lock_video_stage(root: Path, cancelled: Callable[[], bool]) -> Iterator[None]:
    """Serialize media work and cleanup on the same private source across workers."""
    import fcntl

    with (root / ".lock").open("a+b") as lock:
        while not cancelled():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sleep(0.05)
            else:
                break
        else:
            raise ValueError("video_operation_cancelled")
        yield


def stage_video_source(
    db: CharactersRAGDB,
    *,
    persona_id: str,
    user_id: str,
    stream: BinaryIO,
) -> dict[str, Any]:
    """Store a size-bounded local source under a server-generated identity."""
    head = stream.read(16)
    if head.startswith(b"\x1a\x45\xdf\xa3") or head[4:8] == b"ftyp":
        kind, cap = "video", MAX_VISUAL_VIDEO_BYTES
    elif head.startswith((b"PK\x03\x04", b"\x1f\x8b")):
        kind, cap = "dsh_pet", _MAX_ARCHIVE_BYTES
    else:
        raise ValueError("unsupported_video_source")
    source_id = uuid4().hex
    root = video_stage_directory(user_id, source_id)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    digest = hashlib.sha256(head)
    size = len(head)
    try:
        with (root / "source").open("xb") as output:
            output.write(head)
            while chunk := stream.read(_SIZE_CHUNK):
                size += len(chunk)
                if size > cap:
                    raise ValueError("video_source_too_large")
                digest.update(chunk)
                output.write(chunk)
        return PersonaVideoStore(db).register_source(
            source_id=source_id,
            persona_id=persona_id,
            user_id=user_id,
            checksum=digest.hexdigest(),
            byte_size=size,
            kind=kind,
        )
    except BaseException:
        (root / "source").unlink(missing_ok=True)
        root.rmdir()
        raise


def enqueue_video_expiry(jobs: JobManager, source: dict[str, Any], *, preview_key: str | None = None) -> None:
    """Expire source staging and individual previews independently."""
    payload = {"user_id": source["user_id"], "persona_id": source["persona_id"], "source_id": source["id"]}
    available_at = datetime.fromisoformat(source["expires_at"])
    idempotency_key = f"persona-video-expire:{source['id']}"
    if preview_key is not None:
        payload["preview_key"] = preview_key
        available_at = datetime.now(timezone.utc) + timedelta(seconds=PERSONA_VIDEO_SOURCE_TTL_SECONDS)
        idempotency_key += f":{preview_key}"
    with jobs.scoped_rls_context(
        is_admin=False,
        domain_allowlist=PERSONA_VISUALS_DOMAIN,
        owner_user_id=source["user_id"],
    ):
        jobs.create_job(
            domain=PERSONA_VISUALS_DOMAIN,
            queue=persona_visual_portability_queue(),
            job_type=VIDEO_EXPIRY_JOB_TYPE,
            owner_user_id=source["user_id"],
            payload=payload,
            available_at=available_at,
            idempotency_key=idempotency_key,
            max_retries=2,
        )


def enqueue_video_operation(
    jobs: JobManager,
    target: dict[str, Any],
    operation: str,
    settings: dict[str, Any],
    *,
    retry_of: str | None = None,
    existing_only: bool = False,
) -> dict[str, Any] | None:
    """Apply owner-scoped limits and reuse equal submissions for each operation."""
    target_field = "pack_id" if operation == "review" else "source_id"
    canonical = {"operation": operation, **settings}
    if target_field == "source_id":
        canonical["checksum"] = target["checksum"]
    # The owning preview Job ID is public. Its staging key may expire independently.
    request_key = (
        f"retry:{retry_of}"
        if retry_of is not None
        else settings_fingerprint({key: value for key, value in canonical.items() if key != "preview_key"})
    )
    owner = target["user_id"]
    job_type = VIDEO_JOB_TYPES[operation]
    key_prefix = f"persona-video:{target['id']}:"
    idempotency_key = key_prefix + request_key
    queue = persona_visual_portability_queue()
    with jobs.scoped_rls_context(is_admin=False, domain_allowlist=PERSONA_VISUALS_DOMAIN, owner_user_id=owner):
        if existing_only:
            # Each unsuccessful Job has at most one explicit successor. Follow
            # those exact owner-scoped receipts when the initial request replays.
            latest = None
            while True:
                job = jobs.get_job_or_archived_by_idempotency_key(
                    idempotency_key=idempotency_key,
                    domain=PERSONA_VISUALS_DOMAIN,
                    queue=queue,
                    job_type=job_type,
                    owner_user_id=owner,
                )
                if job is None:
                    return latest
                if job["status"] not in VIDEO_RETRYABLE_STATUSES:
                    return job
                latest = job
                idempotency_key = f"{key_prefix}retry:{job['uuid']}"
        return jobs.create_job(
            domain=PERSONA_VISUALS_DOMAIN,
            queue=queue,
            job_type=job_type,
            owner_user_id=owner,
            max_retries=1,
            payload={
                "user_id": owner,
                "persona_id": target["persona_id"],
                target_field: target["id"],
                "settings": canonical,
            },
            idempotency_key=idempotency_key,
            owner_scope_admission=OwnerScopeAdmissionPolicy(
                active_statuses=("queued", "processing"),
                active_limit=1,
                admission_limit={"analyze": 20, "preview": 30, "publish": 8, "review": 8}[operation],
                created_after=datetime.now(timezone.utc) - timedelta(hours=1),
            ),
        )


def _has_attempt(jobs: JobManager, job: dict[str, Any], owner: str) -> bool:
    """Check the exact acquired attempt, including cancellation and lease expiry."""
    row = jobs.get_job(job["id"], owner_user_id=owner)
    if (
        row is None
        or row.get("status") != "processing"
        or row.get("cancel_requested_at")
        or not job.get("worker_id")
        or not job.get("lease_id")
        or any(job.get(field) != row.get(field) for field in ("uuid", "worker_id", "lease_id"))
    ):
        return False
    return jobs.owns_live_lease(job["id"], job["lease_id"])


def _verify_source_file(source: dict[str, Any], path: Path, cancelled: Callable[[], bool]) -> None:
    digest = hashlib.sha256()
    remaining = source["byte_size"]
    with path.open("rb") as stream:
        while chunk := stream.read(_SIZE_CHUNK):
            remaining -= len(chunk)
            if remaining < 0 or cancelled():
                raise ValueError("video_source_changed_or_cancelled")
            digest.update(chunk)
    if remaining or digest.hexdigest() != source["checksum"]:
        raise ValueError("video_source_checksum_mismatch")


def publish_converted_pack(
    *,
    db: CharactersRAGDB,
    source: dict[str, Any],
    intent: str,
    authority_uuid: str,
    generation: int,
    title: str,
    clips: dict[str, tuple[Path, Path]],
    baseline: float,
    cancelled: Callable[[], bool],
    retain_source: bool = False,
    behavior: dict[str, Any] | None = None,
    mirror_safe: set[str] | None = None,
    loops: set[str] | None = None,
    labels: dict[str, str] | None = None,
    validate_attempt: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Publish one reviewed, immutable inactive revision and its replay receipt."""
    store = PersonaVideoStore(db)
    if prior := store.get_publication(source=source, intent=intent, authority_uuid=authority_uuid):
        return prior
    verified_clips = {
        path: (sha256_file(path), validate_persona_video_output(path, cancelled=cancelled))
        for path in dict.fromkeys(path for path, _ in clips.values())
    }
    service = PersonaVisualService(db)
    owner = {"user_id": source["user_id"], "persona_id": source["persona_id"]}
    written: list[Path] = []

    def create() -> dict[str, Any]:
        if (validate_attempt or cancelled)():
            raise ValueError("video_conversion_cancelled")
        pack = db.persona_state_store.create_persona_visual_pack(
            **owner,
            title=title,
            renderer_type="video_clips",
            provenance="imported" if source["kind"] == "dsh_pet" else "generated",
        )
        identity = {**owner, "pack_id": pack["id"]}
        fallback = service.create_asset_from_upload(
            **identity,
            content=clips["idle"][1].read_bytes(),
            mime_type="image/png",
            original_filename="fallback.png",
            asset_role="still_pose",
            provenance="generated",
        )
        written.append(Path(fallback["storage_path"]))
        animations = {}
        clip_assets = {}
        for state, (file, _) in clips.items():
            if file not in clip_assets:
                video = service.create_video_asset_from_file(
                    **identity,
                    source=file,
                    provenance="generated",
                    cancelled=cancelled,
                    verified_clip=verified_clips[file],
                )
                written.append(Path(video["storage_path"]))
                clip_assets[file] = video["id"]
            animations[state] = {
                "asset_id": clip_assets[file],
                "loop": state in (loops if loops is not None else {"idle"}),
                "mirror_safe": state in (mirror_safe or set()),
                "alignment": {"baseline": baseline},
            }
        manifest: dict[str, Any] = {
            "renderer_type": "video_clips",
            "manifest_version": 1,
            "states": {state: {"animation_id": state} for state in animations},
            "animations": animations,
            "fallback_manifest": {
                "renderer_type": "sprite_frames",
                "manifest_version": 1,
                "states": {state: {"animation_id": "still"} for state in VISUAL_STATE_IDS},
                "animations": {"still": {"frames": [{"asset_id": fallback["id"]}], "loop": False}},
            },
        }
        if labels:
            fallback_manifest = manifest["fallback_manifest"]
            custom = {state: label for state, label in labels.items() if state not in VISUAL_STATE_IDS}
            fallback_manifest["state_catalog"] = {
                state: {"label": label, "kind": "pack_private"} for state, label in custom.items()
            }
            fallback_manifest["states"].update({state: {"animation_id": "still"} for state in custom})
        updated = db.persona_state_store.update_persona_visual_pack_payload(
            pack_id=pack["id"],
            user_id=owner["user_id"],
            manifest=manifest,
            companion_behavior=behavior,
            expected_version=pack["version"],
        )
        if updated is None:
            raise ValueError("video_conversion_pack_not_found")
        sealed = db.persona_state_store.update_persona_visual_pack_status(
            **identity,
            status="review",
            expected_version=updated["version"],
        )
        if sealed is None:
            raise ValueError("video_conversion_pack_not_found")
        review = service.review_pack(
            pack_id=pack["id"],
            user_id=owner["user_id"],
            reviewer_user_id=owner["user_id"],
            expected_version=sealed["version"],
            cancelled=cancelled,
            verified_video_checksums={checksum for checksum, _ in verified_clips.values()},
        )
        if (validate_attempt or cancelled)():
            raise ValueError("video_conversion_cancelled")
        return {
            "pack_id": pack["id"],
            "review_id": review["id"],
            "fingerprint": review["fingerprint"],
            "version": sealed["version"],
        }

    try:
        return store.publish_once(
            source=source,
            intent=intent,
            authority_uuid=authority_uuid,
            generation=generation,
            retain_source=retain_source,
            publish=create,
        )
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise


def _publication_intent(settings: dict[str, Any]) -> str:
    return settings_fingerprint(
        {
            "source_checksum": settings["checksum"],
            "controls": settings["controls"],
            "converter": CONVERTER_VERSION,
            "title": settings["title"],
            "fallback": "reviewed-shared-png-v1",
            "retain_source": settings["retain_source"],
        }
    )


def require_video_review_pack(
    db: CharactersRAGDB, *, persona_id: str, user_id: str, pack_id: str, expected_version: int,
) -> dict[str, Any]:
    """Require the exact owned inactive video revision at admission and execution."""
    pack = db.persona_state_store.get_persona_visual_pack(pack_id=pack_id, persona_id=persona_id, user_id=user_id)
    if pack is None:
        raise PersonaVisualServiceError("pack_not_found", "Persona visual pack not found for user.")
    if pack["version"] != expected_version:
        raise PersonaVisualServiceError("review_conflict", "Persona visual pack version changed before review.")
    if pack["renderer_type"] != "video_clips" or pack["status"] not in {"draft", "review"}:
        raise PersonaVisualServiceError("review_conflict", "An inactive video revision is required for review.")
    return pack


def _run_video_review_job(
    db: CharactersRAGDB, payload: dict[str, Any], cancelled: Callable[..., bool],
) -> dict[str, Any]:
    expected_version = payload["settings"]["expected_version"]
    if type(expected_version) is not int or expected_version < 1:
        raise ValueError("invalid_video_job_binding")
    scope = {key: payload[key] for key in ("pack_id", "persona_id", "user_id")}

    def ensure_live_attempt() -> None:
        if cancelled(fresh=True):
            raise ValueError("video_job_inactive")

    try:
        require_video_review_pack(db, **scope, expected_version=expected_version)
        review = db.persona_state_store.get_persona_visual_pack_current_review(**scope)
        if review is None:
            review = PersonaVisualService(db).review_pack(
                pack_id=scope["pack_id"], user_id=scope["user_id"], reviewer_user_id=scope["user_id"],
                expected_version=expected_version, cancelled=cancelled, ensure_live_attempt=ensure_live_attempt,
            )
        else:
            # A previous attempt may have committed the review before acknowledging the Job.
            if review["pack_version"] != expected_version:
                raise ValueError("review_conflict")
            ensure_live_attempt()
    except PersonaVisualServiceError as exc:
        raise ValueError(exc.code) from exc
    except (ConflictError, InputError) as exc:
        raise ValueError("review_conflict") from exc
    return {
        "pack_id": scope["pack_id"], "review_id": review["id"],
        "fingerprint": review["fingerprint"], "version": review["pack_version"],
    }


def execute_video_job(db: CharactersRAGDB, jobs: JobManager, job: dict[str, Any]) -> dict[str, Any]:
    """Run a leased owner operation in the worker's bounded media lane."""
    payload = job["payload"]
    owner = payload["user_id"]
    if job.get("owner_user_id") != owner:
        raise ValueError("invalid_video_job_binding")
    store = PersonaVideoStore(db)
    source = None
    if job["job_type"] != VIDEO_JOB_TYPES["review"]:
        source = store.get_source(
            payload["source_id"], persona_id=payload["persona_id"], user_id=owner, include_inactive=True,
        )
        if source is None:
            raise ValueError("conversion_source_not_found")
        if job["job_type"] == VIDEO_EXPIRY_JOB_TYPE:
            preview_key = payload.get("preview_key")
            if preview_key is None:
                clean_video_source(store, source, expired_only=True)
            else:
                root = video_stage_directory(owner, source["id"])
                try:
                    with _lock_video_stage(root, lambda: False):
                        _discard_staged_preview(root, preview_key)
                except FileNotFoundError:
                    pass
            return {}
    settings = payload["settings"]
    operation = settings["operation"]
    if VIDEO_JOB_TYPES.get(operation) != job["job_type"] or (
        source is not None and settings["checksum"] != source["checksum"]
    ):
        raise ValueError("invalid_video_job_binding")
    proof_until = 0.0
    permitted = False
    deadline = monotonic() + 900

    def cancelled(*, fresh: bool = False) -> bool:
        nonlocal proof_until, permitted
        tick = monotonic()
        if tick >= deadline:
            raise ValueError("video_operation_timeout")
        if fresh or tick >= proof_until:
            permitted = _has_attempt(jobs, job, owner)
            proof_until = tick + 0.4
        return not permitted

    with jobs.scoped_rls_context(
        is_admin=False,
        domain_allowlist=PERSONA_VISUALS_DOMAIN,
        owner_user_id=owner,
    ):
        if cancelled(fresh=True):
            raise ValueError("video_job_inactive")
        if source is None:
            return _run_video_review_job(db, payload, cancelled)
        intent = _publication_intent(settings) if operation == "publish" else ""
        if intent:
            prior = store.get_publication(source=source, intent=intent, authority_uuid=source["id"])
            if prior is not None:
                return prior
        if store.get_source(source["id"], persona_id=source["persona_id"], user_id=source["user_id"]) is None:
            raise ValueError("conversion_source_expired")
        root = video_stage_directory(source["user_id"], source["id"])
        with _lock_video_stage(root, cancelled):
            result = _run_staged_video_job(db, source, root, settings, job["id"], intent, cancelled)
            if operation == "preview":
                try:
                    enqueue_video_expiry(jobs, source, preview_key=result["preview_key"])
                except BaseException:
                    _discard_staged_preview(root, result["preview_key"])
                    raise
            return result


def _run_staged_video_job(
    db: CharactersRAGDB,
    source: dict[str, Any],
    root: Path,
    settings: dict[str, Any],
    job_id: int,
    intent: str,
    cancelled: Callable[..., bool],
) -> dict[str, Any]:
    input_path = root / "source"
    _verify_source_file(source, input_path, cancelled)
    if source["kind"] != "video":
        return _execute_dsh_job(db, source, input_path, root, settings, job_id, intent, cancelled)
    if settings["operation"] == "analyze":
        result = inspect_visual_source(input_path, cancelled=cancelled)
        return {
            "controls": result["controls"].model_dump(),
            "confidence": result["confidence"],
            "requires_manual_confirmation": result["requires_manual_confirmation"],
            "sample_timestamps_ms": result["sample_timestamps_ms"],
            "media": asdict(result["info"]),
        }
    controls = VisualConversionControls.model_validate(settings["controls"])
    if settings["operation"] == "preview":
        return _write_preview(input_path, root, controls, settings["generation"], cancelled)
    with TemporaryDirectory(prefix="convert-", dir=root) as temporary:
        video, still = Path(temporary) / "clip.webm", Path(temporary) / "still.png"
        convert_visual_source(input_path, video, still, controls, cancelled=cancelled)
        return publish_converted_pack(
            db=db,
            source=source,
            intent=intent,
            authority_uuid=source["id"],
            generation=job_id,
            title=settings["title"],
            clips={"idle": (video, still)},
            baseline=controls.baseline,
            cancelled=cancelled,
            validate_attempt=lambda: cancelled(fresh=True),
            retain_source=settings["retain_source"],
        )


def _write_preview(
    source: Path,
    root: Path,
    controls: VisualConversionControls,
    generation: int,
    cancelled: Callable[[], bool],
    *,
    rendered: tuple[Path, Path, VisualMediaInfo] | None = None,
) -> dict[str, Any]:
    token = uuid4().hex
    directory = root / token
    directory.mkdir(mode=0o700)
    try:
        write_visual_source_preview(source, directory / _PREVIEW_FILES["before"], cancelled=cancelled)
        clip = directory / _PREVIEW_FILES["clip"]
        still = directory / _PREVIEW_FILES["after"]
        if rendered is None:
            media = convert_visual_source(source, clip, still, controls, cancelled=cancelled)
        else:
            prepared_clip, prepared_still, media = rendered
            prepared_clip.replace(clip)
            prepared_still.replace(still)
        return {
            "preview_key": token,
            "generation": generation,
            "media": {**asdict(media), "byte_size": (directory / _PREVIEW_FILES["clip"]).stat().st_size},
            "warnings": ["One checked PNG still is shared across all nine Buddy states."],
        }
    except BaseException:
        shutil.rmtree(directory)
        raise


def preview_asset_path(user_id: str, source_id: str, preview_key: str, side: str) -> Path:
    """Keep private preview reads inside the owning source and selected Job."""
    if side not in _PREVIEW_FILES or not _SOURCE_ID.fullmatch(preview_key):
        raise ValueError("video_preview_not_found")
    root = video_stage_directory(user_id, source_id)
    path = (root / preview_key / _PREVIEW_FILES[side]).resolve()
    if path.parent != root / preview_key or not path.is_file():
        raise ValueError("video_preview_not_found")
    return path


def clean_video_source(
    store: PersonaVideoStore,
    source: dict[str, Any],
    *,
    expired_only: bool,
    preview_key: str | None = None,
) -> None:
    """Remove only this owner/source staging directory after lifecycle authorization."""
    root = video_stage_directory(source["user_id"], source["id"])
    try:
        with _lock_video_stage(root, lambda: False):
            if store.consume_source(source, expired_only=expired_only):
                shutil.rmtree(root)
            elif not expired_only and preview_key:
                _discard_staged_preview(root, preview_key)
    except FileNotFoundError:
        # Cleanup is also replayable after a prior attempt removed the directory.
        store.consume_source(source, expired_only=expired_only)


def _discard_staged_preview(root: Path, preview_key: str) -> None:
    """Remove an application-issued preview while its source lock is held."""
    if not _SOURCE_ID.fullmatch(preview_key):
        raise ValueError("video_preview_not_found")
    target = root / preview_key
    if target.is_dir():
        shutil.rmtree(target)


def _execute_dsh_job(
    db: CharactersRAGDB,
    source: dict[str, Any],
    input_path: Path,
    root: Path,
    settings: dict[str, Any],
    job_id: int,
    intent: str,
    cancelled: Callable[..., bool],
) -> dict[str, Any]:
    """Review declarative pools and convert each distinct local clip at most once."""
    proposal = inspect_dsh_pet_archive(input_path, cancelled=cancelled)
    if proposal.source_fingerprint != source["checksum"]:
        raise ValueError("dsh_pet_source_changed")
    with TemporaryDirectory(prefix="dsh-review-", dir=root) as temporary:
        work = Path(temporary)
        paths = materialize_dsh_pet_media(proposal, work, cancelled=cancelled)
        source_info = {name: inspect_video(path, cancelled=cancelled) for name, path in paths.items()}
        idle_member = proposal.mappings[0].member_name
        idle = paths[idle_member]
        if settings["operation"] == "analyze":
            analysis = inspect_visual_source(idle, cancelled=cancelled)
            review = proposal.to_review_dict(
                durations_ms={name: info.duration_ms for name, info in source_info.items()}
            )
            return {
                "controls": analysis["controls"].model_dump(),
                "confidence": analysis["confidence"],
                "requires_manual_confirmation": analysis["requires_manual_confirmation"],
                "sample_timestamps_ms": analysis["sample_timestamps_ms"],
                "media": asdict(analysis["info"]),
                "archive": _public_archive_review(review),
            }
        controls = VisualConversionControls.model_validate(settings["controls"])
        converted: dict[str, tuple[Path, Path, VisualMediaInfo]] = {}
        normalized = {}
        output_bytes = 0
        for index, (name, path) in enumerate(paths.items()):
            clip_controls = _archive_clip_controls(
                path,
                source_info[name],
                controls,
                primary=name == idle_member,
                cancelled=cancelled,
            )
            video, still = work / f"clip-{index}.webm", work / f"clip-{index}.png"
            media = convert_visual_source(path, video, still, clip_controls, cancelled=cancelled)
            converted[name] = video, still, media
            normalized[name] = {
                "width": media.width,
                "height": media.height,
                "duration_ms": media.duration_ms,
                "key_color": clip_controls.key_color,
            }
            output_bytes += video.stat().st_size + still.stat().st_size
            if output_bytes > _MAX_ARCHIVE_BYTES:
                raise ValueError("dsh_pet_converted_pack_too_large")
        review = proposal.to_review_dict(durations_ms={name: item[2].duration_ms for name, item in converted.items()})
        if settings["operation"] == "preview":
            for item in review["mappings"]:
                item["normalization"] = normalized[item["member_name"]]
            preview = _write_preview(
                idle, root, controls, settings["generation"], cancelled, rendered=converted[idle_member]
            )
            return {**preview, "archive": _public_archive_review(review)}
        behavior = review["companion_behavior"]
        behavior["entries"] = [entry for entry in behavior["entries"] if entry["state"] != "idle"]
        return publish_converted_pack(
            db=db,
            source=source,
            intent=intent,
            authority_uuid=source["id"],
            generation=job_id,
            title=settings["title"],
            baseline=controls.baseline,
            clips={item.native_state: converted[item.member_name][:2] for item in proposal.mappings},
            behavior=behavior,
            mirror_safe={item.native_state for item in proposal.mappings if item.mirror_safe},
            labels={item.native_state: item.label for item in proposal.mappings},
            cancelled=cancelled,
            validate_attempt=lambda: cancelled(fresh=True),
            retain_source=settings["retain_source"],
        )


def _public_archive_review(review: dict[str, Any]) -> dict[str, Any]:
    return {
        "warnings": review["warnings"],
        "entries": [
            {**item, "state": item["native_state"], "source": item["member_name"]} for item in review["mappings"]
        ],
        "clamps": review["clamps"],
        "ignored_fields": review["ignored_fields"],
        "first_size_hint": review["first_size_hint"],
    }


def _archive_clip_controls(
    path: Path,
    source: VisualMediaInfo,
    controls: VisualConversionControls,
    *,
    primary: bool,
    cancelled: Callable[[], bool],
) -> VisualConversionControls:
    """Use the selected crop for idle and keep the other clips' full motion."""
    if not primary:
        controls = controls.model_copy(
            update={
                "crop_x": 0,
                "crop_y": 0,
                "crop_width": 1,
                "crop_height": 1,
                "scale": min(controls.scale, MAX_VISUAL_VIDEO_DIMENSION / max(source.width, source.height)),
            }
        )
    if source.alpha and source.codec == "vp9":
        return controls.model_copy(update={"key_color": None, "spill_suppression": 0})
    if controls.key_color is None:
        proposal = inspect_visual_source(path, cancelled=cancelled)
        if proposal["requires_manual_confirmation"] or proposal["controls"].key_color is None:
            raise ValueError("dsh_pet_clip_requires_key_color")
        return controls.model_copy(update={"key_color": proposal["controls"].key_color})
    return controls
