"""Recover verified GGUF publication across the local filesystem, asset inventory, and Jobs."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import unicodedata
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError

RECEIPT = "acquisition_publication"


class Publication(BaseModel):
    """A prepared inode and its immutable job identity, persisted before publication."""

    version: Literal[1] = 1
    job_uuid: str
    destination: str
    source_hash: str
    stage: str = Field(pattern=r"^[a-f0-9]{32}$")
    device: int
    inode: int
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    previous: tuple[int, int, int, int, int] | None
    proof: Literal["link", "attribute", "unavailable"] = "link"
    published: bool = False
    registered: bool = False
    asset_id: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def partial(self) -> Path:
        return service.partial_download_path(Path(self.destination), self.stage)

    @property
    def witness(self) -> Path:
        # A hard link pins the exact inode across a crash, even when an unrelated
        # writer installs identical bytes or an inode number would otherwise be reused.
        return self.partial.with_suffix(".published")

    def owns(self, path: Path) -> bool:
        entry = _regular_identity(path)
        return entry is not None and entry[:2] == (self.device, self.inode)


def _regular_identity(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode):
        raise ServerError("The acquisition path no longer identifies a regular file.")
    return entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns


def attempt_token(job: dict[str, Any]) -> str:
    """Keep staging files independent across Jobs databases, reused IDs, and leases."""
    return hashlib.sha256(f"{job['uuid']}\0{job.get('lease_id') or ''}".encode()).hexdigest()[:32]


def _source_hash(job: dict[str, Any]) -> str:
    # Bind to the persisted request identically on initial validation and offline replay.
    return hashlib.sha256(str(job["payload"].get("source_url") or "").encode()).hexdigest()


def read_receipt(job: dict[str, Any], validated: service.LlamaCppValidatedDownload) -> Publication | None:
    payload = job["payload"]
    if RECEIPT not in payload:
        return None
    try:
        record = Publication.model_validate(payload[RECEIPT])
    except ValidationError as exc:
        raise ServerError("The acquisition publication checkpoint is invalid.") from exc
    if (
        record.job_uuid != job.get("uuid")
        or record.destination != str(validated.destination_path)
        or record.source_hash != _source_hash(job)
        or (validated.expected_sha256 is not None and record.sha256 != validated.expected_sha256)
        or (validated.expected_size_bytes is not None and record.size != validated.expected_size_bytes)
    ):
        raise ServerError("The publication checkpoint does not belong to this acquisition.")
    return record


def _save(jobs: JobManager, job: dict[str, Any], record: Publication) -> None:
    old = job["payload"]
    new = {**old, RECEIPT: record.model_dump(mode="json")}
    if not jobs.replace_job_payload(
        int(job["id"]),
        payload=new,
        expected_payload=old,
        expected_uuid=record.job_uuid,
        expected_domain=job.get("domain"),
        expected_worker_id=job.get("worker_id"),
        expected_lease_id=job.get("lease_id"),
    ):
        current = jobs.get_job(int(job["id"])) or {}
        if current.get("uuid") == record.job_uuid and (
            current.get("status") == "cancelled" or current.get("cancel_requested_at")
        ):
            raise service.LlamaCppDownloadCancelled()
        raise RuntimeError("The acquisition no longer owns its Jobs payload.")
    job["payload"] = new


def _clear_own(path: Path, record: Publication) -> None:
    if record.owns(path):
        path.unlink(missing_ok=True)


def _lock(final: Path) -> FileLock:
    name = hashlib.sha256(unicodedata.normalize("NFC", final.name).casefold().encode()).hexdigest()[:32]
    return FileLock(final.with_name(f".llamacpp-publication-{name}.lock"), timeout=10)


_OWNER_ATTRIBUTE = "user.tldw.acquisition"


def _marked(path: Path, record: Publication) -> bool:
    try:
        get_attribute = getattr(os, "getxattr", None)
        return get_attribute is not None and record.owns(path) and bool(get_attribute(path, _OWNER_ATTRIBUTE) == record.stage.encode())
    except (AttributeError, OSError):
        return False


def _install_proof(record: Publication) -> Publication:
    if record.proof != "link" or record.owns(record.witness):
        return record
    if _regular_identity(record.witness) is not None or not record.owns(record.partial):
        raise ServerError("Verified acquisition staging is missing or has changed.")
    if service.link_if_supported(record.partial, record.witness):
        return record
    # Some removable or network volumes cannot hard-link files. A marker on
    # the staged inode travels with a native rename and also proves ownership.
    proof = "attribute"
    try:
        set_attribute = getattr(os, "setxattr", None)
        if set_attribute is None:
            proof = "unavailable"
        else:
            set_attribute(record.partial, _OWNER_ATTRIBUTE, record.stage.encode())
    except AttributeError:
        proof = "unavailable"
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EACCES, errno.EPERM, errno.EINVAL}:
            raise
        proof = "unavailable"
    return record.model_copy(update={"proof": proof})


def _owns_final(record: Publication, path: Path) -> bool:
    if record.proof == "link":
        return record.owns(path) and record.owns(record.witness)
    return record.proof == "attribute" and _marked(path, record)


def _verified_input(record: Publication, final: Path) -> Path:
    if record.proof == "link" and record.owns(record.witness):
        return record.witness
    if record.owns(record.partial):
        return record.partial
    if record.proof == "attribute" and _marked(final, record):
        return final
    if record.proof == "unavailable":
        raise service.PublicationUnsupported(
            "This filesystem cannot verify ownership of the existing publication after interruption.",
            "publication_ownership_unavailable",
        )
    raise ServerError("The published model is missing or its ownership has changed.")


def _require_attempt(jobs: JobManager, job: dict[str, Any], cancelled: service.CancelCheck) -> None:
    if cancelled():
        raise service.LlamaCppDownloadCancelled()
    if not jobs.owns_live_lease(int(job["id"]), str(job.get("lease_id") or "")):
        raise RuntimeError("The acquisition no longer owns its Jobs lease.")


def finish_publication(
    jobs: JobManager,
    job: dict[str, Any],
    validated: service.LlamaCppValidatedDownload,
    record: Publication | None,
    partial: Path | None,
    cancelled: service.CancelCheck,
) -> Publication:
    """Finish one verified publication or its retry without opening a network stream."""
    final = validated.destination_path
    _require_attempt(jobs, job, cancelled)
    source = _verified_input(record, final) if record is not None else partial
    if source is None:
        raise ValueError("Missing staged acquisition.")
    identity = _regular_identity(source)
    size = validated.expected_size_bytes if record is None else record.size
    expected_digest = validated.expected_sha256 if record is None else record.sha256
    service.validate_completed_download(source, expected_size_bytes=size)
    digest = service.download_sha256(source)
    if expected_digest is not None and digest != expected_digest:
        raise ServerError("Downloaded file checksum did not match expected sha256.")

    # Downloads and hashing of multi-GB files run outside the destination lock.
    # Recheck the exact file and the live lease before a filesystem or registry write.
    with _lock(final):
        _require_attempt(jobs, job, cancelled)
        if identity is None or _regular_identity(source) != identity:
            raise RuntimeError("The verified acquisition file changed during validation.")
        if record is None:
            previous = _regular_identity(final)
            if previous is not None and not validated.overwrite:
                raise ServerError("Destination file already exists; set overwrite=true to replace it.")
            record = Publication(
                job_uuid=job["uuid"],
                destination=str(final),
                source_hash=_source_hash(job),
                stage=attempt_token(job),
                device=identity[0],
                inode=identity[1],
                size=identity[2],
                sha256=digest,
                previous=previous,
            )
            _save(jobs, job, record)
        with_proof = _install_proof(record)
        if with_proof is not record:
            record = with_proof
            _save(jobs, job, record)
        if not _owns_final(record, final):
            if record.published:
                raise ServerError("The published model is missing or belongs to another file.")
            current = _regular_identity(final)
            if current != record.previous or (current is not None and not validated.overwrite):
                raise ServerError("The acquisition destination changed before publication.")
            if not record.owns(record.partial):
                if record.proof != "link" or not record.owns(record.witness):
                    raise ServerError("Verified acquisition staging is missing or has changed.")
                os.link(record.witness, record.partial)
            service.promote_partial_download(record.partial, final, overwrite=validated.overwrite)
        _clear_own(record.partial, record)
        if not record.published:
            record = record.model_copy(update={"published": True})
            _save(jobs, job, record)
        _require_attempt(jobs, job, cancelled)
        if record.proof != "unavailable" and not _owns_final(record, final):
            raise ServerError("The verified publication changed before registration.")
        if validated.register_asset and not record.registered:
            try:
                asset = service.register_completed_download(final)
            except ServerError as exc:
                # The inventory registers canonical paths idempotently across retries.
                raise RuntimeError("Failed to register the published llama.cpp asset.") from exc
            values = asset if isinstance(asset, dict) else {"asset_id": asset.asset_id, "warnings": asset.warnings}
            record = record.model_copy(
                update={
                    "registered": True,
                    "asset_id": values.get("asset_id"),
                    "warnings": values.get("warnings") or [],
                }
            )
            _save(jobs, job, record)
        return record


def release_terminal_witness(jobs: JobManager, job: dict[str, Any], result: dict[str, Any] | None = None) -> None:
    """Retire only this job's proof after an exact, durable Jobs terminal outcome."""
    row = jobs.get_job(int(job["id"]))
    if not row or row.get("uuid") != job.get("uuid"):
        return
    if row.get("status") == "completed":
        if result is None or result.get("status") != "ready" or row.get("result") != result:
            return
    elif row.get("status") not in {"cancelled", "failed", "quarantined"}:
        return
    if RECEIPT not in (row.get("payload") or {}):
        return
    try:
        validated = service.validate_download_payload(row["payload"], check_remote=False)
        record = read_receipt(row, validated)
        if record is not None:
            with _lock(validated.destination_path):
                _clear_own(record.partial, record)
                if record.proof == "link":
                    _clear_own(record.witness, record)
                # The marker is small and leaves with its published inode.
    except (OSError, ServerError, LockAcquisitionError) as exc:
        # Cleanup is best effort after a committed terminal state. Changed
        # roots or unrelated entries must preserve the model and its Jobs outcome.
        logger.warning("Could not retire llama.cpp publication proof for job {} ({})", job["id"], type(exc).__name__)
