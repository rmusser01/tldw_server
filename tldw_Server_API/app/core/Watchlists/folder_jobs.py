"""Dispatch durable Smart Folder intents and run one leased scan page at a time."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import UUID

from loguru import logger

from ...api.v1.schemas.smart_folders import ScanPage, ScanRequest
from ..DB_Management.Collections_DB import CollectionsDatabase
from ..DB_Management.smart_folder_jobs import ScanOperations
from ..DB_Management.smart_folders import CandidateChanged, FolderConflict, ScanStore, get_folder
from ..DB_Management.watchlist_reader_schema import folder_reader_ready
from ..DB_Management.watchlist_reader_state import ReaderState
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from ..Jobs.manager import _JOB_NONCRITICAL_EXCEPTIONS, JobManager
from .delivery import DELIVERY_ERRORS
from .folder_access import OwnerCheck
from .folder_scan import MAX_PAGE, FolderScanner, WorkerProgress, scan_definition

if TYPE_CHECKING:
    from .folder_embeddings import FolderEmbeddings

DOMAIN = "smart_folders"
QUEUE = "default"
JOB_TYPE = "scan"
SEMANTIC_JOB = "semantic"
JOB_ERRORS: tuple[type[BaseException], ...] = (*DELIVERY_ERRORS, *_JOB_NONCRITICAL_EXCEPTIONS)
_TERMINAL = {"completed", "cancelled", "failed"}


class LeaseLost(FolderConflict):
    """The SDK or Jobs store no longer owns the current attempt."""


class InvalidFolderJob(FolderConflict):
    """An unrelated Jobs row cannot become valid by reacquiring the same work."""


class ScanCancelled(FolderConflict):
    """The Jobs owner cancelled this operation."""


def _key(row: dict[str, Any]) -> str:
    """Scope version is the owner's increasing boundary for the entire vector of periods.

    Automatic lease retries resume the same continuation. Explicit retries use
    a new server-issued scan ID and must revalidate the old scope and rule.
    """
    return ":".join(
        str(row[k]) for k in ("user_id", "folder_uid", "revision", "scope_version", "inputs", "mode", "scan_uid")
    )


def _job_type(row: dict[str, Any]) -> str:
    """Grant-bearing work cannot be executed by the generic embedding queue."""
    request = json.loads(row["request"])
    return SEMANTIC_JOB if request.get("grant_uid") or request.get("semantic") else JOB_TYPE


def _owns(row: dict[str, Any], job: dict[str, Any]) -> bool:
    """Require the exact outbox record. Never expand user-authored Jobs payloads."""
    return (
        job.get("domain") == DOMAIN
        and job.get("queue") == QUEUE
        and job.get("job_type") == _job_type(row)
        and job.get("owner_user_id") == row["user_id"]
        and job.get("idempotency_key") == _key(row)
        and job.get("payload") == {"scan_uid": row["scan_uid"]}
        and row["job_uid"] in (None, str(job["uuid"]))
    )


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    """Expose only public progress and references. The draft and lease remain private."""
    return {
        k: row[k]
        for k in (
            "scan_uid",
            "job_uid",
            "folder_uid",
            "mode",
            "state",
            "revision",
            "scope_version",
            "processed",
            "total",
            "reason_code",
            "updated_at",
        )
    }


def enqueue_scan(owner: str, request: ScanRequest) -> str:
    """Return the Jobs UUID for an owner-bound server request."""
    return FolderJobs(WatchlistsDatabase.for_user(owner)).enqueue(request)


def dispatch_pending(db: WatchlistsDatabase, *, limit: int = 100) -> int:
    """Deliver committed intents. A broken queue never rolls back ingestion or a save."""
    try:
        if not folder_reader_ready(db):
            return 0
        store = ScanOperations(db)
        if store.dirty():
            with db.transaction() as conn:
                ReaderState(db, conn).lock()
                ScanOperations(db, conn).collect(min(limit, MAX_PAGE))
        pending = store.pending(limit)
        if not pending:
            return 0
        jobs = FolderJobs(db)
        dispatched = 0
        for row in pending:
            try:
                jobs.dispatch(row)
                dispatched += 1
            except JOB_ERRORS as exc:
                logger.warning("Smart Folder operation deferred ({})", type(exc).__name__)
        return dispatched
    except JOB_ERRORS as exc:
        # Driver errors may contain bound parameters or private draft text.
        logger.warning("Pending Smart Folder dispatch deferred ({})", type(exc).__name__)
        return 0


class FolderJobs:
    """Queue, inspect, cancel and safely retry an authenticated owner's requests."""

    def __init__(self, db: WatchlistsDatabase, manager: JobManager | None = None) -> None:
        self.db = db
        self.manager = manager or JobManager(enforce_leases=True)
        self.store = ScanOperations(db)

    def enqueue(self, request: ScanRequest) -> str:
        """Commit the intent before contacting Jobs. Duplicates use the original Jobs UUID."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            if request.draft and request.draft.uid and request.revision is None:
                folder = get_folder(self.db, request.draft.uid, connection=conn)
                request = request.model_copy(
                    update={"revision": folder.rule_revision, "scope_version": folder.scope_version}
                )
            definition = scan_definition(self.db, request, connection=conn)
            request = request.model_copy(update={"semantic": definition.needs_vectors})
            row = ScanOperations(self.db, conn).save(request)
        return row["job_uid"] or self.dispatch(row)

    def dispatch(self, row: dict[str, Any]) -> str:
        """A crash between create and acknowledgement repeats the identical idempotency key."""
        if row["user_id"] != self.db.user_id or row["state"] != "dispatching":
            raise FolderConflict("invalid_folder_dispatch")
        job = self.manager.create_job(
            domain=DOMAIN,
            queue=QUEUE,
            job_type=_job_type(row),
            owner_user_id=self.db.user_id,
            request_id=row["scan_uid"],
            idempotency_key=_key(row),
            payload={"scan_uid": row["scan_uid"]},
        )
        job_uid = str(job["uuid"])
        # SQLite create_job may return a serialized (or encrypted) payload.
        stored = self.manager.get_job_by_uuid(job_uid)
        if not stored or not _owns(row, stored):
            raise FolderConflict("invalid_folder_job")
        self.store.dispatched(UUID(row["scan_uid"]), job_uid)
        return job_uid

    def operation(self, scan_uid: UUID) -> dict[str, Any]:
        """Also reflect cancellations made directly through Jobs, before a worker starts."""
        row = self.store.get(scan_uid)
        if row["state"] not in _TERMINAL and row["job_uid"]:
            job = self.manager.get_job_by_uuid(row["job_uid"])
            if job and _owns(row, job):
                if job["status"] == "cancelled" or job.get("cancel_requested_at"):
                    self.store.stop(scan_uid, "cancelled", "cancelled", row["generation"])
                elif job["status"] in {"failed", "quarantined"}:
                    self.store.stop(scan_uid, "failed", "scan_failed", row["generation"])
                row = self.store.get(scan_uid)
        return _summary(row)

    def latest(self, folder_uid: UUID) -> dict[str, Any] | None:
        """Return progress even when the Jobs backend has not acknowledged dispatch."""
        row = self.store.latest(folder_uid)
        if row and row["state"] in _TERMINAL:
            return _summary(row)
        return self.operation(UUID(row["scan_uid"])) if row else None

    def cancel(self, scan_uid: UUID) -> dict[str, Any]:
        """Fence publication in the owner transaction before asking Jobs to stop."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            store = ScanOperations(self.db, conn)
            row = store.get(scan_uid)
            if row["state"] in _TERMINAL:
                return _summary(row)
            store.stop(scan_uid, "cancelled", "cancelled", row["generation"])
        self.cancel_job(row)
        return self.operation(scan_uid)

    def cancel_job(self, row: dict[str, Any]) -> None:
        """Cancel the matching external job after its local operation has been fenced or removed."""
        if row["user_id"] != self.db.user_id:
            raise KeyError("operation_not_found")
        if row["job_uid"]:
            job = self.manager.get_job_by_uuid(row["job_uid"])
            if job and _owns(row, job):
                self.manager.cancel_job(
                    job["id"],
                    reason="requested",
                    expected_uuid=str(job["uuid"]),
                    expected_domain=DOMAIN,
                    expected_job_type=job["job_type"],
                )

    def cancel_folder(self, folder_uid: UUID) -> None:
        """Revoke outstanding folder work without touching source entries."""
        for uid in self.store.open_scans(folder_uid):
            self.cancel(uid)

    def retry(self, scan_uid: UUID) -> dict[str, Any]:
        """Retry a stopped scan as a fresh operation, preserving the original authorization boundary."""
        if self.operation(scan_uid)["state"] not in {"cancelled", "failed"}:
            raise FolderConflict("scan_not_retryable")
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            row = ScanOperations(self.db, conn).retry(scan_uid)
        if row["state"] == "dispatching":
            self.dispatch(row)
        return self.operation(UUID(row["scan_uid"]))

    def job_record(self, job: dict[str, Any], *, conn: Any = None) -> dict[str, Any]:
        """Validate the entire envelope, including before replaying an earlier acknowledgement."""
        try:
            uid = UUID(job["payload"]["scan_uid"])
            row = ScanOperations(self.db, conn).get(uid)
            if _owns(row, job) and job.get("lease_id") and job.get("worker_id"):
                return row
        except (AttributeError, KeyError, TypeError, ValueError):
            raise InvalidFolderJob("invalid_folder_job") from None
        raise InvalidFolderJob("invalid_folder_job")

    def claim(self, job: dict[str, Any], *, lost: threading.Event | None = None) -> ScanClaim:
        """Bind a fresh generation to the active lease before reading the private scan."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            store = ScanOperations(self.db, conn)
            row = self.job_record(job, conn=conn)
            request = ScanRequest.model_validate_json(row["request"])
            generation = store.claim(request.scan_uid, str(job["uuid"]), job["lease_id"])
            claim = ScanClaim(self, job, request, generation, lost or threading.Event())
            claim.check(conn)
        return claim


class ScanClaim:
    """A single worker attempt. Never use the original lease deadline as a renewal signal."""

    def __init__(
        self, jobs: FolderJobs, job: dict[str, Any], request: ScanRequest, generation: int, lost: threading.Event
    ) -> None:
        self.jobs = jobs
        self.job = job
        self.request = request
        self.generation = generation
        self.lost = lost
        self.page: ScanPage | WorkerProgress | None = None
        self.active_owner: OwnerCheck | None = None
        self.retry_interrupted_page = False

    def check(self, conn: Any) -> None:
        """Fence every page, outbound attempt and effect under the owner's transaction lock."""
        self._verify(conn, checkpoint=False)

    def embeddings(self) -> FolderEmbeddings:
        """Never let a retry or background evaluation choose its own permission."""
        from .folder_embeddings import FolderEmbeddings

        return FolderEmbeddings(self.jobs.db, self.request, self)

    def _verify(self, conn: Any, *, checkpoint: bool) -> None:
        """The scanner's final fence also checks a terminal receipt written in this transaction."""
        ScanOperations(self.jobs.db, conn).verify(self.request)
        self._require_lease(conn, checkpoint=checkpoint)

    def _require_lease(self, conn: Any, *, checkpoint: bool) -> None:
        """Check the live Jobs row last, after all possibly blocking content reads."""
        if self.lost.is_set():
            raise LeaseLost("folder_lease_lost")
        store = ScanOperations(self.jobs.db, conn)
        row = store.get(self.request.scan_uid)
        live = self.jobs.manager.get_job(self.job["id"])
        if (
            not live
            or not _owns(row, live)
            or row["generation"] != self.generation
            or str(live.get("uuid")) != str(self.job["uuid"])
            or not row["lease_id"]
            or row["lease_id"] != self.job.get("lease_id")
        ):
            raise LeaseLost("folder_lease_lost")
        # Jobs clears the worker and lease when it terminally cancels a row.
        # Recognize that exact incarnation before checking the live lease.
        if row["state"] == "cancelled" or live.get("cancel_requested_at") or live["status"] == "cancelled":
            raise ScanCancelled("cancelled")
        if not checkpoint and row["state"] != "running":
            raise LeaseLost("folder_claim_closed")
        if (
            live["status"] != "processing"
            or not live.get("leased_until")
            or live.get("lease_id") != self.job.get("lease_id")
            or live.get("worker_id") != self.job.get("worker_id")
        ):
            raise LeaseLost("folder_lease_lost")
        until = datetime.fromisoformat(str(live["leased_until"]))
        if until.tzinfo is None:
            until = until.replace(tzinfo=timezone.utc)
        if until <= datetime.now(timezone.utc) or self.lost.is_set():
            raise LeaseLost("folder_lease_lost")

    def fail(self, reason: str) -> None:
        """Only the current lease may record a terminal failure, even for a stale rule."""
        with self.jobs.db.transaction() as conn:
            ReaderState(self.jobs.db, conn).lock()
            self._require_lease(conn, checkpoint=True)
            ScanOperations(self.jobs.db, conn).stop(self.request.scan_uid, "failed", reason, self.generation)
            self._require_lease(conn, checkpoint=True)

    def _checkpoint(self, conn: Any, page: ScanPage | WorkerProgress) -> None:
        """Advance operation and scan within the same publication transaction."""
        if self.request.grant_uid:
            # Single-use previews close at this checkpoint. Any earlier
            # provider evidence must also remain authorized through commit.
            verify_grant = self.request.mode in {"sample", "preview"}
            if not verify_grant:
                scan = ScanStore(self.jobs.db, conn, page.scan_uid).load()
                if scan is None:
                    raise FolderConflict("missing_scan_checkpoint")
                verify_grant = bool(scan["model_key"])
            if verify_grant:
                self.embeddings().verify(conn)
            else:
                self.embeddings().check_access(conn)
        ScanOperations(self.jobs.db, conn).checkpoint(page, self.generation)
        self.page = page

    def _scanner(self, collections: CollectionsDatabase | None) -> FolderScanner:
        """Use the same fences for page, resume and activation."""

        def fence(conn: Any) -> None:
            """Membership checks consent with its inputs. Preview checkpoints close their own grants."""
            if self.request.grant_uid and self.page is None:
                if self.request.mode in {"sample", "preview"}:
                    self.embeddings().verify(conn)
                else:
                    self.embeddings().check_access(conn)
            else:
                self._verify(conn, checkpoint=self.page is not None)

        return FolderScanner(
            self.jobs.db,
            collections,
            fence=fence,
            on_progress=self._checkpoint,
            embeddings=self.embeddings(),
            retry_interrupted_page=self.retry_interrupted_page,
        )

    def publish(self, collections: CollectionsDatabase | None = None, *, raise_conflicts: bool = False) -> bool:
        """Reject stale publication even if the rule revision has not changed."""
        from .filing import FilingService

        self.page = None
        filing = FilingService(self.jobs.db, collections) if collections else None
        batch = None

        def effects(conn: Any, other: Any) -> None:
            """Apply automatic effects only under this worker's still-live publication claim."""
            nonlocal batch
            if filing and self.page and self.page.state == "published":
                self._verify(conn, checkpoint=True)
                if self.request.folder_uid is None:
                    raise FolderConflict("stale_folder_scan")
                batch = filing.publish(conn, other, self.request.folder_uid, self.request.scan_uid)

        try:
            published = self._scanner(collections).publish(self.request.scan_uid, on_published=effects)
        except (LeaseLost, ScanCancelled, CandidateChanged):
            raise
        except FolderConflict:
            self.page = None
            # Direct publication reports a rejected attempt as False. The
            # worker needs the original conflict for its safe reason mapping.
            if raise_conflicts:
                raise
            return False
        if batch and filing and not filing.sync._shared():
            filing.sync._attempt(batch, False)
        return published

    def batch(
        self, collections: CollectionsDatabase | None = None, *, limit: int = MAX_PAGE, progress_only: bool = False
    ) -> ScanPage | WorkerProgress:
        """Resume from the last committed page or a bounded catch-up after a restart."""
        self.page = None
        scan = ScanStore(self.jobs.db, None, self.request.scan_uid).checkpoint()
        if scan["state"] in {"ready", "catching_up"}:
            self.publish(collections, raise_conflicts=True)
        else:
            self._scanner(collections).advance(
                self.request, scan["cursor"], limit, processed=scan["processed"] if progress_only else None
            )
        if not self.page:
            raise FolderConflict("stale_folder_scan")
        return self.page

    def report(self, page: ScanPage | WorkerProgress) -> None:
        """Report only non-sensitive counters, fenced against takeover in the Jobs database."""
        done = page.state == "published" or (page.state == "ready" and self.request.mode in {"preview", "sample"})
        percent = 100 if done else min(99, 100 * page.processed / max(page.total, 1))
        if self.lost.is_set() or not self.jobs.manager.update_job_progress(
            self.job["id"],
            lease_id=self.job["lease_id"],
            progress_percent=percent,
            progress_message=f"{page.state} {page.processed}/{page.total}",
        ):
            raise LeaseLost("folder_lease_lost")
