"""Owner-scoped definitions, health, reader pages and verified folder targets."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import groupby
from typing import Any
from uuid import UUID, uuid4

from loguru import logger

from ...api.v1.schemas.smart_folders import (
    ArticleGroup,
    ArticleSummary,
    ExceptionChange,
    ExceptionPage,
    FilingAttribution,
    Folder,
    FolderCapabilities,
    FolderDraft,
    FolderHealth,
    FolderList,
    FolderOperation,
    FolderPage,
    FolderPreview,
    FolderSelectors,
    FolderSummary,
    PauseMode,
    ScanRequest,
    Scope,
)
from ...api.v1.schemas.watchlists_schemas import AffectedFeed, FolderSelectionRequest, ScrapedItem
from ..DB_Management.Collections_DB import CollectionsDatabase
from ..DB_Management.folder_filing import FilingStore
from ..DB_Management.folder_grants import GrantStore
from ..DB_Management.smart_folder_jobs import ScanOperations
from ..DB_Management.smart_folders import (
    ExceptionStore,
    FolderConflict,
    FolderReader,
    get_folder,
    resolve_scope,
    store_folder,
)
from ..DB_Management.watchlist_reader_schema import folder_reader_ready, next_reader_sequence
from ..DB_Management.watchlist_reader_state import ReaderState
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from .folder_access import OwnerCheck, rollout_enabled
from .folder_embeddings import FolderEmbeddings, FolderPermissions
from .folder_groups import project_cluster, project_group
from .folder_jobs import JOB_ERRORS, FolderJobs
from .folder_scan import FolderScanner, _in_window


def _summary(row: dict[str, Any]) -> FolderSummary:
    """Keep last published results visible during replacement, with truthful progress."""
    folder = Folder.model_validate_json(row["definition"])
    current = row["active_revision"] == folder.rule_revision and row["rebuilt_at"] is not None
    state = row["state"] or "pending"
    incomplete = folder.grouping == "similar" and bool(row["grouping_incomplete"])
    reason = row["reason_code"]
    if state == "completed" and (not current or row["corrections_pending"]):
        state = "pending"
    elif incomplete and state == "completed":
        # Grouping can be partial while a source restoration still has more
        # batches. Report it as the stopping reason only once work has ended.
        state = "pending"
        reason = "grouping_incomplete"
    if row["processing_paused"]:
        state = "paused"
    health = FolderHealth(
        state=state,
        complete=current and state == "completed",
        processed=row["processed"] or 0,
        total=row["total"] or 0,
        last_success_at=row["last_success_at"],
        reason_code=reason,
        retryable=state in {"cancelled", "failed"},
    )
    fields = folder.model_dump()
    fields.update(active_revision=row["active_revision"], scope_version=row["scope_version"])
    return FolderSummary(
        **fields,
        health=health,
        unread=row["unread"],
        unread_articles=row["unread_articles"],
        grouping_incomplete=incomplete,
        manual_exact_groups=row["manual_exact_groups"] if folder.grouping == "similar" else 0,
        operation_uid=row["scan_uid"],
        grant_uid=row["grant_uid"],
        grant=json.loads(row["grant_json"]) if row["grant_json"] else None,
        pause="processing" if row["processing_paused"] else "filing" if row["filing_paused"] else "none",
        pending_historical_confirmation=folder.file_on_match and bool(row["pending_history"]),
    )


def _attribute(store: FilingStore, entries: dict[str, ArticleSummary | ScrapedItem]) -> None:
    """Attach all contributions to the observed source version, including overlapping folders."""
    for row in store.attributions(list(entries)):
        item = entries[row["target_uid"]]
        if item.read_version == row["applied_version"]:
            item.automatic_filings.append(FilingAttribution(folder_name=json.loads(row["definition"])["name"], **row))


def _article(row: dict[str, Any]) -> ArticleSummary:
    """Join the current flags with evidence from the published scan."""
    article: ArticleSummary = ArticleSummary.model_validate({**row, "reasons": json.loads(row["reasons"])})
    return article


def _version(folder: Folder, row: dict[str, Any]) -> str:
    """Publish increments on additions, count catches removals, and decisions advance monotonically."""
    parts = (
        folder.uid,
        folder.revision,
        folder.scope_version,
        row["group_uid"],
        row["publication"],
        row["newest"],
        row["copies"],
        row["last_read"],
        row["reviews"],
        row["inputs"],
    )
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def _groups(
    store: FolderReader,
    filing: FilingStore,
    folder: Folder,
    heads: list[dict[str, Any]],
    *,
    offset: int = 0,
    limit: int = 5,
) -> list[ArticleGroup]:
    """Bound copy details independently of page size and keep continuation tokens server-owned."""
    rows = store.copies(folder.uid, [r["group_uid"] for r in heads], offset=offset, limit=limit)
    details: dict[str, list[ArticleSummary]] = defaultdict(list)
    filed = {}
    for row in rows:
        item = _article(row)
        details[row["group_uid"]].append(item)
        if row["read_origin"] == "filing":
            filed[row["uid"]] = item
    _attribute(filing, filed)
    groups = []
    for head in heads:
        key = head["group_uid"]
        version = _version(folder, head)
        articles = details[key]
        copies = articles[1:] if offset else articles
        if len(copies) != min(head["copies"] - offset, limit):
            raise FolderConflict("stale_folder_group")
        end = offset + len(copies)
        cursor = None
        if end < head["copies"]:
            cursor = str(store.remember(folder.uid, {"group": key, "version": version, "offset": end}))
        groups.append(
            project_group(
                UUID(key),
                articles[0],
                copies,
                unread=bool(head["unread"]),
                version=version,
                count=head["copies"],
                cursor=cursor,
            )
        )
    return groups


def _checked_group(store: FolderReader, folder: Folder, uid: UUID, version: str) -> dict[str, Any]:
    """Validate membership and decisions across every copy, even unseen continuation pages."""
    heads = store.heads(folder.uid, group_uid=uid, limit=1)
    if not heads:
        raise KeyError("group_not_found")
    if _version(folder, heads[0]) != version:
        raise FolderConflict("stale_folder_group")
    return heads[0]


def _boundary(folder: Folder, row: dict[str, Any]) -> list[int | None]:
    """A new publication, visibility change or read decision invalidates the cursor."""
    return [folder.revision, folder.scope_version, row["publication"], row["entries"], row["last_read"], row["unread"]]


def _check_page(
    store: FolderReader, folder: Folder, prior: dict[str, Any], boundary: list[int | None]
) -> list[dict[str, Any]]:
    """Both continuation and action must still describe exactly the observed page."""
    if prior.get("boundary") != boundary:
        raise FolderConflict("stale_folder_page")
    rows = store.heads(
        folder.uid,
        before=prior["before"],
        unread_only=prior["unread_only"],
        similar=folder.grouping == "similar" or folder.active_revision != folder.rule_revision,
        limit=prior.get("count", len(prior["versions"])),
    )
    if [_version(folder, r) for r in rows] != prior["versions"]:
        raise FolderConflict("stale_folder_page")
    return rows


class FolderService:
    """Serialize authored definitions and effective revisions for one owner."""

    def __init__(self, db: WatchlistsDatabase, collections: CollectionsDatabase | None = None) -> None:
        self.db = db
        self.collections = collections

    def capabilities(self) -> FolderCapabilities:
        """Only explicitly configured test users past cutover may enter this stage."""
        ready = folder_reader_ready(self.db)
        enabled = ready and rollout_enabled(self.db.user_id)
        return FolderCapabilities(
            reader_ready=ready, enabled=enabled, filing=enabled, independent=enabled, semantic=enabled
        )

    def annotate_items(self, items: list[ScrapedItem]) -> None:
        """Decorate a source page only for readers with access to private filing history."""
        filed = {str(item.uid): item for item in items if item.uid and item.read_origin == "filing"}
        if filed and self.capabilities().filing:
            with self.db.transaction() as conn:
                _attribute(FilingStore(self.db, conn), filed)

    def selectors(self) -> FolderSelectors:
        """Offer the editor only this owner's current identities."""
        with self.db.transaction() as conn:
            selectors: FolderSelectors = FolderSelectors.model_validate(FolderReader(self.db, conn).selectors())
            return selectors

    def list(self) -> FolderList:
        """Return all badges without running a scan or fetching Jobs payloads."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            return FolderList(folders=[_summary(row) for row in FolderReader(self.db, conn).summaries()])

    def summary(self, uid: UUID) -> FolderSummary:
        """Read a single definition with its most recent operation."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            return _summary(FolderReader(self.db, conn).summary(uid))

    def resolve_scope(self, scope: Scope) -> set[UUID]:
        """Resolve a selection independently of which monitor collected each source."""
        return resolve_scope(self.db, scope)

    def get(self, uid: UUID) -> Folder:
        """Read the latest definition and the last published evaluation revision."""
        return get_folder(self.db, uid)

    def save(self, draft: FolderDraft, expected_revision: int | None, *, grant_uid: UUID | None = None) -> Folder:
        """Save an optimistic edit or issue a new folder identity and history cutoff."""
        if (draft.uid is None) != (expected_revision is None):
            raise ValueError("folder_edit_requires_uid_and_revision")
        with self.db.transaction() as conn:
            seq = next_reader_sequence(self.db, conn)
            if not folder_reader_ready(self.db, connection=conn):
                raise FolderConflict("reader_not_ready")
            prior = get_folder(self.db, draft.uid, connection=conn) if draft.uid else None
            if prior and prior.revision != expected_revision:
                raise FolderConflict("folder_revision_conflict")
            scope_changed = prior is None or prior.scope != draft.scope
            revision = prior.revision + 1 if prior else 1
            # A rename does not revoke previously eligible work. Other changes
            # fence it immediately, even while the last results are still visible.
            effective_fields = set(FolderDraft.model_fields) - {"name", "uid"}
            unchanged = prior is not None and all(getattr(prior, k) == getattr(draft, k) for k in effective_fields)
            grants = FolderPermissions(self.db).require(conn, grant_uid) if grant_uid else None
            if prior and unchanged and grants and grant_uid and draft.rule.topics:
                unchanged = grants.same_scoring(prior, grant_uid)
            folder = Folder(
                **draft.model_dump(include=set(FolderDraft.model_fields) - {"uid"}),
                uid=draft.uid or uuid4(),
                owner=self.db.user_id,
                revision=revision,
                rule_revision=prior.rule_revision if prior and unchanged else revision,
                active_revision=prior.active_revision if prior else None,
                cutoff_seq=prior.cutoff_seq if prior else seq,
                filing_from_seq=prior.filing_from_seq
                if prior and unchanged
                else (seq if draft.file_on_match else None),
                scope_version=prior.scope_version if prior and not scope_changed else seq,
            )
            if prior is None or folder.rule != prior.rule:
                sources = folder.rule.source_uids()
                if sources and resolve_scope(self.db, Scope(source_uids=sources), connection=conn) != sources:
                    raise KeyError("folder_selector_not_found")
            store_folder(self.db, conn, folder, seq, scope_changed=scope_changed)
            if grants and grant_uid:
                grants.bind(grant_uid, draft, folder, prior)
            if prior and prior.independent != folder.independent:
                ReaderState(self.db, conn).tracking_change(folder.uid, folder.independent, seq)
            if not unchanged or grant_uid:
                ScanOperations(self.db, conn).rebuild(folder.uid)
            return folder

    def exceptions(self, uid: UUID, *, limit: int = 50, offset: int = 0, cursor: str | None = None) -> ExceptionPage:
        """Return removable targets even when a narrowed scope temporarily hides their labels."""
        if not 1 <= limit <= 100 or offset < 0 or (cursor is not None and offset):
            raise ValueError("invalid_exception_page")
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            folder = get_folder(self.db, uid, connection=conn)
            # The cursor is only a position within this authenticated folder. The
            # previous target need not exist after retention deletes a page.
            boundary = f"{uid}:{folder.revision}:{folder.scope_version}"
            after = ""
            if cursor is not None:
                prefix, _, target = cursor.rpartition(":")
                try:
                    after = str(UUID(target))
                except ValueError:
                    raise ValueError("invalid_exception_page") from None
                if prefix != boundary:
                    raise FolderConflict("stale_exception_page")
            rows = ExceptionStore(self.db, conn, uid).page(limit + 1, offset, after)
            for row in rows:
                if row["arrival_seq"] is not None and not _in_window(row, folder, folder.cutoff_seq):
                    row["title"] = None
                    row["dormant_reason"] = "outside_history"
            return ExceptionPage(
                revision=folder.revision,
                scope_version=folder.scope_version,
                items=rows[:limit],
                next_offset=offset + limit if cursor is None and len(rows) > limit else None,
                next_cursor=f"{boundary}:{rows[limit - 1]['target_uid']}" if len(rows) > limit else None,
            )

    def set_exception(self, uid: UUID, target_uid: UUID, kind: str | None, expected_revision: int) -> Folder:
        """Change one retained occurrence or source without replacing the saved rule or its consent."""
        change = ExceptionChange(kind=kind)
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            folder = get_folder(self.db, uid, connection=conn)
            if folder.revision != expected_revision:
                raise FolderConflict("folder_revision_conflict")
            store = ExceptionStore(self.db, conn, uid)
            prior = store.current(target_uid)
            kind = change.kind or (prior["kind"] if prior else None)
            if kind is None:
                raise KeyError("exception_not_found")
            source = kind == "exclude_source"
            row = store.target(target_uid, source=source)
            eligible = row and (source or _in_window(row, folder, folder.cutoff_seq))
            target = row or prior
            if target is None or (change.kind and not eligible):
                raise KeyError("exception_target_not_found")
            if prior and prior["kind"] == change.kind:
                return folder
            seq = next_reader_sequence(self.db, conn)
            updated: Folder = folder.model_copy(update={"revision": folder.revision + 1})
            store_folder(self.db, conn, updated, seq, scope_changed=False)
            # An outstanding full replacement already catches up under its own
            # revision. A targeted correction must never activate it early.
            recheck = (
                bool(eligible)
                and change.kind in (None, "include_entry")
                and folder.active_revision == folder.rule_revision
                and not FilingStore(self.db, conn).boundary(uid)["processing_paused"]
            )
            store.change(target_uid, target, change.kind, seq, recheck=recheck)
            if source:
                # Reconcile split URL groups now, while the source mutation
                # still owns the lock. Opening a folder must stay bounded.
                FolderReader(self.db, conn).refresh(uid)
            return updated

    def delete(self, uid: UUID, expected_revision: int, expected_latest_batch_uid: UUID | None = None) -> None:
        """Atomically fence publication before asking Jobs to stop external work."""
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn)
            if get_folder(self.db, uid, connection=conn).revision != expected_revision:
                raise FolderConflict("folder_revision_conflict")
            filing = FilingStore(self.db, conn)
            filing.check_deletion(uid, expected_latest_batch_uid)
            operations = ScanOperations(self.db, conn)
            jobs = [operations.get(scan) for scan in operations.open_scans(uid)]
            filing.keep_decisions(uid)
            FolderReader(self.db, conn).delete(uid, expected_revision)
        if jobs:
            try:
                queue = FolderJobs(self.db)
                for job in jobs:
                    try:
                        queue.cancel_job(job)
                    except JOB_ERRORS as exc:
                        logger.warning("Deleted folder job cancellation deferred ({})", type(exc).__name__)
            except JOB_ERRORS as exc:
                # The checkpoint no longer exists. Even a worker holding a lease cannot commit.
                logger.warning("Deleted folder job cancellation unavailable ({})", type(exc).__name__)

    def pause(self, uid: UUID, mode: PauseMode, expected_revision: int) -> FolderSummary:
        """Advance the optimistic revision and both fences under the same owner lock."""
        with self.db.transaction() as conn:
            store = FilingStore(self.db, conn)
            store.lock()
            folder = get_folder(self.db, uid, connection=conn)
            if folder.revision != expected_revision:
                raise FolderConflict("folder_revision_conflict")
            updated = folder.model_copy(update={"revision": expected_revision + 1})
            store_folder(self.db, conn, updated, next_reader_sequence(self.db, conn), scope_changed=False)
            ScanOperations(self.db, conn).pause_processing(uid, mode == "processing")
            store.pause(uid, mode != "none", next_reader_sequence(self.db, conn))
            return _summary(FolderReader(self.db, conn).summary(uid))

    def filing_preview(self, uid: UUID, expected_revision: int, *, grant_uid: UUID | None = None) -> FolderOperation:
        """Only a published, unpaused saved definition can start a historical approval."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            folder = _summary(FolderReader(self.db, conn).summary(uid))
            if folder.revision != expected_revision:
                raise FolderConflict("folder_revision_conflict")
            if not folder.file_on_match or folder.pause != "none" or not folder.health.complete:
                raise FolderConflict("stale_filing_authority")
            request = ScanRequest(
                mode="preview",
                grant_uid=grant_uid,
                folder_uid=uid,
                revision=folder.rule_revision,
                authored_revision=expected_revision,
                scope_version=folder.scope_version,
            )
            if grant_uid:
                FolderPermissions(self.db).require(conn, grant_uid).reserve(request)
        queue = FolderJobs(self.db)
        try:
            queue.enqueue(request)
        except JOB_ERRORS:
            if grant_uid:
                FolderPermissions(self.db).revoke(grant_uid)
            raise
        return self._operation(queue.operation(request.scan_uid))

    def preview(
        self,
        draft: FolderDraft,
        entry_uid: UUID | None,
        full: bool,
        *,
        grant_uid: UUID | None = None,
        active_owner: OwnerCheck | None = None,
    ) -> FolderPreview:
        """Run a bounded sample immediately. Only explicit full previews enqueue background work."""
        request = ScanRequest(
            mode="sample", draft=draft, entry_uids=(entry_uid,) if entry_uid else (), grant_uid=grant_uid
        )
        scan = ScanRequest(mode="preview", draft=draft, grant_uid=grant_uid) if full else None
        if grant_uid or draft.uid:
            with self.db.transaction() as conn:
                ReaderState(self.db, conn).lock()
                if draft.uid:
                    folder = get_folder(self.db, draft.uid, connection=conn)
                    versions = {
                        "revision": folder.rule_revision,
                        "scope_version": folder.scope_version,
                        "authored_revision": folder.revision,
                    }
                    request = request.model_copy(update=versions)
                    scan = scan.model_copy(update=versions) if scan else None
                if grant_uid:
                    FolderPermissions(self.db).require(conn, grant_uid).reserve(request, scan)
        complete = False
        try:
            scanner = FolderScanner(
                self.db, self.collections, embeddings=FolderEmbeddings(self.db, request, active_owner=active_owner)
            )
            sample = scanner.scan(request, None, 50)
            with self.db.transaction() as conn:
                if draft.uid:
                    ReaderState(self.db, conn).lock()
                    if get_folder(self.db, draft.uid, connection=conn).revision != request.authored_revision:
                        raise FolderConflict("stale_folder_preview")
                articles = [_article(row) for row in FolderReader(self.db, conn).sample(request.scan_uid)]
            if scan:
                FolderJobs(self.db).enqueue(scan)
            complete = True
            return FolderPreview(sample=sample, articles=articles, operation_uid=scan.scan_uid if scan else None)
        finally:
            if grant_uid:
                with self.db.transaction() as conn:
                    ReaderState(self.db, conn).lock()
                    GrantStore(self.db, conn).end_sample(grant_uid, cancel=not complete)

    def rebuild(self, uid: UUID) -> FolderOperation:
        """Request fresh evaluation of the owner's effective rule, with no read effects."""
        folder = self.get(uid)
        request = ScanRequest(
            mode="rebuild",
            folder_uid=uid,
            revision=folder.rule_revision,
            scope_version=folder.scope_version,
            grant_uid=GrantStore(self.db, None).current(uid, folder.rule_revision),
        )
        queue = FolderJobs(self.db)
        queue.enqueue(request)
        return self._operation(queue.operation(request.scan_uid))

    def operation(self, uid: UUID, action: str = "status") -> FolderOperation:
        """Read, stop or replace only this owner's scan."""
        jobs = FolderJobs(self.db)
        method = {"status": jobs.operation, "cancel": jobs.cancel, "retry": jobs.retry}[action]
        return self._operation(method(uid))

    def _operation(self, row: dict[str, Any]) -> FolderOperation:
        """Only expose a validated preview diff when all of its work is complete."""
        preview = None
        if row["mode"] == "preview" and row["state"] == "completed":
            preview = FolderScanner(self.db, self.collections).progress(UUID(row["scan_uid"]))
        return FolderOperation(operation_uid=row["scan_uid"], preview=preview, **row)

    def page(self, uid: UUID, cursor: str | None, unread_only: bool, limit: int) -> FolderPage:
        """Read only live members. The first page also receives a server-owned observation."""
        if not 1 <= limit <= 200:
            raise ValueError("invalid_folder_page_size")
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            store = FolderReader(self.db, conn)
            row = store.summary(uid)
            folder = _summary(row)
            boundary = _boundary(folder, row)
            before = None
            if cursor:
                try:
                    token = UUID(cursor)
                except ValueError as exc:
                    raise FolderConflict("stale_folder_page") from exc
                prior = store.observed(uid, token)
                before = prior.get("next")
                if not before or prior["unread_only"] != unread_only:
                    raise FolderConflict("stale_folder_page")
                _check_page(store, folder, prior, boundary)
            # Bound the flat exact projection to at most 198 rows even if
            # every cluster contains its representative plus 32 candidates.
            if folder.grouping == "similar" or folder.active_revision != folder.rule_revision:
                limit = min(limit, 6)
            rows = store.heads(
                uid,
                before=before,
                unread_only=unread_only,
                limit=limit + 1,
                similar=folder.grouping == "similar" or folder.active_revision != folder.rule_revision,
            )
            batches = [list(batch) for _, batch in groupby(rows, key=lambda r: r["cluster_uid"])]
            heads = [head for batch in batches[:limit] for head in batch]
            groups = _groups(store, FilingStore(self.db, conn), folder, heads)
            after = [heads[-1]["cluster_newest"], heads[-1]["cluster_uid"]] if len(batches) > limit else None
            clusters = []
            if folder.grouping == "similar" or any(len(batch) > 1 for batch in batches):
                index = 0
                for batch in batches[:limit]:
                    clusters.append(project_cluster(groups[index : index + len(batch)]))
                    index += len(batch)
            ref = store.remember(
                uid,
                {
                    "boundary": boundary,
                    "before": before,
                    "next": after,
                    "unread_only": unread_only,
                    "versions": [g.version for g in groups],
                    "count": min(len(batches), limit),
                },
            )
            return FolderPage(
                groups=groups,
                clusters=clusters,
                unread_articles=folder.unread_articles,
                grouping_incomplete=folder.grouping_incomplete,
                manual_exact_groups=folder.manual_exact_groups,
                next_cursor=str(ref) if after else None,
                page_token=ref,
                unread=folder.unread,
                revision=folder.revision,
                scope_version=folder.scope_version,
                health=folder.health,
            )

    def copies(self, uid: UUID, group_uid: UUID, version: str, cursor: str | None, limit: int) -> ArticleGroup:
        """Expand only the represented version, within a bounded page."""
        if not 1 <= limit <= 200:
            raise ValueError("invalid_folder_page_size")
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            folder = get_folder(self.db, uid, connection=conn)
            store = FolderReader(self.db, conn)
            head = _checked_group(store, folder, group_uid, version)
            offset = 0
            if cursor:
                try:
                    token = UUID(cursor)
                except ValueError as exc:
                    raise FolderConflict("stale_folder_group") from exc
                prior = store.observed(uid, token)
                if prior.get("group") != str(group_uid) or prior.get("version") != version:
                    raise FolderConflict("stale_folder_group")
                offset = prior["offset"]
            return _groups(store, FilingStore(self.db, conn), folder, [head], offset=offset, limit=limit)[0]

    def targets(
        self, request: FolderSelectionRequest, conn: Any, *, committed: tuple[UUID, ...] = ()
    ) -> tuple[tuple[UUID, ...], str, tuple[AffectedFeed, ...], int]:
        """Resolve the requested selection under the reader lock. A handoff can only narrow to frozen copies."""
        uid = request.folder_uid
        store = FolderReader(self.db, conn)
        folder = get_folder(self.db, uid, connection=conn)
        if folder.revision != request.revision:
            raise FolderConflict("stale_folder_selection")
        if committed or request.selection == "entry":
            ids = committed or request.ids
            rows = store.members(uid, ids=ids)
            if len(rows) != len(set(ids)):
                raise KeyError("folder_entry_not_found")
        elif request.selection == "page":
            if request.page_token is None:
                raise FolderConflict("stale_folder_selection")
            prior = store.observed(uid, request.page_token)
            heads = _check_page(store, folder, prior, _boundary(folder, store.summary(uid)))
            rows = store.members(uid, groups=tuple(head["group_uid"] for head in heads)) if heads else []
        elif request.selection == "group":
            if request.group_uid is None or request.group_version is None:
                raise FolderConflict("stale_folder_selection")
            head = _checked_group(store, folder, request.group_uid, request.group_version)
            rows = store.members(uid, groups=(head["group_uid"],))
        else:
            rows = store.members(uid, unread_only=request.unread_only)
        if not rows or len(rows) > 5000:
            raise ValueError("invalid_reader_selection_size")
        # ReadingSync independently verifies decisions and links. Keep this proof
        # stable across the origin's own write when retrying a separate store.
        members = [(r["uid"], r["revision"], r["period"], r["content_version"], r["input_version"]) for r in rows]
        version = hashlib.sha256(json.dumps([folder.scope_version, members]).encode()).hexdigest()
        sources = {r["source_uid"]: r["source_name"] for r in rows}
        feeds = tuple(AffectedFeed(uid=source, name=sources[source]) for source in sorted(sources))
        group_count = len({row["group_uid"] for row in rows})
        return tuple(UUID(r["uid"]) for r in rows), version, feeds, group_count
