"""Bounded, explainable scans over retained Watchlists entries. Scans never file or fetch."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ...api.v1.schemas.smart_folders import (
    Decision,
    Folder,
    FolderDraft,
    Predicate,
    Rule,
    RuleReason,
    ScanPage,
    ScanRequest,
    ScanResult,
    Scope,
)
from ..DB_Management.Collections_DB import CollectionsDatabase
from ..DB_Management.folder_filing import FilingStore
from ..DB_Management.smart_folders import (
    PROVIDER_PENDING,
    SCAN_FIELDS,
    CandidateChanged,
    FolderConflict,
    GroupingRequired,
    GroupPlan,
    ScanStore,
    get_folder,
    resolve_scope,
)
from ..DB_Management.watchlist_reader_schema import article_change_version, folder_reader_ready
from ..DB_Management.watchlist_reader_state import ReaderState
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from .delivery import article_key
from .filters import _parse_iso
from .folder_groups import match_identity
from .folder_rules import ENTRY_BUDGET_SECONDS, evaluate, score_topic
from .reading_sync import ReadingSync

if TYPE_CHECKING:
    from .folder_embeddings import FolderEmbeddings

SCAN_LIFETIME = timedelta(hours=1)
MAX_PAGE = 200
MAX_SAMPLE = 50
thread_time: Callable[[], float] | None = getattr(time, "thread_time", None)


class InterruptedPage(Exception):
    """Roll back a worker page when a literal comparison lost a full deadline off CPU."""


def _thread_seconds() -> float | None:
    """Missing CPU accounting disables replay, leaving the ordinary wall deadline intact."""
    if thread_time is None:
        return None
    try:
        return thread_time()
    except (OSError, NotImplementedError):
        return None


def _worker_literal(rule: Rule, entry: dict[str, Any]) -> Decision:
    """Discard a late result. Thread time can justify a new transaction, never a match."""
    cpu_start = _thread_seconds()
    start = monotonic()
    decision = evaluate(rule, entry)
    if cpu_start is not None and decision.truth is None and decision.reasons[0].issue == "timeout":
        elapsed = monotonic() - start
        cpu_end = _thread_seconds()
        if cpu_end is None:
            return decision
        cpu = cpu_end - cpu_start
        if 0 <= cpu < ENTRY_BUDGET_SECONDS and elapsed - cpu >= ENTRY_BUDGET_SECONDS:
            raise InterruptedPage
    return decision


@dataclass(frozen=True)
class WorkerProgress:
    """Intermediate worker receipt. Only a completed pass needs exact cross-page group totals."""

    scan_uid: UUID
    snapshot_uid: UUID
    cutoff_seq: int
    next_cursor: str
    results: list[ScanResult]
    processed: int
    total: int
    state: str = "scanning"
    reason_code: None = None


@dataclass
class _Prepared:
    """Bounded, transient evidence tied to the authorized candidate versions."""

    refs: list[tuple[str, int, int, int]]
    requires_grant: bool
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    vectors: dict[str, list[float]] = field(default_factory=dict)
    unavailable: set[str] = field(default_factory=set)
    grouping: GroupPlan | None = None


def _refs(entries: list[dict[str, Any]]) -> list[tuple[str, int, int, int]]:
    """Fence content, uninterrupted scope and exceptions even across removal and re-addition."""
    return [(e["uid"], e["period"], e["content_version"] or 0, e["exception_seq"]) for e in entries]


def scan_definition(db: WatchlistsDatabase, request: ScanRequest, *, connection: Any = None) -> FolderDraft:
    """Use the private draft when present, otherwise resolve the addressed saved folder."""
    if request.draft is not None:
        return request.draft
    if request.folder_uid is None:
        raise FolderConflict("stale_folder_scan")
    return get_folder(db, request.folder_uid, connection=connection)


def _in_window(entry: dict[str, Any], definition: FolderDraft, boundary: int) -> bool:
    """History exclusion always precedes an embedding request."""
    instant = _parse_iso(entry["created_at"])
    return (
        definition.history.includes(entry["arrival_seq"], instant, boundary)
        if instant
        else definition.history.mode == "all"
    )


def _historical(entry: dict[str, Any], folder: Folder | None, decision: Decision, fields: tuple[str, ...]) -> bool:
    """Require proof of uninterrupted eligibility on the original qualifying inputs."""
    if not folder or entry["is_history"] or entry["invalidated"] or entry["restored"]:
        return True
    if entry["original_revision"] != folder.rule_revision or entry["original_fields"] is None:
        return True
    observed = entry["observed_seq"] or entry["arrival_seq"]
    if observed <= max(entry["entered_seq"], entry["exception_seq"], folder.cutoff_seq, folder.filing_from_seq or 0):
        return True
    for reason in decision.reasons:
        if reason.truth is not None:
            if reason.field == "semantic":
                # A delayed inference can qualify on the original article, but
                # never on text added or replaced after arrival.
                if any(entry["changed_fields"] & SCAN_FIELDS[name] for name in fields):
                    return True
                if not any(entry["original_fields"] & SCAN_FIELDS[name] for name in fields):
                    return True
                continue
            field = "tags_json" if reason.field == "tags" else reason.field
            bit = SCAN_FIELDS.get(field, 0)
            if not entry["original_fields"] & bit or entry["changed_fields"] & bit:
                return True
    return False


def _eligible_seq(
    store: ScanStore,
    entry: dict[str, Any],
    definition: FolderDraft,
    scores: dict[str, float] | None,
    fields: tuple[str, ...],
) -> int:
    """Walk back only newly supplied fields, stopping where this match first became true."""
    eligible: int = max(entry["arrival_seq"], entry["entered_seq"], entry["rule_seq"] or 0, entry["exception_seq"])
    if not entry["changed_seq"] or entry["changed_seq"] <= eligible:
        return eligible
    earlier = entry.copy()
    for event in store.input_times(entry["uid"]):
        seq: int = event["seq"]
        if seq <= eligible:
            break
        if event["restored"]:
            return seq
        if entry["exception_kind"] == "include_entry":
            continue
        for name, bit in SCAN_FIELDS.items():
            if event["fields"] & bit:
                earlier[name] = None
                if name in fields:
                    scores = None
        if evaluate(definition.rule, earlier, scores).truth is not True:
            return seq
    return eligible


class FolderScanner:
    """One owner's scanner. Jobs may require a current lease in each progress transaction."""

    def __init__(
        self,
        db: WatchlistsDatabase,
        collections: CollectionsDatabase | None = None,
        *,
        fence: Callable[[Any], None] | None = None,
        on_progress: Callable[[Any, ScanPage | WorkerProgress], None] | None = None,
        embeddings: FolderEmbeddings | None = None,
        retry_interrupted_page: bool = False,
    ) -> None:
        self.db = db
        self.sync = ReadingSync(db, collections) if collections else None
        self.fence = fence
        self.on_progress = on_progress
        self.embeddings = embeddings
        self.retry_interrupted_page = retry_interrupted_page

    def _lock(self, conn: Any) -> dict[str, Any]:
        """Check the claim after locking the owned reader. A fence failure rolls back all work."""
        state = ReaderState(self.db, conn)
        state.lock()
        if not folder_reader_ready(self.db, connection=conn):
            raise FolderConflict("reader_not_ready")
        if self.fence:
            self.fence(conn)
        return state.preference()

    @contextmanager
    def _batch(
        self, scan_uid: UUID, *, after_projection: Callable[[Any, Any], None] | None = None
    ) -> Iterator[tuple[ScanStore, dict[str, Any], Any, int]]:
        """Hold the verified article projection through the Watchlists commit, including separate stores."""
        with ExitStack() as projections, self.db.transaction() as conn:
            pref = self._lock(conn)
            store = ScanStore(self.db, conn, scan_uid)
            other = None
            if self.sync is None or pref["mode"] != "unified":
                yield store, pref, None, -1
            else:
                other = projections.enter_context(self.sync._articles(conn))
                backend = self.sync.collections.backend
                version = article_change_version(backend, self.db.user_id, other)
                yield store, pref, other, version
                if article_change_version(backend, self.db.user_id, other, lock=True) != version:
                    raise FolderConflict("stale_article_projection")
            # A worker may now change the projected articles in this very
            # transaction. Never treat its own authorized writes as scan drift.
            if after_projection:
                after_projection(conn, other)
            # Waiting on a projection lock can outlast the worker's lease.
            if self.fence:
                self.fence(conn)

    def _folder(self, request: ScanRequest, conn: Any) -> Folder | None:
        """Do not revive a superseded rule, even after a scope leaves and returns unchanged."""
        uid = request.draft.uid if request.draft else request.folder_uid
        if not uid:
            return None
        folder = get_folder(self.db, uid, connection=conn)
        if request.authored_revision not in (None, folder.revision):
            raise FolderConflict("folder_revision_conflict")
        if FilingStore(self.db, conn).boundary(uid)["processing_paused"]:
            raise FolderConflict("processing_paused")
        if request.revision not in (None, folder.rule_revision) or request.scope_version not in (
            None,
            folder.scope_version,
        ):
            raise FolderConflict("stale_folder_scan")
        if (
            request.entry_uids
            and request.mode == "incremental"
            and folder.active_revision not in (None, folder.rule_revision)
        ):
            raise FolderConflict("folder_rebuild_required")
        return folder

    def _validate(
        self, store: ScanStore, scan: dict[str, Any], pref: dict[str, Any], projection_version: int
    ) -> tuple[ScanRequest, Folder | None]:
        """Revalidate a server-side cursor, never a replacement request supplied by a client."""
        if datetime.fromisoformat(scan["expires_at"]) <= datetime.now(timezone.utc):
            raise FolderConflict("expired_folder_scan")
        request = ScanRequest.model_validate_json(scan["request"])
        folder = self._folder(request, store.connection)
        if request.draft:
            store.verify_draft_scope(request.draft.scope)
        if request.mode == "preview":
            if folder and folder.revision != scan["authored_revision"]:
                raise FolderConflict("stale_folder_preview")
            store.verify_preview(request, scan, projection_version)
        if (
            folder and (folder.rule_revision != scan["revision"] or folder.scope_version != scan["scope_version"])
        ) or pref["version"] != scan["preference_version"]:
            raise FolderConflict("stale_folder_scan")
        return request, folder

    def _articles(self, conn: Any, entries: list[dict[str, Any]], unified: bool) -> dict[str, dict[str, Any]]:
        """Project only verified one-hop links in the owner's current reading mode."""
        if not unified or self.sync is None:
            return {}
        ids = tuple({e["article_uid"] for e in entries if e["article_uid"]})
        if not ids:
            return {}
        articles = self.sync.collections.reader_articles(ids, connection=conn)
        return {a["uid"]: a for a in articles}

    def _start(
        self, store: ScanStore, request: ScanRequest, pref: dict[str, Any], limit: int
    ) -> tuple[dict[str, Any], Folder | None]:
        """Validate filters and freeze the candidate universe before resolving any text."""
        folder = self._folder(request, store.connection)
        if request.draft:
            sources = request.draft.rule.source_uids()
            if sources and resolve_scope(self.db, Scope(source_uids=sources), connection=store.connection) != sources:
                raise KeyError("folder_selector_not_found")
        scan = store.start(request, folder, pref["version"], datetime.now(timezone.utc) + SCAN_LIFETIME, limit)
        return scan, folder

    def _prepare(
        self, request: ScanRequest, cursor: str | None, limit: int, *, catch_up: bool = False
    ) -> _Prepared | None:
        """Freeze a page, release both locks, then infer only on still-decisive branches."""
        if not self.embeddings:
            return None
        definition = scan_definition(self.db, request)
        if not definition.needs_vectors:
            return None
        with self._batch(request.scan_uid) as (store, pref, _, projection):
            scan = store.load()
            if scan:
                saved, folder = self._validate(store, scan, pref, projection)
                if saved != request or scan["cursor"] != cursor:
                    raise FolderConflict("stale_scan_cursor")
                if catch_up:
                    if scan["state"] not in {"ready", "catching_up"} or request.mode not in {"rebuild", "incremental"}:
                        raise FolderConflict("stale_folder_scan")
                    limit = scan["page_size"]
                elif scan["state"] != "scanning":
                    raise FolderConflict("stale_scan_cursor")
            elif cursor or catch_up:
                raise KeyError("scan_not_found")
            else:
                scan, folder = self._start(store, request, pref, limit)
            entries = store.candidates(request, scan, limit, catch_up=catch_up, projection_version=projection)
            boundary = folder.cutoff_seq if folder else scan["cutoff_seq"]
            self.embeddings.model_key = scan["model_key"]
            eligible = [
                entry for entry in entries if _in_window(entry, definition, boundary) and not entry["exception_kind"]
            ]
            # A membership scan entirely resolved by exceptions can run while
            # a pinned grant is unavailable. No previous provider evidence or
            # single-use preview may cross that boundary.
            requires_grant = bool(
                request.grant_uid
                and (
                    request.mode in {"sample", "preview"}
                    or self.embeddings.model_key
                    or eligible
                    or (catch_up and store.has_staged_rule_inputs())
                )
            )
            if requires_grant:
                # Determine the exact approved text before batching. Each
                # outbound attempt still revalidates the grant and references.
                self.embeddings.verify(store.connection)
        evidence = _Prepared(_refs(entries), requires_grant)
        if catch_up and not entries and request.mode == "rebuild" and definition.similarity_threshold is not None:
            # No publication lock while building or searching the local index.
            # A new transaction rechecks authority, versions, head order and every vector.
            evidence.grouping = ScanStore(self.db, None, request.scan_uid).prepare_groups(
                scan, definition.similarity_threshold
            )
        fresh = []
        indexes = {id(leaf): str(index) for index, leaf in enumerate(definition.rule.topics)}
        for entry in eligible:
            if not entry.get("prior_reasons"):
                if self.embeddings.article_text(entry).strip():
                    fresh.append(entry)
                continue
            # Rule evaluation uses authored topic order, including skipped branches.
            uid = entry["uid"]
            for reason in json.loads(entry["prior_reasons"]):
                if reason.get("score") is not None:
                    leaf = definition.rule.root
                    for child in reason["path"]:
                        leaf = leaf.children[child]
                    evidence.scores.setdefault(uid, {})[indexes[id(leaf)]] = reason["score"]
            if entry["prior_vector"]:
                evidence.vectors[uid] = json.loads(entry["prior_vector"])
        if fresh:
            asyncio.run(self._infer(request, definition, fresh, evidence))
        return evidence

    async def _infer(
        self, request: ScanRequest, definition: FolderDraft, entries: list[dict[str, Any]], evidence: _Prepared
    ) -> None:
        """Resolve one pending topic at a time, coalescing entries without speculative topic requests."""
        from .folder_embeddings import MAX_BATCH, EmbedEntry, EmbedRequest

        if self.embeddings is None:
            raise FolderConflict("stale_embedding_inputs")
        decisions = {e["uid"]: evaluate(definition.rule, e) for e in entries}
        refs = {uid: EmbedEntry(UUID(uid), period, version, seq) for uid, period, version, seq in _refs(entries)}
        articles: dict[str, list[float]] = {}
        try:
            for index in range(len(definition.rule.topics)):
                key = str(index)
                pending = [e for e in entries if key in decisions[e["uid"]].pending]
                for start in range(0, len(pending), MAX_BATCH - 1):
                    batch = pending[start : start + MAX_BATCH - 1]
                    needed = [e["uid"] for e in batch if e["uid"] not in articles]
                    query = EmbedRequest.for_scan(
                        request,
                        [refs[uid] for uid in needed],
                        topics=[index],
                        reused=[refs[e["uid"]] for e in batch if e["uid"] in articles],
                    )
                    topic, *vectors = await self.embeddings.embed(query)
                    articles.update(zip(needed, vectors, strict=True))
                    for e in batch:
                        uid = e["uid"]
                        scores = evidence.scores.setdefault(uid, {})
                        scores[key] = score_topic(topic, articles[uid])
                        decisions[uid] = evaluate(definition.rule, e, scores)
            if definition.grouping == "similar":
                matched = [uid for uid, decision in decisions.items() if decision.truth is True]
                evidence.vectors.update({uid: articles[uid] for uid in matched if uid in articles})
                needed = [uid for uid in matched if uid not in articles]
                for start in range(0, len(needed), MAX_BATCH):
                    ids = needed[start : start + MAX_BATCH]
                    query = EmbedRequest.for_scan(request, [refs[uid] for uid in ids], operation="similarity")
                    evidence.vectors.update(zip(ids, await self.embeddings.embed(query), strict=True))
        except FolderConflict as exc:
            if str(exc) != "folder_provider_unavailable":
                raise
            # Unresolved semantic conditions stay unknown. Deterministic
            # matches remain available as exact groups without a vector.
            evidence.unavailable = {uid for uid, decision in decisions.items() if decision.pending}

    def _evaluate(
        self,
        store: ScanStore,
        scan: dict[str, Any],
        request: ScanRequest,
        folder: Folder | None,
        entries: list[dict[str, Any]],
        pref: dict[str, Any],
        other: Any,
        projection_version: int,
        prepared: _Prepared | None,
    ) -> list[ScanResult]:
        """Stage evidence and decision versions in one batch. Misses never become live."""
        definition = request.draft or folder
        if definition is None:
            raise FolderConflict("stale_folder_scan")
        embeddings = self.embeddings if prepared else None
        if prepared:
            if embeddings is None or prepared.refs != _refs(entries):
                raise CandidateChanged("stale_embedding_inputs")
            if prepared.requires_grant or embeddings.model_key:
                embeddings.verify(store.connection)
        boundary = folder.cutoff_seq if folder else scan["cutoff_seq"]
        unified = pref["mode"] == "unified"
        articles = self._articles(other, entries, unified)
        reader = ReaderState(self.db, store.connection)
        fields = self.embeddings.fields if self.embeddings else ()
        root = definition.rule.root
        watch_literal = (
            self.retry_interrupted_page
            and request.mode in {"rebuild", "incremental"}
            and not request.grant_uid
            and not request.semantic
            and prepared is None
            and not definition.needs_vectors
            and isinstance(root, Predicate)
            and root.field in {"title", "summary", "content", "url"}
            and root.operator in {"contains", "equals", "prefix", "suffix"}
        )
        results = []
        rows = []
        for e in entries:
            instant = _parse_iso(e["created_at"])
            in_window = _in_window(e, definition, boundary)
            scores = prepared.scores.get(e["uid"]) if prepared else None
            if not in_window:
                decision = Decision(truth=False, reasons=[])
            elif kind := e["exception_kind"]:
                included = kind == "include_entry"
                decision = Decision(
                    truth=included,
                    reasons=[RuleReason(path=(), field="exception", operator=kind, truth=included)],
                )
            else:
                decision = (
                    _worker_literal(definition.rule, e) if watch_literal else evaluate(definition.rule, e, scores)
                )
                if decision.pending and embeddings and not embeddings.article_text(e).strip():
                    # No authorized article input exists. Preserve unknown through
                    # NOT, and let later content enrichment schedule a fresh scan.
                    for reason in decision.reasons:
                        if reason.field == "semantic" and reason.truth is None:
                            reason.issue = "missing"
                    if request.mode in {"rebuild", "incremental"}:
                        decision.pending.clear()
            if decision.truth is None and any(r.issue == "timeout" for r in decision.reasons):
                decision.pending.append("timeout")
            pending = int(bool(decision.pending))
            if pending and prepared and e["uid"] in prepared.unavailable:
                pending = PROVIDER_PENDING
            historical_input = _historical(e, folder, decision, fields)
            history = bool(request.draft) or historical_input
            result = ScanResult(
                entry_uid=e["uid"],
                source_uid=e["source_uid"],
                arrival_seq=e["arrival_seq"],
                period=e["period"],
                read_version=e["read_version"],
                is_history=history,
                **decision.model_dump(),
            )
            if in_window:
                results.append(result)
            article = articles.get(e["article_uid"])
            if article and not (
                article_key(e["url"])
                == e["article_key"]
                == article_key(article["url"])
                == article_key(article["canonical_url"])
            ):
                article = None
            unread_article = article is not None and article["read_at"] is None
            context_read = e["shared"] if e["shared"] is not None else e["is_read"]
            if definition.independent and folder and folder.independent:
                if e["local_value"] is not None:
                    context_read = e["local_value"]
                elif decision.truth is True:
                    previously_included = (
                        folder.history.includes(e["arrival_seq"], instant, boundary)
                        if instant
                        else folder.history.mode == "all"
                    )
                    if not request.draft or (definition.rule == folder.rule and previously_included):
                        context_read = reader.shared_read_at(
                            UUID(e["uid"]), _eligible_seq(store, e, definition, scores, fields)
                        )
            identity: tuple[str | None, int] = (None, 0)
            if decision.truth is True:
                identity = match_identity(
                    definition.uid or request.scan_uid,
                    result.entry_uid,
                    e["url"],
                    definition.grouping,
                    observed=e["observed_seq"] is not None,
                    linked_uid=e["article_uid"],
                    linked_key=e["article_key"],
                )
            rows.append(
                (
                    e["uid"],
                    e["source_uid"],
                    e["period"],
                    e["arrival_seq"],
                    e["content_version"] or 0,
                    e["original_fields"] or 0,
                    e["original_revision"],
                    e["filing_from_seq"],
                    e["original_read_version"],
                    e["preference_version"],
                    e["read_version"],
                    e["link_version"],
                    article["uid"] if article else None,
                    article["read_version"] if article else None,
                    int(not e["is_read"]),
                    int(not e["is_read"] and e["read_origin"] == "manual"),
                    int(unread_article),
                    int(
                        unread_article
                        and article is not None
                        and article["read_version"] > 0
                        and article["read_version"] != article["filing_version"]
                    ),
                    int(unified and article is None),
                    int(history),
                    json.dumps([r.model_dump() for r in decision.reasons]),
                    int(decision.truth is True),
                    pending,
                    int(in_window),
                    projection_version,
                    e["article_uid"],
                    *identity,
                    bool(context_read),
                    e["exception_seq"],
                    int(in_window and e["exception_kind"] == "include_entry"),
                )
            )
        store.stage(rows)
        if prepared and embeddings and embeddings.model_key:
            store.vectors(embeddings.model_key, prepared.vectors)
        return results

    def _page(
        self,
        store: ScanStore,
        scan: dict[str, Any],
        request: ScanRequest,
        results: list[ScanResult],
        *,
        commit: bool = True,
    ) -> ScanPage:
        """Expose partial results explicitly. A timed-out comparison never completes a preview."""
        counts = store.totals(scan, request.entry_uids)
        visited = counts.pop("visited")
        pending_kind = counts.pop("pending_kind", 0)
        sample = request.mode == "sample"
        if scan["state"] == "ready" and (
            counts["pending"] or (request.mode == "preview" and counts.get("grouping_incomplete"))
        ):
            scan = store.advance("pending")
        complete = not sample and scan["state"] in {"ready", "published"}
        reason = None
        if scan["state"] == "pending":
            reason = "folder_provider_unavailable" if pending_kind == PROVIDER_PENDING else "evaluation_pending"
        total = counts["processed"] if complete else counts["processed"] + max(0, scan["total"] - visited)
        page = ScanPage(
            **counts,
            scan_uid=request.scan_uid,
            snapshot_uid=scan["snapshot_uid"],
            cutoff_seq=scan["cutoff_seq"],
            state=scan["state"],
            reason_code=reason,
            next_cursor=scan["cursor"],
            results=results,
            total=total,
            complete=complete,
            estimated=sample,
            warning=counts["matched"] * 2 > counts["processed"],
            expires_at=scan["expires_at"],
        )
        if commit and self.on_progress:
            self.on_progress(store.connection, page)
        return page

    def scan(self, request: ScanRequest, cursor: str | None, limit: int) -> ScanPage:
        """Process a bounded page, capping immediate samples at fifty without a continuation."""
        page = self.advance(request, cursor, limit)
        if isinstance(page, WorkerProgress):
            raise FolderConflict("invalid_worker_progress")
        return page

    def advance(
        self, request: ScanRequest, cursor: str | None, limit: int, *, processed: int | None = None
    ) -> ScanPage | WorkerProgress:
        """Keep ordinary worker progress independent of the size of the already staged snapshot."""
        if limit < 1:
            raise ValueError("invalid_scan_limit")
        limit = min(limit, MAX_SAMPLE if request.mode == "sample" else MAX_PAGE)
        prepared = self._prepare(request, cursor, limit)
        try:
            return self._advance(request, cursor, limit, processed, prepared)
        except GroupingRequired as pending:
            proposal = pending.prepare()
        return self._advance(request, cursor, limit, processed, prepared, proposal)

    def _advance(
        self,
        request: ScanRequest,
        cursor: str | None,
        limit: int,
        processed: int | None,
        prepared: _Prepared | None,
        proposal: GroupPlan | None = None,
    ) -> ScanPage | WorkerProgress:
        """Revalidate the page and its optional grouping proposal before checkpointing."""
        sample = request.mode == "sample"
        with self._batch(request.scan_uid) as (store, pref, other, projection_version):
            scan = store.load()
            if scan:
                persisted, folder = self._validate(store, scan, pref, projection_version)
                if (
                    request != persisted
                    or (not cursor and not prepared)
                    or scan["cursor"] != cursor
                    or scan["state"] != "scanning"
                ):
                    raise FolderConflict("stale_scan_cursor")
            else:
                if cursor:
                    raise KeyError("scan_not_found")
                scan, folder = self._start(store, request, pref, limit)
            entries = store.candidates(request, scan, limit if sample else limit + 1)
            results = self._evaluate(
                store, scan, request, folder, entries[:limit], pref, other, projection_version, prepared
            )
            if len(entries) > limit:
                scan = store.advance("scanning", entries[limit - 1]["arrival_seq"])
                if processed is not None and self.on_progress:
                    done = processed + len(results)
                    receipt = WorkerProgress(
                        request.scan_uid,
                        UUID(scan["snapshot_uid"]),
                        scan["cutoff_seq"],
                        scan["cursor"],
                        results,
                        done,
                        done + max(0, scan["total"] - scan["staged_count"]),
                    )
                    self.on_progress(store.connection, receipt)
                    return receipt
            else:
                scan = store.advance("ready")
                if request.mode == "preview":
                    store.verify_preview(request, scan, projection_version)
                definition = request.draft or folder
                if definition is None:
                    raise FolderConflict("stale_folder_scan")
                if definition.similarity_threshold is not None and request.mode in {"sample", "preview"}:
                    store.regroup(scan, definition.similarity_threshold, live=False, proposal=proposal)
            return self._page(store, scan, request, results)

    def progress(self, scan_uid: UUID) -> ScanPage:
        """Recover the opaque continuation and cumulative counts for this owner."""
        with self._batch(scan_uid) as (store, pref, _, projection_version):
            scan = store.load()
            if not scan:
                raise KeyError("scan_not_found")
            request, _ = self._validate(store, scan, pref, projection_version)
            return self._page(store, scan, request, [], commit=False)

    def publish(self, scan_uid: UUID, *, on_published: Callable[[Any, Any], None] | None = None) -> bool:
        """Catch up one bounded batch before switching. More work is signaled by catching_up."""
        prepared = None
        if self.embeddings:
            if self.embeddings.scan.scan_uid != scan_uid:
                raise FolderConflict("stale_folder_scan")
            prepared = self._prepare(self.embeddings.scan, None, MAX_PAGE, catch_up=True)
        try:
            return self._publish(scan_uid, on_published, prepared, prepared.grouping if prepared else None)
        except GroupingRequired as pending:
            # Late arrivals and incremental scans need the post-switch set of
            # heads. Build its index off-lock and reuse this page's inference.
            proposal = pending.prepare()
        return self._publish(scan_uid, on_published, prepared, proposal)

    def _publish(
        self,
        scan_uid: UUID,
        on_published: Callable[[Any, Any], None] | None,
        prepared: _Prepared | None,
        proposal: GroupPlan | None,
    ) -> bool:
        """Only verified assignments and a current claim may switch the live revision."""
        published = False

        def apply_effects(conn: Any, other: Any) -> None:
            """Only this transaction's successful switch can trigger an effect."""
            if published and on_published:
                on_published(conn, other)

        with self._batch(scan_uid, after_projection=apply_effects) as (store, pref, other, projection_version):
            scan = store.load()
            if not scan or scan["state"] not in {"ready", "catching_up"}:
                return False
            try:
                request, folder = self._validate(store, scan, pref, projection_version)
            except (KeyError, FolderConflict):
                return False
            if request.mode not in {"incremental", "rebuild"}:
                return False
            limit = scan["page_size"]
            entries = store.candidates(request, scan, limit + 1, catch_up=True, projection_version=projection_version)
            results = self._evaluate(
                store, scan, request, folder, entries[:limit], pref, other, projection_version, prepared
            )
            if any(r.pending for r in results):
                state = "pending"
            elif len(entries) > limit:
                state = "catching_up"
            else:
                store.activate(scan, request.entry_uids, proposal=proposal)
                state = "published"
            self._page(store, store.advance(state), request, results)
            published = state == "published"
            return published

    def members(self, uid: UUID) -> list[ScanResult]:
        """Inspect active membership and evidence without reading any article text."""
        get_folder(self.db, uid)
        rows = ScanStore(self.db, None, uid).members(uid)
        return [ScanResult(**{**row, "reasons": json.loads(row["reasons"])}, truth=True) for row in rows]
