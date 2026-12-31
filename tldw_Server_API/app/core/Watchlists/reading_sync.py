"""One-hop reading decisions, with a durable handoff between separate databases."""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from loguru import logger

from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
    AffectedFeed,
    FolderSelectionRequest,
    ReadCommand,
    ReadingMode,
    ReadingPreference,
    ReadingPreferenceStatus,
    ReadResult,
    ReadSelectionPreview,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, ContentItemRow
from tldw_Server_API.app.core.DB_Management.content_backend import backend_target_key
from tldw_Server_API.app.core.DB_Management.smart_folders import get_folder
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import next_reader_sequence, reader_ready
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict, ReaderJournal, ReaderState
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import ScrapedItemRow, WatchlistsDatabase

from .delivery import article_key
from .reader_state import ReaderService, Selection, SelectionIntent, _validate_scope, _versions

_RETRYABLE = (DatabaseError, sqlite3.OperationalError, OSError, RuntimeError)


class ConfirmReadCopies(ReaderConflict):
    """A direct Collections action needs explicit confirmation of its feed copies."""

    def __init__(self, preview: ReadSelectionPreview) -> None:
        super().__init__("confirm_read_copies")
        self.preview = preview


def _merge(left: ReadResult, right: ReadResult) -> ReadResult:
    """Combine the two disjoint target sets after a successful commit."""
    return ReadResult(
        changed=left.changed + right.changed, unchanged=left.unchanged + right.unchanged, skipped=left.skipped
    )


def _article_key(url: str | None, canonical_url: str | None) -> str | None:
    """A hash-based upsert must not redirect an old link to a different article."""
    key = article_key(url)
    return key if key == article_key(canonical_url) else None


class ReadingSync:
    """Bind owner, intent and verified counterparts before a manual decision."""

    def __init__(self, db: WatchlistsDatabase, collections: CollectionsDatabase) -> None:
        if str(db.user_id) != str(collections.user_id):
            raise KeyError("reader_owner_mismatch")
        self.db = db
        self.collections = collections

    def _shared(self) -> bool:
        """Distinct wrappers may point at a single transactional database."""
        backend = self.db.backend
        other = self.collections.backend
        key = backend_target_key(backend)
        return backend is other or bool(key and key != ":memory:" and key == backend_target_key(other))

    def _articles(self, connection: Any) -> Any:
        """Always acquire the Watchlists owner lock before locking Collections rows."""
        return nullcontext(connection) if self._shared() else self.collections.transaction()

    def preference(self) -> ReadingPreferenceStatus:
        """Return the account preference, defaulting to Unified."""
        return ReadingPreferenceStatus(**ReaderState(self.db, None).preference(), reader_ready=reader_ready(self.db))

    def set_preference(self, mode: ReadingMode, version: int) -> ReadingPreferenceStatus:
        """Fence old snapshots and pending actions, without any reconciliation."""
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn, require_ready=False)
            store = ReaderState(self.db, conn)
            if not reader_ready(self.db, connection=conn):
                raise ReaderConflict("reader_not_ready")
            current = ReadingPreferenceStatus(**store.preference(), reader_ready=True)
            if version != current.version:
                raise ReaderConflict("stale_reading_preference")
            if current.mode == mode:
                return current
            updated = ReadingPreferenceStatus(mode=mode, version=version + 1, reader_ready=True)
            store.set_preference(updated.mode, updated.version)
            return updated

    @staticmethod
    def preview(snapshot: Selection) -> ReadSelectionPreview:
        """Expose counts and affected feeds without accepting client-expanded targets."""
        return ReadSelectionPreview(
            selection_id=snapshot.selection_id,
            expires_at=snapshot.expires_at,
            group_count=snapshot.group_count,
            entry_count=len(snapshot.target_uids),
            article_count=len(snapshot.articles),
            skipped_count=len(snapshot.skipped),
            feeds=snapshot.feeds,
        )

    @staticmethod
    def _local_versions(store: ReaderState, snapshot: Selection, targets: tuple[UUID, ...]) -> tuple[int, ...]:
        """Include same-value private decisions in interactive checks and handoffs."""
        if snapshot.intent.tracking_mode != "independent":
            return ()
        folder_uid = snapshot.intent.folder_uid
        if folder_uid is None:
            raise ReaderConflict("stale_folder_selection")
        versions = []
        for uid in targets:
            local = store.local(folder_uid, uid)
            if local is None:
                raise ReaderConflict("stale_folder_selection")
            versions.append(local["version"])
        return tuple(versions)

    def _resolve(
        self, store: ReaderState, other: Any, snapshot: Selection, *, handoff: bool = False
    ) -> tuple[Selection, list[ScrapedItemRow]]:
        """Rebuild only the authorized, one-hop target set for comparison or freezing."""
        intent = snapshot.intent
        explicit = intent.expanded_ids if intent.origin == "folder" else intent.explicit_ids
        direct = intent.origin == "collections"
        preference = ReadingPreference.model_validate(store.preference())
        ready = reader_ready(self.db, connection=store.connection)
        if not ready and not direct:
            raise ReaderConflict("reader_not_ready")
        mirror = ready and preference.mode == "unified" and intent.action not in {"review", "unreview"}
        if intent.tracking_mode == "independent" and intent.action == "unread":
            mirror = False
        links = store.links(explicit, from_collections=direct) if mirror else []
        if handoff and direct:
            # An already-committed direct action cannot expand to later copies.
            frozen = set(snapshot.target_uids + snapshot.skipped)
            links = [link for link in links if UUID(link["entry_uid"]) in frozen]
        article_ids = tuple(str(uid) for uid in explicit) if direct else tuple({link["article_uid"] for link in links})
        articles = {
            UUID(row["uid"]): (
                int(row["read_version"]),
                _article_key(row["url"], row["canonical_url"]),
                row["read_at"] is not None,
            )
            for row in self.collections.reader_articles(article_ids, connection=other)
        }
        if direct and len(articles) != len(explicit):
            raise KeyError("content_item_not_found")
        verified = []
        feeds = {}
        for link in links:
            article = UUID(link["article_uid"])
            key = link["article_key"]
            if article not in articles or key != articles[article][1] or key != article_key(link["url"]):
                continue
            verified.append((UUID(link["entry_uid"]), article, int(link["version"]), key))
            feeds[link["uid"]] = AffectedFeed(uid=link["uid"], name=link["name"])
        linked = {entry for entry, *_ in verified}
        targets = tuple(sorted(linked)) if direct else explicit
        if len(targets) > 5000:
            raise ValueError("invalid_reader_selection_size")
        rows = self.db.reader_targets(targets, store.connection, snapshot.frozen_seq) if targets else []
        if len(rows) != len(targets):
            raise KeyError("item_not_found")
        selected = set(explicit) if direct else {link[1] for link in verified}
        candidates = (UUID(link["entry_uid"]) for link in links) if direct else iter(explicit)
        return (
            snapshot.model_copy(
                update={
                    "target_uids": targets,
                    "versions": _versions(rows),
                    "local_versions": self._local_versions(store, snapshot, targets),
                    "links": tuple(verified),
                    "articles": tuple((uid, *articles[uid]) for uid in sorted(selected)),
                    "preference_version": preference.version,
                    "skipped": tuple(uid for uid in candidates if uid not in linked) if mirror else (),
                    # A folder also represents unlinked copies and Watchlists-only decisions.
                    "feeds": (
                        snapshot.feeds if intent.origin == "folder" else tuple(feeds[key] for key in sorted(feeds))
                    ),
                }
            ),
            rows,
        )

    def _snapshot(self, intent: SelectionIntent, ids: tuple[UUID, ...], seq: int, selection_id: UUID) -> Selection:
        """Bind explicit identities to this owner and the current transaction's sequence."""
        return Selection(
            selection_id=selection_id,
            owner=self.db.user_id,
            target_uids=(),
            versions=(),
            frozen_seq=seq,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
            intent=intent.model_copy(update={"explicit_ids": ids}),
        )

    def freeze(self, intent: SelectionIntent, ids: list[UUID]) -> Selection:
        """Freeze explicit IDs and all current target, link and preference versions."""
        explicit = tuple(dict.fromkeys(ids))
        if not explicit or len(explicit) > 5000:
            raise ValueError("invalid_reader_selection_size")
        if intent.origin == "collections" and intent.action not in {"read", "unread"}:
            raise ValueError("collections_read_intent_required")
        _validate_scope(intent, explicit, collections=True)
        with self.db.transaction() as conn:
            seq = next_reader_sequence(self.db, conn, require_ready=False)
            store = ReaderState(self.db, conn)
            snapshot = self._snapshot(intent, explicit, seq, uuid4())
            with self._articles(conn) as other:
                snapshot, _ = self._resolve(store, other, snapshot)
            store.save_selection(snapshot.selection_id, snapshot.expires_at, snapshot.model_dump_json())
            return snapshot

    def freeze_folder(self, request: FolderSelectionRequest) -> Selection:
        """Authorize a live selection and its linked copies under one owner lock."""
        from .folders import FolderService

        with self.db.transaction() as conn:
            seq = next_reader_sequence(self.db, conn)
            store = ReaderState(self.db, conn)
            targets, version, feeds, group_count = FolderService(self.db).targets(request, conn)
            folder = get_folder(self.db, request.folder_uid, connection=conn)
            intent = SelectionIntent(
                action=request.action,
                origin="folder",
                folder_uid=request.folder_uid,
                revision=request.revision,
                folder_request=request,
                tracking_mode="independent" if folder.independent else "shared",
                expanded_ids=targets,
                membership_version=version,
            )
            snapshot = self._snapshot(intent, request.ids, seq, uuid4()).model_copy(
                update={"feeds": feeds, "group_count": group_count}
            )
            with self._articles(conn) as other:
                snapshot, _ = self._resolve(store, other, snapshot)
            store.save_selection(snapshot.selection_id, snapshot.expires_at, snapshot.model_dump_json())
            return snapshot

    @staticmethod
    def _remaining(snapshot: Selection, pending: tuple[UUID, ...]) -> Selection:
        """Compare versions only for outstanding pairs. All link and membership proofs stay frozen."""
        wanted = set(pending)
        if snapshot.intent.origin == "collections":
            entries = wanted
            articles = {article for entry, article, *_ in snapshot.links if entry in entries}
        else:
            articles = wanted
            entries = {entry for entry, article, *_ in snapshot.links if article in articles}
        remaining: Selection = snapshot.model_copy(
            update={
                "articles": tuple(a for a in snapshot.articles if a[0] in articles),
                "versions": tuple(
                    # Review has its own writer. A committed read never writes that channel on replay.
                    (read_version, 0, status)
                    for uid, (read_version, _, status) in zip(snapshot.target_uids, snapshot.versions, strict=True)
                    if uid in entries
                ),
                "local_versions": tuple(
                    v for uid, v in zip(snapshot.target_uids, snapshot.local_versions, strict=False) if uid in entries
                ),
            }
        )
        return remaining

    def _verify(
        self,
        store: ReaderState,
        other: Any,
        snapshot: Selection,
        command: ReadCommand,
        *,
        pending: tuple[UUID, ...] = (),
    ) -> list[ScrapedItemRow]:
        """Reject stale or mismatched authorizations before writing either side."""
        handoff = bool(pending)
        if (
            snapshot.owner != self.db.user_id
            or snapshot.selection_id != command.selection_id
            or snapshot.intent.action != command.action
            or snapshot.intent.folder_uid != command.folder_uid
            or (not handoff and snapshot.expires_at <= datetime.now(timezone.utc))
        ):
            raise ReaderConflict("reader_selection_mismatch")
        try:
            if snapshot.intent.origin == "folder":
                from .folders import FolderService

                request = snapshot.intent.folder_request
                if not request or request.action != command.action or request.folder_uid != command.folder_uid:
                    raise ReaderConflict("reader_selection_mismatch")
                try:
                    targets, version, _, group_count = FolderService(self.db).targets(
                        request, store.connection, committed=snapshot.target_uids if handoff else ()
                    )
                except ValueError as exc:
                    raise ReaderConflict("stale_folder_selection") from exc
                if (
                    targets != snapshot.target_uids
                    or version != snapshot.intent.membership_version
                    or (not handoff and group_count != snapshot.group_count)
                ):
                    raise ReaderConflict("stale_folder_selection")
            current, rows = self._resolve(store, other, snapshot, handoff=handoff)
        except KeyError as exc:
            raise ReaderConflict("stale_reader_selection") from exc
        if handoff:
            current = self._remaining(current, pending)
            snapshot = self._remaining(snapshot, pending)
        if current != snapshot:
            raise ReaderConflict("stale_reader_selection")
        return rows

    def reserved_targets(self, store: ReaderState, other: Any, targets: set[str]) -> set[str]:
        """Honor manual work in either origin journal under the same locks as automatic effects."""
        if not targets or self._shared() or store.preference()["mode"] != "unified":
            return set()
        articles = ReaderJournal(self.collections, other)
        reserved = set()
        for origin, destination in ((store, articles), (articles, store)):
            for work in origin.manual_handoffs():
                pending = ReadResult.model_validate_json(work["result"]).pending
                overlap = targets.intersection(map(str, pending))
                if not overlap or destination.receipt(UUID(work["operation_id"]), work["command"]):
                    continue
                snapshot = Selection.model_validate_json(work["pending"])
                command = ReadCommand.model_validate_json(work["command"])
                try:
                    self._verify(store, other, snapshot, command, pending=pending)
                except ReaderConflict:
                    continue
                reserved.update(overlap)
        return reserved

    @staticmethod
    def _supersede(origin: ReaderJournal, destination: ReaderJournal, targets: tuple[UUID, ...]) -> None:
        """Retire older manual intents per counterpart in the new decision's origin transaction."""
        wanted = set(targets)
        for work in origin.manual_handoffs():
            previous = ReadResult.model_validate_json(work["result"])
            overlap = tuple(uid for uid in previous.pending if uid in wanted)
            op = UUID(work["operation_id"])
            if not overlap or destination.receipt(op, work["command"]):
                continue
            pending = tuple(uid for uid in previous.pending if uid not in wanted)
            receipt = previous.model_copy(update={"pending": pending, "skipped": previous.skipped + overlap})
            origin.finish(op, receipt.model_dump_json(), work["pending"] if pending else None)

    def _write_articles(self, snapshot: Selection, connection: Any) -> ReadResult:
        """Write each distinct authorized article exactly once, without entering a source handler."""
        changed: list[UUID] = []
        unchanged: list[UUID] = []
        is_read = snapshot.intent.action != "unread"
        for uid, version, _, prior in snapshot.articles:
            self.collections.apply_article_read(str(uid), version, is_read, connection=connection)
            (unchanged if prior == is_read else changed).append(uid)
        return ReadResult(changed=tuple(changed), unchanged=tuple(unchanged))

    def apply_linked(self, selection: Selection, is_read: bool, operation_id: UUID) -> ReadResult:
        """Apply a frozen read intent, always loading the authoritative snapshot again."""
        action = selection.intent.action
        if action not in {"read", "unread", "read_and_review"} or is_read != (action != "unread"):
            raise ReaderConflict("reader_selection_mismatch")
        return self.apply(ReadCommand(selection_id=selection.selection_id, operation_id=operation_id, action=action))

    def update_articles(
        self,
        item_ids: list[int],
        is_read: bool,
        *,
        selection_id: UUID | None = None,
        operation_id: UUID | None = None,
        uid: UUID | None = None,
        read_version: int | None = None,
        item_uids: dict[int, UUID] | None = None,
    ) -> ReadResult:
        """Map legacy Collections IDs to verified articles, requiring a preview for multiple copies."""
        unique = list(dict.fromkeys(item_ids))
        if not unique or len(unique) > 5000:
            raise ValueError("invalid_reader_selection_size")
        observed = {unique[0]: uid} if uid is not None else item_uids
        resolved = self.collections.mutation_uids(unique, observed=observed, confirmed=selection_id is not None)
        if len(resolved) != len(unique):
            raise KeyError("content_item_not_found")
        ids = [resolved[item_id] for item_id in unique]
        return self.apply(self._article_command(ids, is_read, selection_id, operation_id, read_version))

    def _article_command(
        self,
        ids: list[UUID],
        is_read: bool,
        selection_id: UUID | None,
        operation_id: UUID | None,
        read_version: int | None = None,
    ) -> ReadCommand:
        """Confirm a direct decision before changing the article or any of its copies."""
        if operation_id is not None and selection_id is None:
            raise ReaderConflict("reader_selection_required")
        intent = SelectionIntent(origin="collections", action="read" if is_read else "unread")
        if selection_id is not None:
            snapshot = Selection.model_validate_json(ReaderState(self.db, None).selection(selection_id))
            if snapshot.intent.origin != "collections" or set(snapshot.intent.explicit_ids) != set(ids):
                raise ReaderConflict("reader_selection_mismatch")
        else:
            snapshot = self.freeze(intent, ids)
        if read_version is not None and [item[1] for item in snapshot.articles] != [read_version]:
            raise ReaderConflict("stale_collection_article")
        if len(snapshot.target_uids) > 1 and selection_id is None:
            raise ConfirmReadCopies(self.preview(snapshot))
        return ReadCommand(
            selection_id=snapshot.selection_id, operation_id=operation_id or uuid4(), action=intent.action
        )

    def save_article(
        self,
        *,
        is_read: bool,
        selection_id: UUID | None,
        operation_id: UUID | None,
        **fields: Any,
    ) -> ContentItemRow:
        """Resolve by URL before an upsert can change provenance, and bind the exact article."""
        existing = self.collections.get_content_item_by_url(fields["canonical_url"])
        if existing is None:
            if selection_id is not None or operation_id is not None:
                raise ReaderConflict("reader_selection_mismatch")
            command = ReadCommand(selection_id=uuid4(), operation_id=uuid4(), action="read" if is_read else "unread")
        else:
            command = self._article_command([UUID(existing.uid)], is_read, selection_id, operation_id)
        result, row = self._commit(command, save_fields=fields, existing=existing)
        if row is None:
            raise ReaderConflict("stale_collection_article")
        row.read_result = result.model_dump(mode="json")
        return row

    def update_entries(self, rows: list[ScrapedItemRow], **patch: Any) -> dict[str, Any]:
        """Preserve legacy scope and observed versions while synchronizing only matched entries."""
        read = patch["is_read"]
        action = "read_and_review" if read and patch.get("reviewed") else "read" if read else "unread"
        snapshot = self.freeze(SelectionIntent(origin="source", action=action), [UUID(row.uid) for row in rows])
        if snapshot.versions != _versions(rows):
            raise ReaderConflict("stale_reader_selection")
        command = ReadCommand(selection_id=snapshot.selection_id, operation_id=uuid4(), action=action)
        result = self.apply(command, legacy=patch)
        entries = set(snapshot.target_uids)
        return {
            "changed": [str(uid) for uid in result.changed if uid in entries],
            "unchanged": [str(uid) for uid in result.unchanged if uid in entries],
            "read_result": result.model_dump(mode="json"),
        }

    def apply(self, command: ReadCommand, *, legacy: dict[str, Any] | None = None) -> ReadResult:
        """Commit the origin and any durable handoff before attempting a separate store."""
        return self._commit(command, legacy=legacy)[0]

    def _commit(
        self,
        command: ReadCommand,
        *,
        legacy: dict[str, Any] | None = None,
        save_fields: dict[str, Any] | None = None,
        existing: ContentItemRow | None = None,
    ) -> tuple[ReadResult, ContentItemRow | None]:
        """Keep article saves, decisions, receipts and pending work in one origin transaction."""
        op = command.operation_id
        serialized = command.model_dump_json()
        saved = None
        with self.db.transaction() as conn:
            seq = next_reader_sequence(self.db, conn, require_ready=False)
            store = ReaderState(self.db, conn)
            with self._articles(conn) as other:
                journal = ReaderJournal(self.collections, other)
                prior = store.receipt(op, serialized) or journal.receipt(op, serialized)
                if prior is not None:
                    return ReadResult.model_validate_json(prior), existing
                if save_fields is not None and existing is None:
                    # An empty guard forbids a match by content hash or a concurrent insert.
                    saved = self.collections.upsert_content_item(
                        **save_fields, selected_article_uid="", connection=other
                    )
                    intent = SelectionIntent(origin="collections", action=command.action)
                    snapshot = self._snapshot(intent, (UUID(saved.uid),), seq, command.selection_id)
                    snapshot, rows = self._resolve(store, other, snapshot)
                else:
                    snapshot = Selection.model_validate_json(store.selection(command.selection_id))
                    rows = self._verify(store, other, snapshot, command)
                    if save_fields is not None and existing is not None:
                        saved = self.collections.upsert_content_item(
                            **save_fields, selected_article_uid=existing.uid, connection=other
                        )
                        if snapshot.links and _article_key(saved.url, saved.canonical_url) != snapshot.articles[0][2]:
                            raise ReaderConflict("stale_collection_article")
                direct = snapshot.intent.origin == "collections"
                shared = self._shared()
                source = ReadResult()
                articles = ReadResult()
                if rows and (not direct or shared):
                    if legacy is not None:
                        source = ReadResult.model_validate(
                            store.apply_flags(rows, operation_id=op, command=serialized, **legacy)
                        )
                    else:
                        source = ReaderService.apply_verified(
                            store,
                            command,
                            rows,
                            local_folder=command.folder_uid if snapshot.intent.tracking_mode == "independent" else None,
                        )
                if direct or shared:
                    articles = self._write_articles(snapshot, other)
                if saved is not None:
                    current = self.collections.get_content_item(saved.id, connection=other)
                    current.is_new, current.content_changed = saved.is_new, saved.content_changed
                    saved = current
                result = _merge(source, articles).model_copy(update={"skipped": snapshot.skipped})
                pending = None
                if not shared and snapshot.links:
                    # Persist the post-commit origin version, retaining the frozen counterpart versions.
                    if direct:
                        updated = tuple(
                            (uid, version + 1, key, command.action == "read")
                            for uid, version, key, _ in snapshot.articles
                        )
                        snapshot = snapshot.model_copy(update={"articles": updated})
                        targets = snapshot.target_uids
                    else:
                        after = self.db.reader_targets(snapshot.target_uids, conn, snapshot.frozen_seq)
                        snapshot = snapshot.model_copy(
                            update={
                                "versions": _versions(after),
                                "local_versions": self._local_versions(store, snapshot, snapshot.target_uids),
                            }
                        )
                        targets = tuple(article[0] for article in snapshot.articles)
                    origin, destination = (journal, store) if direct else (store, journal)
                    self._supersede(origin, destination, targets)
                    pending = snapshot.model_dump_json()
                    result = result.model_copy(update={"pending": targets})
                if direct and (not shared or not rows):
                    journal.record(op, seq, serialized, result.model_dump_json(), pending)
                else:
                    store.finish(op, result.model_dump_json(), pending)
        if pending:
            result = self._attempt(op, direct) or result
        return result, saved

    def _attempt(self, op: UUID, direct: bool) -> ReadResult | None:
        """Leave a failed handoff durable, including after a counterpart already committed."""
        try:
            return self._dispatch(op, direct)
        except _RETRYABLE as exc:
            logger.warning("Reading synchronization deferred ({})", type(exc).__name__)
            return None

    def _dispatch(self, op: UUID, direct: bool) -> ReadResult | None:
        """Authorize the frozen counterpart again and acknowledge only a durable receipt."""
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn, require_ready=False)
            store = ReaderState(self.db, conn)
            with self._articles(conn) as other:
                journal = ReaderJournal(self.collections, other)
                origin, destination = (journal, store) if direct else (store, journal)
                work = origin.pending(op)
                if not work:
                    return None
                if not direct and work["command"] == "filing:" + str(op):
                    from .filing import FilingService

                    return FilingService(self.db, self.collections).dispatch(conn, other, op, work)
                command = ReadCommand.model_validate_json(work["command"])
                snapshot = Selection.model_validate_json(work["pending"])
                initial = ReadResult.model_validate_json(work["result"])
                receipt = destination.receipt(op, work["command"])
                result: ReadResult
                if receipt:
                    result = ReadResult.model_validate_json(receipt)
                else:
                    try:
                        rows = self._verify(store, other, snapshot, command, pending=initial.pending)
                    except ReaderConflict:
                        result = initial.model_copy(
                            update={"skipped": initial.skipped + initial.pending, "pending": ()}
                        )
                    else:
                        if direct:
                            remaining = set(initial.pending)
                            rows = [row for row in rows if UUID(row.uid) in remaining]
                            applied = ReaderService.apply_verified(store, command, rows)
                            result = _merge(initial, applied)
                            store.finish(op, result.model_dump_json())
                        else:
                            applied = self._write_articles(self._remaining(snapshot, initial.pending), other)
                            result = _merge(initial, applied)
                            journal.record(op, snapshot.frozen_seq, work["command"], result.model_dump_json())
            if not direct:
                store.finish(op, result.model_dump_json())
        if direct:
            # Watchlists commits last. A crash before this acknowledgement replays its receipt.
            with self.collections.transaction() as connection:
                ReaderJournal(self.collections, connection).finish(op, result.model_dump_json())
        return result

    def retry_pending(self, limit: int) -> int:
        """Drain a bounded batch without generating a new operation or expanding targets."""
        if limit <= 0:
            return 0
        completed = 0
        remaining = limit
        for direct, db in ((False, self.db), (True, self.collections)):
            if not remaining:
                break
            for op in ReaderJournal(db, None).pending_ids(remaining):
                remaining -= 1
                if self._attempt(op, direct) is not None:
                    completed += 1
        return completed
