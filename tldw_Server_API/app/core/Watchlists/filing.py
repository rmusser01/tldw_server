"""Authorize original arrivals or an explicitly confirmed preview and reverse each contribution once."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from ...api.v1.schemas.smart_folders import FilingAttribution, FilingBatch, Folder, ScanRequest
from ...api.v1.schemas.watchlists_schemas import ReadResult
from ..DB_Management.Collections_DB import CollectionsDatabase
from ..DB_Management.folder_filing import FilingStore, apply_filing_article
from ..DB_Management.smart_folders import FolderConflict, FolderReader, get_folder
from ..DB_Management.watchlist_reader_schema import next_reader_sequence, reader_ready
from ..DB_Management.watchlist_reader_state import ReaderJournal
from ..DB_Management.Watchlists_DB import WatchlistsDatabase
from .delivery import article_key
from .folder_access import rollout_enabled
from .reader_state import Selection
from .reading_sync import ReadingSync, _article_key


def _original(row: dict, folder: Folder, epoch: int) -> bool:
    """Membership alone is insufficient. Require the same uninterrupted delivery and rule."""
    observed = row["observed_seq"] or row["arrival_seq"]
    return bool(
        not row["is_history"]
        and not row["filed"]
        and not row["delayed"]
        and not row["invalidated"]
        and folder.filing_from_seq is not None
        and row["filing_from_seq"] == folder.filing_from_seq
        and row["original_revision"] == folder.rule_revision
        and row["arrival_content_version"] is not None
        and row["original_fields"]
        and row["original_read_version"] is not None
        and observed > max(folder.filing_from_seq, folder.cutoff_seq, row["entered_seq"], epoch)
    )


def _linked(row: dict, article: dict | None) -> bool:
    """Recheck current one-hop provenance using the same canonicalization as ReadingSync."""
    return bool(
        article
        and row["article_key"]
        and row["article_key"] == article_key(row["url"]) == _article_key(article["url"], article["canonical_url"])
    )


def attach_article_filings(owner: int | str, collections: CollectionsDatabase, items: list[Any]) -> None:
    """Show only live contributions to observed read versions on this owner's page."""
    if not rollout_enabled(str(owner)):
        return
    versions = {str(item.uid): item.read_version for item in items if item.uid and item.is_read}
    if versions:
        filing = FilingService(WatchlistsDatabase.for_user(owner), collections)
        live = filing.article_attributions(versions)
        for item in items:
            item.automatic_filings = live.get(str(item.uid), [])


class FilingService:
    """Apply only owner-issued snapshots. Keep human review and folder decisions independent."""

    def __init__(self, db: WatchlistsDatabase, collections: CollectionsDatabase) -> None:
        self.db = db
        self.sync = ReadingSync(db, collections)

    def _articles(self, other: Any, ids: set[str]) -> dict[str, dict]:
        """Lock each distinct Collections identity once in deterministic order."""
        if not ids:
            return {}
        return {row["uid"]: row for row in self.sync.collections.reader_articles(tuple(sorted(ids)), connection=other)}

    def _preview(self, store: FilingStore, folder: Folder, uid: UUID, epoch: int) -> list[dict]:
        """Only full, completed previews of this exact published save can grant authority."""
        scan, targets = store.preview(uid)
        request = ScanRequest.model_validate_json(scan["request"])
        if scan["folder_uid"] != str(folder.uid):
            raise KeyError("preview_not_found")
        if request.authored_revision is not None:
            # A saved HTTP preview may have finished just before a rebuild
            # started or stopped. Check publication again under the write lock.
            current = FolderReader(self.db, store.connection).summary(folder.uid)
            if (
                current["state"] != "completed"
                or not current["rebuilt_at"]
                or request.authored_revision != folder.revision
            ):
                raise FolderConflict("stale_filing_authority")
        if (
            request.mode != "preview"
            or scan["authored_revision"] != folder.revision
            or scan["revision"] != folder.rule_revision
            or scan["scope_version"] != folder.scope_version
            or scan["preference_version"] != store.preference()["version"]
            or scan["cutoff_seq"] < epoch
            or request.draft is not None
        ):
            raise FolderConflict("stale_folder_preview")
        return targets

    def confirm(self, folder_uid: UUID, preview_uid: UUID, *, include_protected: bool = False) -> FilingBatch:
        """Explicitly opt into the complete server-side set, excluding protections by default."""
        return self._commit(folder_uid, preview_uid, None, include_protected)

    def file(self, selection: Selection, *, folder_uid: UUID, preview_uid: UUID | None) -> FilingBatch:
        """Apply a server-owned selection. A client may never add IDs to a preview."""
        return self._commit(folder_uid, preview_uid, selection, False)

    def _commit(self, uid: UUID, preview: UUID | None, selection: Selection | None, protected: bool) -> FilingBatch:
        """Lock owner, current membership and counterparts before starting a contribution."""
        with self.db.transaction() as conn:
            store = FilingStore(self.db, conn)
            store.lock()
            folder = get_folder(self.db, uid, connection=conn)
            if selection:
                saved = Selection.model_validate_json(store.selection(selection.selection_id))
                if (
                    selection != saved
                    or saved.owner != self.db.user_id
                    or saved.intent.action != "read"
                    or saved.intent.origin == "collections"
                    or saved.intent.folder_uid not in (None, uid)
                    or saved.intent.revision not in (None, folder.revision)
                    or selection.expires_at <= datetime.now(timezone.utc)
                    or selection.preference_version != store.preference()["version"]
                ):
                    raise FolderConflict("stale_filing_selection")
            ids = selection.target_uids if selection and not preview else ()
            rows = store.published(uid, ids=ids)
            if selection and {r["entry_uid"] for r in rows} != set(map(str, selection.target_uids)):
                raise FolderConflict("stale_filing_selection")
            with self.sync._articles(conn) as other:
                batch = self._apply(store, other, folder, rows, preview, protected, selection)
        if not self.sync._shared():
            self.sync._attempt(batch, False)
        return self.detail(uid, batch)

    def publish(self, conn: Any, other: Any, folder_uid: UUID, scan_uid: UUID) -> UUID | None:
        """Worker-only. Apply new qualifying arrivals inside the fenced publication transaction."""
        store = FilingStore(self.db, conn)
        if not rollout_enabled(self.db.user_id):
            store.fence_rollout(next_reader_sequence(self.db, conn))
            return None
        folder = get_folder(self.db, folder_uid, connection=conn)
        if not folder.file_on_match or store.boundary(folder_uid)["filing_paused"]:
            return None
        rows = store.published(folder_uid, scan_uid=scan_uid)
        if not rows:
            return None
        return self._apply(store, other, folder, rows, None, False, None)

    def _apply(
        self,
        store: FilingStore,
        other: Any,
        folder: Folder,
        rows: list[dict],
        preview: UUID | None,
        protected: bool,
        selection: Selection | None,
    ) -> UUID:
        """Check authority, original versions, overlap and protection independently per target."""
        fence = store.boundary(folder.uid)
        if (
            fence["processing_paused"]
            or fence["filing_paused"]
            or not folder.file_on_match
            or folder.active_revision != folder.rule_revision
            or any(row["stale"] or row["input_version"] != row["content_version"] for row in rows)
        ):
            raise FolderConflict("stale_filing_authority")
        pref = store.preference()
        epoch = fence["filing_epoch"]
        approved = self._preview(store, folder, preview, epoch) if preview else []
        if preview and [r["entry_uid"] for r in approved] != [r["entry_uid"] for r in rows]:
            raise FolderConflict("stale_folder_preview")
        unified = pref["mode"] == "unified"
        articles = self._articles(
            other, {r["current_article_uid"] for r in rows if unified and r["current_article_uid"]}
        )
        reserved = self.sync.reserved_targets(store, other, {r["entry_uid"] for r in rows}.union(articles))
        seq = next_reader_sequence(self.db, store.connection)
        batch = uuid4()
        targets, deliveries = [], []
        skipped = {}
        links = defaultdict(list)
        selected = {str(e): (str(a), v, k) for e, a, v, k in selection.links} if selection else {}
        for index, row in enumerate(rows):
            uid = row["entry_uid"]
            original = approved[index] if preview else row
            article = articles.get(row["current_article_uid"])
            linked = _linked(row, article)
            aid = article["uid"] if linked and article is not None else None
            version = row["current_link_version"]
            if preview and (
                any(row[key] != original[key] for key in ("source_uid", "period", "content_version"))
                or original["linked_uid"] != row["current_article_uid"]
                or original["link_version"] != version
                or original["article_uid"] != aid
            ):
                raise FolderConflict("stale_folder_preview")
            if selection and selected.get(uid) != ((aid, version, row["article_key"]) if aid else None):
                raise FolderConflict("stale_filing_selection")
            if not preview and not _original(row, folder, epoch):
                skipped[uid] = "already_filed" if row["filed"] else "history"
                continue
            deliveries.append(uid)
            prior = store.contribution(uid, row["current_read_version"])
            source_version = row["current_read_version"]
            original_version = original["read_version"] if preview else row["original_read_version"]
            if uid in reserved:
                skipped[uid] = "manual_pending"
            elif row["current_read_version"] != original_version and not (
                prior and prior["prior_version"] == original_version
            ):
                skipped[uid] = "newer_decision"
            elif not protected and not row["is_read"] and row["read_origin"] == "manual":
                skipped[uid] = "protected"
            elif prior:
                targets.append(
                    (
                        uid,
                        "source",
                        prior["prior_read"],
                        prior["prior_version"],
                        prior["prior_origin"],
                        prior["applied_version"],
                        "[]",
                    )
                )
            elif not row["is_read"]:
                store.source(uid, row["current_read_version"], seq, True, "filing")
                source_version = seq
                targets.append((uid, "source", False, row["current_read_version"], row["read_origin"], seq, "[]"))
            if not aid:
                if unified and row["current_article_uid"]:
                    skipped[row["current_article_uid"]] = "disconnected"
                continue
            if not preview and (
                row["original_preference_version"] != pref["version"]
                or aid != row["original_article_uid"]
                or version != row["original_link_version"]
                or row["original_article_key"] != row["article_key"]
                or row["original_article_version"] is None
            ):
                skipped[aid] = "disconnected"
                continue
            expected = original["article_version"] if preview else row["original_article_version"]
            links[aid].append(
                (uid, version, row["article_key"], source_version, row["input_version"], row["period"], expected)
            )
        writes = []
        for aid, proof in links.items():
            if aid in reserved:
                skipped[aid] = "manual_pending"
                continue
            article = articles[aid]
            current = article["read_version"]
            prior = (
                self._live_contribution(store, other, aid, current) if article["filing_version"] == current else None
            )
            manual = current > 0 and article["filing_version"] != current and article["read_at"] is None
            proof = [p for p in proof if current == p[-1] or (prior and prior["prior_version"] == p[-1])]
            if not proof:
                skipped[aid] = "newer_decision"
                continue
            if manual and not protected:
                skipped[aid] = "protected"
                continue
            if prior:
                targets.append(
                    (
                        aid,
                        "article",
                        prior["prior_read"],
                        prior["prior_version"],
                        prior["prior_origin"],
                        prior["applied_version"],
                        json.dumps(proof),
                    )
                )
            elif article["read_at"] is None:
                targets.append(
                    (aid, "article", False, current, "manual" if manual else None, current + 1, json.dumps(proof))
                )
                writes.append((aid, current, False))
            skipped.pop(aid, None)
        store.create(batch, folder, seq, preview, skipped, targets, deliveries)
        self._record(store, other, batch, batch, seq, True, writes, ReadResult())
        return batch

    def _record(
        self,
        store: FilingStore,
        other: Any,
        batch: UUID,
        op: UUID,
        seq: int,
        is_read: bool,
        writes: list[tuple],
        result: ReadResult,
    ) -> ReadResult:
        """Atomically deliver to the shared store or journal the exact other-store work."""
        pending = None
        if writes:
            if self.sync._shared():
                for uid, version, restore in writes:
                    apply_filing_article(
                        self.sync.collections, other, uid, version, is_read, restore_protection=restore
                    )
                result = result.model_copy(
                    update={"changed": result.changed + tuple(UUID(uid) for uid, _, _ in writes)}
                )
            else:
                pending = json.dumps({"batch": str(batch), "is_read": is_read, "writes": writes})
                store.queue(batch, op, writes)
                result = result.model_copy(update={"pending": tuple(UUID(uid) for uid, _, _ in writes)})
        store.record(op, seq, "filing:" + str(op), result.model_dump_json(), pending)
        return result

    def _allowed(self, store: FilingStore, batch: dict, op: UUID, is_read: bool) -> bool:
        """Revalidate permission for a committed handoff, including a joined clearance."""
        pref = store.preference()
        if pref["mode"] != "unified" or pref["version"] != batch["preference_version"]:
            return False
        if not is_read:
            return bool(batch["undo_uid"] == str(op))
        if not rollout_enabled(self.db.user_id):
            store.fence_rollout(next_reader_sequence(self.db, store.connection))
            return False
        folder_uid = UUID(batch["folder_uid"])
        folder = get_folder(self.db, folder_uid, connection=store.connection)
        fence = store.boundary(folder_uid)
        return (
            not batch["undo_uid"]
            and folder.file_on_match
            and folder.active_revision == folder.rule_revision == batch["revision"]
            and folder.scope_version == batch["scope_version"]
            and not fence["filing_paused"]
            and not fence["processing_paused"]
            and fence["filing_epoch"] < batch["seq"]
        )

    @staticmethod
    def _proof_current(store: FilingStore, folder_uid: UUID, target: dict, article: dict, batch_seq: int) -> bool:
        """Require an unchanged published copy and its exact frozen link and source versions."""
        proof = {p[0]: tuple(p[1:6]) for p in json.loads(target["links"])}
        current = store.published(folder_uid, ids=tuple(map(UUID, proof)))
        return any(
            not r["stale"]
            and r["exception_seq"] < batch_seq
            and not r["invalidated"]
            and r["content_version"] == r["input_version"]
            and r["current_article_uid"] == target["target_uid"]
            and _linked(r, article)
            and proof[r["entry_uid"]]
            == (
                r["current_link_version"],
                r["article_key"],
                r["current_read_version"],
                r["input_version"],
                r["period"],
            )
            for r in current
        )

    def dispatch(self, conn: Any, other: Any, op: UUID, work: dict) -> ReadResult:
        """Deliver the authorized article subset, recovering a receipt after lost acknowledgement."""
        store = FilingStore(self.db, conn)
        journal = ReaderJournal(self.sync.collections, other)
        command = work["command"]
        data = json.loads(work["pending"])
        uid = UUID(data["batch"])
        is_read = data["is_read"]
        initial = ReadResult.model_validate_json(work["result"])
        receipt = journal.receipt(op, command)
        result: ReadResult
        if receipt:
            result = ReadResult.model_validate_json(receipt)
        else:
            try:
                batch = store.batch(uid)
            except KeyError:
                result = initial.model_copy(update={"pending": (), "skipped": initial.skipped + initial.pending})
                store.finish(op, result.model_dump_json())
                return result
            folder_uid = UUID(batch["folder_uid"])
            valid = self._allowed(store, batch, op, is_read)
            targets = {t["target_uid"]: t for t in store.targets(uid)}
            articles = self._articles(other, {key for key, _, _ in data["writes"]}) if valid else {}
            reserved = self.sync.reserved_targets(store, other, set(articles))
            changed, skipped = list(initial.changed), list(initial.skipped)
            unchanged = list(initial.unchanged)
            for key, version, restore in data["writes"]:
                article = articles.get(key)
                target = targets[key]
                if not valid or key in reserved or not article or not self._connected(store, target, article):
                    skipped.append(UUID(key))
                    continue
                if is_read:
                    if not self._proof_current(store, folder_uid, target, article, batch["seq"]):
                        skipped.append(UUID(key))
                        continue
                elif self._keep_read(store, other, target):
                    skipped.append(UUID(key))
                    continue
                if version != article["read_version"]:
                    # A concurrent, verified filing may already have cleared
                    # the same unread article while this handoff was deferred.
                    prior = None
                    current = article["read_version"]
                    if (
                        is_read
                        and current == target["applied_version"]
                        and current == article["filing_version"]
                        and article["read_at"] is not None
                    ):
                        prior = self._live_contribution(store, other, key, current)
                    if prior and prior["prior_version"] == version:
                        unchanged.append(UUID(key))
                    else:
                        skipped.append(UUID(key))
                    continue
                apply_filing_article(self.sync.collections, other, key, version, is_read, restore_protection=restore)
                changed.append(UUID(key))
            result = ReadResult(changed=changed, unchanged=unchanged, skipped=skipped)
            journal.record(op, batch["seq"], command, result.model_dump_json())
        store.acknowledge(uid, op)
        for failed in set(initial.pending).intersection(result.skipped):
            store.skip(uid, str(failed), "stale_handoff")
        store.finish(op, result.model_dump_json())
        return result

    def _keep_read(self, store: FilingStore, other: Any, target: dict) -> bool:
        """Before restoring, resolve competing receipts for this unreserved target alone."""
        key, version = target["target_uid"], target["applied_version"]
        if target["prior_read"] or self._live_contribution(store, other, key, version):
            return True
        if target["kind"] != "article":
            return False
        pending = store.competing(key, version)
        if not pending:
            return False
        article = self._articles(other, {key}).get(key)
        if (
            not article
            or article["read_at"] is None
            or article["read_version"] != version
            or article["filing_version"] != version
        ):
            return False
        journal = ReaderJournal(self.sync.collections, other)
        for candidate in pending:
            op = UUID(candidate["batch_uid"])
            work = store.pending(op)
            if not work or work["command"] != "filing:" + str(op):
                continue
            if journal.receipt(op, work["command"]):
                # A committed destination receipt is authoritative after a lost acknowledgement.
                self.dispatch(store.connection, other, op, work)
                continue
            data = json.loads(work["pending"])
            if (
                data["batch"] != str(op)
                or not data["is_read"]
                or candidate["prior_version"] != target["prior_version"]
                or [key, target["prior_version"], False] not in data["writes"]
                or not self._allowed(store, candidate, op, True)
                or not self._proof_current(store, UUID(candidate["folder_uid"]), candidate, article, candidate["seq"])
            ):
                continue
            # The article is already read. Settle only this entry in the origin
            # receipt, leaving all other writes to the ordinary retry path.
            initial = ReadResult.model_validate_json(work["result"])
            result = initial.model_copy(
                update={
                    "pending": tuple(t for t in initial.pending if t != UUID(key)),
                    "unchanged": initial.unchanged + (UUID(key),),
                }
            )
            data["writes"] = [write for write in data["writes"] if write[0] != key]
            store.join_competitor(op, key)
            store.finish(op, result.model_dump_json(), json.dumps(data) if data["writes"] else None)
        return bool(self._live_contribution(store, other, key, version))

    def _live_contribution(self, store: FilingStore, other: Any, uid: str, version: int) -> dict | None:
        """An expired link cannot prevent a different, still-authorized undo."""
        while prior := store.contribution(uid, version):
            if prior["kind"] == "source":
                return prior
            reason = self._invalid(store, prior, prior, other)
            if not reason:
                return prior
            store.skip(UUID(prior["batch_uid"]), uid, reason)
        return None

    def _invalid(self, store: FilingStore, batch: dict, target: dict, other: Any) -> str | None:
        """Refuse superseded, deleted or disconnected targets without disturbing the others."""
        uid = target["target_uid"]
        if target["reason"]:
            return str(target["reason"])
        if target["kind"] == "source":
            current = store.retained(uid)
            if not current:
                return "expired"
        else:
            pref = store.preference()
            if pref["mode"] != "unified" or pref["version"] != batch["preference_version"]:
                return "preference_changed"
            current = self._articles(other, {uid}).get(uid)
            if not current:
                return "deleted"
            if current["filing_version"] != current["read_version"]:
                return "newer_decision"
            if not self._connected(store, target, current):
                return "disconnected"
        return None if current["read_version"] == target["applied_version"] else "newer_decision"

    @staticmethod
    def _connected(store: FilingStore, target: dict, article: dict) -> bool:
        """At least one of the originally authorized links must still verify."""
        return target["target_uid"] == article["uid"] and _article_key(
            article["url"], article["canonical_url"]
        ) in store.linked_keys(target)

    def article_attributions(self, versions: dict[str, int]) -> dict[str, list[FilingAttribution]]:
        """Expose only current automatic article decisions with still-verifiable one-hop links."""
        result: dict[str, list[FilingAttribution]] = defaultdict(list)
        if not versions or not rollout_enabled(self.db.user_id):
            return result
        with self.db.transaction() as conn:
            if not reader_ready(self.db, connection=conn):
                return result
            store = FilingStore(self.db, conn)
            store.lock()
            pref = store.preference()
            if pref["mode"] != "unified":
                return result
            rows = store.article_contributions(list(versions))
            if not rows:
                return result
            with self.sync._articles(conn) as other:
                articles = self._articles(other, {row["target_uid"] for row in rows})
                for row in rows:
                    uid = row["target_uid"]
                    article = articles.get(uid)
                    if (
                        article
                        and article["read_at"] is not None
                        and row["preference_version"] == pref["version"]
                        and versions[uid]
                        == row["applied_version"]
                        == article["read_version"]
                        == article["filing_version"]
                        and self._connected(store, row, article)
                    ):
                        result[uid].append(FilingAttribution(folder_name=json.loads(row["definition"])["name"], **row))
        return result

    def _describe(
        self, store: FilingStore, other: Any, batch: dict, *, limit: int = 100, offset: int = 0
    ) -> FilingBatch:
        """Report original counts separately from current undo eligibility."""
        uid = UUID(batch["uid"])
        targets = store.targets(uid, limit=limit, offset=offset)
        counts = store.target_counts(uid)
        end = offset + len(targets)
        outstanding = []
        skipped = {}
        eligible = []
        for target in targets:
            key = target["target_uid"]
            if target["reason"]:
                skipped[key] = target["reason"]
            elif target["pending_uid"]:
                outstanding.append(key)
            elif not batch["undo_uid"]:
                reason = self._invalid(store, batch, target, other)
                if reason:
                    skipped[key] = reason
                else:
                    eligible.append(key)
        entries = [t["target_uid"] for t in targets if t["kind"] == "source"]
        articles = [t["target_uid"] for t in targets if t["kind"] == "article"]
        return FilingBatch(
            uid=uid,
            folder_uid=batch["folder_uid"],
            revision=batch["revision"],
            created_at=batch["created_at"],
            source_count=counts["sources"],
            article_count=counts["articles"],
            target_count=counts["targets"],
            pending_count=counts["pending"],
            affected=store.affected(targets, self.sync.collections, other),
            skipped_count=counts["skipped"],
            next_offset=end if end < counts["targets"] else None,
            entry_uids=entries,
            article_uids=articles,
            eligible=eligible,
            skipped=skipped,
            pending=outstanding,
            undone=batch["undo_uid"] is not None,
        )

    def history(self, folder_uid: UUID, *, limit: int = 20, offset: int = 0) -> list[FilingBatch]:
        """Read a bounded page of the current owner's automatic history."""
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("invalid_filing_page")
        with self.db.transaction() as conn:
            store = FilingStore(self.db, conn)
            store.lock()
            store.boundary(folder_uid)
            with self.sync._articles(conn) as other:
                return [
                    self._describe(store, other, row, limit=100) for row in store.history(folder_uid, limit, offset)
                ]

    def detail(self, folder_uid: UUID, batch_uid: UUID, *, limit: int = 100, offset: int = 0) -> FilingBatch:
        """Resolve one owner- and folder-bound history item."""
        if offset < 0 or not 1 <= limit <= 500:
            raise ValueError("invalid_filing_page")
        with self.db.transaction() as conn:
            store = FilingStore(self.db, conn)
            store.lock()
            with self.sync._articles(conn) as other:
                return self._describe(store, other, store.batch(batch_uid, folder_uid), limit=limit, offset=offset)

    def undo(self, batch_uid: UUID, *, folder_uid: UUID | None = None) -> ReadResult:
        """Release just this contribution. Replay never restores a target twice."""
        with self.db.transaction() as conn:
            store = FilingStore(self.db, conn)
            store.lock()
            batch = store.batch(batch_uid, folder_uid)
            if batch["undo_uid"]:
                return ReadResult()
            op = uuid4()
            seq = next_reader_sequence(self.db, conn)
            store.end(batch_uid, op)
            writes, changed, unchanged, skipped = [], [], [], []
            with self.sync._articles(conn) as other:
                targets = store.targets(batch_uid)
                reserved = self.sync.reserved_targets(store, other, {t["target_uid"] for t in targets})
                for target in targets:
                    uid = target["target_uid"]
                    version = target["applied_version"]
                    reason = "manual_pending" if uid in reserved else self._invalid(store, batch, target, other)
                    if reason:
                        store.skip(batch_uid, uid, reason)
                        skipped.append(UUID(uid))
                    elif self._keep_read(store, other, target):
                        unchanged.append(UUID(uid))
                    elif target["kind"] == "source":
                        store.source(uid, version, seq, False, target["prior_origin"])
                        changed.append(UUID(uid))
                    else:
                        writes.append((uid, version, target["prior_origin"] == "manual"))
                result = self._record(
                    store,
                    other,
                    batch_uid,
                    op,
                    seq,
                    False,
                    writes,
                    ReadResult(changed=changed, unchanged=unchanged, skipped=skipped),
                )
        if result.pending:
            result = self.sync._attempt(op, False) or result
        return result
