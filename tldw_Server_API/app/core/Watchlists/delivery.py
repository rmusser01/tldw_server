"""Durable feed registration shared by WebSub, scheduled polling and recovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from loguru import logger

from ..DB_Management.backends.base import DatabaseError
from ..DB_Management.content_backend import backend_target_key
from ..DB_Management.watchlist_deliveries import DeliveryRepository
from ..DB_Management.watchlist_reader_schema import backfill_reader, next_reader_sequence, reader_ready
from .filters import evaluate_filters, normalize_filters

if TYPE_CHECKING:
    from ..DB_Management.Collections_DB import CollectionsDatabase, ContentItemRow
    from ..DB_Management.Watchlists_DB import ScrapedItemRow, SourceRow, WatchlistsDatabase, WebSubRow

_TRACKERS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "utm_source_platform",
        "utm_creative_format",
        "fbclid",
        "gclid",
        "gclsrc",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "twclid",
        "igshid",
    }
)
MAX_PUSH_BYTES = 1024 * 1024
MAX_PUSH_ITEMS = 500
DELIVERY_ERRORS = (DatabaseError, RuntimeError, OSError, TypeError, ValueError, LookupError, OverflowError)


def article_key(url: str | None) -> str | None:
    """Normalize HTTP authority and known trackers only, preserving opaque URL components."""
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url) or "\\" in url:
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return None
        # HTTP reg-names include local aliases and escaped octets. Only exact
        # grouping needs stronger evidence about DNS labels and IP literals.
        if parts.netloc.endswith(":") or re.search(r'[<>"^{}|\x60\x7f]|%(?![0-9a-fA-F]{2})', parts.hostname):
            return None
        port = parts.port
        authority = parts.netloc.rsplit(":", 1)[0] if port is not None else parts.netloc
        hostname = parts.hostname.lower()
        if authority.lower() != (f"[{hostname}]" if ":" in hostname else hostname):
            return None
    except ValueError:
        return None
    host = parts.netloc.lower()
    if (parts.scheme, port) in {("http", 80), ("https", 443)}:
        host = host.rsplit(":", 1)[0]
    query = [pair for pair in parts.query.split("&") if pair.partition("=")[0].lower() not in _TRACKERS]
    key = f"{parts.scheme}://{host}{parts.path}"
    if query and "?" in url.partition("#")[0]:
        key += "?" + "&".join(query)
    if "#" in url:
        key += "#" + parts.fragment
    return key


def _identity(candidate: dict[str, Any]) -> tuple[str, str, str | None]:
    """Keep GUID and URL namespaces disjoint and bound indexed key size."""
    canonical = article_key(candidate.get("url") or candidate.get("link"))
    guid = str(candidate.get("guid") or "").strip()
    raw = guid or canonical or str(uuid4())
    key = ("guid:" if guid else "url:") + hashlib.sha256(raw.encode()).hexdigest()
    return key, raw if len(raw.encode()) <= 1800 else key, canonical


def history_key(candidate: dict[str, Any]) -> str | None:
    """Use the same typed identity and URL evidence for decided and incoming archive items."""
    key, _, canonical = _identity(candidate)
    return _history_boundary(key, canonical)


def _history_boundary(key: str, canonical: str | None) -> str | None:
    """Disambiguate recycled GUIDs without deriving the identity twice."""
    if not canonical:
        return None
    if key.startswith("guid:"):
        return key + ":url:" + hashlib.sha256(canonical.encode()).hexdigest()
    return key


@dataclass(frozen=True)
class DeliveryIdentity:
    """A candidate's stable identity and any prior accepted occurrence."""

    key: str
    item_key: str
    canonical: str | None
    boundary: str | None
    entry: dict[str, Any] | None
    legacy: dict[str, Any] | None
    unlinked: bool


def resolve_delivery(repo: DeliveryRepository, source_uid: str, candidate: dict[str, Any]) -> DeliveryIdentity | None:
    """Use the same occurrence and expiry evidence when ranking and consuming a batch."""
    key, item_key, canonical = _identity(candidate)
    boundary = _history_boundary(key, canonical)
    entry = repo.occurrence(source_uid, key)
    recycled = False
    if boundary and key.startswith("guid:"):
        recycled = (entry is not None and article_key(entry["url"]) != canonical) or repo.guid_conflict(
            source_uid, key, boundary
        )
        if recycled:
            key = item_key = boundary
            entry = repo.occurrence(source_uid, key)
    expiry = repo.expiry_match(source_uid, key, url=canonical)
    if expiry == "delivery":
        return None
    if expiry == "legacy_url" and not entry:
        # A new GUID sharing an old URL has no safe Collections counterpart.
        # An accepted occurrence's own seen marker must not suppress its next replay.
        if not key.startswith("guid:") or repo.seen_item(source_uid, item_key):
            return None
    unlinked = recycled or expiry == "legacy_url"
    legacy = None
    if canonical and not entry and not unlinked:
        legacy = repo.legacy_occurrence(source_uid, candidate.get("url") or candidate["link"])
    return DeliveryIdentity(key, item_key, canonical, boundary, entry, legacy, unlinked)


def _direct_default(owner: int) -> bool:
    """Resolve a synchronous registration without moving the server's PostgreSQL pool to another loop."""
    from .pipeline import owner_require_include_default

    async def resolve() -> bool:
        return await owner_require_include_default(owner, direct=True)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(resolve())
    from anyio.from_thread import start_blocking_portal

    with start_blocking_portal() as portal:
        return bool(portal.call(resolve))


def stage_push(
    db: WatchlistsDatabase, sub: WebSubRow, items: list[dict[str, Any]], *, require_include: bool | None = None
) -> list[str]:
    """Commit signed input under the subscription's immutable identity before acknowledgment."""
    if len(items) > MAX_PUSH_ITEMS or len(json.dumps(items).encode()) > MAX_PUSH_BYTES * 2:
        raise ValueError("push_too_large")
    if sub.user_id != db.user_id:
        raise KeyError("subscription_not_active")
    if not sub.uid and not sub.source_uid:
        # The authenticated read-only lookup can precede this store's first schema upgrade.
        # Resolve only the exact signed subscription, never a successor for the same feed.
        current = db.get_websub_subscription_by_token(sub.callback_token)
        if not current or any(
            getattr(current, field) != getattr(sub, field)
            for field in ("id", "user_id", "source_id", "topic_url", "created_at", "secret")
        ):
            raise KeyError("subscription_not_active")
        sub = current
    if not sub.uid or not sub.source_uid:
        raise KeyError("subscription_not_active")
    if require_include is None:
        require_include = _direct_default(int(db.user_id))
    with db.transaction() as conn:
        repo = DeliveryRepository(db, conn)
        source = repo.source(sub.source_uid)
        if not source or source.id != sub.source_id:
            raise KeyError("source_not_found")
        return repo.stage(
            source,
            items,
            subscription_uid=sub.uid,
            monitor_uid=None,
            run_id=None,
            origin="feed",
            require_include=require_include,
            validators=None,
        )


def _decision(job: dict[str, Any], candidate: dict[str, Any], require_include: bool) -> str:
    """Use the polling rules, including include-only gating, for every monitor."""
    settings = json.loads(job["job_filters_json"] or "{}")
    filters = normalize_filters(settings)
    if isinstance(settings, dict):
        require_include = bool(settings.get("require_include", require_include))
    decision, _ = evaluate_filters(filters, {**candidate, "published_at": candidate.get("published"), "content": None})
    if decision != "include" and require_include and any(f["action"] == "include" for f in filters):
        return "exclude"
    return decision or "include"


@dataclass
class DeliveryResult:
    """The accepted UID and the current monitor's first reportable result."""

    entry_uid: UUID | None = None
    item: ScrapedItemRow | None = None
    article: ContentItemRow | None = None


class DeliveryService:
    """Register durable candidates, retry incomplete commits and enforce owner isolation."""

    def __init__(self, db: WatchlistsDatabase, collections: CollectionsDatabase) -> None:
        if str(db.user_id) != str(collections.user_id):
            raise ValueError("delivery_owner_mismatch")
        self.db = db
        self.collections = collections

    def _collections_transaction(self, conn: Any) -> Any:
        """Share the transaction on a common target, otherwise use idempotent writes."""
        watch = self.db.backend
        other = self.collections.backend
        target = backend_target_key(watch)
        if watch is other or (target and backend_target_key(other) == target):
            return nullcontext(conn)
        return self.collections.transaction()

    def migrate(self, *, limit: int = 100) -> bool:
        """Run a bounded backfill step. Staged work waits for the final locked check."""
        if limit <= 0:
            raise ValueError("reader_batch_limit_must_be_positive")
        if not reader_ready(self.db) and (backfill_reader(self.db, limit=limit) or not reader_ready(self.db)):
            return False
        if DeliveryRepository(self.db, None).migrated():
            return True
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn)
            repo = DeliveryRepository(self.db, conn)
            with self._collections_transaction(conn) as connection:
                batch = repo.legacy_batch(self.collections, connection, limit)
                unresolved = sum(not self._restore_push(repo, row) for row in batch)
                repo.advance(batch[-1]["id"] if batch else 0, unresolved, len(batch) < limit)
        return len(batch) < limit

    def _restore_push(self, repo: DeliveryRepository, row: dict[str, Any]) -> bool:
        """Reconcile only independently attested WebSub articles. No remote work."""
        try:
            meta = json.loads(row["metadata_json"])
        except (ValueError, TypeError):
            return False
        if (
            not isinstance(meta, dict)
            or meta.get("websub_push") is not True
            or meta.get("source_id") != row["source_id"]
        ):
            return False
        candidate = {
            "url": row["url"],
            "guid": meta.get("guid"),
            "title": row["title"],
            "summary": row["summary"],
            "published": row["published_at"],
            "created_at": row["created_at"],
        }
        key, item_key, canonical = _identity(candidate)
        if not canonical or canonical != article_key(row["canonical_url"]):
            return False
        source = repo.legacy_source(row, item_key)
        if not source or repo.expiry_match(source.uid, key, url=canonical) or repo.occurrence(source.uid, key):
            return False
        seq = next_reader_sequence(self.db, repo.conn)
        entry = repo.record(source, {"run_id": None}, candidate, key=key, status="ingested", seq=seq, tags=source.tags)
        repo.historical_read(entry["uid"], bool(row["read_at"] or row["status"] == "read"))
        repo.publish(source, entry, row["uid"], canonical, item_key, history=True, observed=seq)
        self._retain(repo, source)
        return True

    def register(self, source_uid: UUID, candidate: dict[str, Any], *, monitor_uid: UUID | None) -> UUID | None:
        """Return a stable accepted entry UID, retaining failed inputs for replay."""
        require_include = _direct_default(int(self.db.user_id))
        with self.db.transaction() as conn:
            repo = DeliveryRepository(self.db, conn)
            source = repo.source(str(source_uid))
            if not source:
                return None
            sub = None if monitor_uid else repo.subscription(source.uid)
            if not monitor_uid and not sub:
                return None
            ids = repo.stage(
                source,
                [candidate],
                subscription_uid=sub,
                monitor_uid=str(monitor_uid) if monitor_uid else None,
                run_id=None,
                origin="feed",
                require_include=require_include,
                validators=None,
            )
        return self.consume(ids[0]).entry_uid

    @asynccontextmanager
    async def live_poll(self, run_id: int, monitor_uid: str) -> AsyncIterator[None]:
        """Renew the claim while optional network and media work is in flight."""
        repo = DeliveryRepository(self.db, None)
        done = asyncio.Event()

        async def renew() -> None:
            """A stopped process leaves a bounded delay before another consumer may take over."""
            while not done.is_set():
                try:
                    await asyncio.wait_for(done.wait(), timeout=20)
                except TimeoutError:
                    await asyncio.to_thread(repo.claim_poll, run_id, monitor_uid)

        await asyncio.to_thread(repo.claim_poll, run_id, monitor_uid)
        renewal = asyncio.create_task(renew())
        try:
            yield
        finally:
            done.set()
            try:
                await renewal
            finally:
                await asyncio.to_thread(repo.claim_poll, run_id, monitor_uid, release=True)

    def needs_enrichment(self, source_uid: str, candidate: dict[str, Any], *, media: bool) -> bool:
        """Skip external work only when the same retained delivery is already complete."""
        identity = resolve_delivery(DeliveryRepository(self.db, None), source_uid, candidate)
        if not identity:
            return False
        entry = identity.entry or identity.legacy
        return not entry or not entry["has_content"] or (media and not entry["media_id"])

    def stage_poll(
        self,
        source: SourceRow,
        items: list[dict[str, Any]],
        *,
        monitor_uid: str,
        run_id: int,
        origin: str,
        require_include: bool,
        response: dict[str, Any],
    ) -> list[str]:
        """Stage one response and every covering monitor before advancing the validator."""
        with self.db.transaction() as conn:
            return DeliveryRepository(self.db, conn).stage(
                source,
                items,
                subscription_uid=None,
                monitor_uid=monitor_uid,
                run_id=run_id,
                origin=origin,
                require_include=require_include,
                validators=response,
            )

    def seen_keys(self, source_uid: str, monitor_uid: str, limit: int) -> list[str]:
        """Read a bounded set of decided keys for one monitor."""
        return DeliveryRepository(self.db, None).seen_keys(source_uid, monitor_uid, limit)

    def recover(self, *, limit: int = 100, source_uid: str | None = None) -> int:
        """Replay pending work in a bounded batch, even after a restart or 304."""
        if limit <= 0 or not self.migrate(limit=limit):
            return 0
        ids = DeliveryRepository(self.db, None).pending(limit, source_uid)
        count = 0
        for uid in ids:
            try:
                self.consume(uid, recovery=True)
                count += 1
            except DELIVERY_ERRORS as exc:
                logger.warning("Feed delivery postponed ({})", type(exc).__name__)
        return count

    def conditional_poll(
        self, source: SourceRow, *, monitor_uid: str, job_id: int, run_id: int, limit: int = 100
    ) -> list[ScrapedItemRow]:
        """Finish pending inputs and attach the current monitor's previously accepted outputs."""
        self.recover(limit=limit, source_uid=source.uid)
        if not DeliveryRepository(self.db, None).migrated():
            return []
        work = {"monitor_uid": monitor_uid, "run_id": run_id}
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn)
            repo = DeliveryRepository(self.db, conn)
            live = repo.source(source.uid)
            if not live or monitor_uid not in repo.monitors(live):
                return []
            actual = self.db._require_live_run(conn, run_id, job_id=job_id, source_id=source.id, source_uid=source.uid)
            if actual != monitor_uid:
                return []
            self._retain(repo, live)
            ids = [
                row["id"]
                for row in repo.unreported(source.uid, monitor_uid, limit)
                if repo.poll(work, row["uid"], job_id)
            ]
        return [self._report(item_id, work, job_id) for item_id in ids]

    def _report(self, item_id: int, work: dict[str, Any], job_id: int) -> ScrapedItemRow:
        """Project the accepting run before applying the existing noncritical alert hook."""
        from .pipeline import evaluate_content_alert_rules_for_item

        item = replace(self.db.get_item(item_id), run_id=work["run_id"], job_id=job_id, monitor_uid=work["monitor_uid"])
        try:
            job = self.db.get_job(job_id)
            if job.uid == work["monitor_uid"] and job.watchlist_id:
                evaluate_content_alert_rules_for_item(self.db, watchlist_id=job.watchlist_id, item=item)
        except DELIVERY_ERRORS as exc:
            logger.warning("Watchlist delivery alert skipped ({})", type(exc).__name__)
        return item

    def consume(self, uid: str, *, enrichment: dict[str, Any] | None = None, recovery: bool = False) -> DeliveryResult:
        """Commit an occurrence, links, diagnostics, event and seen key exactly once."""
        if not self.migrate():
            return DeliveryResult()
        try:
            with self.db.transaction() as conn:
                seq = next_reader_sequence(self.db, conn)
                repo = DeliveryRepository(self.db, conn)
                with repo.take(uid, recovery=recovery) as work:
                    if not work or work["expires_at"] <= datetime.now(timezone.utc).isoformat():
                        return DeliveryResult()
                    source = repo.source(work["source_uid"])
                    if not source or repo.stale(source.uid, work["started_seq"]):
                        return DeliveryResult()
                    if work["subscription_uid"] and not repo.subscription(
                        source.uid, work["subscription_uid"], monitored="" not in json.loads(work["monitors"])
                    ):
                        return DeliveryResult()
                    result, output_id, job_id = self._accept(repo, source, work, seq, enrichment or {}, recovery)
                    if result.entry_uid:
                        self.db.request_folder_dispatch()
            if output_id and job_id:
                result.item = self._report(output_id, work, job_id)
            return result
        except Exception:
            DeliveryRepository(self.db, None).retry(uid)
            raise

    def _accept(
        self,
        repo: DeliveryRepository,
        source: SourceRow,
        work: dict[str, Any],
        seq: int,
        enrichment: dict[str, Any],
        recovery: bool,
    ) -> tuple[DeliveryResult, int | None, int | None]:
        """Account for every still-authorized monitor, then persist one accepted entry."""
        from .pipeline import _sanitize_feed_html

        empty = (DeliveryResult(), None, None)
        candidate = json.loads(work["candidate"])
        identity = resolve_delivery(repo, source.uid, candidate)
        if not identity:
            return empty
        key, item_key, canonical = identity.key, identity.item_key, identity.canonical
        entry = identity.entry
        candidate["url"] = candidate.get("url") or candidate.get("link")
        jobs = repo.monitors(source)
        caller = work["monitor_uid"]
        poll = None
        if work["run_id"]:
            poll = repo.poll_job(work, source)
            if poll:
                jobs[caller] = poll
            else:
                # The shared validator advanced for all monitors. Cancellation
                # withdraws only the initiating monitor and its run output.
                jobs.pop(caller, None)
        decisions = {}
        for uid in json.loads(work["monitors"]):
            if uid == "" and not jobs and work["subscription_uid"]:
                decisions[uid] = "include"
            elif uid == "paused":
                decisions[uid] = "paused"
            elif (
                uid in jobs
                and (jobs[uid]["active"] or (poll and uid == caller))
                and not repo.stale(uid, work["started_seq"])
            ):
                decisions[uid] = _decision(jobs[uid], candidate, work["require_include"])
        if not decisions:
            return empty
        if not canonical:
            decisions = dict.fromkeys(decisions, "incomplete")
        allowed = {"include", "flag"}
        report = poll and decisions.get(caller) in allowed
        if report:
            candidate.update(enrichment)
        candidate["summary"] = _sanitize_feed_html(candidate.get("summary"))
        candidate["content"] = _sanitize_feed_html(candidate.get("content"))
        tags = list(source.tags)
        if "flag" in decisions.values() and "flagged" not in tags:
            tags.append("flagged")
        previous = repo.first_observation(source.uid, key)
        historical = previous is not None or (
            not entry and (repo.seen_item(source.uid, item_key) or repo.unresolved_article(source, candidate["url"]))
        )
        observed = previous or work["started_seq"]
        article = None
        output_id = None
        accepted_url = canonical if allowed.intersection(decisions.values()) else None
        if accepted_url:
            new_entry = entry is None
            migrated = identity.legacy is not None
            if identity.legacy is not None:
                entry = identity.legacy
                repo.adopt_legacy(source.uid, key, entry)
                observed = entry["arrival_seq"]
            if not identity.unlinked and not repo.ambiguous(source.uid, key, accepted_url):
                with self._collections_transaction(repo.conn) as connection:
                    article = self.collections.upsert_feed_item(
                        connection=connection,
                        source_id=source.id,
                        source_uid=source.uid,
                        origin=work["origin"],
                        url=candidate["url"],
                        canonical=accepted_url,
                        candidate=candidate,
                        expected_article_uid=entry.get("article_uid") if entry else None,
                        # A push or a poll may contain just the teaser for an enriched occurrence.
                        preserve_content=bool(
                            entry and entry["has_content"] and not (report and enrichment.get("content"))
                        ),
                        tags=tags,
                        job_id=poll["id"] if poll and report else None,
                        run_id=work["run_id"] if report else None,
                    )
            if not entry:
                entry = repo.record(
                    source,
                    work if report else {"run_id": None},
                    candidate,
                    key=key,
                    status="ingested",
                    seq=seq,
                    tags=tags,
                )
            else:
                repo.enrich(entry["uid"], candidate)
        # Restored poll provenance needs the monitor's decision to check the
        # pre-existing seen marker before publish refreshes it.
        repo.decide(
            source.uid, key, item_key, decisions, seq, observed, entry["uid"] if entry else None, identity.boundary
        )
        if accepted_url and entry is not None:
            if poll and report and repo.poll(work, entry["uid"], poll["id"]):
                output_id = entry["id"]
            if new_entry and not migrated and work["batch_seq"] is not None:
                repo.position_new_entry(
                    source.uid,
                    entry["uid"],
                    work["batch_seq"],
                    work["ordinal"],
                    archive=bool(candidate.get("is_history")),
                )
            repo.publish(
                source,
                entry,
                article.uid if article else None,
                accepted_url,
                item_key,
                history=bool(migrated or candidate.get("is_history") or historical or recovery or work["attempts"] > 0),
                observed=observed,
                new_entry=new_entry,
                article_version=article.read_version if article else None,
                batch_seq=None if migrated else work["batch_seq"],
                ordinal=work["ordinal"],
            )
        if poll and not output_id:
            repo.record(
                source,
                work,
                candidate,
                key="diagnostic:" + str(uuid4()),
                status="duplicate" if report else "filtered",
                seq=next_reader_sequence(self.db, repo.conn),
                tags=tags,
            )
        if accepted_url:
            self._retain(repo, source)
            if output_id and repo.expiry_match(source.uid, key):
                # A tail item beyond a count cap is already gone. It has no
                # remaining report target and must not abort the rest of the run.
                return empty
        return (
            DeliveryResult(UUID(entry["uid"]) if accepted_url and entry is not None else None, article=article),
            output_id,
            poll["id"] if poll else None,
        )

    def retire_sources(self, *, limit: int) -> None:
        """Recheck live and reversible identities under the owner lock before physical removal."""
        with self.db.transaction() as conn:
            next_reader_sequence(self.db, conn, require_ready=False)
            repo = DeliveryRepository(self.db, conn)
            sources = repo.retired_sources(min(10, limit))
            for uid in sources:
                self._expire_articles(repo, repo.retire(uid, max(1, limit // len(sources))))

    def retain_idle(self, feeds: list[dict[str, Any]], *, limit: int) -> None:
        """Apply age and count limits independently of polling, bounding deletions per tick."""
        for feed in feeds[:limit]:
            try:
                with self.db.transaction() as conn:
                    next_reader_sequence(self.db, conn)
                    repo = DeliveryRepository(self.db, conn)
                    source = repo.source(feed["uid"], retention=True)
                    if source:
                        self._retain(repo, source, limit=max(1, limit // len(feeds)))
            except DELIVERY_ERRORS as exc:
                logger.warning("Feed retention postponed ({})", type(exc).__name__)
            DeliveryRepository(self.db, None).advance_retention(feed["id"])

    def _retain(self, repo: DeliveryRepository, source: SourceRow, *, limit: int = 250) -> None:
        """Apply source settings after each successful acceptance, including push-only feeds."""
        from .pipeline import _FEED_RETENTION_DAYS, _FEED_RETENTION_MAX_ITEMS

        try:
            settings = json.loads(source.settings_json or "{}")
            retention = settings.get("retention", {}) if isinstance(settings, dict) else None
            if not isinstance(retention, dict):
                raise ValueError("invalid_retention")
            for name in ("max_items", "retention_days"):
                value = retention.get(name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, str))):
                    raise ValueError("invalid_retention_limit")
            maximum = int(retention.get("max_items") or _FEED_RETENTION_MAX_ITEMS or 0)
            days = int(retention.get("retention_days") or _FEED_RETENTION_DAYS or 0)
            if not 0 <= maximum < 2**63 or not 0 <= days < datetime.now(timezone.utc).toordinal():
                raise ValueError("retention_limit_out_of_range")
        except (TypeError, ValueError, OverflowError):
            logger.warning("Skipping malformed feed retention limits")
            return
        if maximum <= 0 and days <= 0:
            return
        orphaned = repo.expire(source.uid, maximum=maximum, days=days, limit=limit)
        self._expire_articles(repo, orphaned)

    def _expire_articles(self, repo: DeliveryRepository, orphaned: list[dict[str, Any]]) -> None:
        """Collections additionally verifies favorites, notes and personal references."""
        if orphaned:
            with self._collections_transaction(repo.conn) as connection:
                for row in orphaned:
                    self.collections.expire_feed_item(row["article_uid"], row["article_key"], connection=connection)
