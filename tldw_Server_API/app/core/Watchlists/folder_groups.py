"""Exact article identities for authorized matches and their bounded reader projections."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from heapq import merge
from ipaddress import ip_address
from itertools import chain, islice
from urllib.parse import urlsplit
from uuid import UUID, uuid5

from ...api.v1.schemas.smart_folders import ArticleGroup, ArticleSummary, Cluster
from .delivery import article_key
from .folder_rules import direction_cosine, unit_direction

MAX_CANDIDATES = 32
Score = Callable[[UUID], float]
Search = Callable[[UUID, int, set[UUID], Score], Sequence[UUID]]


@dataclass(frozen=True)
class Entry:
    """A visible occurrence with optional source and link provenance for detecting reuse."""

    uid: UUID
    url: str | None
    arrival_seq: int
    is_read: bool
    source_uid: UUID | None = None
    article_uid: UUID | None = None
    ambiguous: bool = False

    def summary(self) -> ArticleSummary:
        """Project minimal entries without inventing article text or a human review."""
        return ArticleSummary(
            uid=self.uid,
            source_uid=self.source_uid or self.uid,
            source_name="",
            title=None,
            summary=None,
            url=self.url,
            published_at=None,
            arrival_seq=self.arrival_seq,
            is_read=self.is_read,
            shared_read=self.is_read,
            reviewed=False,
            read_version=0,
            review_version=0,
            period=0,
            reasons=[],
        )


def _groupable_host(host: str | None) -> bool:
    """Only unambiguous DNS names and IP literals can identify copies across feeds."""
    if not host or "%" in host:
        return False
    try:
        if ":" in host or re.fullmatch(r"[0-9.]+", host):
            ip_address(host)
            return True
        name = host.encode("idna").decode("ascii").removesuffix(".")
    except ValueError:
        return False
    return len(name) <= 253 and all(
        re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label) for label in name.split(".")
    )


def group_key(namespace: UUID, uid: UUID, url: str | None, mode: str) -> UUID:
    """Scope an exact URL to its folder or draft. Unusable URLs can only represent themselves."""
    if mode == "separate":
        return uid
    if mode not in {"exact", "similar"}:
        raise ValueError("invalid_grouping_mode")
    key = article_key(url)
    return uuid5(namespace, key) if key and _groupable_host(urlsplit(key).hostname) else uid


def match_identity(
    namespace: UUID,
    uid: UUID,
    url: str | None,
    mode: str,
    *,
    observed: bool,
    linked_uid: str | None,
    linked_key: str | None,
) -> tuple[str, int]:
    """Keep ambiguous deliveries and conflicting URL provenance out of merged groups."""
    ambiguous = (observed and not linked_uid) or (linked_key is not None and linked_key != article_key(url))
    return str(group_key(namespace, uid, url, mode)), int(ambiguous)


def project_group(
    uid: UUID,
    representative: ArticleSummary,
    copies: list[ArticleSummary],
    *,
    unread: bool,
    version: str,
    count: int,
    cursor: str | None = None,
) -> ArticleGroup:
    """Keep the head and totals stable across copy pages. IDs describe only returned copies."""
    return ArticleGroup(
        uid=uid,
        entry_uids=[copy.uid for copy in copies],
        unread=unread,
        version=version,
        representative=representative,
        copies=copies,
        reasons=representative.reasons,
        copy_count=count,
        next_cursor=cursor,
    )


def group_entries(entries: Sequence[Entry], mode: str = "exact") -> list[ArticleGroup]:
    """Group one complete authorized set. Repeated feeds or conflicting article links split the entire key."""
    buckets: dict[UUID, list[Entry]] = defaultdict(list)
    for entry in sorted(entries, key=lambda item: (-item.arrival_seq, item.uid)):
        buckets[group_key(UUID(int=0), entry.uid, entry.url, mode)].append(entry)
    groups = []
    for key, bucket in buckets.items():
        sources = {entry.source_uid or entry.uid for entry in bucket}
        articles = {entry.article_uid for entry in bucket if entry.article_uid}
        split = len(sources) < len(bucket) or len(articles) > 1 or any(entry.ambiguous for entry in bucket)
        for batch in ([[entry] for entry in bucket] if split else [bucket]):
            copies = [entry.summary() for entry in batch]
            evidence = "|".join(f"{copy.uid}:{copy.is_read}" for copy in copies)
            groups.append(
                project_group(
                    copies[0].uid if split else key,
                    copies[0],
                    copies,
                    unread=any(not copy.shared_read for copy in copies),
                    version=hashlib.sha256(evidence.encode()).hexdigest(),
                    count=len(copies),
                )
            )
    return sorted(groups, key=lambda group: (-group.representative.arrival_seq, group.uid))


@contextmanager
def _search_index(vectors: Mapping[UUID, tuple[float, ...]]) -> Iterator[Search]:
    """Build a deterministic in-memory index for the authorized unit directions."""
    from scipy.spatial import cKDTree

    # Duplicate directions share one search slot. Their members expand in
    # UUID order, so a large tie cannot crowd the same 32 IDs into every query.
    ranks: dict[tuple[float, ...], int] = {}
    by_uid: dict[UUID, int] = {}
    members: dict[int, deque[UUID]] = defaultdict(deque)
    for uid in sorted(vectors):
        rank = ranks.setdefault(vectors[uid], len(ranks))
        members[rank].append(uid)
        by_uid[uid] = rank

    # Squared distance on the unit sphere equals 2 - 2*cosine. A small
    # rank coordinate adds a stable secondary order *before* truncation.
    # It affects retrieval only. Direct comparisons use unperturbed directions.
    directions = list(ranks)
    index = cKDTree([(*unit, math.sqrt(rank) * 2**-23) for rank, unit in enumerate(directions)])

    def search(uid: UUID, limit: int, remaining: set[UUID], score: Score) -> Sequence[UUID]:
        """Rank at most limit live directions and return at most limit candidates."""
        if not remaining:
            return []
        rank = by_uid[uid]
        # Reserve a slot for self but remove it by ID. The rank coordinate
        # can make another direction closer to the query than its own point.
        size = min(limit + 1, len(directions))
        _, hits = index.query((*directions[rank], 0.0), k=list(range(1, size + 1)))

        def live_buckets() -> Iterator[deque[UUID]]:
            """Keep peers in the query direction without spending a slot on self."""
            for hit in chain((rank,), (hit for hit in hits if hit != rank)):
                bucket = members[hit]
                while bucket and bucket[0] not in remaining:
                    bucket.popleft()
                if bucket:
                    yield bucket

        def candidates(bucket: deque[UUID]) -> Iterator[tuple[float, UUID]]:
            """Merge by direct cosine and UID before cutting off a tie."""
            priority = -score(bucket[0])
            for other in bucket:
                if other in remaining:
                    yield priority, other

        streams = (candidates(bucket) for bucket in islice(live_buckets(), limit))
        return [candidate for _, candidate in islice(merge(*streams), limit)]

    yield search


def _direct_neighbors(
    uid: UUID,
    directions: Mapping[UUID, tuple[float, ...]],
    remaining: set[UUID],
    threshold: float,
    search: Search,
) -> list[UUID]:
    """Keep scoring under the representative's control even if an index over-returns IDs."""
    scores: dict[tuple[float, ...], float] = {}

    def score(other: UUID) -> float:
        """Share the direct comparison across every member of a retrieved direction."""
        if other not in remaining or other not in directions:
            return -math.inf
        direction = directions[other]
        if direction not in scores:
            scores[direction] = direction_cosine(directions[uid], direction)
        return scores[direction]

    candidates = set(islice(search(uid, MAX_CANDIDATES, remaining, score), MAX_CANDIDATES))
    ranked = []
    for other in candidates:
        if (similarity := score(other)) >= threshold:
            ranked.append((-similarity, other))
    return [other for _, other in sorted(ranked)]


def cluster_ids(ordered: Sequence[UUID], vectors: Mapping[UUID, Sequence[float]], threshold: float) -> list[list[UUID]]:
    """Partition ordered exact identities using at most one bounded query per representative."""
    if not -1 <= threshold <= 1:
        raise ValueError("invalid_similarity_threshold")
    allowed = {uid: unit_direction(vectors[uid]) for uid in ordered if uid in vectors}
    if len(allowed) < 2:
        return [[uid] for uid in ordered]
    remaining = set(ordered)
    clusters = []
    with _search_index(allowed) as search:
        for uid in ordered:
            if uid not in remaining:
                continue
            remaining.remove(uid)
            neighbors = _direct_neighbors(uid, allowed, remaining, threshold, search) if uid in allowed else []
            remaining.difference_update(neighbors)
            clusters.append([uid, *neighbors])
    return clusters


def project_cluster(groups: list[ArticleGroup]) -> Cluster:
    """Retain the exact read units and count mixed groups once."""
    return Cluster(
        uid=groups[0].uid,
        representative=groups[0],
        groups=groups,
        unread_articles=sum(group.unread for group in groups),
    )


def cluster_groups(
    groups: Sequence[ArticleGroup], vectors: Mapping[UUID, Sequence[float]], threshold: float
) -> list[Cluster]:
    """Group authorized exact results independently of input order. Invalid vectors remain singletons."""
    by_uid = {group.uid: group for group in sorted(groups, key=lambda g: (-g.representative.arrival_seq, g.uid))}
    valid = {}
    for uid in by_uid:
        vector = vectors.get(uid)
        if vector and 0 < math.hypot(*vector) < math.inf:
            valid[uid] = vector
    if len({len(v) for v in valid.values()}) > 1:
        valid.clear()
    return [
        project_cluster([by_uid[uid] for uid in members]) for members in cluster_ids(list(by_uid), valid, threshold)
    ]
