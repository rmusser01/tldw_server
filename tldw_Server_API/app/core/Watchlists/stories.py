"""Group updates from different feeds that report the same story."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

_MAX_GAP = timedelta(hours=72)
_MIN_SIMILARITY = 0.7
_WORD = re.compile(r"\w+")
# "Headline - The Verge", "Headline | Reuters": the feed's name is not part of the story.
_SITE_SUFFIX = re.compile(r"\s+[-|–—]\s+(?:\S+\s*){1,4}$")


def _words(title: str | None) -> list[str]:
    return _WORD.findall(_SITE_SUFFIX.sub("", str(title or "").strip()).casefold())


def _same_headline(left: list[str], right: list[str]) -> bool:
    if left == right:
        # Two-word titles such as "Breaking news" are section names. A long single word is a
        # headline in a script written without spaces.
        return len(left) > 2 or len("".join(left)) >= 10 and len(left) == 1
    first = {word for word in left if len(word) > 2}
    second = {word for word in right if len(word) > 2}
    if min(len(first), len(second)) < 4:
        return False
    return len(first & second) / len(first | second) >= _MIN_SIMILARITY


def _when(item: Any) -> datetime:
    for value in (item.published_at, item.created_at):
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            continue
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return datetime.min.replace(tzinfo=timezone.utc)


def group_stories(items: Sequence[Any], clusters_by_media: Mapping[int, set[int]]) -> list[list[int]]:
    """Return the ids of each story's items, in the order given.

    Items are linked when they come from different feeds within three days and share a claim
    cluster or a near-identical headline. Items in no story are left out.
    """
    words = [_words(item.title) for item in items]
    times = [_when(item) for item in items]
    clusters = [clusters_by_media.get(item.media_id, set()) if item.media_id else set() for item in items]
    root = list(range(len(items)))

    def find(index: int) -> int:
        while root[index] != index:
            root[index] = root[root[index]]
            index = root[index]
        return index

    # ponytail: every pair is compared; callers pass one page (at most 200 items).
    for right in range(len(items)):
        for left in range(right):
            if items[left].source_id == items[right].source_id or abs(times[left] - times[right]) > _MAX_GAP:
                continue
            if clusters[left] & clusters[right] or _same_headline(words[left], words[right]):
                # The earlier item stays the root, so stories keep the list's order.
                first, second = sorted((find(left), find(right)))
                root[second] = first

    stories: dict[int, list[int]] = {}
    for index, item in enumerate(items):
        stories.setdefault(find(index), []).append(item.id)
    return [ids for ids in stories.values() if len(ids) > 1]
