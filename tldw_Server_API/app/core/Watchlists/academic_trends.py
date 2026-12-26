"""On-demand comparisons of publication dates in a private academic Watchlist."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from typing import Any

from . import academic_monitor

MIN_SAMPLE = 5
PAGE_SIZE = 20


def enabled() -> bool:
    """Require a separate operator opt-in for the experimental report."""
    return academic_monitor.enabled() and os.getenv("RESEARCH_RADAR_TRENDS_ENABLED", "").lower() in {
        "true",
        "yes",
        "on",
        "1",
    }


def _day(value: str | None) -> date | None:
    """Use UTC for instants and never substitute a discovery timestamp."""
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.astimezone(timezone.utc).date() if stamp.tzinfo else stamp.date()
    except (ValueError, OverflowError):
        return None


def _incomplete(topic: dict[str, Any], start: date, stop: date) -> set[str]:
    """Require positive coverage proof for every day, even when no papers were found."""
    missing = set(topic["pending"])
    for provider in topic["providers"]:
        windows = [run.get(provider, {}) for run in topic["runs"]]
        if not windows or windows[0].get("status") != "complete" or windows[0].get("baseline") is not False:
            missing.add(provider)
            continue
        covered: set[date] = set()
        for window in windows:
            if window.get("status") != "complete" or window.get("baseline") is not False:
                continue
            first, last = _day(window.get("start")), _day(window.get("end"))
            if first and last:
                day = max(start, first)
                # The last day was still in progress when the window closed. A later window completes it.
                while day < min(stop, last):
                    covered.add(day)
                    day += timedelta(days=1)
        if len(covered) < (stop - start).days:
            missing.add(provider)
    return missing


def compare(
    topics: list[dict[str, Any]], monitor_id: str, *, days: int, today: date, offset: int = 0
) -> dict[str, Any]:
    """Count each membership once across topics. Never infer a trend from missing evidence."""
    if days not in (7, 30) or offset < 0:
        raise ValueError("invalid_period")
    if not any(t["id"] == monitor_id for t in topics):
        raise KeyError("topic_not_found")
    split = today - timedelta(days=days)
    start = split - timedelta(days=days)
    incomplete: set[str] = set()
    excluded: set[str] = set()
    in_scope: set[str] = set()
    dates: dict[str, date] = {}
    selected: dict[str, dict[str, Any]] = {}
    for topic in topics:
        incomplete.update(_incomplete(topic, start, today))
        for paper in topic["papers"]:
            key = paper["match_id"]
            published = _day(paper["published_at"])
            if published is None or start <= published < today:
                in_scope.add(key)
            if not published or not paper["identified"] or dates.setdefault(key, published) != published:
                excluded.add(key)
                continue
            if topic["id"] == monitor_id and start <= published < today:
                if key not in selected or paper["observation_id"] < selected[key]["observation_id"]:
                    selected[key] = {
                        "match_id": key,
                        "observation_id": paper["observation_id"],
                        "title": paper["title"],
                        "published_at": published.isoformat(),
                    }

    # Old-only conflicts cannot affect this comparison. Keep cross-window
    # conflicts and undated observations visible regardless of arrival order.
    excluded.intersection_update(in_scope)
    corpus = in_scope - excluded
    target = corpus.intersection(selected)

    def period(first: date, stop: date) -> dict[str, Any]:
        """Keep a missing denominator distinct from a zero share."""
        works = {key for key in corpus if first <= dates[key] < stop}
        count = len(works & target)
        return {
            "start": first.isoformat(),
            "end": (stop - timedelta(days=1)).isoformat(),
            "count": count,
            "corpus": len(works),
            "share": count / len(works) if works else None,
        }

    previous, current = period(start, split), period(split, today)
    warnings = []
    if incomplete:
        warnings.append("coverage")
    if excluded:
        warnings.append("unresolved")
    if not previous["count"]:
        warnings.append("zero_baseline")
    elif min(previous["count"], current["count"]) < MIN_SAMPLE:
        warnings.append("small_sample")
    change = None if warnings else (current["count"] - previous["count"]) / previous["count"]
    ordered = sorted(target, key=lambda key: (-dates[key].toordinal(), key))
    return {
        "monitor_id": monitor_id,
        "days": days,
        "minimum_sample": MIN_SAMPLE,
        "previous": previous,
        "current": current,
        "relative_change": change,
        "warnings": warnings,
        "incomplete_providers": sorted(incomplete),
        "excluded": len(excluded),
        "papers": [selected[key] for key in ordered[offset : offset + PAGE_SIZE]],
        "next_offset": offset + PAGE_SIZE if offset + PAGE_SIZE < len(ordered) else None,
    }
