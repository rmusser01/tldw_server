"""Publication-time controls for the opt-in RR-09 Reports comparison."""

from datetime import date, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Watchlists.academic_trends import compare

pytestmark = pytest.mark.unit
TODAY = date(2026, 12, 15)


def article(i: int, day: str) -> dict:
    """One retained work, independent of delivery order."""
    return {
        "match_id": str(i),
        "title": f"Work {i}",
        "published_at": day,
        "observation_id": f"o{i}",
        "identified": True,
    }


def topic(name="a") -> dict:
    """Five earlier and ten recent papers with complete publication windows."""
    return {
        "id": name,
        "providers": ["openalex"],
        "pending": [],
        "runs": [{"openalex": {"start": "2026-12-01", "end": "2026-12-15", "baseline": False, "status": "complete"}}],
        "papers": [article(i, "2026-12-01" if i < 5 else "2026-12-14") for i in range(15)],
    }


def report(*topics, offset=0, days=7):
    """Use a fixed UTC day so no fixture depends on the test clock."""
    return compare(list(topics), "a", days=days, today=TODAY, offset=offset)


def test_adjacent_closed_periods_deduplicate_members_and_compute_share():
    """The denominator is the distinct union, including overlap once."""
    a, b = topic(), topic("b")
    a["papers"] += [article(1, "2026-12-01"), article(44, "2026-12-15")]
    b["papers"] += [article(45, "2026-12-08"), article(46, "2026-12-07")]
    result = report(a, b)
    assert result["previous"] == {"start": "2026-12-01", "end": "2026-12-07", "count": 5, "corpus": 6, "share": 5 / 6}
    assert result["current"] == {
        "start": "2026-12-08",
        "end": "2026-12-14",
        "count": 10,
        "corpus": 11,
        "share": 10 / 11,
    }
    assert result["relative_change"] == 1 and not result["warnings"]
    assert len(result["papers"]) == 15
    assert result["papers"][0]["published_at"] == "2026-12-14"


@pytest.mark.parametrize("count", [0, 1, 4])
def test_no_unsupported_percentage_for_small_or_zero_baseline(count):
    """No division by zero or gain claim on sparse data."""
    a = topic()
    a["papers"] = a["papers"][5 - count :]
    result = report(a)
    assert result["relative_change"] is None
    assert ("zero_baseline" if not count else "small_sample") in result["warnings"]
    assert result["previous"]["share"] == (1 if count else None)


@pytest.mark.parametrize(
    "issue", ["baseline", "gap", "provider", "pending", "failed", "missing_date", "conflict", "identity"]
)
def test_any_incomplete_topic_blocks_direction(issue):
    """Coverage of other monitors matters because it affects the share denominator."""
    b = topic("b")
    window = b["runs"][0]["openalex"]
    if issue == "baseline":
        window["baseline"] = True
    elif issue == "gap":
        window["start"] = "2026-12-02"
    elif issue == "provider":
        b["providers"].append("arxiv")
    elif issue == "pending":
        b["pending"].append("openalex")
    elif issue == "failed":
        b["runs"].insert(0, {"openalex": {"status": "rate_limited"}})
    elif issue == "missing_date":
        b["papers"][0]["published_at"] = None
    elif issue == "conflict":
        b["papers"].append(article(0, "2026-12-08"))
    else:
        b["papers"][0]["identified"] = False
    result = report(topic(), b)
    assert result["warnings"] and result["relative_change"] is None
    if issue == "provider":
        assert "arxiv" in result["incomplete_providers"]
    if issue in {"conflict", "identity", "missing_date"}:
        assert result["excluded"] == 1 and result["previous"]["count"] == 4


def test_covered_days_can_span_overlapping_runs_but_not_initial_backfill():
    """Disjoint adjacent intervals count once each, including empty provider days."""
    a = topic()
    window = a["runs"][0]["openalex"]
    a["runs"] = [{"openalex": {**window, "start": "2026-12-07"}}, {"openalex": {**window, "end": "2026-12-07"}}]
    assert report(a)["relative_change"] == 1
    a["runs"][1]["openalex"]["baseline"] = True
    assert report(a)["relative_change"] is None


def test_thirty_day_pagination_and_utc_dates():
    """Page contributors without changing the comparison totals."""
    a = topic()
    a["papers"] += [article(i, "2026-11-14T23:00:00-02:00") for i in range(15, 30)]
    first, last = report(a, days=30), report(a, days=30, offset=20)
    assert first["current"]["start"] == "2026-11-15"
    assert first["current"]["count"] == last["current"]["count"] == 30
    assert first["next_offset"] == 20 and last["next_offset"] is None
    assert len({p["match_id"] for p in first["papers"] + last["papers"]}) == 30


# Draw the full UTC range with one integer instead of generating each calendar field separately.
@given(st.integers(0, (datetime.max - datetime.min) // timedelta(microseconds=1)), st.booleans())
def test_ingestion_clock_and_order_cannot_move_publication(microseconds: int, reverse: bool):
    """Moving the discovery clock never changes the report."""
    instant = datetime.min.replace(tzinfo=timezone.utc) + timedelta(microseconds=microseconds)
    a = topic()
    before = report(a)
    for paper in a["papers"]:
        paper["first_seen"] = instant.isoformat()
    if reverse:
        a["papers"].reverse()
    assert report(a) == before


def test_large_completed_historical_import_is_neutral():
    """An old import must never create a surge on its arrival day."""
    a = topic()
    before = report(a)
    a["papers"].extend(article(i, "2001-01-01") for i in range(100, 10100))
    assert report(a) == before


def test_old_identity_reviews_do_not_permanently_hide_a_recent_comparison():
    """Only unresolved works that could contribute to either window affect confidence."""
    a = topic()
    before = report(a)
    a["papers"] += [
        {**article(100, "2014-01-01"), "identified": False},
        article(101, "2014-01-01"),
        article(101, "2015-01-01"),
    ]
    assert report(a) == before
    a["papers"].append(article(101, "2026-12-01"))
    assert report(a)["relative_change"] is None


def test_last_day_of_a_window_is_only_partly_collected():
    """A check in the morning misses that day's later papers, which looked like a decline."""
    a = topic()
    a["runs"][0]["openalex"]["end"] = "2026-12-14"
    result = report(a)
    assert result["incomplete_providers"] == ["openalex"] and result["relative_change"] is None


def test_window_ending_today_does_not_count_today_as_a_completed_day():
    """Coverage and publication days are independent even on a declining topic."""
    a = topic()
    a["papers"] += [article(i, "2026-12-01") for i in range(40, 55)]
    a["papers"].append(article(66, "2026-12-15"))
    assert report(a)["relative_change"] == -0.5
