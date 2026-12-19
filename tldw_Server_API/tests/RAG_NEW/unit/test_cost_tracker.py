"""Window, retention and snapshot guarantees of the process-local RAG cost tracker."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service import quick_wins as qw

pytestmark = pytest.mark.unit


@pytest.fixture()
def tracker(monkeypatch: pytest.MonkeyPatch) -> qw.CostTracker:
    """Count characters without any tokenizer downloads."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(qw, "datetime", SimpleNamespace(now=lambda tz: now.astimezone(tz)))
    monkeypatch.setattr(qw, "logger", SimpleNamespace(debug=lambda *_: None))
    monkeypatch.setattr(qw.tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode=str))
    return qw.CostTracker()


def test_recent_groups_and_tokens_use_only_selected_calls(tracker: qw.CostTracker) -> None:
    tracker.track_cost("old", "previous", "a", "b")
    event = tracker.track_cost("new", "latest", "in", "out")
    recent = tracker.get_summary(last_n=1)
    assert recent["by_provider"] == {"new": event.total_cost}
    assert recent["by_model"] == {"new/latest": event.total_cost}
    assert (recent["total_input_tokens"], recent["total_output_tokens"]) == (2, 3)
    assert tracker.get_summary()["call_count"] == 2


def test_bounded_history_and_groups_do_not_truncate_totals(tracker: qw.CostTracker) -> None:
    for i in range(2000):
        tracker.track_cost(str(i), str(i), "a", "b")
    assert len(tracker.costs) == 1024
    assert tracker.get_summary(last_n=2000)["call_count"] == 1024
    report = tracker.get_report()
    for totals in (report["daily"], report["summary"], tracker.get_summary()):
        assert totals["call_count"] == 2000
        assert totals["total_input_tokens"] == totals["total_output_tokens"] == 2000
        assert totals["total_cost"] == pytest.approx(0.004)
        assert totals["avg_cost_per_call"] == pytest.approx(0.000002)
        for key in ("by_model", "by_provider"):
            assert len(totals[key]) <= 257
            assert totals[key]["__other__"] == pytest.approx((2000 - 256) * 0.000002)
            assert sum(totals[key].values()) == pytest.approx(totals["total_cost"])


def test_concurrent_snapshots_have_consistent_totals(tracker: qw.CostTracker) -> None:
    def record_and_read(i: int) -> None:
        tracker.track_cost("test", str(i % 3), "in", "out")
        report = tracker.get_report()
        summary = report["summary"]
        assert report["daily"]["call_count"] == summary["call_count"]
        assert summary["total_input_tokens"] == 2 * summary["call_count"]
        assert summary["total_output_tokens"] == 3 * summary["call_count"]
        assert sum(summary["by_model"].values()) == pytest.approx(summary["total_cost"])
        summary["by_model"].clear()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record_and_read, range(400)))
    totals = tracker.get_summary()
    assert totals["call_count"] == 400
    assert len(totals["by_model"]) == 3


@given(
    calls=st.binary(min_size=1, max_size=20),
    last_n=st.integers(1, 20),
)
@settings(max_examples=25)
def test_recent_costs_agree_with_selected_events(calls: bytes, last_n: int) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qw.tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode=str))
        tracker = qw.CostTracker()
    # Each byte selects one of two providers and a prompt length from 1 to 128.
    events = []
    for call in calls:
        provider_index, length = divmod(call, 128)
        provider = ("openai", "test")[provider_index]
        events.append(tracker.track_cost(provider, "gpt-4", "x" * (length + 1), ""))
    selected = events[-last_n:]
    totals = tracker.get_summary(last_n=last_n)
    assert totals["call_count"] == len(selected)
    assert totals["total_input_tokens"] == sum(event.input_tokens for event in selected)
    assert totals["total_cost"] == pytest.approx(sum(event.total_cost for event in selected))
    for key in ("by_model", "by_provider"):
        assert sum(totals[key].values()) == pytest.approx(totals["total_cost"])
