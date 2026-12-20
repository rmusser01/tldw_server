"""Campaign days are event-driven, private and independent of wall-clock time."""

from dataclasses import asdict

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RPG.context import SessionContextBuilder
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.reducer import reduce_events

pytestmark = pytest.mark.unit


def action(kind, **data):
    return {"event_type": "calendar." + kind, "source_type": "user", "event_payload": data}


def advance(start, days):
    return action("advanced", advance_id="trip", from_day=start, days=days, reason="Travel")


def test_skipping_multiple_days_resolves_once_and_excludes_undiscovered_events():
    scheduled = action("scheduled", schedule_id="a", title="Festival", day=3)
    hidden = action("scheduled", schedule_id="b", title="Buried ambush", day=2, known=False)
    setup = action("configured", calendar_id="world", months=["Wind", "Rain"], month_length=5)
    state = reduce_events(RPGSnapshotState(), [setup, scheduled, hidden])
    for day in (1, 6):
        assert state.calendar["day"] == day
        prompt = SessionContextBuilder(3000).build("fate", "Port", state, []).text
        assert "Buried ambush" not in prompt and "Festival" in prompt
        if day == 1:
            state = reduce_events(state, [advance(1, 5)])
    assert state.calendar["schedule"]["a"]["resolved_day"] == 3
    assert state.for_continuation().calendar == state.calendar
    with pytest.raises(RPGValidationError):
        reduce_events(state, [advance(1, 5)])
    with pytest.raises(RPGValidationError):
        reduce_events(state, [hidden])
    assert reduce_events(state, [advance(6, 3)]).calendar["schedule"] == state.calendar["schedule"]


@given(st.integers(min_value=1, max_value=30), st.integers(min_value=1, max_value=30))
def test_splitting_travel_matches_one_long_advance(a, b):
    base = reduce_events(RPGSnapshotState(), [action("scheduled", schedule_id="road", title="Fog", day=13)])
    one = reduce_events(base, [advance(1, a + b)])
    split = reduce_events(base, [advance(1, a), advance(1 + a, b)])
    assert asdict(one) == asdict(split)
    assert base.calendar["day"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        advance(1, 0),
        advance(1, -1),
        advance(1, True),
        advance(2, 2),
        advance(1, 10001),
        action("scheduled", schedule_id="bad", day=1, title="Past"),
        action("configured", calendar_id="world", months=["Sun", "Sun"], month_length=30),
        dict(advance(1, 2), source_type="model"),
    ],
)
def test_rejects_invalid_calendar_changes(bad):
    with pytest.raises(RPGValidationError):
        reduce_events(RPGSnapshotState(), [bad])
