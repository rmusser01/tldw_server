from datetime import datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter

from tldw_Server_API.app.core.Utils.iso_datetime import (
    UtcDatetime,
    distinct_instant,
    parse_iso_utc,
    utc_iso_sort_key,
    utc_now_iso,
)

_EXPECTED = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        "2024-01-02 03:04:05",  # SQLite CURRENT_TIMESTAMP
        "2024-01-02T03:04:05",
        "2024-01-02T03:04:05Z",
        "2024-01-02T03:04:05+00:00",
        "2024-01-02T05:04:05+02:00",
        " 2024-01-02T03:04:05Z ",
        datetime(2024, 1, 2, 3, 4, 5),
        datetime(2024, 1, 2, 5, 4, 5, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_awareness_does_not_depend_on_input_format(value):
    parsed = parse_iso_utc(value)
    assert parsed == _EXPECTED
    assert parsed.utcoffset() == timedelta(0)


@pytest.mark.unit
def test_fractional_seconds_are_kept():
    assert parse_iso_utc("2024-01-02 03:04:05.250000").microsecond == 250000


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        None, "", "   ", "garbage", "2024-13-40", 1700000000, object(),
        "0001-01-01T00:00:00+23:59", "9999-12-31T23:59:59-12:00",
    ],
)
def test_unparseable_input_is_none_never_now(value):
    assert parse_iso_utc(value) is None


@pytest.mark.unit
def test_utc_sort_keys_preserve_microseconds_and_handle_unrepresentable_bounds():
    instant = "2025-01-01T23:59:59.000001+00:00"
    assert utc_iso_sort_key("2025-01-02 00:59:59.000001+01:00") == instant
    assert utc_iso_sort_key("2025-01-01 23:59:59") < instant
    assert utc_iso_sort_key("0001-01-01T00:00:00+02:00") is None


@pytest.mark.unit
def test_utc_now_iso_is_aware_and_round_trips():
    parsed = parse_iso_utc(utc_now_iso())
    assert utc_now_iso().endswith("+00:00")
    assert abs(datetime.now(timezone.utc) - parsed) < timedelta(seconds=5)


@pytest.mark.unit
def test_chat_dictionary_entry_timestamps_are_aware_utc_for_sqlite_format():
    """The old canonical returned a NAIVE datetime for SQLite's "YYYY-MM-DD HH:MM:SS"
    but an aware one for ISO-with-offset input, so one response mixed the two."""
    from tldw_Server_API.app.api.v1.endpoints.chat_dictionaries import _entry_dict_to_response

    response = _entry_dict_to_response(
        {
            "id": 1,
            "dictionary_id": 1,
            "pattern": "a",
            "replacement": "b",
            "created_at": "2024-01-02 03:04:05",
            "updated_at": "2024-01-02T05:04:05+02:00",
            "last_used_at": "2024-01-02 03:04:05",
        }
    )
    assert response.created_at == _EXPECTED
    assert response.created_at.utcoffset() == timedelta(0)
    assert response.updated_at == _EXPECTED
    assert response.last_used_at == _EXPECTED


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        "2026-11-29 08:02:58",  # SQLite datetime('now')
        "2026-11-29T08:02:58.123456",
        "2026-11-29T08:02:58+00:00",
        "2026-11-29T10:02:58+02:00",
        datetime(2026, 11, 29, 8, 2, 58),
    ],
)
def test_utc_datetime_reads_space_separated_and_fractional_times(value):
    adapter = TypeAdapter(UtcDatetime)
    parsed = adapter.validate_python(value)
    assert parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)
    assert (parsed.hour, parsed.minute, parsed.second) == (8, 2, 58)
    assert adapter.dump_json(parsed).decode().endswith('Z"')


@pytest.mark.unit
def test_api_key_audit_entries_carry_their_zone():
    from tldw_Server_API.app.api.v1.schemas.api_key_schemas import APIKeyAuditEntry

    entry = APIKeyAuditEntry(id=1, api_key_id=2, action="created", created_at="2026-11-29 08:02:58")
    assert '"created_at":"2026-11-29T08:02:58Z"' in entry.model_dump_json()
    assert APIKeyAuditEntry(id=1, api_key_id=2, action="created").created_at is None


def test_distinct_instants_follow_the_clock_but_never_repeat():
    """A clock that stands still or steps back a little still moves on; one set back is followed as is."""
    start = datetime(2100, 1, 1, tzinfo=timezone.utc)
    tick = timedelta(microseconds=1)
    assert distinct_instant(start) == start
    assert distinct_instant(start) == start + tick
    assert distinct_instant(start - timedelta(seconds=0.5)) == start + 2 * tick
    assert distinct_instant(start - timedelta(seconds=5)) == start - timedelta(seconds=5)
    assert distinct_instant(start) == start
