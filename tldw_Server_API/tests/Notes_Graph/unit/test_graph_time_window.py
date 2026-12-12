"""The Notes graph recency filter (#3558, #3101).

``GET /api/v1/notes/graph`` documented a ``time_range`` filter that no client
could send: it was a nested model in a query string. The request now takes
flat ``time_start`` and ``time_end`` bounds next to ``time_range_field``.

A graph with no focus note, tag or source used to filter only the notes it
had already gathered, and that gather is capped by the All-notes cap, so a
large library could not be filtered at all. The notes in the window are now
selected in the database first, newest first, the way a tag or source seeds
the graph. Requests without a window behave as before.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.notes_graph import NoteGraphRequest, TimeRange
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError
from tldw_Server_API.app.core.Notes_Graph.graph_service import NoteGraphService
from tldw_Server_API.tests.Notes_Graph.unit.test_graph_service import (
    _manual_edge,
    _mock_db,
    _note,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _default_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "NOTES_GRAPH_ALL_NOTES_NOTE_CAP",
        "NOTES_GRAPH_MAX_NODES",
        "NOTES_GRAPH_MAX_EDGES",
        "NOTES_GRAPH_MAX_DEGREE",
    ):
        monkeypatch.delenv(name, raising=False)


def _uid() -> str:
    return str(uuid.uuid4())


def _dated(note_id: str, *, modified: str, created: str = "2020-01-01T00:00:00") -> dict:
    return {**_note(note_id), "created_at": created, "last_modified": modified}


def _windowed_db(notes: list[dict], *, note_count: int, window_ids: list[str]):
    """A mock DB whose projection store answers the window seed query."""

    db = _mock_db(notes=notes, note_count=note_count, all_ids=[note["id"] for note in notes])
    calls: list[dict] = []

    def list_live_note_ids_in_window(*, time_field, start, end, limit):
        calls.append({"time_field": time_field, "start": start, "end": end, "limit": limit})
        return tuple(window_ids[:limit])

    db.note_graph_projection_store.list_live_note_ids_in_window = list_live_note_ids_in_window
    return db, calls


class TestFlatTimeBounds:
    def test_flat_bounds_make_the_time_range(self):
        req = NoteGraphRequest(time_start="2026-01-01T00:00:00Z", time_end="2026-02-01T00:00:00Z")

        assert req.time_range == TimeRange(
            start=datetime(2026, 1, 1, tzinfo=timezone.utc),
            end=datetime(2026, 2, 1, tzinfo=timezone.utc),
        )

    def test_one_bound_is_enough(self):
        assert NoteGraphRequest(time_end="2026-02-01T00:00:00Z").time_range == TimeRange(
            end=datetime(2026, 2, 1, tzinfo=timezone.utc)
        )

    def test_no_bounds_means_no_time_range(self):
        assert NoteGraphRequest().time_range is None

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            ("2026-02-01T00:00:00Z", "2026-01-01T00:00:00Z"),
            # A bound without an offset is UTC, so comparing it with an aware one works.
            ("2026-02-01T00:00:00", "2026-01-01T00:00:00Z"),
        ],
    )
    def test_start_after_end_is_rejected(self, start, end):
        with pytest.raises(ValidationError, match="time_start"):
            NoteGraphRequest(time_start=start, time_end=end)

    @pytest.mark.parametrize(
        "bounds",
        [
            {"time_start": "0001-01-01T00:00:00+01:00", "time_end": "2026-01-01T00:00:00Z"},
            {"time_start": "0001-01-01T00:00:00+01:00"},
            {"time_end": "9999-12-31T23:59:59-01:00"},
        ],
    )
    def test_a_bound_outside_the_utc_range_is_rejected(self, bounds):
        # Its UTC instant is outside datetime's range: a 422, not an OverflowError.
        with pytest.raises(ValidationError, match="supported"):
            NoteGraphRequest(**bounds)

    def test_bounds_are_kept_as_utc_instants(self):
        req = NoteGraphRequest(time_start="2026-01-01T09:00:00+09:00", time_end="2026-02-01T00:00:00")

        assert req.time_start == datetime(2026, 1, 1, tzinfo=timezone.utc)
        assert req.time_start.tzinfo is timezone.utc
        assert req.time_end == datetime(2026, 2, 1, tzinfo=timezone.utc)

    def test_a_nested_time_range_is_refused_not_ignored(self):
        # time_range is derived now; dropping it silently would hand back an
        # unfiltered graph to a caller that asked for a window.
        with pytest.raises(ValidationError, match="time_start"):
            NoteGraphRequest.model_validate({"time_range": {"start": "2026-01-01T00:00:00Z"}})


class TestWindowSeedsTheLibraryGraph:
    def test_library_over_the_cap_is_seeded_from_the_window(self):
        recent, older = _uid(), _uid()
        notes = [_dated(recent, modified="2026-03-01T00:00:00"), _dated(older, modified="2026-02-01T00:00:00")]
        db, calls = _windowed_db(notes, note_count=2_000, window_ids=[recent, older])
        service = NoteGraphService(user_id="u1", db=db)

        graph = service.generate_graph(NoteGraphRequest(time_start="2026-01-01T00:00:00Z", max_nodes=1_000))

        assert [node.id for node in graph.nodes if node.type == "note"] == [recent, older]
        assert graph.truncated is False
        assert graph.all_notes_eligible is False
        assert calls == [
            {
                "time_field": "updated_at",
                "start": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "end": None,
                "limit": 501,
            }
        ]
        db.get_all_note_ids_for_graph.assert_not_called()

    def test_a_window_over_the_cap_keeps_the_most_recent_notes(self, monkeypatch):
        monkeypatch.setenv("NOTES_GRAPH_ALL_NOTES_NOTE_CAP", "2")
        newest, middle, oldest = _uid(), _uid(), _uid()
        notes = [
            _dated(newest, modified="2026-03-03T00:00:00"),
            _dated(middle, modified="2026-03-02T00:00:00"),
            _dated(oldest, modified="2026-03-01T00:00:00"),
        ]
        db, calls = _windowed_db(notes, note_count=10, window_ids=[newest, middle, oldest])
        service = NoteGraphService(user_id="u1", db=db)

        graph = service.generate_graph(NoteGraphRequest(time_start="2026-01-01T00:00:00Z", max_nodes=1_000))

        assert [node.id for node in graph.nodes if node.type == "note"] == [newest, middle]
        assert graph.truncated is True
        assert graph.truncated_by == ["max_nodes"]
        assert graph.has_more is False
        assert calls[0]["limit"] == 3

    def test_the_window_seed_follows_the_time_field(self):
        note_id = _uid()
        db, calls = _windowed_db(
            [_dated(note_id, modified="2026-03-01T00:00:00", created="2026-03-01T00:00:00")],
            note_count=1,
            window_ids=[note_id],
        )
        service = NoteGraphService(user_id="u1", db=db)

        service.generate_graph(
            NoteGraphRequest(
                time_start="2026-01-01T00:00:00Z",
                time_end="2026-12-31T00:00:00+02:00",
                time_range_field="created_at",
            )
        )

        assert calls[0]["time_field"] == "created_at"
        assert calls[0]["end"] == datetime(2026, 12, 30, 22, tzinfo=timezone.utc)

    def test_window_graph_only_admits_notes_in_the_window(self):
        recent, outside = _uid(), _uid()
        notes = [_dated(recent, modified="2026-03-01T00:00:00"), _dated(outside, modified="2020-01-01T00:00:00")]
        db, _ = _windowed_db(notes, note_count=2, window_ids=[recent])
        db.get_manual_edges_for_notes.side_effect = lambda _user, ids: [
            edge for edge in [_manual_edge(recent, outside)] if edge["from_note_id"] in ids
        ]
        service = NoteGraphService(user_id="u1", db=db)

        # One node of room: a neighbor outside the window must not take it.
        graph = service.generate_graph(NoteGraphRequest(time_start="2026-01-01T00:00:00Z", max_nodes=1))

        assert {node.id for node in graph.nodes if node.type == "note"} == {recent}
        assert graph.truncated is False

    def test_a_store_without_the_window_query_falls_back_to_the_capped_gather(self):
        recent, older = _uid(), _uid()
        notes = [_dated(recent, modified="2026-03-01T00:00:00"), _dated(older, modified="2020-01-01T00:00:00")]
        db = _mock_db(notes=notes, note_count=2, all_ids=[recent, older])
        service = NoteGraphService(user_id="u1", db=db)

        graph = service.generate_graph(NoteGraphRequest(time_start="2026-01-01T00:00:00Z"))

        assert {node.id for node in graph.nodes if node.type == "note"} == {recent}

        too_many = _mock_db(notes=notes, note_count=2_000, all_ids=[recent, older])
        with pytest.raises(InputError):
            NoteGraphService(user_id="u1", db=too_many).generate_graph(
                NoteGraphRequest(time_start="2026-01-01T00:00:00Z")
            )

    def test_a_tag_or_focus_note_still_seeds_the_graph(self):
        center, neighbor = _uid(), _uid()
        notes = [_dated(center, modified="2026-03-01T00:00:00"), _dated(neighbor, modified="2026-03-01T00:00:00")]
        db, calls = _windowed_db(notes, note_count=2, window_ids=[center, neighbor])
        db.get_manual_edges_for_notes.side_effect = lambda _user, ids: [_manual_edge(center, neighbor)]
        service = NoteGraphService(user_id="u1", db=db)

        service.generate_graph(NoteGraphRequest(center_note_id=center, time_start="2026-01-01T00:00:00Z"))
        service.generate_graph(NoteGraphRequest(tag="reading", time_start="2026-01-01T00:00:00Z"))

        assert calls == []


class TestWindowAroundAFocusNote:
    def test_the_focus_note_stays_in_its_own_graph(self):
        center, recent, old = _uid(), _uid(), _uid()
        notes = [
            _dated(center, modified="2020-01-01T00:00:00"),
            _dated(recent, modified="2026-03-01T00:00:00"),
            _dated(old, modified="2020-01-01T00:00:00"),
        ]
        db = _mock_db(
            notes=notes,
            edges=[_manual_edge(center, recent), _manual_edge(center, old)],
            note_count=3,
        )
        service = NoteGraphService(user_id="u1", db=db)

        graph = service.generate_graph(NoteGraphRequest(center_note_id=center, time_start="2026-01-01T00:00:00Z"))

        assert {node.id for node in graph.nodes if node.type == "note"} == {center, recent}
        assert [(edge.source, edge.target) for edge in graph.edges] == [(center, recent)]


class TestTheResponseSaysWhichWindowApplied:
    def test_a_windowed_graph_reports_its_window(self):
        note_id = _uid()
        db, _ = _windowed_db([_dated(note_id, modified="2026-03-01T00:00:00")], note_count=1, window_ids=[note_id])

        graph = NoteGraphService(user_id="u1", db=db).generate_graph(
            NoteGraphRequest(time_start="2026-01-01T00:00:00Z", time_range_field="created_at")
        )

        assert graph.model_dump(mode="json")["time_filter"] == {
            "field": "created_at",
            "start": "2026-01-01T00:00:00Z",
            "end": None,
        }

    def test_an_unfiltered_graph_has_no_time_filter_field(self):
        note_id = _uid()
        db = _mock_db(notes=[_note(note_id)], note_count=1, all_ids=[note_id])

        graph = NoteGraphService(user_id="u1", db=db).generate_graph(NoteGraphRequest())

        assert "time_filter" not in graph.model_dump(mode="json")
