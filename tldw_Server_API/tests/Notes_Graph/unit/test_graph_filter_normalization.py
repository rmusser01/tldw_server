"""Notes graph time and edge filters share their model and service contracts."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.notes_graph import LEGACY_EDGE_TYPES, EdgeType, NoteGraphRequest
from tldw_Server_API.app.core.Notes_Graph.graph_service import NoteGraphService
from tldw_Server_API.tests.Notes_Graph.unit.test_graph_service import _mock_db, _note

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("field", "column"), [("created_at", "created_at"), ("updated_at", "last_modified")])
@pytest.mark.parametrize("as_datetime", [True, False])
@pytest.mark.parametrize(
    ("stored", "start", "end", "outside"),
    [
        # Same local time during the US fall-back represents two different instants.
        ("2026-11-01T01:30:00-04:00", "2026-11-01T05:30:00Z", "2026-11-01T06:30:00+01:00", "2026-11-01T01:30:00-05:00"),
        ("2026-03-08T03:00:00-04:00", "2026-03-08T02:00:00-05:00", "2026-03-08T07:00:00Z", "2026-03-08T01:59:59-05:00"),
        ("2026-01-01T00:15:00+02:00", "2025-12-31T22:15:00", "2025-12-31T14:15:00-08:00", "2025-12-31T22:15:01Z"),
        ("2026-01-01T00:00:00", "2025-12-31T19:00:00-05:00", "2026-01-01T02:00:00+02:00", "2025-12-31T23:59:59"),
    ],
)
def test_equivalent_instants_survive_both_inclusive_bounds(field, column, as_datetime, stored, start, end, outside):
    def row(note_id, value):
        return {
            **_note(note_id),
            "created_at": "2020-01-01",
            "last_modified": "2020-01-01",
            column: datetime.fromisoformat(value.replace("Z", "+00:00")) if as_datetime else value,
        }

    notes = [row("in", stored), row("out", outside)]
    db = _mock_db(notes=notes, note_count=2, all_ids=["in", "out"])
    service = NoteGraphService(user_id="u1", db=db)
    req = NoteGraphRequest(time_start=start, time_end=end, time_range_field=field)
    result = service.generate_graph(req)
    assert [node.id for node in result.nodes if node.type == "note"] == ["in"]  # nosec B101
    assert result.time_filter.start == result.time_filter.end  # nosec B101


@pytest.mark.parametrize(
    "timestamp", [None, "invalid", "0001-01-01T00:00:00+01:00", datetime.fromisoformat("9999-12-31T23:59:59-01:00")]
)
def test_unusable_stored_time_keeps_legacy_pass_through(timestamp):
    row = {**_note("legacy"), "last_modified": timestamp}
    db = _mock_db(notes=[row], note_count=1, all_ids=["legacy"])
    result = NoteGraphService(user_id="u1", db=db).generate_graph(NoteGraphRequest(time_start="2026-01-01T00:00:00Z"))
    assert [node.id for node in result.nodes if node.type == "note"] == ["legacy"]  # nosec B101


@pytest.mark.parametrize(
    "raw",
    [
        " manual,wikilink ",
        [" wikilink ", "manual"],
        [EdgeType.wikilink, "manual, wikilink, "],
        ["", " manual,", "wikilink"],
    ],
)
def test_edge_types_normalize_to_canonical_identity(raw):
    assert NoteGraphRequest(edge_types=raw).edge_types == [EdgeType.manual, EdgeType.wikilink]  # nosec B101


@pytest.mark.parametrize("raw", [None, [], "", "  , ", ["", " , "]])
def test_blank_edges_use_legacy_selection(raw):
    request = NoteGraphRequest(edge_types=raw)
    assert request.edge_types is None  # nosec B101
    assert frozenset(request.resolved_edge_types) == LEGACY_EDGE_TYPES  # nosec B101


@pytest.mark.parametrize("raw", ["manual,unknown", ["manual", "bad, wikilink"], ["manual", 42], [None]])
def test_invalid_edge_type_rejected_by_model(raw):
    with pytest.raises(ValidationError):
        NoteGraphRequest(edge_types=raw)
