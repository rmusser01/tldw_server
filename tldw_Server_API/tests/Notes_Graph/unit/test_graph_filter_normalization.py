"""Notes graph time and edge filters share their model and service contracts."""

from datetime import datetime, timezone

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


@pytest.mark.parametrize(("field", "column"), [("updated_at", "last_modified"), ("created_at", "created_at")])
@pytest.mark.parametrize(
    "timestamp", [None, "invalid", "0001-01-01T00:00:00+01:00", datetime.fromisoformat("9999-12-31T23:59:59-01:00")]
)
def test_unusable_stored_time_keeps_legacy_pass_through(field, column, timestamp):
    row = {**_note("legacy"), column: timestamp}
    db = _mock_db(notes=[row], note_count=1, all_ids=["legacy"])
    result = NoteGraphService(user_id="u1", db=db).generate_graph(
        NoteGraphRequest(time_start="2026-01-01T00:00:00Z", time_range_field=field)
    )
    note_nodes = [node for node in result.nodes if node.type == "note"]
    assert [node.id for node in note_nodes] == ["legacy"]  # nosec B101
    if column == "created_at":
        assert note_nodes[0].created_at is None  # nosec B101


@pytest.mark.parametrize("raw_ts", ["2026-01-01T00:00:00z", " 2026-01-01T00:00:00Z "])
def test_stored_utc_handles_lowercase_z_and_whitespace(raw_ts):
    parsed = NoteGraphService._stored_utc(raw_ts)
    assert parsed == datetime(2026, 1, 1, tzinfo=timezone.utc)  # nosec B101


@pytest.mark.parametrize("raw_ts", ["", "   "])
def test_stored_utc_returns_none_for_blank_strings(raw_ts):
    assert NoteGraphService._stored_utc(raw_ts) is None  # nosec B101


def test_apply_time_range_normalizes_naive_bounds_from_model_construct():
    service = NoteGraphService(user_id="u1", db=_mock_db(notes=[], note_count=0, all_ids=[]))
    req = NoteGraphRequest.model_construct(
        time_start=datetime(2026, 1, 1, 0, 0, 0),
        time_end=datetime(2026, 1, 2, 0, 0, 0),
        time_range_field="created_at",
        center_note_id=None,
    )
    note_map = {
        "in": {**_note("in"), "created_at": "2026-01-01T12:00:00Z"},
        "out": {**_note("out"), "created_at": "2026-01-03T00:00:00Z"},
    }
    assert service._apply_time_range(["in", "out"], note_map, req) == ["in"]  # nosec B101


def test_list_orphans_normalizes_lowercase_z_and_unreadable_created_at(monkeypatch):
    from types import SimpleNamespace

    notes = [
        {**_note("ok"), "created_at": " 2026-01-01T00:00:00z "},
        {**_note("bad"), "created_at": "not-a-timestamp"},
    ]
    db = _mock_db(notes=notes, note_count=2, all_ids=["ok", "bad"])
    service = NoteGraphService(user_id="u1", db=db)

    class _FakeProjectionStore:
        def get_projection_status(self):
            return SimpleNamespace(rebuild_state="ready", parser_version=1)

        def get_revision(self):
            return 1

        def count_dirty(self):
            return 0

        def list_orphan_note_ids(self, *, after_note_id, limit):
            return ["ok", "bad"]

    monkeypatch.setattr(service, "_projection_store", lambda: _FakeProjectionStore())
    orphan_nodes, has_more, next_cursor = service.list_orphans(limit=10, cursor=None)
    assert has_more is False and next_cursor is None  # nosec B101
    by_id = {node.id: node for node in orphan_nodes}
    assert by_id["ok"].created_at == datetime(2026, 1, 1, tzinfo=timezone.utc)  # nosec B101
    assert by_id["bad"].created_at is None  # nosec B101


def test_neighbors_route_exposes_edge_types_as_query_param_not_request_body():
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints.notes_graph import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/notes")
    schema = app.openapi()
    neighbors_get = schema["paths"]["/api/v1/notes/{note_id}/neighbors"]["get"]
    assert "requestBody" not in neighbors_get  # nosec B101
    query_params = {p["name"] for p in neighbors_get.get("parameters", []) if p.get("in") == "query"}
    assert "edge_types" in query_params  # nosec B101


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
