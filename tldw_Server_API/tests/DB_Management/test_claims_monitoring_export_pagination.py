"""Claims analytics exports transfer one selected window independently of history length."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_analytics_exports import (
    ClaimsAnalyticsExportError,
    create_queued_artifact,
    normalize_export_request,
    process_export_artifact,
    render_export,
)
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

_TIMESTAMP = "2026-08-08T12:00:00.000Z"


def render(db, fmt, offset, *, limit=1, high_water=None, filters=None, max_bytes=10_000):
    return render_export(
        db,
        owner_user_id="7",
        format=fmt,
        filters={"event_type": "review", "severity": "info", "provider": "p", "model": "m"}
        if filters is None
        else filters,
        pagination={"offset": offset, "limit": limit},
        snapshot_at=_TIMESTAMP,
        snapshot_event_id=high_water,
        max_bytes=max_bytes,
    )


@pytest.fixture(scope="module")
def large_history(tmp_path_factory):
    db = MediaDatabase(db_path=str(tmp_path_factory.mktemp("claims-count") / "media.db"), client_id="export-tests")
    try:
        db.execute_query(
            """WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<100000)
               INSERT INTO claims_monitoring_events (user_id, event_type, severity, payload_json, created_at)
               SELECT '7', 'review', 'info',
                 CASE i % 5 WHEN 0 THEN '{"provider":"p","model":"m"}'
                            WHEN 1 THEN '{"provider":"p","model":"other"}'
                            WHEN 2 THEN '{"provider":true,"model":7}'
                            WHEN 3 THEN 'malformed' ELSE NULL END, ? FROM ids""",
            (_TIMESTAMP,),
            commit=True,
        )
        yield db
    finally:
        db.close_connection()


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_one_event_from_one_hundred_thousand_rows(large_history, monkeypatch, fmt):
    db = large_history
    counts = Counter()
    statements = []
    original = db.execute_query

    def execute(sql, params=None, **options):
        result = original(sql, params, **options)
        if "claims_monitoring_events" not in sql.lower():
            return result
        statements.append((sql, params))

        class Observed:
            def fetchall(self):
                rows = result.fetchall()
                counts["metadata_rows"] += sum("id" in dict(row) for row in rows)
                return rows

            def fetchone(self):
                row = result.fetchone()
                if row:
                    counts["payload_rows"] += "payload_source" in dict(row)
                    counts["scalar_rows"] += "total" in dict(row)
                return row

        return Observed()

    monkeypatch.setattr(db, "execute_query", execute)
    result = render(db, fmt, 18_000, high_water=100_000)
    if fmt == "json":
        payload = json.loads(result["payload_json"])
        assert payload["pagination"] == {"offset": 18_000, "limit": 1, "total": 20_000}
        assert payload["events"][0]["id"] == 90_005
    else:
        rows = list(csv.DictReader(io.StringIO(result["payload_csv"])))
        assert [row["id"] for row in rows] == ["90005"]
    assert counts["payload_rows"] == 1
    assert counts["metadata_rows"] == 1
    assert len(statements) <= 3
    if fmt == "json":
        assert counts["scalar_rows"] == 1
    page_sql, bind = next((sql, params) for sql, params in statements if " OFFSET " in sql.upper())
    with closing(sqlite3.connect(db.db_path_str)) as connection:
        plan = [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + page_sql, bind)]
    assert any("idx_claims_monitoring_events_user_created_id" in step for step in plan), plan
    assert not any("TEMP B-TREE" in step for step in plan)


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_offset_past_snapshot_end_returns_empty_with_exact_json_count(large_history, fmt):
    result = render(large_history, fmt, 10**25, high_water=50)
    assert result["event_count"] == 0
    if fmt == "json":
        assert json.loads(result["payload_json"])["pagination"]["total"] == 10
    else:
        assert list(csv.DictReader(io.StringIO(result["payload_csv"]))) == []


@pytest.mark.parametrize(
    "fmt,offset,oversize_position,expected_error",
    [
        ("json", 0, 2, True),
        ("csv", 0, 2, False),
        ("csv", 2, 0, True),
        ("csv", 1, 1, True),
    ],
)
def test_filtered_oversize_guard_follows_the_rendered_prefix(tmp_path, fmt, offset, oversize_position, expected_error):
    db = MediaDatabase(db_path=str(tmp_path / "guard.db"), client_id="guard")
    try:
        for i in range(3):
            raw = " " * 80_000 if i == oversize_position else '{"provider":"p","model":"m"}'
            db.execute_query(
                """INSERT INTO claims_monitoring_events (user_id, event_type, severity, payload_json, created_at)
                              VALUES ('7','review','info',?,?)""",
                (raw, _TIMESTAMP),
                commit=True,
            )
        if expected_error:
            with pytest.raises(ClaimsAnalyticsExportError) as error:
                render(db, fmt, offset, max_bytes=512)
            assert error.value.code == "claims_export_too_large"
        else:
            assert render(db, fmt, offset, max_bytes=512)["event_count"] == 1
    finally:
        db.close_connection()


def _exercise_artifact(db):
    def insert(owner, value, event_type="review", severity="info"):
        db.execute_query(
            """INSERT INTO claims_monitoring_events (user_id, event_type, severity, payload_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (owner, event_type, severity, value, _TIMESTAMP),
            commit=True,
        )

    matching = '{"provider":"p","model":"m"}'
    for data in (
        ("7", "bad JSON"),
        ("7", None),
        ("7", '{"provider":true,"model":7}'),
        ("8", matching),
        ("7", matching, "other"),
        ("7", matching, "review", "warning"),
        ("7", matching),
        ("7", matching),
        ("7", matching),
    ):
        insert(*data)
    high_water = db.get_claims_monitoring_event_high_water(user_id="7")
    artifacts = {}
    for fmt in ("json", "csv"):
        normalized = normalize_export_request(
            {
                "format": fmt,
                "filters": {"event_type": "review", "severity": "info", "provider": "p", "model": "m"},
                "pagination": {"limit": 1, "offset": 1},
            },
            owner_user_id="7",
            now=datetime.fromisoformat(_TIMESTAMP),
        )
        queued = create_queued_artifact(db, owner_user_id="7", normalized=normalized)
        assert queued["snapshot_event_id"] == high_water
        artifacts[fmt] = queued["export_id"]

    # This insert shares the timestamp of the old rows but is above the queued ID.
    insert("7", matching)
    for job_id, (fmt, artifact_id) in enumerate(artifacts.items(), 1):
        process_export_artifact(db, owner_user_id="7", export_id=artifact_id, job_id=job_id)
        stored = db.get_claims_analytics_export(artifact_id, user_id="7")
        assert stored["status"] == "ready"
        assert json.loads(stored["pagination_json"]) == {"limit": 1, "offset": 1}
        if fmt == "json":
            body = json.loads(stored["payload_json"])
            assert body["pagination"]["total"] == 3
            assert [row["id"] for row in body["events"]] == [high_water - 1]
        else:
            assert [row["id"] for row in csv.DictReader(io.StringIO(stored["payload_csv"]))] == [str(high_water - 1)]

    raw = render(db, "json", 0, limit=2, filters={}, high_water=high_water)
    assert [row["payload"] for row in json.loads(raw["payload_json"])["events"]] == [{}, {}]
    assert render(db, "csv", 3, high_water=high_water)["event_count"] == 0


def test_sqlite_queued_exports_keep_pagination_and_snapshot(tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "queued.db"), client_id="exports")
    try:
        _exercise_artifact(db)
    finally:
        db.close_connection()


@pytest.mark.integration
def test_postgres_queued_exports_keep_pagination_and_snapshot(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=":memory:", client_id="exports", backend=backend)
    try:
        _exercise_artifact(db)
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def test_offset_is_applied_once_across_tied_keyset_pages(large_history):
    result = render(large_history, "json", 998, limit=1_003, high_water=100_000, max_bytes=600_000)
    body = json.loads(result["payload_json"])
    assert body["pagination"]["total"] == 20_000
    assert [row["id"] for row in body["events"]] == list(range(4_995, 10_006, 5))


def test_direct_export_pins_backdated_insert_between_count_and_page(tmp_path, monkeypatch):
    db = MediaDatabase(db_path=str(tmp_path / "concurrent.db"), client_id="exports")

    def insert(when):
        db.execute_query(
            """INSERT INTO claims_monitoring_events (user_id, event_type, severity, payload_json, created_at)
               VALUES ('7','review','info','{}',?)""",
            (when,),
            commit=True,
        )

    try:
        insert(_TIMESTAMP)
        count = db.count_claims_monitoring_export_candidates

        def summary_then_insert(**kwargs):
            summary = count(**kwargs)
            insert("2026-08-01T00:00:00.000Z")
            return summary

        monkeypatch.setattr(db, "count_claims_monitoring_export_candidates", summary_then_insert)
        result = render(db, "json", 0, filters={})
        body = json.loads(result["payload_json"])
        assert body["pagination"]["total"] == 1
        assert [row["id"] for row in body["events"]] == [1]
    finally:
        db.close_connection()


def test_postgres_scalar_and_window_share_guarded_typed_filter_query():
    from unittest.mock import Mock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import claims_monitoring_event_ops as ops

    calls = Mock()
    calls.return_value.fetchone.return_value = {"total": 2, "filter_payload_oversized": 0}
    calls.return_value.fetchall.return_value = []
    db = SimpleNamespace(backend_type=BackendType.POSTGRESQL, execute_query=calls)
    filters = {"user_id": "7", "provider": "true", "model": "7", "max_event_id": 10, "max_filter_source_bytes": 123}
    ops.count_claims_monitoring_export_candidates(db, **filters)
    ops.count_claims_monitoring_export_candidates(db, **filters, prefix_limit=3)
    ops.list_claims_monitoring_events_page(db, **filters, limit=1, offset=3)
    (count_sql, count_params), (prefix_sql, prefix_params), (page_sql, page_params) = [
        call.args for call in calls.call_args_list
    ]
    filter_query = page_sql.split(" ORDER BY", 1)[0]
    assert filter_query in count_sql and filter_query in prefix_sql
    assert "ORDER BY" not in count_sql
    assert "ORDER BY created_at ASC, id ASC LIMIT ?" in prefix_sql
    assert "octet_length(" in filter_query
    assert "json_typeof(tldw_claims_safe_json(payload_json) -> 'provider') = 'string'" in filter_query
    assert "json_typeof(tldw_claims_safe_json(payload_json) -> 'model') = 'string'" in filter_query
    assert prefix_params == (*count_params, 3)
    assert page_params == (*count_params, 1, 3)
