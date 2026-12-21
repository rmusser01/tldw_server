"""Exercise history interchange through the registered tldw-evals command."""

import asyncio
import csv
import json
import os
import sqlite3
import tracemalloc
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from click.testing import CliRunner
from hypothesis import example, given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.evaluation_history import _utc_key
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.migrations import migrate_evaluations_database
from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager
from tldw_Server_API.cli.commands import export
from tldw_Server_API.cli.evals_cli import main

NOW = datetime(2025, 6, 9, 12, 34, 56, 123456, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def isolated_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def invoke(database, *args):
    return CliRunner().invoke(main, ["--db-path", str(database), "export", *map(str, args)])


def record(evaluation_id="original"):
    return {
        "evaluation_id": evaluation_id,
        "evaluation_type": "quality",
        "created_at": NOW.isoformat(),
        "input_data": {"text": "line, one\n第二"},
        "results": {"metrics": {"clarity": {"score": 0.75}}, "extra": [True, None]},
        "metadata": {"session_id": "original-session", "nested": {"x": 1}},
        "status": "completed",
        "completed_at": NOW.isoformat(),
        "user_id": "owner-7",
        "embedding_model": "local-model",
        "embedding_provider": "local",
    }


def seed(database, ids_and_times, payload="{}"):
    migrate_evaluations_database(database)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executemany(
            "INSERT INTO internal_evaluations (evaluation_id, evaluation_type, created_at, input_data, results) "
            "VALUES (?, 'quality', ?, ?, '{}')",
            ((key, when, payload) for key, when in ids_and_times),
        )


def identities(database):
    with closing(sqlite3.connect(database)) as conn:
        return conn.execute("SELECT evaluation_id FROM internal_evaluations ORDER BY evaluation_id").fetchall()


def test_selected_store_filters_native_utc_dates_before_limit(tmp_path, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz)

    monkeypatch.setattr(export, "datetime", FixedClock)
    db = tmp_path / "selected.sqlite"
    seed(DatabasePaths.get_evaluations_db_path(DatabasePaths.get_single_user_id()), [("other-store", NOW.isoformat())])
    seed(
        db,
        [
            ("future", "2025-06-09T12:34:56.123457Z"),
            ("now", NOW.isoformat()),
            ("epoch", NOW.timestamp() - 1),
            ("epoch-string", str(NOW.timestamp() - 2)),
            ("naive", "2025-06-09 12:30:00"),
            ("start", "2025-06-08T05:34:56.123456-07:00"),
            ("too-early", "2025-06-08T12:34:56.123455Z"),
        ],
    )
    config = tmp_path / "cli.yaml"
    config.write_text(f"database:\n  path: {db}\n", encoding="utf-8")
    output = tmp_path / "history.json"
    command = ["--config", str(config), "export", "evaluations", str(output), "--days", "1", "--limit", "5"]
    result = CliRunner().invoke(main, command)
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    assert [r["evaluation_id"] for r in json.loads(output.read_text(encoding="utf-8"))] == [  # nosec B101 - pytest assertion
        "now",
        "epoch",
        "epoch-string",
        "naive",
        "start",
    ]
    result = invoke(db, "evaluations", output, "--days", 0)
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    assert [r["evaluation_id"] for r in json.loads(output.read_text(encoding="utf-8"))] == ["now"]  # nosec B101 - pytest assertion


def test_unlimited_export_streams_all_tied_rows_and_honors_zero_limits(tmp_path):
    db = tmp_path / "selected.sqlite"
    count = 1207
    payload = json.dumps({"large": "a" * 8192})
    seed(db, ((f"id-{i:04d}", NOW.isoformat()) for i in range(count)), payload)
    output = tmp_path / "history.json"
    assert invoke(db, "evaluations", output, "--limit", 1).exit_code == 0  # nosec B101 - pytest assertion
    tracemalloc.start()
    try:
        result = invoke(db, "evaluations", output)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    rows = json.loads(output.read_text(encoding="utf-8"))
    assert [r["evaluation_id"] for r in rows] == [f"id-{i:04d}" for i in reversed(range(count))]  # nosec B101 - pytest assertion
    assert peak < 6_000_000  # nosec B101 - pytest assertion
    assert invoke(db, "evaluations", output, "--limit", 2).exit_code == 0  # nosec B101 - pytest assertion
    assert [r["evaluation_id"] for r in json.loads(output.read_text(encoding="utf-8"))] == ["id-1206", "id-1205"]  # nosec B101 - pytest assertion
    assert invoke(db, "evaluations", output, "--limit", 0).exit_code == 0  # nosec B101 - pytest assertion
    assert json.loads(output.read_text(encoding="utf-8")) == []  # nosec B101 - pytest assertion
    assert invoke(db, "evaluations", output, "--format", "csv", "--limit", 0).exit_code == 0  # nosec B101 - pytest assertion
    with output.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert "evaluation_id" in reader.fieldnames and list(reader) == []  # nosec B101 - pytest assertion


@pytest.mark.parametrize("api_schema", [False, True])
def test_export_import_round_trip_reopened_store_with_metric_rows_and_original_identity(tmp_path, api_schema):
    source, target = tmp_path / "source.sqlite", tmp_path / "target.sqlite"
    if api_schema:
        EvaluationsDatabase(str(source))
        EvaluationsDatabase(str(target))
    manager = EvaluationManager(db_path=source)
    original = record()
    key = asyncio.run(
        manager.store_evaluation("quality", original["input_data"], original["results"], original["metadata"])
    )
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute(
            "UPDATE internal_evaluations SET user_id='owner-7', status='failed', error_message='late', "
            "embedding_model='local-model', completed_at=? WHERE evaluation_id=?",
            (NOW.isoformat(), key),
        )
    seed(target, [("existing", NOW.isoformat())])
    output = tmp_path / "bundle.json"
    result = invoke(source, "evaluations", output)
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    assert [r["evaluation_id"] for r in json.loads(output.read_text(encoding="utf-8"))] == [key]  # nosec B101 - pytest assertion
    result = invoke(target, "import", output, "--type", "evaluations")
    assert result.exit_code == 0 and "Imported 1 evaluations" in result.output  # nosec B101 - pytest assertion
    reopened = asyncio.run(EvaluationManager(db_path=target).get_history())["items"]
    restored = next(r for r in reopened if r["evaluation_id"] == key)
    assert {k: v for k, v in restored.items() if k != "id"} == {  # nosec B101 - pytest assertion
        k: v for k, v in json.loads(output.read_text(encoding="utf-8"))[0].items() if k != "id"
    }
    result = invoke(target, "import", output, "--type", "evaluations")
    assert result.exit_code == 0 and "Imported 0 evaluations" in result.output  # nosec B101 - pytest assertion
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute(  # nosec B101 - pytest assertion
            "SELECT metric_name, score FROM evaluation_metrics WHERE evaluation_id=?", (key,)
        ).fetchall() == [("clarity", 0.75)]
    assert identities(target) == sorted([(key,), ("existing",)])  # nosec B101 - pytest assertion


def test_validated_dry_run_singleton_and_idempotent_intra_file_duplicate(tmp_path):
    db, bundle = tmp_path / "new.sqlite", tmp_path / "input.json"
    bundle.write_text(json.dumps(record()), encoding="utf-8")
    result = invoke(db, "import", bundle, "--type", "evaluations", "--dry-run")
    assert result.exit_code == 0 and "Would import 1" in result.output  # nosec B101 - pytest assertion
    assert not db.exists()  # nosec B101 - pytest assertion
    bundle.write_text(json.dumps([record(), {**record(), "id": 37}]), encoding="utf-8")
    result = invoke(db, "import", bundle, "--type", "evaluations")
    assert result.exit_code == 0 and "Imported 1 evaluations" in result.output  # nosec B101 - pytest assertion
    assert identities(db) == [("original",)]  # nosec B101 - pytest assertion
    bundle.write_text(json.dumps(record()), encoding="utf-8")
    result = invoke(db, "import", bundle, "--type", "evaluations", "--dry-run")
    assert result.exit_code == 0 and "Would import 0" in result.output  # nosec B101 - pytest assertion


@pytest.mark.parametrize(
    "bad",
    [
        {"evaluation_id": "broken"},
        {**record("broken"), "results": []},
        {**record("broken"), "created_at": "not-a-date"},
        {**record("broken"), "results": {"metrics": {"x": {"score": "invalid"}}}},
        {**record("broken"), "newer_schema_field": 99},
        {**record("first"), "input_data": {"different": True}},
    ],
)
def test_batch_validation_reports_failing_record_and_rolls_back_parents_and_metrics(tmp_path, bad):
    db, bundle = tmp_path / "selected.sqlite", tmp_path / "batch.json"
    seed(db, [("untouched", NOW.isoformat())])
    bundle.write_text(json.dumps([record("first"), bad]), encoding="utf-8")
    for flags in (["--dry-run"], []):
        result = invoke(db, "import", bundle, "--type", "evaluations", *flags)
        assert result.exit_code != 0 and "record 2" in result.output.lower(), result.output  # nosec B101 - pytest assertion
        assert identities(db) == [("untouched",)]  # nosec B101 - pytest assertion
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM evaluation_metrics").fetchone() == (0,)  # nosec B101 - pytest assertion


def test_native_constraint_rolls_back_batch_and_is_checked_in_dry_run(tmp_path):
    db, bundle = tmp_path / "selected.sqlite", tmp_path / "batch.json"
    seed(db, [("untouched", NOW.isoformat())])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER no_bad BEFORE INSERT ON evaluation_metrics WHEN NEW.evaluation_id='rejected' "
            "BEGIN SELECT RAISE(ABORT, 'metric write blocked'); END"
        )
    bundle.write_text(json.dumps([record("first"), record("rejected")]), encoding="utf-8")
    for flags in (["--dry-run"], []):
        result = invoke(db, "import", bundle, "--type", "evaluations", *flags)
        assert result.exit_code == 1 and "record 2" in result.output.lower() and "rejected" in result.output  # nosec B101 - pytest assertion
        assert identities(db) == [("untouched",)]  # nosec B101 - pytest assertion
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TRIGGER no_bad")
    result = invoke(db, "import", bundle, "--type", "evaluations")
    assert result.exit_code == 0 and "Imported 2 evaluations" in result.output  # nosec B101 - pytest assertion
    assert identities(db) == [("first",), ("rejected",), ("untouched",)]  # nosec B101 - pytest assertion


def test_late_corrupt_source_preserves_previous_output_and_selected_database(tmp_path):
    db, output = tmp_path / "selected.sqlite", tmp_path / "artifact.json"
    seed(db, [("corrupt", NOW.isoformat())], payload="{")
    output.write_text("previous complete export", encoding="utf-8")
    result = invoke(db, "evaluations", output)
    assert result.exit_code == 1 and output.read_text(encoding="utf-8") == "previous complete export"  # nosec B101 - pytest assertion
    result = invoke(db, "evaluations", db)
    assert result.exit_code == 1 and identities(db) == [("corrupt",)]  # nosec B101 - pytest assertion


@pytest.mark.parametrize("format_name", ["csv", "json"])
def test_empty_database_exports_readable_file_without_initializing_history(tmp_path, format_name):
    db, output = tmp_path / "selected.sqlite", tmp_path / "history"
    db.touch()
    result = invoke(db, "evaluations", output, "--format", format_name)
    assert result.exit_code == 0 and "Exported 0" in result.output, result.output  # nosec B101 - pytest assertion
    if format_name == "csv":
        assert "evaluation_id" in next(csv.reader(output.read_text(encoding="utf-8").splitlines()))  # nosec B101 - pytest assertion
    else:
        assert json.loads(output.read_text(encoding="utf-8")) == []  # nosec B101 - pytest assertion
    assert db.stat().st_size == 0  # nosec B101 - pytest assertion


def test_csv_json_cells_and_read_snapshot_across_concurrent_changes(tmp_path, monkeypatch):
    db, output = tmp_path / "selected.sqlite", tmp_path / "history.csv"
    seed(db, [(f"id-{i:04d}", NOW.isoformat()) for i in range(300)], json.dumps(record()["input_data"]))
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    writerow = csv.DictWriter.writerow
    writes = 0

    def append_during_export(writer, row):
        nonlocal writes
        if writes == 5:
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("DELETE FROM internal_evaluations WHERE evaluation_id='id-0000'")
                conn.execute("UPDATE internal_evaluations SET evaluation_id='new' WHERE evaluation_id='id-0001'")
        writes += 1
        return writerow(writer, row)

    monkeypatch.setattr(csv.DictWriter, "writerow", append_during_export)
    result = invoke(db, "evaluations", output, "--format", "csv")
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["evaluation_id"] for r in rows] == [f"id-{i:04d}" for i in reversed(range(300))]  # nosec B101 - pytest assertion
    assert json.loads(rows[0]["input_data"]) == record()["input_data"]  # nosec B101 - pytest assertion
    assert ("new",) in identities(db)  # nosec B101 - pytest assertion


def test_invalid_batch_json_and_unsafe_path_do_not_touch_default_history(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import db_path_utils

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "trusted"))
    monkeypatch.setattr(db_path_utils, "is_test_context", lambda: False)
    db = DatabasePaths.get_evaluations_db_path(DatabasePaths.get_single_user_id())
    seed(db, [("default", NOW.isoformat())])
    bundle = tmp_path / "batch.json"
    bundle.write_text('[{"truncated":', encoding="utf-8")
    result = invoke(db, "import", bundle, "--type", "evaluations")
    assert result.exit_code == 1 and "batch" in result.output.lower()  # nosec B101 - pytest assertion
    bundle.write_text(json.dumps(record()), encoding="utf-8")
    outside = tmp_path / "untrusted.sqlite"
    result = invoke(outside, "import", bundle, "--type", "evaluations")
    assert result.exit_code == 1 and identities(db) == [("default",)]  # nosec B101 - pytest assertion
    output = tmp_path / "history.json"
    result = invoke(outside, "evaluations", output)
    assert result.exit_code == 1 and not output.exists()  # nosec B101 - pytest assertion


def test_conflict_with_persisted_id_rolls_back_earlier_new_record(tmp_path):
    db, bundle = tmp_path / "selected.sqlite", tmp_path / "batch.json"
    bundle.write_text(json.dumps(record("stored")), encoding="utf-8")
    assert invoke(db, "import", bundle, "--type", "evaluations").exit_code == 0  # nosec B101 - pytest assertion
    bundle.write_text(json.dumps([record("new"), {**record("stored"), "status": "failed"}]), encoding="utf-8")
    for flags in ([], ["--dry-run"]):
        result = invoke(db, "import", bundle, "--type", "evaluations", *flags)
        assert result.exit_code == 1 and "record 2" in result.output.lower() and "stored" in result.output  # nosec B101 - pytest assertion
        assert identities(db) == [("stored",)]  # nosec B101 - pytest assertion


def test_replacing_an_export_preserves_private_permissions_and_link_target(tmp_path):
    db, output = tmp_path / "selected.sqlite", tmp_path / "history.json"
    seed(db, [("private", NOW.isoformat())])
    output.write_text("old", encoding="utf-8")
    output.chmod(0o600)
    # Windows chmod controls only the read-only flag. Compare its actual mode
    # across replacement while still requiring exactly 0600 on POSIX.
    expected_mode = output.stat().st_mode & 0o777 if os.name == "nt" else 0o600
    alias = tmp_path / "latest.json"
    alias.symlink_to(output)
    result = invoke(db, "evaluations", alias)
    assert result.exit_code == 0 and alias.is_symlink(), result.output  # nosec B101 - pytest assertion
    assert [r["evaluation_id"] for r in json.loads(output.read_text(encoding="utf-8"))] == ["private"]  # nosec B101 - pytest assertion
    assert output.stat().st_mode & 0o777 == expected_mode  # nosec B101 - pytest assertion


@given(
    st.datetimes(min_value=datetime(1971, 1, 1), max_value=datetime(2037, 12, 31)),
    st.integers(min_value=-720, max_value=840),
)
@example(naive=datetime(1972, 2, 1, 5, 40, 1, 1), offset_minutes=0)
def test_history_order_keys_agree_for_equivalent_sqlite_and_unix_timestamps(naive, offset_minutes):
    instant = naive.replace(tzinfo=timezone.utc)
    shifted = instant.astimezone(timezone(timedelta(minutes=offset_minutes)))
    expected = instant.isoformat(timespec="microseconds")
    values = (naive.isoformat(" "), shifted.isoformat(), instant.timestamp(), str(instant.timestamp()))
    assert all(_utc_key(value) == expected for value in values)  # nosec B101 - pytest assertion
    assert _utc_key(instant + timedelta(microseconds=1)) > expected  # nosec B101 - pytest assertion


def test_compact_calendar_dates_still_sort_as_dates():
    assert _utc_key("20241231") == _utc_key("2024-12-31")  # nosec B101 - pytest assertion
    assert _utc_key("20241231T010203.456789Z") == _utc_key("2024-12-31 01:02:03.456789")  # nosec B101 - pytest assertion


def test_round_trip_metric_types_stored_by_the_native_history_writer(tmp_path):
    source, target = tmp_path / "source.sqlite", tmp_path / "target.sqlite"
    output = tmp_path / "history.json"
    metrics = {"probability": {"score": "0.375"}, "match": {"score": True}, "missing": {}}
    key = asyncio.run(EvaluationManager(db_path=source).store_evaluation("quality", {}, {"metrics": metrics}))
    assert invoke(source, "evaluations", output).exit_code == 0  # nosec B101 - pytest assertion
    result = invoke(target, "import", output, "--type", "evaluations")
    assert result.exit_code == 0, result.output  # nosec B101 - pytest assertion
    with closing(sqlite3.connect(target)) as conn:
        stored = conn.execute("SELECT results FROM internal_evaluations WHERE evaluation_id=?", (key,)).fetchone()
        assert json.loads(stored[0])["metrics"] == metrics  # nosec B101 - pytest assertion
        scores = conn.execute("SELECT metric_name, score FROM evaluation_metrics ORDER BY metric_name").fetchall()
        assert scores == [("match", 1.0), ("missing", 0.0), ("probability", 0.375)]  # nosec B101 - pytest assertion
