"""Exercise the registered SQLite benchmark with real and timed probes."""

import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Barrier, local

import pytest
from click.testing import CliRunner, Result

from tldw_Server_API.cli.commands import testing
from tldw_Server_API.cli.evals_cli import main


@pytest.fixture
def selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "selected #1.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE example (value TEXT)")
    return path


def invoke(path: Path, *options: str) -> Result:
    return CliRunner().invoke(
        main, ["--quiet", "--db-path", str(path), "test", "benchmark", "--duration", "1", *options]
    )


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--duration", "0"),
        ("--duration", "-1"),
        ("--concurrent", "0"),
        ("--concurrent", "-1"),
        ("--concurrent", "33"),
    ],
)
def test_invalid_controls_are_usage_errors(selected: Path, option: str, value: str) -> None:
    result = invoke(selected, option, value)
    assert result.exit_code == 2 and option in result.output, result.output


@pytest.mark.parametrize("workers", [1, 3])
def test_window_counts_only_completed_overlapping_probes(
    selected: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    # No worker can complete its first operation until all have entered SQLite.
    simultaneous = Barrier(workers, timeout=5)
    clock = local()
    paths = []
    closed = []
    rows = {}
    connect = sqlite3.connect

    class RecordingConnection(sqlite3.Connection):
        def execute(self, sql: str, *args, **kwargs):
            if sql == "SELECT 1":
                simultaneous.wait()
                clock.now = getattr(clock, "now", 0.0) + 0.4
            return super().execute(sql, *args, **kwargs)

        def close(self) -> None:
            closed.append(self)
            super().close()

    def open_database(database, *args, **kwargs):
        conn = connect(database, *args, factory=RecordingConnection, **kwargs)
        paths.append(Path(conn.execute("PRAGMA database_list").fetchone()[2]))
        return conn

    monkeypatch.setattr(sqlite3, "connect", open_database)
    monkeypatch.setattr(testing, "monotonic", lambda: getattr(clock, "now", 0.0), raising=False)
    monkeypatch.setattr(
        testing, "print_table", lambda data, title: rows.update((row["Metric"], row["Value"]) for row in data)
    )
    result = invoke(selected, "--concurrent", str(workers))
    assert result.exit_code == 0, result.output
    assert paths == [selected] * workers and len(closed) == workers
    assert rows == {
        "Duration Seconds": 1,
        "Total Operations": 2 * workers,
        "Operations Per Second": f"{2 * workers:.2f}",
        "Avg Operation Time Ms": "400.000",
    }


def test_no_completion_within_window_is_an_error(selected: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 0.0])
    monkeypatch.setattr(testing, "monotonic", lambda: next(ticks, 2.0), raising=False)
    result = invoke(selected)
    assert result.exit_code == 1 and "no operations" in result.output.lower(), result.output
    assert "Benchmark Results" not in result.output


def test_missing_database_is_not_created(selected: Path) -> None:
    missing = selected.with_name("missing.db")
    result = invoke(missing, "--concurrent", "3")
    assert result.exit_code == 1 and "Benchmark Results" not in result.output
    assert not missing.exists()


def test_path_error_is_reported_as_a_cli_failure(selected: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.DB_Management import db_path_utils
    from tldw_Server_API.app.core.exceptions import InvalidStoragePathError

    def reject(*args, **kwargs):
        raise InvalidStoragePathError("invalid_path")

    monkeypatch.setattr(db_path_utils, "resolve_trusted_database_path", reject)
    result = invoke(selected)
    assert result.exit_code == 1 and "Benchmark failed" in result.output, result.output


def test_invalid_database_cannot_produce_successful_samples(selected: Path) -> None:
    selected.write_bytes(b"not SQLite" * 100)
    result = invoke(selected)
    assert result.exit_code == 1 and "Benchmark failed" in result.output
    assert "Benchmark Results" not in result.output
