"""Portable history records for the SQLite-backed evaluation CLI."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tldw_Server_API.app.core.DB_Management.migrations import migrate_evaluations_database
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

_FIELDS = (
    "evaluation_id",
    "evaluation_type",
    "created_at",
    "input_data",
    "results",
    "metadata",
    "user_id",
    "status",
    "error_message",
    "completed_at",
    "embedding_provider",
    "embedding_model",
)
JSON_FIELDS = ("input_data", "results", "metadata")


def _utc_key(value: Any) -> str | None:
    """Compare offset, naive SQLite and historical Unix timestamps at microsecond precision."""
    try:
        # fromisoformat accepts any single separator, so a Unix value like
        # 65770801.000001 can otherwise become a date in the year 6577.
        decimal_epoch = isinstance(value, str) and re.fullmatch(r"[0-9]{8}\.[0-9]+", value.strip())
        instant = None if decimal_epoch else parse_iso_utc(value)
        if instant is None:
            if not isinstance(value, (int, float, str)) or isinstance(value, bool):
                return None
            instant = datetime.fromtimestamp(float(value), tz=timezone.utc)
        return instant.isoformat(timespec="microseconds")
    except (ValueError, OverflowError, OSError):
        return None


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    for field in JSON_FIELDS:
        value = data[field]
        try:
            data[field] = {} if field == "metadata" and not value else json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Evaluation {data['evaluation_id']!r} has invalid {field}") from exc
    return data


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)


@contextmanager
def read_history(
    path: Path,
    *,
    limit: int | None,
    window: tuple[datetime, datetime] | None,
) -> Iterator[tuple[tuple[str, ...], Iterator[dict[str, Any]]]]:
    """Yield field names and rows from one ordered snapshot without loading all results."""
    if not path.exists():
        yield _FIELDS, iter(())
        return
    with closing(_read_only(path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.create_function("history_utc", 1, _utc_key, deterministic=True)
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("BEGIN")
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone() is None:
            yield _FIELDS, iter(())
            return
        start, end = (_utc_key(bound) for bound in window) if window else (None, None)
        cursor = conn.execute(
            """SELECT * FROM internal_evaluations
               WHERE :start IS NULL OR history_utc(created_at) BETWEEN :start AND :end
               ORDER BY history_utc(created_at) DESC, evaluation_id DESC LIMIT :limit""",
            {"start": start, "end": end, "limit": -1 if limit is None else limit},
        )
        # Iterating the native cursor steps one row at a time and holds the same
        # read transaction throughout, including when writers append history.
        yield tuple(col[0] for col in cursor.description), map(_decode, cursor)


def _portable_record(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("expected a JSON object")
    unknown = raw.keys() - (*_FIELDS, "id")
    if unknown:
        raise ValueError(f"unsupported field(s): {', '.join(sorted(unknown))}")
    for field in ("evaluation_id", "evaluation_type"):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
    if _utc_key(raw.get("created_at")) is None:
        raise ValueError("invalid or missing created_at")
    if raw.get("completed_at") is not None and _utc_key(raw["completed_at"]) is None:
        raise ValueError("invalid completed_at")
    data = dict.fromkeys(_FIELDS)
    data.update({k: v for k, v in raw.items() if k != "id"})
    data["status"] = raw.get("status", "completed")
    if data["metadata"] is None:
        data["metadata"] = {}
    for field in JSON_FIELDS:
        if not isinstance(data[field], dict):
            raise ValueError(f"{field} must be a JSON object")
    for field in ("status", "user_id", "error_message", "embedding_provider", "embedding_model"):
        if data[field] is not None and not isinstance(data[field], str):
            raise ValueError(f"{field} must be a string or null")
    return data


def _scores(results: dict[str, Any]) -> Iterator[tuple[str, float]]:
    metrics = results.get("metrics", {})
    if not isinstance(metrics, dict):
        raise ValueError("results.metrics must be an object")
    for name, entry in metrics.items():
        score = entry.get("score", 0.0) if isinstance(entry, dict) else entry
        if score is None:
            continue
        # The history writer lets SQLite coerce finite numeric strings and
        # Boolean values to REAL, while retaining the original type in results.
        try:
            number = float(score)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid score for metric {name!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"invalid score for metric {name!r}")
        yield name, number


def _encoded(data: dict[str, Any]) -> dict[str, Any]:
    return {**data, **{k: json.dumps(data[k], sort_keys=True, allow_nan=False) for k in JSON_FIELDS}}


def _same_record(existing: sqlite3.Row, data: dict[str, Any]) -> bool:
    before = _encoded(_portable_record(_decode(existing)))
    after = data.copy()
    for key in ("created_at", "completed_at"):
        before[key], after[key] = _utc_key(before[key]), _utc_key(after[key])
    return before == after


def _insert_record(conn: sqlite3.Connection, raw: Any) -> bool:
    data = _portable_record(raw)
    scores = list(_scores(data["results"]))
    data = _encoded(data)
    key = data["evaluation_id"]
    existing = conn.execute("SELECT * FROM internal_evaluations WHERE evaluation_id=?", (key,)).fetchone()
    if existing:
        if _same_record(existing, data):
            return False
        raise ValueError("evaluation_id already has different data")
    inserted = conn.execute(
        """INSERT INTO internal_evaluations (
               evaluation_id, evaluation_type, created_at, input_data, results, metadata,
               user_id, status, error_message, completed_at, embedding_provider, embedding_model
           ) VALUES (
               :evaluation_id, :evaluation_type, :created_at, :input_data, :results, :metadata,
               :user_id, :status, :error_message, :completed_at, :embedding_provider, :embedding_model
           )""",
        data,
    )
    if inserted.rowcount != 1:
        raise ValueError("history insert was not applied")
    cursor = conn.executemany(
        "INSERT INTO evaluation_metrics (evaluation_id, metric_name, score, created_at) VALUES (?, ?, ?, ?)",
        ((key, name, score, data["created_at"]) for name, score in scores),
    )
    if cursor.rowcount != len(scores):
        raise ValueError("metric insert was not applied")
    return True


def _import_batch(path: Path, records: Iterable[Any]) -> tuple[int, int]:
    migrate_evaluations_database(path)
    inserted = skipped = 0
    with closing(sqlite3.connect(path, timeout=10)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        for number, raw in enumerate(records, 1):
            try:
                if _insert_record(conn, raw):
                    inserted += 1
                else:
                    skipped += 1
            except (ValueError, OverflowError, sqlite3.Error) as exc:
                key = raw.get("evaluation_id") if isinstance(raw, dict) else None
                raise ValueError(f"record {number} ({key!r}): {exc}") from exc
    return inserted, skipped


def import_history(path: Path, records: Iterable[Any], *, dry_run: bool) -> tuple[int, int]:
    """Replay a batch atomically, including its metric rows, or validate a private snapshot."""
    if not dry_run:
        return _import_batch(path, records)
    with TemporaryDirectory() as directory:
        target = Path(directory) / "history.sqlite"
        if path.exists():
            with closing(_read_only(path)) as source, closing(sqlite3.connect(target)) as copy:
                source.backup(copy)
        return _import_batch(target, records)
