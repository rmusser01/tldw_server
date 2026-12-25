"""Exercise bounded archive transactions against both supported Jobs backends."""

from __future__ import annotations

import base64
import gzip
import json
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Jobs import manager as jobs
from tldw_Server_API.app.core.Jobs.manager import JobManager


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Use isolated databases and force multiple pages with few rows."""
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS", "true")
    monkeypatch.setattr(jobs, "_PRUNE_BATCH_SIZE", 2)
    if request.param == "postgres":
        return JobManager(None, backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(tmp_path / "prune.db")


def _seed(manager: JobManager, index: int) -> int:
    """Store a distinct payload and result large enough to exercise compression."""
    job = manager.create_job(
        domain="archive-pages",
        queue="default",
        job_type="work",
        payload={"index": index, "text": "X" * 102400},
        owner_user_id="owner",
    )
    job_id = int(job["id"])
    result = json.dumps({"answer": index})
    with closing(manager._connect()) as conn, conn:
        if manager.backend == "postgres":
            conn.execute(
                "UPDATE jobs SET status='completed', completed_at='2019-01-01', result=%s::jsonb WHERE id=%s",
                (result, job_id),
            )
        else:
            conn.execute(
                "UPDATE jobs SET status='completed', completed_at='2019-01-01', result=? WHERE id=?",
                (result, job_id),
            )
    return job_id


def _stored(manager: JobManager) -> tuple[list[int], list[tuple[Any, ...]]]:
    """Observe committed data over a different connection."""
    with closing(manager._connect()) as conn:
        live = conn.execute("SELECT id FROM jobs WHERE domain='archive-pages' ORDER BY id").fetchall()
        archived = conn.execute(
            "SELECT id, payload, result, payload_compressed, result_compressed FROM jobs_archive "
            "WHERE domain='archive-pages' ORDER BY id"
        ).fetchall()
    return [row[0] for row in live], [tuple(row) for row in archived]


def _decode(value: str | bytes) -> dict[str, Any]:
    """SQLite stores gzip64 text and PostgreSQL stores binary gzip."""
    if isinstance(value, str):
        assert value.startswith("gzip64:")
        value = base64.b64decode(value.removeprefix("gzip64:"))
    decoded = json.loads(gzip.decompress(value))
    assert isinstance(decoded, dict)
    return decoded


@pytest.mark.parametrize("drop_json", [True, False])
def test_interrupt_then_resume_preserves_each_archive_once(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch, drop_json: bool
) -> None:
    """Interrupt the second page before commit and retry with both archive encodings."""
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", str(drop_json))
    ids = [_seed(manager, index) for index in range(5)]
    transaction = manager._prune_transaction
    durations: list[float] = []
    selected: list[int] = []
    select = jobs.ResourceMutation._select

    def observe_select(mutation: jobs.ResourceMutation, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = select(mutation, *args, **kwargs)
        if mutation.pruning:
            selected.append(len(rows))
        return rows

    @contextmanager
    def interrupt(*args: Any, **kwargs: Any) -> Iterator[None]:
        started = time.monotonic()
        with transaction(*args, **kwargs):
            yield
            if len(durations) == 1:
                raise RuntimeError("interrupted archive page")
        durations.append(time.monotonic() - started)

    monkeypatch.setattr(jobs.ResourceMutation, "_select", observe_select)
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_prune_transaction", interrupt)
        with pytest.raises(RuntimeError, match="interrupted archive page"):
            manager.prune_jobs(domain="archive-pages")
    live, archived = _stored(manager)
    assert live == ids[2:]
    assert [row[0] for row in archived] == ids[:2]
    assert manager.prune_jobs(domain="archive-pages", dry_run=True) == 3
    assert manager.prune_jobs(domain="archive-pages") == 3
    assert manager.prune_jobs(domain="archive-pages") == 0
    assert max(selected) == 2
    live, archived = _stored(manager)
    assert not live
    assert [row[0] for row in archived] == ids
    for index, (_, payload, result, compressed_payload, compressed_result) in enumerate(archived):
        expected = {"index": index, "text": "X" * 102400}
        assert _decode(compressed_payload) == expected
        assert _decode(compressed_result) == {"answer": index}
        if drop_json:
            assert payload is None and result is None
        else:
            assert (json.loads(payload) if isinstance(payload, str) else payload) == expected
            assert (json.loads(result) if isinstance(result, str) else result) == {"answer": index}


def test_prune_stops_at_original_high_water_mark(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """A backdated job inserted after page one belongs to the next sweep."""
    ids = [_seed(manager, index) for index in range(5)]
    transaction = manager._prune_transaction
    durations: list[float] = []
    inserted: list[int] = []

    @contextmanager
    def add_between_pages(*args: Any, **kwargs: Any) -> Iterator[None]:
        started = time.monotonic()
        with transaction(*args, **kwargs):
            yield
        durations.append(time.monotonic() - started)
        if not inserted:
            inserted.append(_seed(manager, 5))

    monkeypatch.setattr(manager, "_prune_transaction", add_between_pages)
    assert manager.prune_jobs(domain="archive-pages") == 5
    assert len(durations) == 3
    request.node.user_properties.append(("archive_commit_ms", [round(t * 1000, 2) for t in durations]))
    live, archived = _stored(manager)
    assert live == inserted
    assert [row[0] for row in archived] == ids


def test_retained_page_does_not_hide_later_jobs(manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """An active resource can fill an entire page without being prunable."""
    from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import make_command, make_request, sql

    monkeypatch.setattr(jobs, "_PRUNE_BATCH_SIZE", 1)
    active = manager.admit_resource_job(make_command(), request=make_request(key=None)).job
    sql(manager, "UPDATE jobs SET created_at='2019-01-01' WHERE id=?", (active["id"],))
    completed = _seed(manager, 0)

    assert manager.prune_jobs(statuses=["queued", "completed"]) == 1
    assert manager.get_job(active["id"]) is not None
    assert manager.get_job(completed) is None
