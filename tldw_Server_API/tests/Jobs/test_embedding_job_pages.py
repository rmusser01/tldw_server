"""Check the media embedding jobs endpoint against both real Jobs backends."""

from contextlib import closing
from threading import get_ident
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings import jobs_adapter
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration

# Oldest first. All roots share a timestamp so every page needs the id tie-breaker.
_STATES = [
    "queued",
    "quarantined",
    "processing",
    "queued",
    "failed",
    "cancelled",
    "progress",
    "completed",
    "completed",
    "completed",
    "completed",
]


class _ObservedJobs(JobManager):
    """Record database work without replacing filtering, ordering or decoding."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reads: list[tuple[int, int]] = []
        self.decoded = 0

    def list_jobs(self, **kwargs):
        self.reads.append((get_ident(), kwargs["limit"]))
        return super().list_jobs(**kwargs)

    def _maybe_decrypt_json(self, *args, **kwargs):
        self.decoded += 1
        return super()._maybe_decrypt_json(*args, **kwargs)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def jobs(request, tmp_path, monkeypatch) -> JobManager:
    if request.param == "postgres":
        manager = _ObservedJobs(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        manager = _ObservedJobs(db_path=tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_adapter, "_jobs_manager", lambda: manager)
    monkeypatch.setattr(jobs_adapter, "_ROOT_READ_BATCH", 3)
    records = []
    for media, state in enumerate([*_STATES, "other-owner", "child"]):
        job = manager.create_job(
            domain="embeddings",
            job_type="embeddings_chunking" if state == "child" else "embeddings_pipeline",
            queue="low",
            owner_user_id="2" if state == "other-owner" else "1",
            payload={"media_id": media, "embedding_model": "test"},
        )
        status = "queued" if state in {"other-owner", "child", "progress"} else state
        records.append((status, 10 if state == "progress" else 0, job["id"]))
    with closing(manager._connect()) as conn, closing(conn.cursor()) as cur:
        query = "UPDATE jobs SET created_at='2026-01-01 00:00:00', status=?, progress_percent=? WHERE id=?"
        cur.executemany(query.replace("?", "%s") if manager.backend == "postgres" else query, records)
        conn.commit()
    manager.decoded = 0
    manager.reads.clear()
    return manager


@pytest.mark.asyncio
async def test_embedding_pages_match_filtered_root_order(jobs):
    from tldw_Server_API.app.api.v1.endpoints.media_embeddings import list_media_embedding_jobs

    loop_thread = get_ident()
    public = {"progress": "processing", "quarantined": "failed"}
    rows = [(index, public.get(raw, raw)) for index, raw in reversed(list(enumerate(_STATES)))]
    for status in ("queued", "processing", "failed", "cancelled", "completed", None):
        expected = [row for row in rows if status is None or row[1] == status]
        for offset in range(len(expected) + 1):
            page = await list_media_embedding_jobs(
                current_user=SimpleNamespace(id=1), status=status, limit=1, offset=offset
            )
            assert [(row["media_id"], row["status"]) for row in page["data"]] == expected[offset : offset + 1]
            more = offset + 1 < len(expected)
            assert page["has_more"] is more
            assert page["next_offset"] == (offset + 1 if more else None)
    assert jobs.reads and all(thread != loop_thread for thread, _ in jobs.reads)


def test_exact_pages_skip_rows_before_decoding(jobs):
    adapter = jobs_adapter.EmbeddingsJobsAdapter()
    page = adapter.list_jobs(user_id="1", status=None, limit=2, offset=8)
    assert [row["media_id"] for row in page] == [2, 1]
    assert jobs.decoded == 4  # Only payload and result per returned row.


def test_sparse_matches_are_read_in_bounded_batches(jobs):
    # SQL status narrowing skips terminal rows (completed/cancelled/failed/quarantined)
    # and scans only candidate (processing, queued) rows in bounded batches.
    page = jobs_adapter.EmbeddingsJobsAdapter().list_jobs(user_id="1", status="PROCESSING", limit=1, offset=1)
    assert [row["media_id"] for row in page] == [2]
    assert [size for _, size in jobs.reads] == [3]

    # Add non-progress queued rows ahead of the matches to exercise multi-batch cursor pagination.
    jobs.reads.clear()
    for media_id in (901, 902, 903):
        jobs.create_job(
            domain="embeddings",
            queue="low",
            job_type="embeddings_pipeline",
            owner_user_id="1",
            payload={"media_id": media_id, "embedding_model": "test"},
        )
    page2 = jobs_adapter.EmbeddingsJobsAdapter().list_jobs(user_id="1", status="PROCESSING", limit=1, offset=1)
    assert [row["media_id"] for row in page2] == [2]
    assert [size for _, size in jobs.reads] == [3, 3]


def test_list_jobs_offset_bounds_and_deduplicated_status_filters(jobs):
    from tldw_Server_API.app.core.Jobs.manager import BadRequestError, JobManager

    with pytest.raises(BadRequestError):
        jobs.list_jobs(domain="embeddings", status=[], limit=10, offset=-1)
    assert jobs.list_jobs(domain="embeddings", status=("processing", "queued"), limit=10, offset=2**63) == []
    assert JobManager._normalize_status_filter(["failed", "failed", "queued"]) == ("failed", "queued")
    assert JobManager._normalize_status_filter({"queued", "failed"}) == ("failed", "queued")
