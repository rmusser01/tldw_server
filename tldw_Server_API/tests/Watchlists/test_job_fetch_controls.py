"""Exercise job fetch controls at the runner and HTTP boundary."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import fetchers, pipeline


@pytest.fixture
def setup_job(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///" + str(tmp_path / "jobs.db"))
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "false")
    monkeypatch.setenv("WATCHLIST_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("WATCHLIST_PER_HOST_DELAY_MS", "0")
    monkeypatch.setattr(pipeline, "is_test_mode", lambda: False)
    monkeypatch.setattr(fetchers, "_check_url_allowed_for_tenant", lambda *args: True)
    db = WatchlistsDatabase.for_user(581)

    def create(urls, *, policy=None, delay=0, source_type="rss", concurrency=4):
        sources = [db.create_source(name=url, url=url, source_type=source_type, tags=[], group_ids=[]) for url in urls]
        job = db.create_job(
            name="Controlled",
            description=None,
            scope_json=json.dumps({"sources": [s.id for s in sources]}),
            schedule_expr=None,
            schedule_timezone="UTC",
            active=True,
            max_concurrency=concurrency,
            per_host_delay_ms=delay,
            retry_policy_json=json.dumps(policy or {}),
            output_prefs_json="{}",
        )
        return db, job, sources

    return create


@pytest.mark.asyncio
@pytest.mark.parametrize("delay,floor,expected", [(250, 750, 0.75), (500, 0, 0.5)])
async def test_hosts_make_progress_and_obey_floor_and_ceiling(setup_job, monkeypatch, delay, floor, expected):
    urls = ["https://a.test/1", "https://a.test/2", "https://b.test/3", "https://c.test/4"]
    db, job, sources = setup_job(urls, delay=delay)
    monkeypatch.setenv("WATCHLIST_PER_HOST_DELAY_MS", str(floor))
    starts = []
    active = peak = 0
    loop = asyncio.get_running_loop()
    now = loop.time()
    yield_control = asyncio.sleep

    async def sleep(seconds):
        nonlocal now
        now += seconds
        await yield_control(0)

    async def fetch(*, url, **kwargs):
        nonlocal active, peak
        starts.append((url, now))
        active += 1
        peak = max(peak, active)
        await yield_control(0)
        active -= 1
        return httpx.Response(200, text="<rss><channel/></rss>")

    monkeypatch.setattr(loop, "time", lambda: now)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(http_client, "afetch", fetch)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert peak == 2
    assert starts[1][0] == urls[2]
    assert dict(starts)[urls[1]] - dict(starts)[urls[0]] >= expected
    assert [s["source_id"] for s in result["source_statuses"]] == [s.id for s in sources]
    assert db.get_run(result["run_id"]).status == "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [(500, 3), (404, 1), (429, 1), (503, 1)])
async def test_retry_budget_and_server_deferral(setup_job, monkeypatch, status, expected):
    db, job, sources = setup_job(["https://a.test/rss"], policy={"retries": 2, "backoff_seconds": 2})
    sleeps = []
    calls = []

    async def sleep(seconds):
        sleeps.append(seconds)

    async def fetch(**kwargs):
        calls.append(kwargs)
        return httpx.Response(status, headers={"Retry-After": "35"} if status in {429, 503} else {})

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(http_client, "afetch", fetch)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert len(calls) == expected
    assert all(call["retry"].attempts == 1 for call in calls)
    assert sum(sleeps) == (6 if expected == 3 else 0)
    if status in {429, 503}:
        assert db.get_source(sources[0].id).defer_until
        assert result["source_statuses"][0]["status"] == "deferred"
    else:
        assert db.get_source(sources[0].id).consec_errors == 1


@pytest.mark.asyncio
async def test_retry_does_not_repeat_prior_items_or_poll_cancelled_runs(setup_job, monkeypatch):
    db, job, _ = setup_job(["https://a.test/1", "https://a.test/2"], policy={"retries": 3, "backoff_seconds": 1})
    calls = []

    async def fetch(**kwargs):
        calls.append(kwargs["url"])
        return httpx.Response(502)

    async def cancel(_seconds):
        runs, _ = db.list_runs_for_job(job.id, limit=1, offset=0)
        db.update_run(runs[0].id, status="cancelled")

    monkeypatch.setattr(http_client, "afetch", fetch)
    monkeypatch.setattr(asyncio, "sleep", cancel)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert result["status"] == "cancelled"
    assert calls == ["https://a.test/1"]


@pytest.mark.asyncio
async def test_site_retry_skips_permanent_extraction_misses_and_keeps_counts_local(setup_job, monkeypatch):
    urls = ["https://site.test/a", "https://second.test/b"]
    db, job, _ = setup_job(urls, policy={"retries": 1, "backoff_seconds": 0}, source_type="site")
    calls = []

    async def article(url):
        calls.append(url)
        await asyncio.sleep(0)
        if url == urls[1]:
            return None
        if calls.count(url) == 1:
            raise TimeoutError
        return {"title": "Post", "url": url, "content": "Published article"}

    monkeypatch.setattr(pipeline, "fetch_site_article", article)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert calls.count(urls[0]) == 2
    assert calls.count(urls[1]) == 1
    assert result["status"] == "partial"
    assert [(s["items_found"], s["items_ingested"]) for s in result["source_statuses"]] == [(1, 1), (1, 0)]


@pytest.mark.asyncio
async def test_host_deferred_without_blocking_other_workers(setup_job, monkeypatch):
    urls = ["https://a.test/1", "https://a.test/2", "https://b.test/3"]
    db, job, sources = setup_job(urls, policy={"retries": 2, "backoff_seconds": 0})
    calls = []

    async def fetch(*, url, **kwargs):
        calls.append(url)
        if url == urls[0]:
            return httpx.Response(429, headers={"Retry-After": "60"})
        return httpx.Response(200, text="<rss><channel/></rss>")

    monkeypatch.setattr(http_client, "afetch", fetch)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert sorted(calls) == sorted([urls[0], urls[2]])
    assert db.get_source(sources[1].id).defer_until
    assert [s["status"] for s in result["source_statuses"]] == ["deferred", "deferred", "ok"]


@pytest.mark.asyncio
async def test_network_exhaustion_is_scoped_to_one_source(setup_job, monkeypatch):
    from tldw_Server_API.app.core.exceptions import NetworkError

    urls = ["https://a.test/1", "https://b.test/2"]
    db, job, _ = setup_job(urls, policy={"retries": 1, "backoff_seconds": 0})
    calls = []

    async def fetch(*, url, **kwargs):
        calls.append(url)
        if url == urls[0]:
            raise NetworkError("TimeoutError")
        return httpx.Response(200, text="<rss><channel/></rss>")

    monkeypatch.setattr(http_client, "afetch", fetch)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert calls.count(urls[0]) == 2
    assert calls.count(urls[1]) == 1
    assert result["source_errors"] == 1


@pytest.mark.asyncio
async def test_task_cancellation_drains_concurrent_workers(setup_job, monkeypatch):
    db, job, _ = setup_job(["https://a.test/a", "https://b.test/b"])
    started = asyncio.Event()
    active = set()

    async def fetch(*, url, **kwargs):
        active.add(url)
        if len(active) == 2:
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            active.remove(url)

    monkeypatch.setattr(http_client, "afetch", fetch)
    task = asyncio.create_task(pipeline.run_watchlist_job(581, job.id))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not active
    runs, _ = db.list_runs_for_job(job.id, limit=1, offset=0)
    assert runs[0].status == "cancelled"


@pytest.mark.asyncio
async def test_exhausted_article_retries_do_not_abort_remaining_rss_items(setup_job, monkeypatch):
    feed_url = "https://feed.test/rss"
    bad_item = "https://feed.test/items/1"
    good_item = "https://feed.test/items/2"
    db, job, sources = setup_job([feed_url], policy={"retries": 1, "backoff_seconds": 0})
    rss_xml = (
        "<rss><channel><title>Feed</title>"
        f"<item><title>First</title><link>{bad_item}</link></item>"
        f"<item><title>Second</title><link>{good_item}</link></item>"
        "</channel></rss>"
    )
    article_calls: list[str] = []

    async def fetch(*, url, **kwargs):
        return httpx.Response(200, text=rss_xml)

    async def article(url):
        article_calls.append(url)
        if url == bad_item:
            raise TimeoutError("timed out")
        return {"title": "Second", "url": url, "content": "Healthy item body"}

    monkeypatch.setattr(http_client, "afetch", fetch)
    monkeypatch.setattr(pipeline, "fetch_site_article", article)
    result = await pipeline.run_watchlist_job(581, job.id)
    assert article_calls.count(bad_item) == 2
    assert article_calls.count(good_item) == 1
    assert result["source_statuses"][0]["status"] == "partial:extraction"
    assert result["source_statuses"][0]["items_found"] == 2
    assert result["source_statuses"][0]["items_ingested"] == 1
    assert db.get_source(sources[0].id).consec_errors == 0


def test_blank_fetch_control_env_vars_use_defaults(monkeypatch):
    from types import SimpleNamespace
    from tldw_Server_API.app.core.Watchlists.fetch_controls import RunFetchControls

    monkeypatch.setenv("WATCHLIST_MAX_CONCURRENCY", "")
    monkeypatch.setenv("WATCHLIST_PER_HOST_DELAY_MS", "   ")
    job = SimpleNamespace(max_concurrency=4, per_host_delay_ms=250, retry_policy_json="{}")
    controls = RunFetchControls(job, lambda: False)
    assert controls.workers == 4
    assert controls.interval == 0.25
