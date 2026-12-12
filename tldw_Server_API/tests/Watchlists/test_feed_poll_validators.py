"""Exercise feed validators and scheduling through native HTTP transports."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime, parsedate_to_datetime

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import fetchers, pipeline


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def watchlists_db(request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "false")
    monkeypatch.setenv("WATCHLISTS_304_BACKOFF_THRESHOLD", "3")
    monkeypatch.setattr(pipeline, "is_test_mode", lambda: False)
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(backend.get_pool().close_all)
        db = WatchlistsDatabase(user_id=7507, backend=backend)
    else:
        db = WatchlistsDatabase.for_user(7507)
    monkeypatch.setenv("JOBS_DB_URL", f"sqlite:///{tmp_path / 'jobs.db'}")
    monkeypatch.setattr(WatchlistsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    return db


@pytest_asyncio.fixture(autouse=True)
async def close_http_clients():
    yield
    await http_client.shutdown_http_client()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["httpx", "aiohttp"])
@pytest.mark.parametrize("retry_format", ["seconds", "date"])
@pytest.mark.parametrize("history", [False, True], ids=["direct", "history"])
async def test_poll_revalidates_and_defers_on_first_rate_limit(
    watchlists_db, monkeypatch, transport, retry_format, history
):
    db = watchlists_db
    seen = []
    retry_at = None
    old_date = "Wed, 21 Oct 2015 07:28:00 GMT"
    new_date = "Thu, 22 Oct 2015 07:28:00 GMT"

    async def feed(request):
        nonlocal retry_at
        seen.append((request.headers.get("If-None-Match"), request.headers.get("If-Modified-Since")))
        if len(seen) == 1:
            return web.Response(text="<rss><channel/></rss>", headers={"eTaG": '"one"', "lAsT-MoDiFied": old_date})
        if len(seen) == 2:
            return web.Response(status=304, headers={"ETAG": 'W/"two"', "LAST-MODIFIED": new_date})
        if len(seen) == 3:
            return web.Response(status=304, headers={"eTag": '"three"'})
        if len(seen) == 4:
            retry = (
                "60"
                if retry_format == "seconds"
                else format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
            )
            if retry_format == "date":
                retry_at = parsedate_to_datetime(retry)
            return web.Response(status=429, headers={"rEtRy-AfTeR": retry})
        return web.Response(text="<rss><channel/></rss>")

    app = web.Application()
    app.router.add_get("/feed", feed)
    async with TestServer(app, host="127.0.0.1") as server:
        url = str(server.make_url("/feed"))
        monkeypatch.setattr(fetchers, "_check_url_allowed_for_tenant", lambda target, tenant: target == url)
        # Scope the real adapter to the loopback fixture. Production feed URLs use normal egress policy.
        afetch = http_client.afetch
        scope = http_client.ConfiguredEndpointScope.from_url(url)

        async def fetch_from_server(**kwargs):
            return await afetch(transport=transport, configured_endpoint=scope, **kwargs)

        monkeypatch.setattr(http_client, "afetch", fetch_from_server)
        history_options = {"strategy": "atom", "max_pages": 2, "on_304": True} if history else {"strategy": "none"}
        source = db.create_source(
            name="Feed",
            url=url,
            source_type="rss",
            active=True,
            tags=[],
            group_ids=[],
            settings_json=json.dumps({"history": history_options}),
        )
        job = db.create_job(
            name="Poll",
            description=None,
            scope_json=json.dumps({"sources": [source.id]}),
            schedule_expr=None,
            schedule_timezone="UTC",
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
        )
        await pipeline.run_watchlist_job(7507, job.id)
        await pipeline.run_watchlist_job(7507, job.id)
        assert seen == [(None, None), ('"one"', old_date)]
        row = db.get_source(source.id)
        assert (row.etag, row.last_modified) == ('W/"two"', new_date)

        await pipeline.run_watchlist_job(7507, job.id)
        assert seen[-1] == ('W/"two"', new_date)

        start = datetime.now(timezone.utc)
        await asyncio.wait_for(pipeline.run_watchlist_job(7507, job.id), timeout=5)
        row = db.get_source(source.id)
        assert seen[-1] == ('"three"', new_date)
        assert row.status == "deferred"
        deadline = datetime.fromisoformat(row.defer_until)
        assert 58 <= (deadline - start).total_seconds() <= 65
        if retry_at is not None:
            assert deadline >= retry_at
        await pipeline.run_watchlist_job(7507, job.id)
        assert len(seen) == 4

        db.update_source_scrape_meta(source.id, defer_until=(start - timedelta(seconds=1)).isoformat())
        await pipeline.run_watchlist_job(7507, job.id)
        assert seen[4:] == [('"three"', new_date)]
