"""Real Jobs and content storage with an offline, controlled gateway."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from itertools import count
from unittest.mock import AsyncMock

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.tests.Watchlists.test_radar_store import spec
from tldw_Server_API.tests.Watchlists.test_watchlists_postgres_integration import _pg_backend

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]

TEXT = "The treatment group used 12% less water."
TARGET = {"provider": "openai", "model": "fixture"}


def extraction(version, **changes):
    """Return a literal supported finding unless the case changes a field."""
    return {
        "field": "principal_finding",
        "text": TEXT,
        "start": 0,
        "end": len(TEXT),
        "evidence_version": version,
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "The treatment group used 20% less water."},
        {"text": "The treatment group used 12% more water."},
        {"evidence_version": "1" * 64},
        {"start": -1},
        {"end": len(TEXT) + 1},
        {"start": False},
        {"field": "opinion"},
    ],
)
def test_invalid_fields_are_suppressed_individually(changes):
    from tldw_Server_API.app.core.Watchlists.academic_cards import verify

    version = "0" * 64
    result = verify(
        json.dumps({"claims": [extraction(version, **changes), extraction(version)]}), version, TEXT, "entry/summary"
    )
    assert result["claims"] == [{**extraction(version), "excerpt": TEXT, "locator": "entry/summary"}]


@pytest.fixture
def scenario(tmp_path, monkeypatch, request):
    from tldw_Server_API.app.core.DB_Management import research_radar_cards as cards
    from tldw_Server_API.app.core.Watchlists import academic_card_jobs as jobs

    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("RESEARCH_RADAR_CARD_PROVIDER", TARGET["provider"])
    monkeypatch.setenv("RESEARCH_RADAR_CARD_MODEL", TARGET["model"])
    monkeypatch.setenv("RESEARCH_RADAR_CARDS_PER_DAY", "1")
    monkeypatch.setattr(blocked_owners, "owner_blocked", lambda _: False)
    if getattr(request, "param", "sqlite") == "postgres":
        _, name = request.getfixturevalue("isolated_test_environment")
        backend = _pg_backend(name)
    else:
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "radar.db"))
        )
    db = WatchlistsDatabase(1, backend=backend)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: db)
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    store = cards.CardStore(db)
    wl = db.create_watchlist(name="Trial")
    body = {**spec(wl.id), "analysis_target": TARGET}
    monitor = store.create(body, "confirm")
    db.set_job_schedule_id(monitor["job_id"], "generation")
    monitor = store.activate(monitor["id"], 1, "generation", "2026-12-20T00:00:00+00:00")
    at = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(cards, "now", lambda: at)
    ticks = count()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.research_radar._now",
        lambda: (at - timedelta(hours=1) + timedelta(seconds=next(ticks))).isoformat(),
    )
    run, _ = store.admit(monitor, {"trigger": "scheduled", "generation": "generation", "slot": "2026-12-20"}, at)

    def observe(n=1, abstract=TEXT, status="available"):
        record = {
            "provider": "openalex",
            "record_id": f"W{n}",
            "aliases": {"openalex": f"W{n}"},
            "title": f"Trial {n}",
            "abstract": abstract,
            "metadata": {"abstract_status": status, "abstract_locator": "abstract_inverted_index"},
        }
        version, _ = store.progress(monitor, "openalex")
        store.save_page(monitor, run, "openalex", version, {}, [record], baseline=False, reset=True)
        return next(r["id"] for r in store.matches(watchlist_id=wl.id, run_id=None) if r["title"] == record["title"])

    def acquire():
        jobs.dispatch(store, manager)
        return manager.acquire_next_job(domain=jobs.DOMAIN, queue="default", worker_id="worker", lease_seconds=300)

    def finish(job):
        assert manager.complete_job(
            job["id"],
            worker_id=job["worker_id"],
            lease_id=job["lease_id"],
            expected_uuid=job["uuid"],
            completion_token=job["lease_id"],
        )

    async def reply(**kwargs):
        data = json.loads(kwargs["messages"][-1]["content"])
        assert set(data) == {"abstract", "evidence_version"}
        assert kwargs["llm_surface"] == "research"
        assert kwargs["model"] == "fixture" and kwargs["api_endpoint"] == "openai"
        content = json.dumps({"claims": [extraction(data["evidence_version"])], "suggestions": ["How general is it?"]})
        return {"choices": [{"message": {"content": content}}]}

    model = AsyncMock(side_effect=reply)
    monkeypatch.setattr(gateway, "perform_chat_api_call_async", model)
    return store, observe, acquire, finish, model, manager, monitor, jobs, cards


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["sqlite", "postgres"], indirect=True)
async def test_replay_and_budget(scenario, monkeypatch):
    store, observe, acquire, finish, model, manager, monitor, jobs, cards = scenario
    first, second = observe(), observe(2)
    job = acquire()
    assert acquire() is None
    await jobs.process(job, manager)
    await jobs.process(job, manager)
    finish(job)
    assert model.await_count == 1 and store.card(first)["claims"][0]["text"] == TEXT
    assert store.card(second)["status"] == "deferred"
    assert store.summary(monitor["watchlist_id"])["deferred"] == 1
    assert store.intent_summary()["pending"] == 1
    assert acquire() is None
    tomorrow = cards.now() + timedelta(days=1)
    monkeypatch.setattr(cards, "now", lambda: tomorrow)
    await jobs.process(acquire(), manager)
    assert store.card(second)["status"] == "ready"
    assert store.intent_summary() == {"pending": 0, "oldest": None}
    other = cards.CardStore(WatchlistsDatabase("2", backend=store.db.backend))
    with pytest.raises(KeyError):
        other.card(first)


@pytest.mark.asyncio
async def test_two_claimants_and_deleted_monitor(scenario):
    store, observe, acquire, _, model, manager, monitor, jobs, _ = scenario
    match = observe()
    job = acquire()
    started, resume = asyncio.Event(), asyncio.Event()
    reply = model.side_effect

    async def pause(**kwargs):
        started.set()
        await resume.wait()
        return await reply(**kwargs)

    model.side_effect = pause
    first = asyncio.create_task(jobs.process(job, manager))
    await asyncio.wait_for(started.wait(), 10)
    await jobs.process(job, manager)
    store.change(monitor["id"], 1, monitor["spec"], "deleted")
    resume.set()
    await first
    assert model.await_count == 1 and not store.card(match)["claims"]


def test_no_rights_no_egress(scenario, monkeypatch):
    store, observe, acquire, _, model, *_ = scenario
    for match in (observe(1, None), observe(2, TEXT, "restricted")):
        assert store.card(match)["status"] == "metadata"
    assert acquire() is None
    observe(3)
    monkeypatch.setenv("RESEARCH_RADAR_CARD_PROVIDER", "different")
    assert acquire() is None
    model.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_card_is_retryable_but_attempt_is_spent(scenario):
    store, observe, acquire, finish, model, manager, _, jobs, _ = scenario
    match = observe()
    job = acquire()
    model.side_effect = None
    model.return_value = {"choices": [{"message": {"refusal": "cannot answer"}}]}
    await jobs.process(job, manager)
    finish(job)
    assert store.card(match)["status"] == "failed"
    assert store.retry(match)["status"] == "deferred"
    assert acquire() is None


@pytest.fixture
def generous(scenario, monkeypatch):
    """Allow several attempts a day so that only the retry pause limits them."""
    store, _, _, _, _, _, monitor, *_ = scenario
    monkeypatch.setenv("RESEARCH_RADAR_CARDS_PER_DAY", "20")
    body = {**monitor["spec"], "limits": {**monitor["spec"]["limits"], "cards_per_day": 20}}
    store._sql(
        None,
        """UPDATE radar_monitors SET spec_json=REPLACE(spec_json,'"cards_per_day":1','"cards_per_day":20')
        WHERE owner_id=?""",
    )
    assert store.get(monitor["id"])["spec"] == body
    return scenario


@pytest.mark.asyncio
async def test_model_outage_pauses_the_queue_instead_of_failing_cards(generous, monkeypatch):
    """A short outage used to fail one card after another and spend the whole daily allowance."""
    store, observe, acquire, finish, model, manager, _, jobs, cards = generous
    first, second = observe(), observe(2)
    start, reply = cards.now(), model.side_effect
    model.side_effect = RuntimeError("provider secret")
    job = acquire()
    await jobs.process(job, manager)
    finish(job)
    for match in (first, second):
        assert store.card(match)["status"] == "pending"
    assert "secret" not in json.dumps(store.card(first))
    monkeypatch.setattr(cards, "now", lambda: start + timedelta(minutes=14))
    assert acquire() is None
    monkeypatch.setattr(cards, "now", lambda: start + timedelta(minutes=15))
    model.side_effect = reply
    for expected in (first, second):
        job = acquire()
        assert job["payload"]["match_id"] == expected
        await jobs.process(job, manager)
        finish(job)
        assert store.card(expected)["status"] == "ready"
    assert model.await_count == 3


@pytest.mark.asyncio
async def test_repeated_model_errors_eventually_fail_one_card(generous, monkeypatch):
    """A paper the model always rejects may not block the papers behind it forever."""
    store, observe, acquire, finish, model, manager, _, jobs, cards = generous
    first, second = observe(), observe(2)
    start = cards.now()
    model.side_effect = RuntimeError
    for minutes in (0, 15, 45, 105):
        monkeypatch.setattr(cards, "now", lambda minutes=minutes: start + timedelta(minutes=minutes))
        job = acquire()
        assert job["payload"]["match_id"] == first
        await jobs.process(job, manager)
        finish(job)
    assert store.card(first)["status"] == "failed"
    assert acquire()["payload"]["match_id"] == second


@pytest.mark.asyncio
async def test_record_without_an_abstract_does_not_hide_a_finished_card(scenario):
    """arXiv and OpenAlex describe the same paper, and either can lack the abstract."""
    store, observe, acquire, _, _, manager, monitor, jobs, _ = scenario
    match = observe()
    await jobs.process(acquire(), manager)
    ready = store.card(match)
    assert ready["status"] == "ready"
    assert observe(1, None, "missing") == match
    assert len(store.match(match)["observations"]) == 2
    assert store.card(match) == ready


def test_card_query_can_look_up_each_link(scenario):
    """Without the observation in the index, SQLite read every link again for every paper."""
    store, observe, *_ = scenario
    observe()
    seen = []
    execute = store._sql

    def spy(conn, statement, *args):
        seen.append((statement, args))
        return execute(conn, statement, *args)

    store._sql = spy
    list(store._rows())
    statement, args = next(s for s in seen if "WITH observations" in s[0])
    plan = [row["detail"] for row in store.db.backend.execute("EXPLAIN QUERY PLAN " + statement, ("1", *args)).rows]
    assert any(s.startswith("SEARCH l ") and "match_id=? AND observation_id=?" in s for s in plan), plan


@pytest.mark.asyncio
async def test_recovered_job_charges_new_lease_and_rejects_stale_publication(scenario, monkeypatch):
    store, observe, acquire, _, model, manager, monitor, jobs, cards = scenario
    match = observe()
    old = acquire()
    attempt, request = jobs._attempt(old)
    assert store.begin(request, attempt, lambda: jobs._authorized(manager, attempt))
    assert manager.fail_job(
        old["id"],
        worker_id=old["worker_id"],
        lease_id=old["lease_id"],
        expected_uuid=old["uuid"],
        error="lost",
        retryable=False,
    )
    tomorrow = cards.now() + timedelta(days=1)
    monkeypatch.setattr(cards, "now", lambda: tomorrow)
    new = acquire()
    assert new["resource_generation"] > old["resource_generation"]
    with pytest.raises(jobs.WorkerLeaseLost):
        await jobs.process(old, manager)
    await jobs.process(new, manager)
    assert not store.publish(request, attempt, {"reason": "stale"}, lambda: True)
    assert store.card(match)["status"] == "ready"
    assert model.await_count == 1


@pytest.mark.asyncio
async def test_superseded_input_never_calls_gateway(scenario):
    store, observe, acquire, _, model, manager, monitor, jobs, cards = scenario
    match = observe()
    old = acquire()
    observe(abstract="A different version.")
    await jobs.process(old, manager)
    assert store.card(match)["status"] == "pending"
    model.assert_not_awaited()


def test_ordinary_or_forged_card_admission_fails(scenario):
    store, observe, _, _, _, manager, _, jobs, _ = scenario
    observe()
    with pytest.raises(ValueError, match="resource_admission_required"):
        manager.create_job(domain=jobs.DOMAIN, queue="default", job_type=jobs.JOB_TYPE, payload={}, owner_user_id="1")
    with pytest.raises(ValueError):
        jobs.radar_card_settings({"owner_user_id": "2", **store.candidate()}, "1")


@pytest.mark.asyncio
async def test_card_freezes_old_version_and_model(scenario, monkeypatch):
    store, observe, acquire, _, _, manager, _, jobs, _ = scenario
    match = observe()
    await jobs.process(acquire(), manager)
    ready = store.card(match)
    observe(abstract="A later revision.")
    monkeypatch.setenv("RESEARCH_RADAR_CARD_MODEL", "changed")
    assert store.card(match, None, ready["observation_id"]) == ready
    assert store.card(match)["claims"] == []


@pytest.mark.asyncio
async def test_refusal_and_retry_do_not_jump_ahead_of_older_intents(scenario, monkeypatch):
    store, observe, acquire, finish, model, manager, _, jobs, cards = scenario
    first, second = observe(), observe(2)
    job = acquire()
    model.side_effect = None
    model.return_value = {"choices": [{"message": {"refusal": "cannot answer"}}]}
    await jobs.process(job, manager)
    finish(job)
    assert store.card(first)["status"] == "failed"
    store.retry(first)
    tomorrow = cards.now() + timedelta(days=1)
    monkeypatch.setattr(cards, "now", lambda: tomorrow)
    assert acquire()["payload"]["match_id"] == second


def test_pause_and_resume_reconcile_approved_intent(scenario):
    store, observe, acquire, _, _, _, monitor, *_ = scenario
    match = observe()
    store.change(monitor["id"], 1, monitor["spec"], "paused")
    assert acquire() is None
    store.change(monitor["id"], 2, monitor["spec"], "pending")
    store.db.set_job_schedule_id(monitor["job_id"], "resumed")
    store.activate(monitor["id"], 3, "resumed", "2026-12-21T00:00:00+00:00")
    job = acquire()
    assert job["payload"]["match_id"] == match and job["payload"]["revision"] == 3


@pytest.mark.asyncio
async def test_worker_processes_actual_admission(scenario, monkeypatch):
    from tldw_Server_API.app.core.Jobs import worker_utils
    from tldw_Server_API.app.services import research_radar_cards as worker
    from tldw_Server_API.app.services import watchlist_output_enrichment_recovery as inventory

    store, observe, _, _, model, manager, *_ = scenario
    match = observe()

    async def one_owner():
        yield 1, None, None

    stop = asyncio.Event()
    monkeypatch.setattr(worker_utils, "jobs_manager_from_env", lambda: manager)
    monkeypatch.setattr(inventory, "_owners", one_owner)
    monkeypatch.setattr(worker, "radar_activity", lambda *_: (True, True))
    handle = asyncio.create_task(worker.run_card_worker(stop))
    try:
        for _ in range(100):
            await asyncio.sleep(0.05)
            if store.card(match)["status"] == "ready":
                break
    finally:
        stop.set()
        await asyncio.wait_for(handle, timeout=5)
    assert store.card(match)["status"] == "ready"
    model.assert_awaited_once()


def test_deleted_watchlist_rejects_retry_and_dispatch(scenario):
    store, observe, acquire, _, _, _, monitor, *_ = scenario
    match = observe()
    store.db.delete_watchlist(monitor["watchlist_id"])
    with pytest.raises(KeyError):
        store.retry(match)
    assert acquire() is None


@pytest.mark.parametrize("change", ["target", "query", "disabled"])
def test_no_retargeting_previously_approved_work(scenario, monkeypatch, change):
    store, observe, acquire, _, _, _, monitor, *_ = scenario
    observe()
    body = dict(monitor["spec"])
    if change == "query":
        body["query"] = {**body["query"], "text": "different"}
    elif change == "target":
        monkeypatch.setenv("RESEARCH_RADAR_CARD_MODEL", "changed")
        body["analysis_target"] = {**TARGET, "model": "changed"}
    else:
        body["analysis_enabled"] = False
    store.change(monitor["id"], 1, body, "pending")
    store.db.set_job_schedule_id(monitor["job_id"], "changed")
    store.activate(monitor["id"], 2, "changed", "2026-12-21T00:00:00+00:00")
    assert acquire() is None


@pytest.mark.asyncio
async def test_lost_lease_during_owner_lock_wait_does_not_consume_budget(scenario, monkeypatch):
    """Simulate another worker taking the lease while the old worker waits on the content lock."""
    store, observe, acquire, _, model, manager, _, jobs, cards = scenario
    match = observe()
    job = acquire()
    current = cards.CardStore._current

    def expire(*args):
        row = current(*args)
        monkeypatch.setattr(manager, "validate_resource_attempt", lambda _: False)
        return row

    monkeypatch.setattr(cards.CardStore, "_current", expire)
    with pytest.raises(jobs.WorkerLeaseLost):
        await jobs.process(job, manager)
    assert store.card(match)["status"] == "pending"
    model.assert_not_awaited()


def test_card_counts_rank_the_papers_once(scenario, monkeypatch):
    """Updates asks for these counts on every visit, so ranking per page of 100 does not scale."""
    store, *_, monitor, _, _ = scenario
    ranked, sql = [], store._sql
    monkeypatch.setattr(store, "_sql", lambda c, q, *a: (ranked.append(q) if "ranked" in q else None) or sql(c, q, *a))
    empty = store.summary(monitor["watchlist_id"])
    assert (empty["pending"], empty["ready"], empty["oldest_pending_at"], ranked) == (0, 0, None, [])
    records = [
        {"provider": "openalex", "record_id": f"W{n}", "aliases": {"openalex": f"W{n}"}, "title": f"Trial {n}",
         "abstract": TEXT, "metadata": {"abstract_status": "available", "abstract_locator": "abstract_inverted_index"}}
        for n in range(101)
    ]
    run = store.db.list_runs_for_job(monitor["job_id"], 1, 0)[0][0].id
    store.save_page(monitor, run, "openalex", 0, {}, records, baseline=False, reset=True)
    ranked.clear()
    assert store.summary(monitor["watchlist_id"])["pending"] == 101
    assert len(ranked) == 1
