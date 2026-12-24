"""Comparison runs under real Jobs leases. Each race happens while the model is working (ADR-349)."""

import asyncio
import json
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError, ResearchWorkspaceOutputJobError
from tldw_Server_API.app.core.Research_Workspace import claim_evidence, comparison_jobs
from tldw_Server_API.app.core.Research_Workspace import comparison_evidence as evidence
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict, ReviewUnavailable
from tldw_Server_API.app.services import workspace_claim_recheck_worker as worker
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import (
    migrated_runtime,  # noqa: F401 -- pytest fixture
)
from tldw_Server_API.tests.Research_Workspace import test_comparison_api as api
from tldw_Server_API.tests.Research_Workspace.test_comparison_api import (
    IDS,
    JOB_TYPE,
    QUESTION,
    RATIONALE,
    ROOT,
    SECRET,
    acquire,
    call,
    command,
    complete,
    edit,
    execute,
    opened,
    queued,
    reconcile,
    run,
    state,
    target,
)

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
env, empty_library = api.env, api.empty_library  # Shared fixtures.


@pytest.fixture
def account(env, monkeypatch):
    """The worker loads the account, library and Media itself. Access is durable, not taken from a token."""
    access = SimpleNamespace(allowed=True)
    repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value={"id": 101, "is_active": True}))
    monkeypatch.setattr(claim_evidence.AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(claim_evidence, "user_has_permission", lambda user, wanted: user == 101 and access.allowed)
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", AsyncMock(return_value=env.db))
    monkeypatch.setattr(worker, "managed_media_db_for_owner", lambda user: nullcontext(env.media))
    return access


def _rerun(env, view):
    """Ask for a new run of an installed comparison and lease its job."""
    body = command(env, target=target(view))
    call(env, "POST", expected=202, json=body)
    return body, acquire(env)


def _while_running(monkeypatch, change):
    """Let the change land after the sources were read and before the result is saved. Returns what happened."""
    real, seen = comparison_jobs.extract_positions, []

    async def raced(*args, **kwargs):
        result = await real(*args, **kwargs)
        # Someone else makes the change, so it does not use the worker's own database operation.
        with chacha_operation(independent=True):
            change()
        seen.append("changed")
        return result

    monkeypatch.setattr(comparison_jobs, "extract_positions", raced)
    return seen


def _candidates(env):
    with env.db.transaction() as conn:
        return conn.execute("SELECT COUNT(*) AS n FROM workspace_comparison_candidates").fetchone()["n"]


# Exact attempts


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_only_the_exact_completed_attempt_is_installed_once(env):
    view = run(env)
    body, job = _rerun(env, view)
    result = execute(env, job)
    assert set(result) == {"attempt_id", "candidate_digest", "positions", "sources"}
    assert reconcile(env, job) is None and state(env, body["operation_id"]) == "running"
    complete(env, job, {**result, "attempt_id": str(uuid4())})
    assert reconcile(env, job) is None
    assert state(env, body["operation_id"]) == "superseded"
    assert opened(env, view) == view and not _candidates(env)

    body, job = _rerun(env, view)
    complete(env, job, execute(env, job))
    assert state(env, body["operation_id"]) == "awaiting_installation"
    event = reconcile(env, job)
    assert event and reconcile(env, job) == event
    now = opened(env, view)
    assert (now["revision"], state(env, body["operation_id"])) == (2, "installed")
    assert not _candidates(env)


def test_a_job_without_the_owner_or_a_live_lease_does_nothing(env):
    call(env, "POST", expected=202, json=command(env))
    job = acquire(env)
    calls = env.model.calls
    for changed in (
        {**job, "owner_user_id": "202"},
        {**job, "lease_id": str(uuid4())},
        {**job, "uuid": str(uuid4())},
        {**job, "payload": {**job["payload"], "operation_id": str(uuid4())}},
    ):
        with pytest.raises((ReviewConflict, ReviewUnavailable)):
            execute(env, changed)
    assert env.model.calls == calls and not _candidates(env)


def test_a_crashed_run_fails_instead_of_spending_again_and_can_be_requested_again(env):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    first = acquire(env)
    abandoned = execute(env, first)
    calls = env.model.calls
    with env.jobs._connect() as conn:
        conn.execute("UPDATE jobs SET leased_until = '2000-01-01 00:00:00'")
    assert acquire(env) is None and state(env, body["operation_id"]) == "failed"
    with pytest.raises(ReviewConflict):
        execute(env, first)
    assert reconcile(env, first) is None and not _candidates(env)
    assert env.model.calls == calls
    view = run(env)
    with env.db.transaction() as conn:
        rows = conn.execute("SELECT run_id, attempt_id FROM workspace_comparison_runs").fetchall()
    assert [row["run_id"] for row in rows] == [view["run_id"]] and rows[0]["attempt_id"] != abandoned["attempt_id"]


# Races


RACES = {
    "workspace deleted": lambda env, view: env.native.delete_workspace(
        "real", env.native.get_workspace("real")["version"]
    ),
    "comparison deleted": lambda env, view: call(
        env,
        "DELETE",
        "/" + view["comparison_id"],
        params={"expected_revision": view["revision"], "operation_id": str(uuid4())},
    ),
    "canceled": lambda env, view: [
        env.jobs.cancel_job(job["id"]) for job in queued(env) if job["status"] == "processing"
    ],
    "corrected first": lambda env, view: edit(env, view, kind="dismiss", group_id=view["groups"][0]["id"]),
    "source changed": lambda env, view: env.media.rows[1].update(version=2),
    "source revoked": lambda env, view: env.media.rows[1].update(owner_user_id=202),
    "source unselected": lambda env, view: env.native.update_workspace_source_selection("real", selected_ids=["right"]),
    "source replaced": lambda env, view: (
        env.native.delete_workspace_source("real", "right"),
        env.native.add_workspace_source("real", {"id": "right", "media_id": 3, "selected": True}),
    ),
}


@pytest.mark.parametrize("race", RACES)
def test_a_change_during_the_run_keeps_the_earlier_version(env, monkeypatch, race):
    view = run(env)
    body, job = _rerun(env, view)
    seen = _while_running(monkeypatch, lambda: RACES[race](env, view))
    with pytest.raises((ReviewConflict, ReviewUnavailable)):
        execute(env, job)
    assert seen and not _candidates(env)
    if race == "corrected first":
        now = opened(env, view)
        assert (now["revision"], now["run_id"]) == (2, view["run_id"]) and now["groups"][0]["dismissed"]
    elif race == "canceled":
        assert opened(env, view) == view


@pytest.mark.parametrize("race", [name for name in RACES if name != "canceled"])
def test_a_change_after_the_run_keeps_the_earlier_version(env, race):
    view = run(env)
    body, job = _rerun(env, view)
    complete(env, job, execute(env, job))
    RACES[race](env, view)
    assert reconcile(env, job) is None
    assert not _candidates(env)
    with env.db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM workspace_comparison_runs").fetchone()["n"] <= 1


@pytest.mark.parametrize("call_number", [1, 3])
def test_canceling_stops_the_model_calls(env, monkeypatch, call_number):
    """Once while the sources are searched and once while the findings are checked."""
    monkeypatch.setattr(comparison_jobs, "LEASE_CHECK_SECONDS", 0.05)
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)

    def slow(*args, **kwargs):
        reply = env.model(*args, **kwargs)
        if env.model.calls == call_number:
            env.jobs.cancel_job(job["id"])
            time.sleep(1)
        return reply

    monkeypatch.setattr(evidence.verifier, "_default_analyze_fn", slow)
    with pytest.raises(ReviewConflict):
        execute(env, job)
    assert env.model.calls == call_number and not _candidates(env)


def test_an_account_runs_one_comparison_at_a_time(env):
    first = command(env)
    call(env, "POST", expected=202, json=first)
    second = command(env, question="And did morale change?")
    call(env, "POST", expected=429, json=second)
    call(env, "POST", expected=202, json=first)
    job = acquire(env)
    call(env, "POST", expected=429, json=second)
    call(env, "DELETE", "/operations/" + first["operation_id"])
    assert call(env, "POST", expected=202, json=second)["state"] == "queued"
    assert env.jobs.get_job(job["id"])["status"] == "cancelled"


def test_a_first_run_that_ended_is_not_shown_as_pending(env):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    (row,) = call(env, "GET")["comparisons"]
    assert (row["state"], row["pending_operation_id"]) == ("pending", body["operation_id"])
    call(env, "DELETE", "/operations/" + body["operation_id"])
    (row,) = call(env, "GET")["comparisons"]
    assert (row["state"], row["pending_operation_id"]) == ("ended", None)
    assert opened(env, row)["state"] == "ended"


def test_a_page_never_shows_an_old_question_over_new_findings(env, monkeypatch):
    view = run(env)
    store = type(env.native.comparisons)
    before = env.native.comparisons.asked("real", view["comparison_id"])
    run(env, question="What changed in output?", target=target(view))
    monkeypatch.setattr(store, "asked", lambda *args: before)
    now = opened(env, view)
    assert (now["revision"], now["question"]) == (2, "What changed in output?")


def test_an_excluded_source_that_becomes_readable_also_counts_as_a_change(env):
    env.native.update_workspace_source_selection("real", selected_ids=[*IDS, "third"])
    env.media.rows[3]["content"] = " "
    call(env, "POST", expected=202, json=command(env, ids=[*IDS, "third"]))
    job = acquire(env)
    complete(env, job, execute(env, job))
    env.media.rows[3]["content"] = "Output decrease."
    assert reconcile(env, job) is None


def test_arranging_sources_during_the_run_does_not_waste_it(env, monkeypatch):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)
    _while_running(monkeypatch, lambda: env.native.reorder_workspace_sources("real", ["third", "right", "left"]))
    complete(env, job, execute(env, job))
    env.native.reorder_workspace_sources("real", ["left", "right", "third"])
    assert reconcile(env, job) and state(env, body["operation_id"]) == "installed"


def test_a_failed_run_leaves_the_earlier_version_and_no_result(env, account, monkeypatch):
    view = run(env)
    body, job = _rerun(env, view)
    execute(env, job)
    assert _candidates(env)
    env.jobs.fail_job(
        job["id"], error="worker stopped", retryable=False, worker_id="worker", lease_id=job["lease_id"], enforce=True
    )
    assert state(env, body["operation_id"]) == "failed"
    asyncio.run(worker.recover_page(env.jobs, "default", comparison_jobs))
    assert not _candidates(env) and state(env, body["operation_id"]) == "failed"
    assert opened(env, view) == view


def test_an_expired_result_is_removed_even_after_its_owner_was_away(env, account):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)
    complete(env, job, execute(env, job))
    with env.db.transaction() as conn:
        conn.execute("UPDATE workspace_comparison_operations SET recovery_deadline='2026-01-01T00:00:00+00:00'")
    with env.jobs._connect() as conn:
        conn.execute("UPDATE jobs SET created_at=DATETIME('now', '-30 hours')")
    assert state(env, body["operation_id"]) == "expired" and _candidates(env)
    asyncio.run(worker.recover_page(env.jobs, "default", comparison_jobs))
    assert state(env, body["operation_id"]) == "expired" and not _candidates(env)


def test_a_result_saved_while_the_owner_canceled_is_removed(env, monkeypatch):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)
    complete(env, job, execute(env, job))
    with env.db.transaction() as conn:
        conn.execute("UPDATE workspace_comparison_operations SET failure_code='canceled'")
    assert _candidates(env)
    assert reconcile(env, job) is None and not _candidates(env)


# The worker


@pytest.mark.parametrize("switched", ["true", "false"])
def test_recovery_scans_comparisons_only_while_the_service_is_on(monkeypatch, switched):
    monkeypatch.setenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED", switched)
    naps, scanned = [], []

    async def nap(seconds):
        naps.append(seconds)
        if len(naps) > 1:
            raise asyncio.CancelledError

    async def scan(jobs, queue, module, cursor, settled):
        scanned.append(module.JOB_TYPE)

    monkeypatch.setattr(worker.asyncio, "sleep", nap)
    monkeypatch.setattr(worker, "recover_page", scan)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(worker.recover_completions(None, "default"))
    assert scanned == ["research_workspace.claim_recheck"] + [JOB_TYPE] * (switched == "true")


def test_a_partial_search_is_installed_and_says_what_is_missing(env, monkeypatch):
    def refuse(endpoint, data, prompt, key, system, *args, **kwargs):
        if system == evidence._SYSTEM and "decrease" in prompt:
            raise LLMQuotaExceededError(category="tokens", current=2, limit=1, message="over", retry_after=60)
        return env.model(endpoint, data, prompt, key, system, *args, **kwargs)

    monkeypatch.setattr(evidence.verifier, "_default_analyze_fn", refuse)
    view = run(env)
    assert [(s["source_id"], s["state"]) for s in view["searches"]] == [("left", "found"), ("right", "incomplete")]
    assert [p["source_id"] for p in view["positions"]] == ["left"] and view["relations"] == []


def test_the_worker_rechecks_the_account_before_running_and_before_installing(env, account):
    body = command(env)
    call(env, "POST", expected=202, json=body)
    job = acquire(env)
    account.allowed = False
    with pytest.raises(ResearchWorkspaceOutputJobError):
        asyncio.run(worker.run_attempt(job, env.jobs))
    assert not env.model.calls
    account.allowed = True
    complete(env, job, asyncio.run(worker.run_attempt(job, env.jobs)))
    account.allowed = False
    with pytest.raises(ResearchWorkspaceOutputJobError):
        asyncio.run(worker.run_attempt(job, env.jobs, completed=True))
    assert state(env, body["operation_id"]) == "awaiting_installation"
    account.allowed = True
    calls = env.model.calls
    asyncio.run(worker.recover_page(env.jobs, "default", comparison_jobs))
    assert state(env, body["operation_id"]) == "installed" and env.model.calls == calls


def test_switching_the_service_off_stops_running_and_installing(env, account, monkeypatch):
    call(env, "POST", expected=202, json=command(env))
    job = acquire(env)
    result = execute(env, job)
    monkeypatch.setenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED", "false")
    calls = env.model.calls
    with pytest.raises(ResearchWorkspaceOutputJobError):
        asyncio.run(worker.run_attempt(job, env.jobs))
    complete(env, job, result)
    asyncio.run(worker.recover_page(env.jobs, "default", comparison_jobs))
    assert env.model.calls == calls
    with env.db.transaction() as conn:
        assert conn.execute("SELECT run_id FROM workspace_comparison_heads").fetchone()["run_id"] is None


# Privacy


PRIVATE = (SECRET, RATIONALE, QUESTION, "experienced staff", "Output increase", "provider said")


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("outcome", ["installed", "provider failure", "judge failure", "unreadable verdict", *RACES])
def test_no_private_text_reaches_jobs_status_or_logs(env, account, monkeypatch, outcome):
    lines, refused = [], []
    view = run(env)
    real = comparison_jobs.execute

    async def watched(*args):
        try:
            return await real(*args)
        except Exception as error:
            refused.append(type(error))  # The worker hides the reason, so a broken run would look like a refusal.
            raise

    monkeypatch.setattr(comparison_jobs, "execute", watched)
    seen = ["no race"]
    if outcome == "provider failure":

        def fail(*args, **kwargs):
            raise RuntimeError(f"provider said {SECRET}")

        monkeypatch.setattr(evidence.verifier, "_default_analyze_fn", fail)
    elif outcome in ("judge failure", "unreadable verdict"):

        def misjudge(endpoint, data, prompt, key, system, *args, **kwargs):
            if system == evidence._SYSTEM:
                return env.model(endpoint, data, prompt, key, system, *args, **kwargs)
            if outcome == "judge failure":
                raise RuntimeError(f"provider said {SECRET}")
            return f"provider said {SECRET}"

        monkeypatch.setattr(evidence.verifier, "_default_analyze_fn", misjudge)
    elif outcome != "installed":
        seen = _while_running(monkeypatch, lambda: RACES[outcome](env, view))
    sink = logger.add(
        lines.append, level="TRACE", format="{message} {exception} {extra}", backtrace=True, diagnose=True
    )
    try:
        body, job = _rerun(env, view)
        try:
            result = asyncio.run(worker.run_attempt(job, env.jobs))
        except ResearchWorkspaceOutputJobError as error:
            assert str(error) == "comparison_unavailable" and error.__suppress_context__
            if outcome != "canceled":
                env.jobs.fail_job(
                    job["id"],
                    error=str(error),
                    retryable=False,
                    worker_id="worker",
                    lease_id=job["lease_id"],
                    enforce=True,
                )
        else:
            complete(env, job, result)
            asyncio.run(worker.run_attempt(job, env.jobs, completed=True))
        shown = env.client.get(f"{ROOT}/operations/{body['operation_id']}").text
    finally:
        logger.remove(sink)
    installs = outcome == "installed"
    assert installs == ("installed" in shown) and seen
    expected = {ReviewConflict, ReviewUnavailable} if outcome in RACES else {RuntimeError, evidence._SearchFailed}
    assert len(refused) == (not installs) and set(refused) <= expected, refused
    with env.jobs._connect() as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        stored = json.dumps([[tuple(row) for row in conn.execute(f'SELECT * FROM "{t}"')] for t in tables], default=str)  # nosec B608 -- names from the schema.
    for text in PRIVATE:
        assert text not in stored and text not in shown and text not in "".join(map(str, lines)), text


@pytest.mark.parametrize("env", ["sqlite", "postgres"], indirect=True)
def test_the_real_poller_reads_real_media_and_installs_the_result(env, account, monkeypatch, tmp_path):
    """Only the account lookup, the choice of database files and the model are replaced."""
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory
    from tldw_Server_API.app.services import research_workspace_output_jobs_worker as output

    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "media.db"), "101")

    @contextmanager
    def library(user):
        session = factory.for_request()
        try:
            yield session
        finally:
            session.release_context_connection()

    async def poll(operation_id):
        stop = asyncio.Event()
        poller = asyncio.create_task(output.run_research_workspace_output_jobs_worker(stop))
        try:
            for _ in range(300):
                if (now := await asyncio.to_thread(state, env, operation_id)) in ("installed", "failed", "superseded"):
                    return now
                await asyncio.sleep(0.1)
        finally:
            stop.set()
            await poller

    monkeypatch.setattr(output, "jobs_manager_from_env", lambda: env.jobs)
    monkeypatch.setattr(worker, "managed_media_db_for_owner", library)
    try:
        with library(101) as media:
            for key, row in zip(IDS, env.media.rows.values(), strict=False):
                media_id, _, _ = media.add_media_with_keywords(
                    title=key, media_type="text", content=row["content"], keywords=None, owner_user_id=101
                )
                env.native.delete_workspace_source("real", key)
                env.native.add_workspace_source("real", {"id": key, "media_id": media_id, "selected": True})
            env.client.app.dependency_overrides[get_media_db_for_user] = lambda: media
            body = command(env)
            call(env, "POST", expected=202, json=body)
            assert asyncio.run(poll(body["operation_id"])) == "installed"
            view = opened(env, queued(env)[0]["payload"])
            assert [position["source_id"] for position in view["positions"]] == IDS
    finally:
        factory.close()


def test_the_output_worker_accepts_comparisons(monkeypatch):
    from tldw_Server_API.app.services import research_workspace_output_jobs_worker as output

    seen, attempts = [], []

    async def run_sdk(self, *, handler, on_completed, job_types, progress_cb=None):
        seen.append(job_types)
        await handler({"job_type": JOB_TYPE})
        await on_completed({"job_type": JOB_TYPE}, {})

    async def attempt(job, jobs, *, completed=False):
        attempts.append(completed)

    monkeypatch.setattr(output, "jobs_manager_from_env", lambda: None)
    monkeypatch.setattr(output.WorkerSDK, "run", run_sdk)
    monkeypatch.setattr(worker, "run_attempt", attempt)
    monkeypatch.setenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED", "true")
    asyncio.run(output.run_research_workspace_output_jobs_worker())
    # A comparison may take 30 minutes, so it never holds up Studio outputs and rechecks.
    assert (JOB_TYPE,) in seen and all(types == (JOB_TYPE,) or JOB_TYPE not in types for types in seen)
    assert len(seen) == 2 and attempts == [False, True] * 2
    seen.clear()
    monkeypatch.setenv("RESEARCH_WORKSPACE_COMPARISONS_ENABLED", "false")
    asyncio.run(output.run_research_workspace_output_jobs_worker())
    assert len(seen) == 1 and JOB_TYPE not in seen[0]
