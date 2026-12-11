from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Scheduler.handlers import watchlists as watchlist_handler
from tldw_Server_API.app.core.Watchlists import briefing_delivery

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_watchlist_run_passes_tenant_id_and_preserves_pipeline_status(monkeypatch):
    captured: dict[str, object] = {}

    async def fake_run_watchlist_job(user_id: int, job_id: int, **kwargs):
        captured["user_id"] = user_id
        captured["job_id"] = job_id
        captured["tenant_id"] = kwargs.get("tenant_id")
        return {"run_id": 42, "status": "cancelled", "items_ingested": 0}

    monkeypatch.setattr(watchlist_handler, "run_watchlist_job", fake_run_watchlist_job)

    result = await watchlist_handler.watchlist_run(
        {
            "inputs": {"watchlist_job_id": 7},
            "user_id": "123",
            "tenant_id": "tenant-acme",
        }
    )

    assert captured == {"user_id": 123, "job_id": 7, "tenant_id": "tenant-acme"}
    assert result == {"run_id": 42, "status": "cancelled", "items_ingested": 0}


@pytest.mark.asyncio
async def test_watchlists_enrich_output_calls_core_handler(monkeypatch):
    captured: dict[str, object] = {}

    async def fake_enrich_output(**kwargs):
        captured.update(kwargs)
        return "completed"

    monkeypatch.setattr(watchlist_handler.output_enrichment_handler, "enrich_output", fake_enrich_output)

    result = await watchlist_handler.watchlists_enrich_output(
        {
            "output_id": "77",
            "user_id": "555",
            "grouping_config": {"group_by": "topic"},
            "summary_config": {"enabled": True, "llm_provider": "mock"},
        }
    )

    assert result == {"output_id": 77, "status": "completed"}
    assert captured == {
        "retry_transient": True,
        "output_id": 77,
        "user_id": 555,
        "grouping_config": {"group_by": "topic"},
        "summary_config": {"enabled": True, "llm_provider": "mock"},
    }


@pytest.mark.asyncio
async def test_watchlists_deliver_briefing_calls_core_handler(monkeypatch):
    captured: dict[str, object] = {}
    marked: dict[str, object] = {}

    async def fake_deliver_for_user(**kwargs):
        captured.update(kwargs)
        return {"occurrence_id": 31, "delivery_status": "delivered"}

    def fake_assert_audio_ready(**kwargs):
        marked.update(kwargs)

    monkeypatch.setattr(
        watchlist_handler.briefing_delivery,
        "deliver_briefing_for_user",
        fake_deliver_for_user,
    )
    monkeypatch.setattr(
        watchlist_handler.briefing_delivery,
        "assert_audio_dependency_ready",
        fake_assert_audio_ready,
    )
    result = await watchlist_handler.watchlists_deliver_briefing(
        {
            "user_id": "17",
            "occurrence_id": "31",
            "audio_dependency_task_id": "audio-7",
            "confirmed_unknown_adapters": ["email"],
        }
    )

    assert result == {"occurrence_id": 31, "delivery_status": "delivered"}
    assert marked == {
        "user_id": 17,
        "occurrence_id": 31,
        "audio_task_id": "audio-7",
    }
    assert captured == {
        "user_id": 17,
        "occurrence_id": 31,
        "requested_adapters": set(),
        "confirmed_unknown_adapters": {"email"},
    }


def _block_seven(monkeypatch) -> None:
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))


def _forbidden(*_args, **_kwargs):
    raise AssertionError("work reached")


async def _forbidden_async(*_args, **_kwargs):
    raise AssertionError("work reached")


def _seed_queued_attempt(adapter: str) -> tuple[int, int]:
    """A real store for user 7: one occurrence with the adapter configured and its attempt queued."""
    db, occurrence_id = _seed_occurrence(adapter)
    attempt = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter=adapter)
    queued = db.transition_briefing_attempt(int(attempt.id), expected_states={"intent"}, state="queued")
    return occurrence_id, int(queued.id)


def _seed_occurrence(adapter: str) -> tuple[WatchlistsDatabase, int]:
    db = WatchlistsDatabase.for_user(7)
    job = db.create_job(
        name="blocked owner job",
        description=None,
        scope_json=json.dumps({}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({}),
        job_filters_json=None,
    )
    run = db.create_run(int(job.id), status="finished")
    occurrence = db.create_or_get_briefing_occurrence(
        run_id=int(run.id),
        occurrence_key="blocked-owner",
        contract_json=json.dumps({"delivery": {adapter: {"enabled": True}}}),
    )
    return db, int(occurrence.id)


@pytest.mark.asyncio
async def test_watchlist_run_skips_a_blocked_owner(monkeypatch) -> None:
    monkeypatch.setattr(watchlist_handler, "run_watchlist_job", _forbidden_async)
    _block_seven(monkeypatch)
    result = await watchlist_handler.watchlist_run({"inputs": {"watchlist_job_id": 1}, "user_id": "7"})
    assert result == {"status": "skipped", "reason": "owner_blocked"}


@pytest.mark.asyncio
async def test_skipped_enrichment_ends_failed_owner_blocked(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    output = CollectionsDatabase.for_user(7).create_output_artifact(
        type_="briefing", title="t", format_="md", storage_path="blocked-owner.md",
        metadata_json=json.dumps({"item_ids": [1], "enrichment_status": "pending"}),
    )
    monkeypatch.setattr(watchlist_handler.output_enrichment_handler, "enrich_output", _forbidden_async)
    _block_seven(monkeypatch)
    result = await watchlist_handler.watchlists_enrich_output({"output_id": output.id, "user_id": 7})
    assert result == {"status": "skipped", "reason": "owner_blocked"}
    metadata = json.loads(CollectionsDatabase.for_user(7).get_output_artifact(output.id).metadata_json)
    assert (metadata["enrichment_status"], metadata["enrichment_error"]) == ("failed", "owner_blocked")


@pytest.mark.asyncio
async def test_skipped_delivery_ends_failed_owner_blocked(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    occurrence_id, attempt_id = _seed_queued_attempt("email")
    monkeypatch.setattr(watchlist_handler.briefing_delivery, "deliver_briefing_for_user", _forbidden_async)
    _block_seven(monkeypatch)
    payload = {"user_id": 7, "occurrence_id": occurrence_id, "requested_adapters": ["email"]}
    assert await watchlist_handler.watchlists_deliver_briefing(payload) == {
        "status": "skipped", "reason": "owner_blocked",
    }
    db = WatchlistsDatabase.for_user(7)
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(occurrence_id))["deliver:email"]
    assert (stage["status"], stage["code"], stage["retryable"]) == ("failed", "owner_blocked", True)
    assert db.get_briefing_attempt(attempt_id).state == "failed"  # so the next delivery claims a new attempt
    assert db.get_briefing_occurrence(occurrence_id).delivery_status == "failed"


@pytest.mark.asyncio
async def test_skipped_delivery_without_a_named_adapter_closes_every_configured_one(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    occurrence_id, attempt_id = _seed_queued_attempt("email")
    monkeypatch.setattr(watchlist_handler.briefing_delivery, "assert_audio_dependency_ready", _forbidden)
    _block_seven(monkeypatch)
    payload = {"user_id": 7, "occurrence_id": occurrence_id, "audio_dependency_task_id": "audio-1"}
    assert await watchlist_handler.watchlists_deliver_briefing(payload) == {
        "status": "skipped", "reason": "owner_blocked",
    }
    assert WatchlistsDatabase.for_user(7).get_briefing_attempt(attempt_id).state == "failed"


def _skip_payload(occurrence_id: int) -> dict:
    return {"user_id": 7, "occurrence_id": occurrence_id, "requested_adapters": ["email"]}


@pytest.mark.asyncio
async def test_skipped_confirmed_retry_closes_the_new_attempt_and_leaves_the_unknown_one(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db, occurrence_id = _seed_occurrence("email")
    first = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter="email")
    unknown_stage = {"status": "failed", "code": "delivery_outcome_unknown", "outcome": "unknown", "attempt_count": 1}
    db.finalize_briefing_attempt(
        int(first.id), expected_states={"intent"}, state="unknown",
        stage_updates={"deliver:email": unknown_stage}, code="delivery_outcome_unknown",
    )
    retry = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter="email", allow_retry=True)
    db.transition_briefing_attempt(int(retry.id), expected_states={"intent"}, state="queued")
    monkeypatch.setattr(watchlist_handler.briefing_delivery, "deliver_briefing_for_user", _forbidden_async)
    _block_seven(monkeypatch)
    payload = {**_skip_payload(occurrence_id), "confirmed_unknown_adapters": ["email"]}
    assert await watchlist_handler.watchlists_deliver_briefing(payload) == {
        "status": "skipped", "reason": "owner_blocked",
    }
    assert (db.get_briefing_attempt(int(retry.id)).state, db.get_briefing_attempt(int(retry.id)).code) == (
        "failed", "owner_blocked",
    )
    assert (db.get_briefing_attempt(int(first.id)).state, db.get_briefing_attempt(int(first.id)).code) == (
        "unknown", "delivery_outcome_unknown",
    )
    again = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter="email", allow_retry=True)
    assert int(again.id) not in {int(first.id), int(retry.id)}


@pytest.mark.asyncio
async def test_skipped_delivery_keeps_an_earlier_failed_attempt_and_stage(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db, occurrence_id = _seed_occurrence("email")
    attempt = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter="email")
    failed_stage = {"status": "failed", "code": "smtp_down", "retryable": True, "outcome": "failed", "attempt_count": 1}
    db.finalize_briefing_attempt(
        int(attempt.id), expected_states={"intent"}, state="failed",
        stage_updates={"deliver:email": failed_stage}, code="smtp_down",
    )
    _block_seven(monkeypatch)
    payload = {"user_id": 7, "occurrence_id": occurrence_id}
    assert await watchlist_handler.watchlists_deliver_briefing(payload) == {
        "status": "skipped", "reason": "owner_blocked",
    }
    assert db.get_briefing_attempt(int(attempt.id)).code == "smtp_down"
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(occurrence_id))["deliver:email"]
    assert stage["code"] == "smtp_down"


@pytest.mark.asyncio
async def test_skipped_delivery_leaves_a_successful_attempt_alone(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db, occurrence_id = _seed_occurrence("email")
    attempt = db.claim_briefing_attempt(occurrence_id=occurrence_id, artifact_version=1, adapter="email")
    ready_stage = {"status": "ready", "code": None, "outcome": "successful", "attempt_count": 1}
    db.finalize_briefing_attempt(
        int(attempt.id), expected_states={"intent"}, state="successful",
        stage_updates={"deliver:email": ready_stage}, configured_delivery_adapters={"email"},
    )
    _block_seven(monkeypatch)
    assert await watchlist_handler.watchlists_deliver_briefing(_skip_payload(occurrence_id)) == {
        "status": "skipped", "reason": "owner_blocked",
    }
    assert db.get_briefing_attempt(int(attempt.id)).state == "successful"
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(occurrence_id))["deliver:email"]
    assert stage["outcome"] == "successful"
