from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.briefing_contract import get_briefing_contract
from tldw_Server_API.app.services.outputs_service import _resolve_output_path_for_user

pytestmark = pytest.mark.unit
USER_ID = 7841


@dataclass(frozen=True)
class SeededOccurrence:
    watchlist_id: int
    job_id: int
    run_id: int
    occurrence_id: int
    output_id: int


@pytest.fixture()
def projection_case(monkeypatch, tmp_path):
    base_dir = tmp_path / "projection-users"
    base_dir.mkdir()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")

    watchlists_db = WatchlistsDatabase.for_user(USER_ID)
    collections_db = CollectionsDatabase.for_user(USER_ID)
    watchlist = watchlists_db.create_watchlist(name="Daily signals")
    contract = get_briefing_contract(
        {
            "briefing_pipeline": {
                "editorial": {"program_format": "concise_briefing", "show_name": "Signal Check"},
                "text": {"enabled": True, "show_notes": True},
                "audio": {
                    "enabled": False,
                    "target_minutes": 20,
                    "cast": {
                        "speaker_count": 2,
                        "speakers": [
                            {"id": "host", "label": "Host", "voice": "alloy"},
                            {"id": "analyst", "label": "Analyst", "voice": "nova"},
                        ],
                    },
                },
                "delivery": {
                    "reports": {"enabled": True},
                    "email": {"enabled": True, "recipients": ["reader@example.com"]},
                },
            }
        },
        scheduled=True,
    )
    job = watchlists_db.create_job(
        name="Signals job",
        description=None,
        scope_json="{}",
        schedule_expr="0 8 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json="{}",
        output_prefs_json=json.dumps({"briefing_pipeline": contract}),
        watchlist_id=int(watchlist.id),
    )
    watchlists_db.set_job_history(int(job.id), next_run_at="2026-07-11T08:00:00+00:00")
    run = watchlists_db.create_run(int(job.id), status="succeeded")
    occurrence = watchlists_db.create_or_get_briefing_occurrence(
        run_id=int(run.id),
        occurrence_key=f"user:{USER_ID}:job:{job.id}:run:{run.id}:v1",
        contract_json=json.dumps(contract),
    )
    output = collections_db.create_output_artifact(
        type_="briefing_markdown",
        title="Signal Check",
        format_="md",
        storage_path="signal-check.md",
        metadata_json=json.dumps(
            {
                "origin": "watchlists",
                "occurrence_id": int(occurrence.id),
                "editorial": contract["editorial"],
                "delivery_plan": contract["delivery"],
            }
        ),
        job_id=int(job.id),
        run_id=int(run.id),
    )
    report_path = _resolve_output_path_for_user(USER_ID, "signal-check.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("# Signal Check\n", encoding="utf-8")
    stages = {
        "collect": {"status": "ready"},
        "select": {"status": "ready", "candidate_count": 5, "selected_count": 3, "omitted_count": 2},
        "render_text": {"status": "ready"},
        "persist_text": {"status": "ready", "artifact_id": int(output.id)},
        "compose_audio_script": {"status": "skipped", "code": "audio_not_selected"},
        "persist_audio_script": {"status": "skipped", "code": "audio_not_selected"},
        "generate_audio": {"status": "skipped", "code": "audio_not_selected"},
        "persist_audio": {"status": "skipped", "code": "audio_not_selected"},
        "deliver": {"status": "failed", "code": "delivery_failed", "retryable": True},
        "deliver:email": {
            "status": "failed",
            "code": "provider_rejected",
            "retryable": True,
            "outcome": "failed",
        },
    }
    watchlists_db.update_briefing_occurrence(
        int(occurrence.id),
        stages=stages,
        artifact_status="ready",
        delivery_status="failed",
        output_id=int(output.id),
        selected_count=3,
        omitted_count=2,
    )

    async def override_user() -> User:
        return User(id=USER_ID, username="projection-user", email="reader@example.com", is_active=True)

    from tldw_Server_API.app.api.v1.endpoints.watchlists import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_watchlists_db_for_user] = lambda: watchlists_db
    app.dependency_overrides[get_collections_db_for_user] = lambda: collections_db

    seeded = SeededOccurrence(
        watchlist_id=int(watchlist.id),
        job_id=int(job.id),
        run_id=int(run.id),
        occurrence_id=int(occurrence.id),
        output_id=int(output.id),
    )
    with TestClient(app) as client:
        yield client, seeded, watchlists_db, collections_db


def test_latest_projection_separates_artifact_and_delivery_state(projection_case):
    client, seeded, _watchlists_db, _collections_db = projection_case

    response = client.get(
        "/api/v1/watchlists/briefings/latest",
        params={"watchlist_id": seeded.watchlist_id},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["artifact_status"] == "ready"
    assert body["delivery_status"] == "failed"
    assert body["output"]["id"] == seeded.output_id
    assert body["selection"] == {"candidate_count": 5, "included_count": 3, "omitted_count": 2}
    assert body["timezone"] == "UTC"
    assert body["editorial"]["cast"]["speaker_count"] == 2
    assert body["editorial"]["target_minutes"] == 20
    assert body["editorial"]["show_notes"] is True
    assert body["delivery"]["email"] == {
        "adapter": "email",
        "recipient_count": 1,
        "masked_label": "1 recipient",
    }
    assert body["recovery"]["can_retry_delivery"] is True


def test_projection_hides_next_run_of_paused_monitor(projection_case):
    client, seeded, watchlists_db, _collections_db = projection_case
    url, params = "/api/v1/watchlists/briefings/latest", {"watchlist_id": seeded.watchlist_id}
    assert client.get(url, params=params).json()["next_run_at"] == "2026-07-11T08:00:00+00:00"

    watchlists_db.update_job(int(seeded.job_id), {"active": False})

    assert client.get(url, params=params).json()["next_run_at"] is None


def test_projection_scrubs_untyped_contract_and_private_values(projection_case):
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import WatchlistBriefingProjection
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    contract = json.loads(occurrence.contract_json)
    contract["editorial"].update(
        {
            "show_name": "Signal Check",
            "premise": "Verified developments.",
            "api_key": "must-not-leak",
            "private_path": "/srv/private/report.md",
            "unknown": {"password": "also-secret"},
        }
    )
    contract["audio"]["cast"] = {
        "speaker_count": 1,
        "speakers": [
            {
                "id": "host-private-id",
                "label": "Host",
                "role": "anchor",
                "voice": "alloy",
                "persona": "private-persona",
                "synthetic": True,
                "token": "speaker-secret",
            }
        ],
    }
    contract["delivery"]["email"] = {
        "enabled": True,
        "recipients": ["private.reader@example.com", "second.reader@example.com"],
        "api_key": "delivery-secret",
    }
    occurrence.contract_json = json.dumps(contract)

    projection = WatchlistBriefingProjection.model_validate(
        build_briefing_projection(
            occurrence=occurrence,
            watchlists_db=watchlists_db,
            collections_db=collections_db,
        )
    ).model_dump()

    assert projection["editorial"] == {
        "program_format": "concise_briefing",
        "outcome_noun": "briefing",
        "show_name": "Signal Check",
        "show_identity": {"name": "Signal Check", "premise": "Verified developments."},
        "show_notes": True,
        "target_minutes": 20,
        "cast": {
            "speaker_count": 1,
            "speakers": [
                {
                    "label": "Host",
                    "role": "anchor",
                    "voice": "alloy",
                    "synthetic": True,
                }
            ],
        },
    }
    assert projection["delivery"]["email"] == {
        "adapter": "email",
        "recipient_count": 2,
        "masked_label": "2 recipients",
    }
    serialized = json.dumps(projection)
    for private_value in (
        "must-not-leak",
        "also-secret",
        "/srv/private",
        "private-persona",
        "speaker-secret",
        "private.reader@example.com",
        "second.reader@example.com",
        "delivery-secret",
    ):
        assert private_value not in serialized


def test_run_projection_uses_exact_owned_occurrence_after_newer_run(projection_case):
    client, seeded, watchlists_db, _collections_db = projection_case
    newer_run = watchlists_db.create_run(seeded.job_id, status="succeeded")
    watchlists_db.create_or_get_briefing_occurrence(
        run_id=int(newer_run.id),
        occurrence_key=f"user:{USER_ID}:job:{seeded.job_id}:run:{newer_run.id}:v1",
        contract_json=json.dumps(get_briefing_contract({}, scheduled=True)),
    )

    response = client.get(f"/api/v1/watchlists/runs/{seeded.run_id}/briefing")

    assert response.status_code == 200, response.text
    assert response.json()["occurrence_id"] == seeded.occurrence_id


def test_retry_rejects_ready_stage_without_regeneration(projection_case):
    client, seeded, _watchlists_db, _collections_db = projection_case

    response = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "persist_text"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "stage_already_ready"


def test_retry_rejects_reports_as_external_delivery_adapter(projection_case):
    client, seeded, _watchlists_db, _collections_db = projection_case

    response = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:reports"},
    )

    assert response.status_code == 422


def test_briefing_stage_retry_passes_resolved_target_tenant(projection_case, monkeypatch):
    client, seeded, _watchlists_db, _collections_db = projection_case
    retry = AsyncMock()
    tenant = AsyncMock(return_value="tenant-target")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Watchlists.briefing_fulfillment.retry_briefing_stage",
        retry,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.endpoints.watchlists._resolve_watchlist_workflow_tenant_id",
        tenant,
    )

    response = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "generate_audio"},
    )

    assert response.status_code == 200, response.text
    assert retry.await_args.kwargs["tenant_id"] == "tenant-target"


def test_unknown_delivery_retry_requires_duplicate_risk_confirmation(projection_case, monkeypatch):
    client, seeded, watchlists_db, _collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["deliver:email"] = {
        "status": "failed",
        "code": "delivery_outcome_unknown",
        "retryable": False,
        "outcome": "unknown",
    }
    watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        delivery_status="unknown",
    )
    submit = AsyncMock(return_value="delivery-task-2")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Watchlists.briefing_delivery.schedule_briefing_delivery",
        submit,
    )

    blocked = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:email"},
    )
    confirmed = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:email", "confirm_unknown_delivery_retry": True},
    )

    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "unknown_delivery_confirmation_required"
    assert "duplicate" in blocked.json()["detail"]["message"].lower()
    assert confirmed.status_code == 200, confirmed.text
    assert submit.await_count == 1


def test_sending_delivery_retry_requires_duplicate_risk_confirmation(projection_case, monkeypatch):
    client, seeded, watchlists_db, _collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["deliver:email"] = {
        "status": "running",
        "code": None,
        "retryable": False,
        "outcome": "sending",
    }
    watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        delivery_status="delivering",
    )
    submit = AsyncMock(return_value="delivery-task-sending")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Watchlists.briefing_delivery.schedule_briefing_delivery",
        submit,
    )

    blocked = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:email"},
    )
    confirmed = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:email", "confirm_unknown_delivery_retry": True},
    )

    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "unknown_delivery_confirmation_required"
    assert confirmed.status_code == 200, confirmed.text
    assert submit.await_count == 1


def test_successful_attempt_ledger_blocks_retry_when_stage_is_stale_sending(projection_case, monkeypatch):
    client, seeded, watchlists_db, _collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["persist_text"]["output_version"] = 1
    stages["deliver:email"] = {
        "status": "running",
        "outcome": "sending",
        "attempt_count": 1,
    }
    watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        delivery_status="delivering",
    )
    attempt = watchlists_db.claim_briefing_attempt(
        occurrence_id=seeded.occurrence_id,
        artifact_version=1,
        adapter="email",
    )
    watchlists_db.transition_briefing_attempt(
        int(attempt.id),
        expected_states={"intent"},
        state="successful",
        code="delivery_acknowledged",
    )
    submit = AsyncMock(return_value="must-not-submit")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Watchlists.briefing_delivery.schedule_briefing_delivery",
        submit,
    )

    response = client.post(
        f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry",
        json={"stage": "deliver:email", "confirm_unknown_delivery_retry": True},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "stage_already_ready"
    submit.assert_not_awaited()
    latest = watchlists_db.get_latest_briefing_attempt(
        occurrence_id=seeded.occurrence_id,
        artifact_version=1,
        adapter="email",
    )
    assert latest is not None and latest.id == attempt.id and latest.attempt == 1
    repaired = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    repaired_stages = json.loads(repaired.stages_json)
    assert repaired.delivery_status == "delivered"
    assert repaired_stages["deliver"]["status"] == "ready"


@pytest.mark.asyncio
async def test_delivery_scheduler_reconciles_successful_ledger_without_resend(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_delivery import (
        BriefingArtifactsNotReadyError,
        schedule_briefing_delivery,
    )

    _client, seeded, watchlists_db, _collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["persist_text"]["output_version"] = 1
    stages["deliver:email"] = {
        "status": "running",
        "outcome": "sending",
        "attempt_count": 1,
    }
    occurrence = watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        delivery_status="delivering",
    )
    attempt = watchlists_db.claim_briefing_attempt(
        occurrence_id=seeded.occurrence_id,
        artifact_version=1,
        adapter="email",
    )
    watchlists_db.transition_briefing_attempt(
        int(attempt.id),
        expected_states={"intent"},
        state="successful",
        code="delivery_acknowledged",
    )
    scheduler = MagicMock()
    scheduler.submit = AsyncMock(return_value="must-not-submit")

    with pytest.raises(BriefingArtifactsNotReadyError, match="delivery_already_successful"):
        await schedule_briefing_delivery(
            occurrence=occurrence,
            audio_task_id=None,
            scheduler=scheduler,
            watchlists_db=watchlists_db,
            requested_adapters={"email"},
            confirmed_unknown_adapters={"email"},
        )

    scheduler.submit.assert_not_awaited()
    persisted = json.loads(watchlists_db.get_briefing_occurrence(seeded.occurrence_id).stages_json)
    assert persisted["deliver:email"]["outcome"] == "successful"
    repaired = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    assert repaired.delivery_status == "delivered"
    assert persisted["deliver"]["status"] == "ready"


@pytest.mark.parametrize(
    ("chatbook_stage", "expected_status", "expected_aggregate_stage"),
    [
        ({"status": "ready", "outcome": "successful"}, "delivered", "ready"),
        ({"status": "not_started"}, "partially_delivered", "failed"),
        ({"status": "failed", "outcome": "failed"}, "partially_delivered", "failed"),
        ({"status": "failed", "outcome": "unknown"}, "unknown", "failed"),
    ],
)
def test_successful_ledger_reconciliation_updates_multi_adapter_aggregate(
    projection_case,
    chatbook_stage,
    expected_status,
    expected_aggregate_stage,
):
    from tldw_Server_API.app.core.Watchlists.briefing_delivery import (
        reconcile_successful_delivery_attempt,
    )

    _client, seeded, watchlists_db, _collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    contract = json.loads(occurrence.contract_json)
    contract["delivery"]["chatbook"] = {"enabled": True}
    stages = json.loads(occurrence.stages_json)
    stages["persist_text"]["output_version"] = 1
    stages["deliver:email"] = {
        "status": "running",
        "outcome": "sending",
        "attempt_count": 1,
    }
    stages["deliver:chatbook"] = chatbook_stage
    occurrence = watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        delivery_status="delivering",
    )
    occurrence.contract_json = json.dumps(contract)
    attempt = watchlists_db.claim_briefing_attempt(
        occurrence_id=seeded.occurrence_id,
        artifact_version=1,
        adapter="email",
    )
    watchlists_db.transition_briefing_attempt(
        int(attempt.id),
        expected_states={"intent"},
        state="successful",
        code="delivery_acknowledged",
    )

    repaired = reconcile_successful_delivery_attempt(
        watchlists_db=watchlists_db,
        occurrence=occurrence,
        adapter="email",
    )

    assert repaired is not None
    repaired_stages = json.loads(repaired.stages_json)
    assert repaired.delivery_status == expected_status
    assert repaired_stages["deliver"]["status"] == expected_aggregate_stage
    assert repaired_stages["deliver"]["code"] == (
        None if expected_status == "delivered" else expected_status
    )


def test_completed_audio_does_not_override_failed_text(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    contract = json.loads(occurrence.contract_json)
    contract["audio"]["enabled"] = True
    stages = json.loads(occurrence.stages_json)
    stages["persist_text"] = {"status": "failed", "code": "text_persist_failed", "retryable": True}
    watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        artifact_status="failed",
    )
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    occurrence.contract_json = json.dumps(contract)

    projection = build_briefing_projection(
        occurrence=occurrence,
        watchlists_db=watchlists_db,
        collections_db=collections_db,
        audio={"status": "completed", "final_artifact": {"artifact_id": "audio-final"}},
    )

    assert projection["artifact_status"] == "failed"
    assert projection["stages"]["persist_text"]["status"] == "failed"
    assert projection["stages"]["persist_audio"]["status"] == "ready"


def test_projection_preserves_zero_candidate_count(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["select"]["candidate_count"] = 0
    watchlists_db.update_briefing_occurrence(seeded.occurrence_id, stages=stages)

    projection = build_briefing_projection(
        occurrence=watchlists_db.get_briefing_occurrence(seeded.occurrence_id),
        watchlists_db=watchlists_db,
        collections_db=collections_db,
    )

    assert projection["selection"]["candidate_count"] == 0


def test_failed_audio_with_script_artifact_marks_generation_stage_failed(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    contract = json.loads(occurrence.contract_json)
    contract["audio"]["enabled"] = True
    stages = json.loads(occurrence.stages_json)
    stages["compose_audio_script"] = {"status": "queued"}
    stages["persist_audio_script"] = {"status": "not_started"}
    stages["generate_audio"] = {"status": "not_started"}
    stages["persist_audio"] = {"status": "not_started"}
    watchlists_db.update_briefing_occurrence(
        seeded.occurrence_id,
        stages=stages,
        artifact_status="running",
    )
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    occurrence.contract_json = json.dumps(contract)

    projection = build_briefing_projection(
        occurrence=occurrence,
        watchlists_db=watchlists_db,
        collections_db=collections_db,
        audio={
            "status": "failed",
            "fallback_reason": "audio_final_artifact_missing",
            "script_artifact": {"artifact_id": "script-1"},
            "final_artifact": None,
        },
    )

    assert projection["artifact_status"] == "failed"
    assert projection["stages"]["compose_audio_script"]["status"] == "ready"
    assert projection["stages"]["persist_audio_script"]["status"] == "ready"
    assert projection["stages"]["generate_audio"]["status"] == "failed"
    assert projection["stages"]["generate_audio"]["code"] == "audio_final_artifact_missing"


def test_briefing_rejects_linked_output_path(projection_case, tmp_path):
    client, seeded, _watchlists_db, _collections_db = projection_case
    path = _resolve_output_path_for_user(USER_ID, "signal-check.md")
    outside = tmp_path / "not-an-output.md"
    outside.write_text("private", encoding="utf-8")
    path.unlink()
    path.symlink_to(outside)

    response = client.get(f"/api/v1/watchlists/runs/{seeded.run_id}/briefing")

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_path"}


def test_missing_report_file_projects_failed_without_mutating_occurrence(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    _resolve_output_path_for_user(USER_ID, "signal-check.md").unlink()
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages_before = occurrence.stages_json
    status_before = occurrence.artifact_status

    projection = build_briefing_projection(
        occurrence=occurrence,
        watchlists_db=watchlists_db,
        collections_db=collections_db,
    )

    assert projection["output"] is None
    assert projection["recovery"]["can_open_report"] is False
    assert projection["artifact_status"] == "failed"
    persisted_after = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    assert persisted_after.stages_json == stages_before
    assert persisted_after.artifact_status == status_before


def test_cross_run_report_projects_failed_without_mutating_occurrence(projection_case):
    from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection

    _client, seeded, watchlists_db, collections_db = projection_case
    wrong = collections_db.create_output_artifact(
        type_="briefing_markdown",
        title="Wrong run",
        format_="md",
        storage_path="wrong-run.md",
        metadata_json=json.dumps({"origin": "watchlists", "occurrence_id": seeded.occurrence_id}),
        job_id=seeded.job_id,
        run_id=seeded.run_id + 999,
    )
    wrong_path = _resolve_output_path_for_user(USER_ID, "wrong-run.md")
    wrong_path.parent.mkdir(parents=True, exist_ok=True)
    wrong_path.write_text("wrong", encoding="utf-8")
    watchlists_db.update_briefing_occurrence(seeded.occurrence_id, output_id=int(wrong.id))
    occurrence = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    stages_before = occurrence.stages_json
    status_before = occurrence.artifact_status

    projection = build_briefing_projection(
        occurrence=occurrence,
        watchlists_db=watchlists_db,
        collections_db=collections_db,
    )

    assert projection["output"] is None
    assert projection["artifact_status"] == "failed"
    persisted_after = watchlists_db.get_briefing_occurrence(seeded.occurrence_id)
    assert persisted_after.stages_json == stages_before
    assert persisted_after.artifact_status == status_before


def test_keyed_run_replays_after_reconnection_and_allows_deliberate_repeat(projection_case, monkeypatch):
    client, seeded, db, _ = projection_case

    async def execute(_user_id, job_id, **_options):
        return {"run_id": db.create_run(job_id, status="succeeded").id}

    pipeline = AsyncMock(side_effect=execute)
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", pipeline)
    path = f"/api/v1/watchlists/jobs/{seeded.job_id}/run"
    headers = {"Idempotency-Key": "original-intent"}
    first = client.post(path, headers=headers)
    assert first.status_code == 200, first.text
    client.app.dependency_overrides[get_watchlists_db_for_user] = lambda: WatchlistsDatabase.for_user(USER_ID)
    replay = client.post(path, headers=headers)
    assert replay.json() == first.json()
    pipeline.assert_awaited_once()
    repeat = client.post(path, headers={"Idempotency-Key": "deliberate-repeat"})
    assert repeat.json()["id"] != first.json()["id"]
    assert pipeline.await_count == 2


def test_keyed_run_uncertain_execution_blocks_repeat(projection_case, monkeypatch):
    client, seeded, _, _ = projection_case
    pipeline = AsyncMock(side_effect=RuntimeError("response lost after work began"))
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", pipeline)
    path = f"/api/v1/watchlists/jobs/{seeded.job_id}/run"
    headers = {"Idempotency-Key": "lost"}
    assert client.post(path, headers=headers).status_code == 500
    retry = client.post(path, headers=headers)
    assert retry.status_code == 409
    assert retry.json()["detail"]["code"] == "watchlist_operation_pending"
    pipeline.assert_awaited_once()


def test_keyed_briefing_retry_replays_and_rejects_different_inputs(projection_case, monkeypatch):
    client, seeded, _, _ = projection_case
    retry = AsyncMock()
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.briefing_fulfillment.retry_briefing_stage", retry)
    path = f"/api/v1/watchlists/runs/{seeded.run_id}"
    headers = {"Idempotency-Key": "briefing-retry"}
    body = {"stage": "generate_audio"}
    first = client.post(f"{path}/briefing/retry", headers=headers, json=body)
    assert first.status_code == 200, first.text
    replay = client.post(
        f"{path}/briefing/retry",
        headers=headers,
        json={**body, "regenerate": False, "confirm_unknown_delivery_retry": False},
    )
    assert replay.json() == first.json()
    for changed in ({"stage": "persist_audio"}, {"regenerate": True}, {"confirm_unknown_delivery_retry": True}):
        response = client.post(f"{path}/briefing/retry", headers=headers, json={**body, **changed})
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "watchlist_idempotency_conflict"
    different_action = client.post(f"{path}/retry-audio", headers=headers)
    assert different_action.status_code == 409
    assert different_action.json()["detail"]["code"] == "watchlist_idempotency_conflict"
    retry.assert_awaited_once()


@pytest.mark.parametrize("stage", ["delivery", "audio"])
def test_keyed_stage_retry_preserves_task_reference_without_resubmitting(projection_case, monkeypatch, stage):
    client, seeded, db, _ = projection_case
    if stage == "delivery":
        submit = AsyncMock(return_value="delivery-task")
        monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.briefing_delivery.schedule_briefing_delivery", submit)
    else:
        occurrence = db.get_briefing_occurrence(seeded.occurrence_id)
        stages = json.loads(occurrence.stages_json)
        stages["generate_audio"] = {"status": "failed"}
        db.update_briefing_occurrence(seeded.occurrence_id, stages=stages)
        submit = AsyncMock(return_value=MagicMock(audio_task_id="audio-task", output_id=seeded.output_id))
        monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.briefing_fulfillment.retry_briefing_stage", submit)
    path = f"/api/v1/watchlists/runs/{seeded.run_id}/retry-{stage}"
    headers = {"Idempotency-Key": "retry-intent"}
    first = client.post(path, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["task_id"] == f"{stage}-task"
    assert client.post(path, headers=headers).json() == first.json()
    submit.assert_awaited_once()


def test_concurrent_run_rejects_duplicate_until_first_request_finishes(projection_case, monkeypatch):
    client, seeded, _, _ = projection_case
    started, release = Event(), Event()

    async def execute(*_args, **_kwargs):
        started.set()
        if not await asyncio.to_thread(release.wait, 15):
            raise TimeoutError("test request was not released")
        return {"run_id": seeded.run_id}

    pipeline = AsyncMock(side_effect=execute)
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", pipeline)
    path = f"/api/v1/watchlists/jobs/{seeded.job_id}/run"
    headers = {"Idempotency-Key": "concurrent-request"}
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post, path, headers=headers)
        try:
            assert started.wait(timeout=15)
            duplicate = client.post(path, headers=headers)
            assert duplicate.status_code == 409
            assert duplicate.json()["detail"]["code"] == "watchlist_operation_pending"
        finally:
            release.set()
    assert first.result().status_code == 200
    assert client.post(path, headers=headers).json()["id"] == seeded.run_id
    pipeline.assert_awaited_once()


def test_invalid_keys_rejected_and_unkeyed_run_behavior_unchanged(projection_case, monkeypatch):
    client, seeded, _, _ = projection_case
    pipeline = AsyncMock(return_value={"run_id": seeded.run_id})
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", pipeline)
    path = f"/api/v1/watchlists/jobs/{seeded.job_id}/run"
    for key in ("", "not valid", "x" * 129):
        assert client.post(path, headers={"Idempotency-Key": key}).status_code == 422
    pipeline.assert_not_awaited()
    assert client.post(path).status_code == 200
    assert client.post(path).status_code == 200
    assert pipeline.await_count == 2


def test_preflight_rejection_releases_keyed_receipt_for_retry(projection_case, monkeypatch):
    client, seeded, db, _ = projection_case
    schedule = AsyncMock(return_value="delivery-task")
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.briefing_delivery.schedule_briefing_delivery", schedule)
    path = f"/api/v1/watchlists/runs/{seeded.run_id}/briefing/retry"

    # 1. Deterministic 422 pre-flight refusal must not poison the key.
    headers_422 = {"Idempotency-Key": "preflight-422"}
    first_422 = client.post(path, headers=headers_422, json={"stage": "deliver:chatbook"})
    assert first_422.status_code == 422
    second_422 = client.post(path, headers=headers_422, json={"stage": "deliver:chatbook"})
    assert second_422.status_code == 422

    # 2. Unknown delivery confirmation 409 must release the key so retrying after state changes works cleanly.
    occurrence = db.get_briefing_occurrence(seeded.occurrence_id)
    stages = json.loads(occurrence.stages_json)
    stages["deliver:email"] = {"status": "failed", "outcome": "unknown"}
    db.update_briefing_occurrence(seeded.occurrence_id, stages=stages)

    headers_409 = {"Idempotency-Key": "preflight-unknown"}
    blocked = client.post(path, headers=headers_409, json={"stage": "deliver:email"})
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "unknown_delivery_confirmation_required"

    # Same key can now be reused with confirm_unknown_delivery_retry=True (not stuck as pending or conflict).
    confirmed = client.post(
        path,
        headers=headers_409,
        json={"stage": "deliver:email", "confirm_unknown_delivery_retry": True},
    )
    assert confirmed.status_code == 200, confirmed.text
    schedule.assert_awaited_once()
