"""Watchlist audio polling and retry regressions using the owner-bound Media stores."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.endpoints import watchlists
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
    find_canonical_watchlist_output,
    mirror_audio_projection,
)
from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import AudioBriefingTriggerResult


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "media.db"))
    )
    db = WatchlistsDatabase(user_id=1, backend=backend)
    outputs = CollectionsDatabase(user_id=1, backend=backend)
    job = db.create_job(
        name="Digest",
        description=None,
        scope_json=None,
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=json.dumps({"generate_audio": True}),
    )
    run = db.create_run(job.id, status="completed")
    stats = {"audio_request_id": "A", "audio_briefing_task_id": "task-A"}
    run = db.update_run(run.id, stats_json=json.dumps(stats))
    yield db, outputs, run
    backend.get_pool().close_all()


def output(outputs, run_id, metadata, kind="briefing_markdown"):
    name = str(uuid4())
    return outputs.create_output_artifact(
        run_id=run_id,
        type_=kind,
        title=name,
        format_="md",
        storage_path=f"{name}.md",
        metadata_json=json.dumps(metadata),
    )


def projection(run_id, request):
    return {
        "run_id": run_id,
        "audio_request_id": request,
        "task_id": f"task-{request}",
        "status": "completed",
        "final_artifact": {"artifact_id": f"final-{request}"},
    }


def test_only_older_exact_base_output_receives_projection(stores):
    db, outputs, run = stores
    exact = output(outputs, run.id, {"audio": {"audio_request_id": "A"}})
    for index in range(50):
        output(outputs, run.id, {"audio_request_id": f"other-{index}"})
    output(outputs, run.id, {})
    output(outputs, run.id, {"audio_request_id": "A"}, kind="tts_audio")
    output(outputs, run.id + 1, {"audio_request_id": "A"})
    foreign = CollectionsDatabase(user_id=2, backend=db.backend)
    other_owner = output(foreign, run.id, {"audio_request_id": "A"})

    assert mirror_audio_projection(db, outputs, run, projection(run.id, "A"), user_id=1)
    rows, _ = outputs.list_output_artifacts(limit=100)
    assert [r.id for r in rows if "final-A" in r.metadata_json] == [exact.id]
    assert foreign.get_output_artifact(other_owner.id).metadata_json == other_owner.metadata_json


@pytest.mark.parametrize(
    ("requested", "tags", "expected"),
    [
        (None, ["other"], None),
        ("A", ["other", None], None),
        ("A", [None, None], None),
        ("A", [None], 0),
        (None, [None], 0),
        ("A", [], None),
    ],
)
def test_exact_and_legacy_output_identity(stores, requested, tags, expected):
    _, outputs, run = stores
    rows = [output(outputs, run.id, {"audio_request_id": tag} if tag else {}) for tag in tags]
    match = find_canonical_watchlist_output(outputs, run.id, requested)
    assert getattr(match, "id", None) == (rows[expected].id if expected is not None else None)


def _patch_workflows_db(monkeypatch, factory):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Manager.get_content_backend_instance",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.DB_Manager.create_workflows_database",
        lambda backend=None: factory(),
    )


@pytest.mark.asyncio
async def test_retry_and_delayed_poll_keep_current_run_and_output(stores, monkeypatch):
    db, outputs, captured = stores
    user = SimpleNamespace(id=1, role="admin", tenant_id="default")
    exact = output(outputs, captured.id, {"audio_request_id": "A"})
    wrong = output(outputs, captured.id, {"audio_request_id": "other"})

    concurrent_outputs = CollectionsDatabase(user_id=1, backend=db.backend)

    async def submit(**kwargs):
        stats = json.loads(db.get_run(captured.id).stats_json)
        db.update_run(captured.id, stats_json=json.dumps({**stats, "new_count": 9}))
        concurrent_outputs.update_output_artifact_metadata(
            exact.id, metadata_json=json.dumps({"audio_request_id": "A", "delivery": "sent"})
        )
        return AudioBriefingTriggerResult(status="submitted", task_id="task-B", audio_request_id="B")

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.trigger_audio_briefing", submit)
    # The retry's output mirror fails after the scheduler accepts B.
    with monkeypatch.context() as fail:
        fail.setattr(outputs, "update_output_artifact_metadata", Mock(side_effect=RuntimeError("storage unavailable")))
        result = await watchlists.retry_run_audio(
            run_id=captured.id,
            target_user_id=None,
            current_user=user,
            db=db,
            collections_db=outputs,
        )
    assert result.task_id == "task-B"
    assert json.loads(outputs.get_output_artifact(exact.id).metadata_json)["audio_request_id"] == "A"

    assert not mirror_audio_projection(db, outputs, captured, projection(captured.id, "A"), user_id=1)
    current = db.get_run(captured.id)
    assert json.loads(current.stats_json)["new_count"] == 9
    assert json.loads(current.stats_json)["audio_request_id"] == "B"

    # The next GET can repair both mirrors even before B creates a Workflow run.
    wf_db = SimpleNamespace(get_watchlist_audio_run=lambda **kwargs: None)
    _patch_workflows_db(monkeypatch, lambda: wf_db)

    async def poll():
        return await watchlists.get_run_audio(
            run_id=captured.id,
            target_user_id=None,
            current_user=user,
            db=db,
            collections_db=outputs,
        )

    assert (await poll())["audio_request_id"] == "B"
    repaired = json.loads(outputs.get_output_artifact(exact.id).metadata_json)
    assert (repaired["audio_request_id"], repaired["delivery"]) == ("B", "sent")
    assert outputs.get_output_artifact(wrong.id).metadata_json == wrong.metadata_json
    counts = {"run": Mock(wraps=db.update_run), "output": Mock(wraps=outputs.update_output_artifact_metadata)}
    monkeypatch.setattr(db, "update_run", counts["run"])
    monkeypatch.setattr(outputs, "update_output_artifact_metadata", counts["output"])
    assert (await poll())["audio_request_id"] == "B"
    assert not counts["run"].called and not counts["output"].called


def test_mirror_merges_edits_since_snapshot_and_refuses_mismatched_run(stores):
    db, outputs, captured = stores
    row = output(outputs, captured.id, {"audio_request_id": "A", "delivery": "sent"})
    db.update_run(captured.id, stats_json=json.dumps({**json.loads(captured.stats_json), "new_count": 11}))
    assert mirror_audio_projection(db, outputs, captured, projection(captured.id, "A"), user_id=1)
    assert json.loads(db.get_run(captured.id).stats_json)["new_count"] == 11
    assert json.loads(outputs.get_output_artifact(row.id).metadata_json)["delivery"] == "sent"
    assert not mirror_audio_projection(db, outputs, captured, projection(captured.id + 1, "A"), user_id=1)
    assert not mirror_audio_projection(db, outputs, captured, projection(captured.id, "A"), user_id=2)


@pytest.mark.parametrize("foreign_run", [False, True])
def test_explicit_output_id_disambiguates_legacy_outputs_only_for_same_run(stores, foreign_run):
    db, outputs, run = stores
    chosen = output(outputs, run.id + int(foreign_run), {})
    other = output(outputs, run.id, {})
    stats = {**json.loads(run.stats_json), "auto_output_id": chosen.id}
    run = db.update_run(run.id, stats_json=json.dumps(stats))
    mirror_audio_projection(db, outputs, run, projection(run.id, "A"), user_id=1)
    assert ("final-A" in outputs.get_output_artifact(chosen.id).metadata_json) is not foreign_run
    assert outputs.get_output_artifact(other.id).metadata_json == other.metadata_json


@pytest.mark.asyncio
async def test_poll_returns_superseding_request_after_workflow_lookup(stores, monkeypatch):
    db, outputs, run = stores
    old = output(outputs, run.id, {"audio_request_id": "A"})
    new = projection(run.id, "B")

    def artifacts(*args):
        db.update_run(
            run.id,
            stats_json=json.dumps(
                {
                    "audio_request_id": "B",
                    "audio_briefing_task_id": "task-B",
                    "audio": new,
                }
            ),
        )
        return [
            SimpleNamespace(
                id="old-final",
                type="tts_audio",
                metadata_json=json.dumps(
                    {
                        "watchlist_run_id": run.id,
                        "audio_request_id": "A",
                        "final_artifact": True,
                    }
                ),
            )
        ]

    wf = SimpleNamespace(
        run_id="workflow-A",
        status="completed",
        metadata_json=json.dumps(
            {
                "watchlist_run_id": run.id,
                "audio_request_id": "A",
            }
        ),
    )
    wf_db = SimpleNamespace(
        get_watchlist_audio_run=lambda **kwargs: wf,
        list_artifacts=lambda run_id=None: artifacts(run_id),
    )
    _patch_workflows_db(monkeypatch, lambda: wf_db)
    response = await watchlists.get_run_audio(
        run_id=run.id,
        target_user_id=None,
        current_user=SimpleNamespace(id=1, role="admin"),
        db=db,
        collections_db=outputs,
    )
    assert response["audio_request_id"] == "B"
    assert json.loads(db.get_run(run.id).stats_json)["audio"] == new
    assert outputs.get_output_artifact(old.id).metadata_json == old.metadata_json


def test_workflow_named_output_is_used_among_untagged_rows(stores):
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    db, outputs, run = stores
    chosen = output(outputs, run.id, {})
    other = output(outputs, run.id, {})
    wf = SimpleNamespace(
        id="wf",
        status="running",
        metadata_json=json.dumps(
            {
                "watchlist_run_id": run.id,
                "audio_request_id": "A",
                "watchlist_output_id": chosen.id,
            }
        ),
    )
    graph = build_audio_projection(run_id=run.id, task_id="task-A", audio_request_id="A", workflow_run=wf, artifacts=[])
    assert mirror_audio_projection(db, outputs, run, graph, user_id=1)
    assert json.loads(outputs.get_output_artifact(chosen.id).metadata_json)["audio_request_id"] == "A"
    assert outputs.get_output_artifact(other.id).metadata_json == other.metadata_json


def test_second_retry_before_output_repair_preserves_original_target(stores):
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import persist_audio_retry

    db, outputs, run = stores
    row = output(outputs, run.id, {"audio_request_id": "A"})
    for request in ["B", "C"]:
        graph = projection(run.id, request)
        run = persist_audio_retry(
            db,
            run,
            graph,
            AudioBriefingTriggerResult(
                status="submitted",
                task_id=f"task-{request}",
                audio_request_id=request,
            ),
        )
    assert mirror_audio_projection(db, outputs, run, graph, user_id=1)
    assert json.loads(outputs.get_output_artifact(row.id).metadata_json)["audio_request_id"] == "C"


def test_output_identity_change_before_row_lock_aborts_both_writes(stores, monkeypatch):
    from dataclasses import replace

    db, outputs, run = stores
    row = output(outputs, run.id, {"audio_request_id": "A"})
    lookup = outputs.get_output_artifact

    def changed_identity(*args, **kwargs):
        value = lookup(*args, **kwargs)
        if kwargs.get("for_update"):
            return replace(value, metadata_json=json.dumps({"audio_request_id": "other"}))
        return value

    monkeypatch.setattr(outputs, "get_output_artifact", changed_identity)
    assert not mirror_audio_projection(db, outputs, run, projection(run.id, "A"), user_id=1)
    assert db.get_run(run.id).stats_json == run.stats_json
    assert lookup(row.id).metadata_json == row.metadata_json


def test_unrelated_output_origin_cannot_become_legacy_watchlist_output(stores):
    db, outputs, run = stores
    unrelated = output(outputs, run.id, {"origin": "reading_digest"})
    assert mirror_audio_projection(db, outputs, run, projection(run.id, "A"), user_id=1)
    assert outputs.get_output_artifact(unrelated.id).metadata_json == unrelated.metadata_json


def test_failed_run_update_rolls_back_the_output_and_next_poll_repairs_both(stores, monkeypatch):
    db, outputs, run = stores
    row = output(outputs, run.id, {"audio_request_id": "A"})
    graph = projection(run.id, "A")
    with monkeypatch.context() as fail:
        fail.setattr(db, "update_run", Mock(side_effect=RuntimeError("storage unavailable")))
        assert not mirror_audio_projection(db, outputs, run, graph, user_id=1)
    assert db.get_run(run.id).stats_json == run.stats_json
    assert outputs.get_output_artifact(row.id).metadata_json == row.metadata_json
    assert mirror_audio_projection(db, outputs, run, graph, user_id=1)
    assert json.loads(db.get_run(run.id).stats_json)["audio"] == graph
    assert json.loads(outputs.get_output_artifact(row.id).metadata_json)["audio"] == graph


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_error", [DatabaseError("transient db error"), KeyError("run_deleted")])
@pytest.mark.parametrize("workflow_fails", [False, True])
async def test_get_run_audio_returns_projection_when_mirror_and_refresh_fail(
    stores, monkeypatch, refresh_error, workflow_fails
):
    db, outputs, run = stores
    if workflow_fails:
        run = db.update_run(
            run.id,
            stats_json=json.dumps({**json.loads(run.stats_json), "audio": projection(run.id, "A")}),
        )
        _patch_workflows_db(monkeypatch, Mock(side_effect=RuntimeError("workflows unavailable")))
    else:
        wf = SimpleNamespace(
            run_id="workflow-A",
            status="completed",
            metadata_json=json.dumps({"watchlist_run_id": run.id, "audio_request_id": "A"}),
        )
        final_artifact = SimpleNamespace(
            id="final-A",
            type="tts_audio",
            metadata_json=json.dumps({"watchlist_run_id": run.id, "audio_request_id": "A", "final_artifact": True}),
        )
        wf_db = SimpleNamespace(
            get_watchlist_audio_run=lambda **kwargs: wf,
            list_artifacts=lambda run_id=None: [final_artifact],
        )
        _patch_workflows_db(monkeypatch, lambda: wf_db)

    real_get_run = db.get_run
    calls = 0

    def flaky_get_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_get_run(*args, **kwargs)
        raise refresh_error

    monkeypatch.setattr(db, "get_run", flaky_get_run)
    response = await watchlists.get_run_audio(
        run_id=run.id,
        target_user_id=None,
        current_user=SimpleNamespace(id=1, role="admin", tenant_id="default"),
        db=db,
        collections_db=outputs,
    )
    assert calls == 3
    assert response["audio_request_id"] == "A"
    assert response["status"] == "completed"
    assert response["final_artifact"]["artifact_id"] == "final-A"
