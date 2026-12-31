import asyncio
from dataclasses import fields
from typing import Any

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.services.lifecycle_worker_specs import (
    ShutdownPhase,
    WorkerLifecycleContext,
    WorkerSpec,
    WorkerSpecValidationError,
    route_enabled_predicate,
)
from tldw_Server_API.app.services.lifespan_worker_runtime_state import (
    LifespanWorkerRuntimeState,
)
from tldw_Server_API.tests.Services.test_worker_lifecycle_ownership_matrix import (
    legacy_worker_names_from_ownership_matrix,
)


def _context() -> WorkerLifecycleContext:
    return WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=lambda *_args, **_kwargs: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )


async def _wait_for_stop(stop_event: asyncio.Event) -> None:
    await stop_event.wait()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_moderation_provider_is_registered_lazy_and_closes_admission(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Moderation import async_execution, execution_incidents, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds
    from tldw_Server_API.app.services.startup_moderation_workers import provide_moderation_worker_specs
    from tldw_Server_API.app.services.startup_worker_groups import startup_worker_spec_providers

    assert provide_moderation_worker_specs in startup_worker_spec_providers()
    review_db_path = tmp_path / "moderation_review.db"
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(review_db_path))
    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)
    monkeypatch.setattr(async_execution, "_closed", False)
    monkeypatch.setattr(execution_incidents, "_closed", False)
    specs = provide_moderation_worker_specs(_context())
    assert review_db_path.is_file()
    assert len(specs) == 1
    assert not owner._closed
    assert owner._reaper is None
    callback = specs[0].shutdown_callback_factory(_context())
    await callback()
    assert owner._closed
    assert async_execution._closed
    assert execution_incidents._closed


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_moderation_prepare_failure_keeps_catalog_and_shutdown_owner(monkeypatch, tmp_path, enabled):
    from loguru import logger

    from tldw_Server_API.app.core.Moderation import async_execution, execution_incidents, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds
    from tldw_Server_API.app.services.lifecycle_worker_catalog import collect_worker_specs
    from tldw_Server_API.app.services.startup_moderation_workers import provide_moderation_worker_specs

    messages, metrics = [], []
    path = tmp_path / "unavailable.db"
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(path))
    monkeypatch.setenv("MODERATION_ENABLED", str(enabled).lower())
    monkeypatch.setattr(execution_incidents, "_last_error", float("-inf"))
    monkeypatch.setattr(execution_incidents, "log_counter", lambda name, **kw: metrics.append((name, kw)))
    monkeypatch.setattr(async_execution, "_closed", False)
    monkeypatch.setattr(execution_incidents, "_closed", False)
    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)

    def fail():
        raise OSError("SECRET_STORE_EXCEPTION")

    monkeypatch.setattr(execution_incidents, "prepare_moderation_incident_store", fail)
    sink = logger.add(lambda message: messages.append(str(message)), level="ERROR")
    context = _context()
    context.settings["MODERATION_ENABLED"] = enabled
    try:
        specs = collect_worker_specs(context, [provide_moderation_worker_specs])
        collect_worker_specs(context, [provide_moderation_worker_specs])
    finally:
        logger.remove(sink)
    assert [spec.name for spec in specs] == ["moderation_execution"]
    assert len(messages) == 1
    assert "enforcement remains blocked" in messages[0]
    assert "SECRET" not in str(messages) + str(metrics)
    assert not path.exists()
    assert not owner._entries
    await specs[0].shutdown_callback_factory(context)()
    assert owner._closed and async_execution._closed and execution_incidents._closed


@pytest.mark.unit
@pytest.mark.asyncio
async def test_moderation_trusted_startup_reopens_same_settled_owner(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution, execution_incidents, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds, FailureMetadata
    from tldw_Server_API.app.services.startup_moderation_workers import provide_moderation_worker_specs
    from tldw_Server_API.tests.unit.test_moderation_execution_runner import request, scope

    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "restart.db"))
    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)
    monkeypatch.setattr(async_execution, "_closed", False)
    monkeypatch.setattr(execution_incidents, "_closed", False)
    context = _context()
    for lifecycle in range(2):
        specs = provide_moderation_worker_specs(context)
        try:
            result = await async_execution._run_moderation_offload(
                lambda: owner.execute(request(), scope()), scope=scope()
            )
            assert result.result.text == "hello"
            assert execution_runner.get_execution_runner() is owner
            if lifecycle:
                with pytest.raises(ModerationExecutionError, match="size_exceeded"):
                    await async_execution.run_moderation_async(
                        lambda: pytest.fail("oversized input was admitted"),
                        metadata=FailureMetadata("evaluate", None, 1_000_001),
                    )
                [item] = ModerationReviewStore(tmp_path / "restart.db").list_items()["items"]
                assert item["excerpt"] == execution_incidents.ENGINE_FAILURE_EXCERPT
                assert item["context"]["reason"] == "size_exceeded"
                assert item["context"]["input_chars"] == 1_000_001
                assert item["matches"] == [] and item["effective_policy"] == {}
        finally:
            await specs[0].shutdown_callback_factory(context)()
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            await async_execution._run_moderation_offload(lambda: "unexpected", scope=scope())


def _worker_spec(name: str, **overrides: Any) -> WorkerSpec:
    values: dict[str, Any] = {
        "name": name,
        "task_name": name,
        "category": "test",
        "phase": ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
        "factory": lambda _context, stop_event: _wait_for_stop(stop_event),
    }
    values.update(overrides)
    return WorkerSpec(**values)


@pytest.mark.unit
def test_route_enabled_predicate_requires_env_flag_and_route_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route_calls: list[tuple[str, dict[str, object]]] = []
    route_allowed = False

    def _route_enabled(route_key: str, **kwargs: object) -> bool:
        route_calls.append((route_key, kwargs))
        return route_allowed

    context = WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=_route_enabled,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )
    predicate = route_enabled_predicate(
        "EXAMPLE_WORKER_ENABLED",
        "example-route",
        default_stable=False,
    )

    monkeypatch.delenv("EXAMPLE_WORKER_ENABLED", raising=False)

    assert predicate(context) is False
    assert route_calls == []

    monkeypatch.setenv("EXAMPLE_WORKER_ENABLED", "1")

    assert predicate(context) is False
    assert route_calls == [("example-route", {"default_stable": False})]

    route_allowed = True

    assert predicate(context) is True
    assert route_calls[-1] == ("example-route", {"default_stable": False})


def _runtime_managed_worker_names() -> set[str]:
    return {field.name for field in fields(LifespanWorkerRuntimeState) if field.name.endswith("_task")}


LEGACY_MANAGED_WORKER_NAMES = legacy_worker_names_from_ownership_matrix() | _runtime_managed_worker_names()

TASK5_JOB_POLLER_SPEC_NAMES = {
    "core_jobs_task",
    "files_jobs_task",
    "data_tables_jobs_task",
    "prompt_studio_jobs_task",
    "study_pack_jobs_task",
    "study_suggestions_jobs_task",
    "notes_graph_suggestions_jobs_task",
    "notes_graph_suggestions_maintenance_task",
    "notes_semantic_index_jobs_task",
    "notes_semantic_maintenance_task",
    "privilege_snapshot_task",
    "audio_jobs_task",
    "audio_studio_jobs_task",
    "tts_jobs_task",
    "audiobook_jobs_task",
    "audio_studio_jobs_task",
    "chat_macros_jobs_task",
    "presentation_render_jobs_task",
    "scheduled_tasks_recurring_question_jobs_task",
    "standalone_html_generation_jobs_task",
    "research_workspace_output_jobs_task",
    "ingestion_sources_task",
    "media_ingest_jobs_task",
    "media_ingest_heavy_jobs_task",
    "watchlist_delivery_recovery_task",
    "smart_folder_jobs_task",
    "reading_sync_recovery_task",
    "reading_digest_jobs_task",
    "calendar_sync_jobs_task",
    "calendar_sync_scheduler_task",
    "notes_graph_suggestions_jobs_task",
    "notes_graph_suggestions_maintenance_task",
    "llamacpp_acquisition_jobs_task",
    "visual_identity_jobs_task",
    "vn_asset_jobs_task",
    "vn_asset_generation_jobs_task",
    "companion_reflection_jobs_task",
    "workspace_file_inventory_jobs_task",
    "writing_annotation_review_jobs_task",
    "shared_workspace_clone_jobs_task",
}

TASK6_BACKGROUND_SPEC_NAMES = {
    "agent_task_jobs_task",
    "reminder_jobs_task",
    "admin_backup_jobs_task",
    "admin_byok_validation_jobs_task",
    "admin_maintenance_rotation_jobs_task",
    "recipe_run_jobs_task",
    "monitoring_digest_task",
    "jobs_notifications_bridge_task",
    "evals_abtest_jobs_task",
    "ephemeral_cleanup_task",
    "chatbooks_cleanup",
    "storage_cleanup_service",
    "notes_trash_purge_task",
    "sync_outbox_drain_task",
    "embeddings_compactor_task",
    "websub_renewal_task",
    "claims_rebuild",
    "usage_aggregator",
    "llm_usage_aggregator",
}

TASK7_SERVICE_TAIL_SPEC_NAMES = {
    "automation_definitions_sched_task",
    "jobs_metrics_task",
    "loop_lag_task",
    "jobs_metrics_reconcile_task",
    "jobs_crypto_rotate_task",
    "admin_webhook_delivery_runtime_task",
    "jobs_webhooks_task",
    "admin_webhook_delivery_runtime_task",
    "meetings_webhook_dlq_task",
    "workflows_dlq_task",
    "workflows_gc_task",
    "workflows_maint_task",
    "jobs_integrity_task",
    "persona_visual_generation_task",
    "persona_visual_portability_task",
    "claims_alerts_task",
    "claims_review_metrics_task",
    "personalization_consolidation",
    "tts_history_cleanup_task",
    "connectors_jobs_task",
    "quality_eval_task",
    "outputs_purge_task",
    "kanban_activity_cleanup_scheduler",
    "ingestion_sources_cleanup",
    "kanban_purge_scheduler",
    "files_export_gc_task",
    "notifications_prune_task",
    "jobs_prune_task",
    "authnz_scheduler",
    "workflows_sched_task",
    "reading_digest_sched_task",
    "admin_backup_sched_task",
    "companion_reflection_sched_task",
    "reminders_sched_task",
    "scheduled_tasks_recurring_question_sched_task",
    "connectors_sync_sched_task",
}


@pytest.mark.unit
def test_collect_worker_specs_collects_specs_from_provider_functions() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        collect_worker_specs,
    )

    provider_calls: list[bool] = []

    def first_provider(context: WorkerLifecycleContext) -> tuple[WorkerSpec, ...]:
        provider_calls.append(context.test_mode)
        return (_worker_spec("alpha_worker"),)

    def second_provider(context: WorkerLifecycleContext) -> list[WorkerSpec]:
        provider_calls.append(context.test_mode)
        return [_worker_spec("beta_worker", depends_on=("alpha_worker",))]

    specs = collect_worker_specs(_context(), [first_provider, second_provider])

    assert [spec.name for spec in specs] == ["alpha_worker", "beta_worker"]
    assert provider_calls == [True, True]


@pytest.mark.unit
def test_collect_worker_specs_rejects_duplicate_provider_names_through_graph_validation() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        collect_worker_specs,
    )

    def first_provider(_context: WorkerLifecycleContext) -> tuple[WorkerSpec, ...]:
        return (_worker_spec("duplicate_worker"),)

    def second_provider(_context: WorkerLifecycleContext) -> tuple[WorkerSpec, ...]:
        return (_worker_spec("duplicate_worker"),)

    with pytest.raises(WorkerSpecValidationError, match="duplicate.*duplicate_worker"):
        collect_worker_specs(_context(), [first_provider, second_provider])


@pytest.mark.unit
def test_collect_worker_specs_accepts_task5_job_poller_spec_providers() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        assert_legacy_worker_spec_parity,
        collect_worker_specs,
    )
    from tldw_Server_API.app.services.startup_content_jobs_pollers import (
        provide_content_jobs_worker_specs,
    )
    from tldw_Server_API.app.services.startup_primary_jobs_pollers import (
        provide_primary_jobs_worker_specs,
    )
    from tldw_Server_API.app.services.startup_study_privilege_jobs_pollers import (
        provide_study_privilege_jobs_worker_specs,
    )

    specs = collect_worker_specs(
        _context(),
        [
            provide_primary_jobs_worker_specs,
            provide_study_privilege_jobs_worker_specs,
            provide_content_jobs_worker_specs,
        ],
    )

    assert {spec.name for spec in specs} == TASK5_JOB_POLLER_SPEC_NAMES
    assert_legacy_worker_spec_parity(TASK5_JOB_POLLER_SPEC_NAMES, specs)


@pytest.mark.unit
def test_collect_worker_specs_accepts_task6_background_spec_providers() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        assert_legacy_worker_spec_parity,
        collect_worker_specs,
    )
    from tldw_Server_API.app.services.llm_usage_aggregator import (
        provide_llm_usage_aggregator_worker_specs,
    )
    from tldw_Server_API.app.services.startup_claims_rebuild import (
        provide_claims_rebuild_worker_specs,
    )
    from tldw_Server_API.app.services.startup_cleanup_workers import (
        provide_cleanup_worker_specs,
    )
    from tldw_Server_API.app.services.startup_compactor_websub_workers import (
        provide_compactor_websub_worker_specs,
    )
    from tldw_Server_API.app.services.startup_notifications_abtest_workers import (
        provide_notifications_abtest_worker_specs,
    )
    from tldw_Server_API.app.services.startup_sidecar_owned_jobs_pollers import (
        provide_sidecar_owned_jobs_worker_specs,
    )
    from tldw_Server_API.app.services.usage_aggregator import (
        provide_usage_aggregator_worker_specs,
    )

    specs = collect_worker_specs(
        _context(),
        [
            provide_sidecar_owned_jobs_worker_specs,
            provide_notifications_abtest_worker_specs,
            provide_cleanup_worker_specs,
            provide_compactor_websub_worker_specs,
            provide_claims_rebuild_worker_specs,
            provide_usage_aggregator_worker_specs,
            provide_llm_usage_aggregator_worker_specs,
        ],
    )

    assert {spec.name for spec in specs} == TASK6_BACKGROUND_SPEC_NAMES
    assert_legacy_worker_spec_parity(TASK6_BACKGROUND_SPEC_NAMES, specs)


@pytest.mark.unit
def test_collect_worker_specs_accepts_task7_service_tail_spec_providers() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        assert_legacy_worker_spec_parity,
        collect_worker_specs,
    )
    from tldw_Server_API.app.services.startup_auxiliary_services import (
        provide_auxiliary_worker_specs,
    )
    from tldw_Server_API.app.services.startup_infra_services import (
        provide_infra_worker_specs,
    )
    from tldw_Server_API.app.services.startup_maintenance_schedulers import (
        provide_maintenance_scheduler_worker_specs,
    )
    from tldw_Server_API.app.services.startup_optional_workers import (
        provide_optional_worker_specs,
    )
    from tldw_Server_API.app.services.startup_recurring_schedulers import (
        provide_recurring_scheduler_worker_specs,
    )
    from tldw_Server_API.app.services.startup_runtime_monitors import (
        provide_runtime_monitor_worker_specs,
    )

    specs = collect_worker_specs(
        _context(),
        [
            provide_runtime_monitor_worker_specs,
            provide_optional_worker_specs,
            provide_auxiliary_worker_specs,
            provide_infra_worker_specs,
            provide_maintenance_scheduler_worker_specs,
            provide_recurring_scheduler_worker_specs,
        ],
    )

    assert {spec.name for spec in specs} == TASK7_SERVICE_TAIL_SPEC_NAMES
    assert_legacy_worker_spec_parity(TASK7_SERVICE_TAIL_SPEC_NAMES, specs)


@pytest.mark.unit
def test_legacy_managed_worker_names_from_runtime_fields_and_matrix_have_specs() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        assert_legacy_worker_spec_parity,
    )

    specs = [_worker_spec(name) for name in sorted(LEGACY_MANAGED_WORKER_NAMES)]

    assert_legacy_worker_spec_parity(LEGACY_MANAGED_WORKER_NAMES, specs)


@pytest.mark.unit
def test_legacy_worker_spec_parity_reports_missing_worker_name() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_catalog import (
        assert_legacy_worker_spec_parity,
    )

    missing_name = "ephemeral_cleanup_task"
    specs = [_worker_spec(name) for name in sorted(LEGACY_MANAGED_WORKER_NAMES) if name != missing_name]

    with pytest.raises(AssertionError, match=missing_name):
        assert_legacy_worker_spec_parity(LEGACY_MANAGED_WORKER_NAMES, specs)
