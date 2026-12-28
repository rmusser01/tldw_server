"""Shutdown contracts for workers migrated from direct lifespan helpers."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from importlib.util import find_spec

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.services import (
    shutdown_job_poller_handoff,
    startup_cleanup_workers,
    startup_notifications_abtest_workers,
    startup_primary_jobs_pollers,
)
from tldw_Server_API.app.services.lifecycle_worker_catalog import collect_worker_specs
from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext, always_enabled
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase
from tldw_Server_API.app.services.shutdown_owned_job_pollers import quiesce_owned_job_pollers_for_shutdown
from tldw_Server_API.app.services.startup_compactor_websub_workers import provide_compactor_websub_worker_specs
from tldw_Server_API.app.services.startup_content_jobs_pollers import provide_content_jobs_worker_specs
from tldw_Server_API.app.services.startup_optional_workers import provide_optional_worker_specs
from tldw_Server_API.app.services.startup_runtime_monitors import provide_runtime_monitor_worker_specs
from tldw_Server_API.app.services.startup_sidecar_owned_jobs_pollers import provide_sidecar_owned_jobs_worker_specs
from tldw_Server_API.app.services.startup_study_privilege_jobs_pollers import provide_study_privilege_jobs_worker_specs

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "module",
    [
        "shutdown_audio_jobs_worker",
        "shutdown_core_jobs_worker",
        "shutdown_data_tables_jobs_worker",
        "shutdown_files_jobs_worker",
        "shutdown_jobs_metrics_reconcile",
        "shutdown_media_ingest_jobs_workers",
        "shutdown_notifications_compactor_websub_workers",
        "shutdown_optional_workers",
        "shutdown_presentation_render_jobs_worker",
        "shutdown_privilege_snapshot_worker",
        "shutdown_prompt_studio_jobs_worker",
        "shutdown_reading_study_companion_jobs_workers",
        "shutdown_recipe_abtest_jobs_workers",
        "shutdown_reminder_admin_jobs_workers",
        "shutdown_runtime_monitors",
    ],
)
def test_direct_worker_shutdown_modules_are_retired(module: str) -> None:
    assert find_spec(f"tldw_Server_API.app.services.{module}") is None


@pytest.fixture
def context() -> WorkerLifecycleContext:
    return WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=lambda *_args, **_kwargs: True,
        logger=None,
        startup_guard_exceptions=(RuntimeError, ValueError),
        import_exceptions=(ImportError,),
    )


@pytest.mark.asyncio
async def test_engine_signals_only_the_current_phase_with_migrated_worker_deadlines(
    context: WorkerLifecycleContext,
) -> None:
    pollers = {
        "core_jobs_task",
        "files_jobs_task",
        "data_tables_jobs_task",
        "prompt_studio_jobs_task",
        "audio_jobs_task",
        "presentation_render_jobs_task",
        "media_ingest_jobs_task",
        "media_ingest_heavy_jobs_task",
        "reading_digest_jobs_task",
        "study_pack_jobs_task",
        "study_suggestions_jobs_task",
        "companion_reflection_jobs_task",
        "privilege_snapshot_task",
        "recipe_run_jobs_task",
        "evals_abtest_jobs_task",
        "reminder_jobs_task",
        "admin_backup_jobs_task",
        "admin_maintenance_rotation_jobs_task",
    }
    background = {
        "jobs_metrics_reconcile_task",
        "jobs_crypto_rotate_task",
        "jobs_integrity_task",
        "jobs_webhooks_task",
        "meetings_webhook_dlq_task",
        "workflows_dlq_task",
        "workflows_gc_task",
        "workflows_maint_task",
        "jobs_notifications_bridge_task",
        "embeddings_compactor_task",
        "websub_renewal_task",
        "jobs_metrics_task",
        "loop_lag_task",
    }
    specs = collect_worker_specs(
        context,
        (
            startup_primary_jobs_pollers.provide_primary_jobs_worker_specs,
            provide_content_jobs_worker_specs,
            provide_study_privilege_jobs_worker_specs,
            provide_sidecar_owned_jobs_worker_specs,
            startup_notifications_abtest_workers.provide_notifications_abtest_worker_specs,
            provide_compactor_websub_worker_specs,
            provide_optional_worker_specs,
            provide_runtime_monitor_worker_specs,
        ),
    )

    async def wait_for_stop(_context: WorkerLifecycleContext, event: asyncio.Event) -> None:
        await event.wait()

    migrated = pollers | background
    engine = LifecycleWorkerEngine()
    session = await engine.start(
        context,
        [replace(spec, enabled=always_enabled, factory=wait_for_stop) for spec in specs if spec.name in migrated],
    )
    try:
        assert session.enabled_names == migrated
        for name, handle in session.handles_by_name.items():
            watchdog = name == "loop_lag_task"
            assert handle.timeout_sec == (2.0 if watchdog else 5.0)
            assert handle.task is not None
            assert handle.task.get_name() == ("loop_lag_watchdog" if watchdog else name)

        await engine.stop_phase(session, ShutdownPhase.JOB_POLLER_QUIESCE)
        assert context.app.state._tldw_shutdown_quiesced_job_poller_names == sorted(pollers)
        for name, handle in session.handles_by_name.items():
            assert handle.stop_event is not None
            assert handle.stop_event.is_set() == (name in pollers)

        await engine.stop_phase(session, ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN)
        assert context.app.state._tldw_shutdown_stopped_background_worker_names == sorted(background)
        for handle in session.handles_by_name.values():
            assert handle.task is not None
            assert handle.task.result() is None
    finally:
        for phase in ShutdownPhase:
            await engine.stop_phase(session, phase)


@pytest.mark.asyncio
async def test_poll_timeout_preserves_bridge_and_cleanup_until_background_shutdown(
    context: WorkerLifecycleContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stuck_poller(stop_event: asyncio.Event) -> None:
        await stop_event.wait()
        await asyncio.Event().wait()

    def unavailable_lease_count(_pollers: list[object]) -> int:
        raise ImportError("Lease count unavailable")

    monkeypatch.setenv("CHATBOOKS_CORE_WORKER_ENABLED", "true")
    monkeypatch.setenv("JOBS_SHUTDOWN_WAIT_FOR_LEASES_SEC", "1")
    monkeypatch.setenv("JOBS_NOTIFICATIONS_BRIDGE_ENABLED", "true")
    monkeypatch.delenv("JOBS_NOTIFICATIONS_BRIDGE_DISABLED", raising=False)
    monkeypatch.setenv("CHATBOOKS_CLEANUP_INTERVAL_SEC", "1")
    monkeypatch.setattr(shutdown_job_poller_handoff, "count_live_poller_claims", unavailable_lease_count)
    monkeypatch.setattr(startup_primary_jobs_pollers, "_run_chatbooks_core_jobs_worker_service", stuck_poller)
    monkeypatch.setattr(startup_cleanup_workers, "_run_chatbooks_cleanup_loop", asyncio.Event.wait)
    bridge = asyncio.create_task(asyncio.Event().wait())
    monkeypatch.setattr(startup_notifications_abtest_workers, "_start_jobs_notifications_service", lambda: bridge)
    specs = collect_worker_specs(
        context,
        (
            startup_primary_jobs_pollers.provide_primary_jobs_worker_specs,
            startup_notifications_abtest_workers.provide_notifications_abtest_worker_specs,
            startup_cleanup_workers.provide_cleanup_worker_specs,
        ),
    )
    by_name = {spec.name: spec for spec in specs}
    engine = LifecycleWorkerEngine()
    session = await engine.start(
        context,
        [
            replace(by_name["core_jobs_task"], timeout_sec=0.01),
            by_name["jobs_notifications_bridge_task"],
            by_name["chatbooks_cleanup"],
        ],
    )
    try:
        handoff = await shutdown_job_poller_handoff.run_shutdown_job_poller_handoff(
            app=context.app,
            worker_lifecycle_session=session,
            lifecycle_worker_engine=engine,
            quiesce_owned_job_pollers_for_shutdown=quiesce_owned_job_pollers_for_shutdown,
            startup_guard_exceptions=context.startup_guard_exceptions,
            import_exceptions=context.import_exceptions,
        )
        assert handoff.early_quiesced_job_poller_names == {"core_jobs_task"}
        # None means the count was unavailable; an idle queue would report 0.
        assert context.app.state._tldw_shutdown_timing_segments[0]["initial_active"] is None
        poller = session.handles_by_name["core_jobs_task"]
        assert poller.stop_event is not None and poller.stop_event.is_set()
        assert poller.task is not None and poller.task.cancelled()
        assert not handoff.should_run_late_stop("core_jobs_task", poller.task)
        cleanup = session.handles_by_name["chatbooks_cleanup"]
        assert cleanup.task is not None and not cleanup.task.done()
        assert not bridge.done()

        await engine.stop_phase(session, ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN)
        assert bridge.cancelled()
        assert cleanup.stop_event is not None and cleanup.stop_event.is_set()
        assert cleanup.task.done() and not cleanup.task.cancelled()
        assert session.stopped_or_quiesced_names == {
            "core_jobs_task",
            "jobs_notifications_bridge_task",
            "chatbooks_cleanup",
        }
    finally:
        await engine.stop_phase(session, ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN)
        await engine.stop_phase(session, ShutdownPhase.JOB_POLLER_QUIESCE)
        bridge.cancel()
        await asyncio.gather(bridge, return_exceptions=True)
