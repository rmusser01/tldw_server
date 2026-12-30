"""Dependency-inversion seam for scheduling workflow steps from core adapters."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol


class WorkflowStepSchedulerProtocol(Protocol):
    def create(
        self,
        *,
        tenant_id: str,
        user_id: str,
        workflow_id: int | None,
        name: str | None,
        cron: str,
        timezone: str | None,
        inputs: dict[str, Any],
        run_mode: str,
        validation_mode: str,
        enabled: bool,
        next_run_at: str | None = None,
    ) -> str: ...


StepTimingFn = Callable[[str | None, str, int | None, str | None, str | None], tuple[str, datetime, str | None]]
SchedulerGetter = Callable[[], WorkflowStepSchedulerProtocol]

_PROVIDER: dict[str, Any] = {}


def register_workflow_step_scheduler(
    *,
    get_scheduler: SchedulerGetter,
    resolve_timing: StepTimingFn,
) -> None:
    """Register the service-layer workflows scheduler for core step adapters."""
    _PROVIDER["get_scheduler"] = get_scheduler
    _PROVIDER["resolve_timing"] = resolve_timing


def get_workflow_step_scheduler() -> WorkflowStepSchedulerProtocol:
    getter: SchedulerGetter | None = _PROVIDER.get("get_scheduler")
    if getter is None:
        raise RuntimeError("Workflow step scheduler provider is not registered")
    return getter()


def resolve_workflow_step_timing(
    schedule: str | None,
    zone: str,
    delay: int | None,
    start: str | None,
    end: str | None,
) -> tuple[str, datetime, str | None]:
    resolver: StepTimingFn | None = _PROVIDER.get("resolve_timing")
    if resolver is None:
        raise RuntimeError("Workflow step timing resolver is not registered")
    return resolver(schedule, zone, delay, start, end)
