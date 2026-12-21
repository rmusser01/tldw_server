from __future__ import annotations

from dataclasses import fields

import pytest

pytestmark = pytest.mark.unit


def test_runtime_state_stores_only_lifecycle_session_and_consolidation_lifespan() -> None:
    from tldw_Server_API.app.services.lifespan_worker_runtime_state import (
        LifespanWorkerRuntimeState,
    )

    assert {field.name for field in fields(LifespanWorkerRuntimeState)} == {
        "worker_lifecycle_session",
        "consolidation_lifespan",
    }


@pytest.mark.asyncio
async def test_apply_startup_worker_bootstrap_handles_stores_lifecycle_session() -> None:
    from tldw_Server_API.app.services.lifespan_worker_runtime_state import (
        LifespanWorkerRuntimeState,
    )
    from tldw_Server_API.app.services.startup_worker_bootstrap import (
        StartupWorkerBootstrapHandles,
    )

    from tldw_Server_API.app.services.personalization_consolidation import ConsolidationLifespan

    session = object()
    owner = ConsolidationLifespan()
    runtime = LifespanWorkerRuntimeState(consolidation_lifespan=owner)
    startup_handles = StartupWorkerBootstrapHandles(
        worker_lifecycle_session=session,
    )

    runtime.apply_startup_worker_bootstrap_handles(startup_handles)

    assert runtime.worker_lifecycle_session is session
    assert runtime.consolidation_lifespan is owner  # nosec B101 - pytest assertion
    owner.close()
    assert await owner.wait_for_startup() is False  # nosec B101 - pytest assertion


def test_runtime_state_no_longer_exposes_worker_inventory_sync_bridge() -> None:
    from tldw_Server_API.app.services.lifespan_worker_runtime_state import (
        LifespanWorkerRuntimeState,
    )

    assert not hasattr(LifespanWorkerRuntimeState, "sync_from_worker_inventory")
    assert not hasattr(LifespanWorkerRuntimeState(), "owned_job_pollers")
    assert not hasattr(LifespanWorkerRuntimeState(), "worker_inventory")


def test_runtime_state_no_longer_exposes_shutdown_apply_bridge_methods() -> None:
    from tldw_Server_API.app.services.lifespan_worker_runtime_state import (
        LifespanWorkerRuntimeState,
    )

    apply_methods = {
        name
        for name in dir(LifespanWorkerRuntimeState)
        if name.startswith("apply_")
    }

    assert apply_methods == {"apply_startup_worker_bootstrap_handles"}
