"""Runtime lists and reconciliation reuse a single on-disk profile snapshot."""

import json
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import JsonLlamaCppProfileStore
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppProfile,
    LlamaCppProfileNotFoundError,
    LlamaCppRuntime,
    LlamaCppRuntimeState,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_reconciler import LlamaCppRuntimeReconciler
from tldw_Server_API.app.core.Local_LLM.llamacpp_supervisor_service import LlamaCppSupervisor
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig
from tldw_Server_API.tests.LLM_Local.test_llamacpp_runtime_api import _make_app_with_manager, _ManagerStub


class RecordingStore(JsonLlamaCppProfileStore):
    """Count actual full-store reads, including ones triggered by single-ID lookups."""

    def __init__(self, path: Path, profiles: list[LlamaCppProfile]) -> None:
        super().__init__(path)
        self.read_threads: list[int] = []
        self.path.write_text(json.dumps([profile.model_dump(mode="json") for profile in profiles]), encoding="utf-8")

    def _read_profiles(self) -> list[LlamaCppProfile]:
        self.read_threads.append(get_ident())
        return super()._read_profiles()


async def _instances(supervisor: LlamaCppSupervisor) -> list[dict]:
    app = _make_app_with_manager(_ManagerStub(supervisor))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/llamacpp/instances")
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()["runtimes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 12, 100])
async def test_instances_read_once_outside_the_loop_in_store_order(tmp_path: Path, count: int) -> None:
    profiles = [
        LlamaCppProfile(profile_id=f"id-{i}", name=f"Profile {i}", port=8080 + i) for i in reversed(range(count))
    ]
    store = RecordingStore(tmp_path / "profiles.json", profiles)
    supervisor = LlamaCppSupervisor(config=LlamaCppConfig(), store=store)

    rows = await _instances(supervisor)

    assert len(store.read_threads) == 1  # nosec B101
    assert store.read_threads[0] != get_ident()  # nosec B101
    assert [(row["profile_id"], row["state"]) for row in rows] == [(p.profile_id, "defined") for p in profiles]  # nosec B101


@pytest.mark.asyncio
async def test_instances_prioritize_paused_then_live_then_saved_state(tmp_path: Path) -> None:
    profiles = [
        LlamaCppProfile(
            profile_id=name,
            name=name,
            port=8090 + i,
            last_runtime_failure={"last_error": "start failed"} if name != "idle" else {},
        )
        for i, name in enumerate(("paused", "live", "failed", "idle"))
    ]
    store = RecordingStore(tmp_path / "profiles.json", profiles)
    supervisor = LlamaCppSupervisor(config=LlamaCppConfig(), store=store)
    status_threads = []

    def status() -> LlamaCppRuntime:
        status_threads.append(get_ident())
        return LlamaCppRuntime(profile_id="live", state=LlamaCppRuntimeState.RUNNING)

    supervisor._paused.add("paused")
    supervisor._runners.update({"live": SimpleNamespace(status=status), "paused": SimpleNamespace(status=status)})
    rows = await _instances(supervisor)
    assert [row["state"] for row in rows] == ["paused", "running", "failed", "defined"]  # nosec B101
    assert rows[2]["last_error"] == "start failed"  # nosec B101
    assert status_threads == [get_ident()]  # nosec B101
    assert len(store.read_threads) == 1  # nosec B101


@pytest.mark.asyncio
async def test_reconciliation_uses_snapshot_for_restart_limited_profiles(tmp_path: Path) -> None:
    profiles = [
        LlamaCppProfile(
            profile_id=str(i),
            name=f"Profile {i}",
            port=8080 + i,
            autostart=True,
            restart_policy={"max_restarts": 1},
            last_runtime_failure={"restart_count": 1, "last_error": "stopped"},
        )
        for i in range(12)
    ]
    store = RecordingStore(tmp_path / "profiles.json", profiles)
    supervisor = LlamaCppSupervisor(config=LlamaCppConfig(), store=store)
    rows = await LlamaCppRuntimeReconciler(supervisor).reconcile_once()
    assert [row.profile_id for row in rows] == [p.profile_id for p in profiles]  # nosec B101
    assert all(row.state == LlamaCppRuntimeState.FAILED for row in rows)  # nosec B101
    assert len(store.read_threads) == 1  # nosec B101
    assert store.read_threads[0] != get_ident()  # nosec B101


def test_direct_list_and_missing_id_have_independent_reads(tmp_path: Path) -> None:
    profiles = [LlamaCppProfile(profile_id=name, name=name, port=8010 + i) for i, name in enumerate(("zed", "alpha"))]
    store = RecordingStore(tmp_path / "profiles.json", profiles)
    supervisor = LlamaCppSupervisor(config=LlamaCppConfig(), store=store)
    assert [r.profile_id for r in supervisor.list_runtimes()] == ["zed", "alpha"]  # nosec B101
    with pytest.raises(LlamaCppProfileNotFoundError, match="missing"):
        supervisor.get_runtime("missing")
    assert len(store.read_threads) == 2  # nosec B101
