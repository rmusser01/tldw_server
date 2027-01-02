"""Exercise the lightweight readiness contract without issuing a user search."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import rag_unified
from tldw_Server_API.app.core.RAG.rag_service import resilience, unified_pipeline

pytestmark = pytest.mark.integration

_PATH = "/api/v1/rag/health/simple"
_HEALTHY = {"status": "healthy", "pipeline": "unified", "version": "1.0.0", "test_successful": True}
_UNHEALTHY = {
    **_HEALTHY,
    "status": "unhealthy",
    "test_successful": False,
    "error": "AN ERROR HAS OCCURRED - RAG HEALTH CHECK FAILED - SEE SERVER LOGS",
}


@pytest.fixture
def coordinator(monkeypatch: pytest.MonkeyPatch) -> resilience.ErrorRecoveryCoordinator:
    """Isolate the same retrieval signals used by the running pipeline."""
    recovery = resilience.ErrorRecoveryCoordinator()
    monkeypatch.setattr(resilience, "_coordinator", recovery)
    return recovery


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Mount the real router with the rate limiter replaced and pipeline execution trapped."""
    app = FastAPI()
    app.include_router(rag_unified.router)
    app.dependency_overrides[rag_unified.check_rate_limit] = lambda: None

    async def _forbid_pipeline(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("health probe must not enter run_rag_pipeline")

    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", _forbid_pipeline)
    with TestClient(app) as test_client:
        yield test_client


def test_repeated_empty_readiness_does_not_search(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold process and a reachable empty index both permit a healthy response."""

    def _forbid_retriever(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("MultiDatabaseRetriever must not be instantiated")

    def _unused_probe() -> bool:
        raise AssertionError("monitor callback must not run during /health/simple")

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", _forbid_retriever)
    response = client.get(_PATH)
    assert response.status_code == 200  # nosec B101
    assert response.json() == _HEALTHY  # nosec B101
    coordinator.health_monitor.register_component("retrieval", _unused_probe)
    coordinator.health_monitor.components["retrieval"].update_health(True)
    for _ in range(3):
        assert client.get(_PATH).json() == _HEALTHY  # nosec B101


@pytest.mark.asyncio
async def test_reported_retriever_failure_and_recovery(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator
) -> None:
    """Unpolled or failing retrieval monitors fail closed and recover after a healthy poll."""
    probe_state = {"healthy": False, "calls": 0}

    def _probe() -> bool:
        probe_state["calls"] += 1
        return bool(probe_state["healthy"])

    coordinator.health_monitor.register_component("retrieval", _probe)
    # Newly registered monitor starts in UNKNOWN status and must fail closed without running the callback.
    assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101
    assert probe_state["calls"] == 0  # nosec B101
    for expected_calls in range(1, 4):
        await coordinator.health_monitor.check_all_health()
        assert probe_state["calls"] == expected_calls  # nosec B101
        response = client.get(_PATH)
        assert response.status_code == 200  # nosec B101
        assert response.json() == _UNHEALTHY  # nosec B101
    probe_state["healthy"] = True
    await coordinator.health_monitor.check_all_health()
    assert probe_state["calls"] == 4  # nosec B101
    assert client.get(_PATH).json() == _HEALTHY  # nosec B101


@pytest.mark.parametrize("state", [resilience.CircuitState.OPEN, resilience.CircuitState.HALF_OPEN])
def test_retrieval_circuit_state_only(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator, state: resilience.CircuitState
) -> None:
    coordinator.circuit_breakers["reranking"] = SimpleNamespace(state=resilience.CircuitState.OPEN)
    assert client.get(_PATH).json() == _HEALTHY  # nosec B101
    coordinator.circuit_breakers["retrieval"] = SimpleNamespace(state=state)
    assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101


@pytest.mark.parametrize("binding", ["MultiDatabaseRetriever", "RetrievalConfig"])
def test_missing_retrieval_dependency(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator, monkeypatch: pytest.MonkeyPatch, binding: str
) -> None:
    monkeypatch.setattr(unified_pipeline, binding, None)
    assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101


def test_readiness_exception_is_sanitized(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    private_detail = "unavailable /private/diagnostic.db"

    def _raise_private(_key: str) -> object:
        raise RuntimeError(private_detail)

    monkeypatch.setattr(coordinator, "circuit_breakers", SimpleNamespace(get=_raise_private))
    logged: list[str] = []
    sink_id = rag_unified.logger.add(lambda message: logged.append(message.record["message"]))
    try:
        assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101
    finally:
        rag_unified.logger.remove(sink_id)
    assert logged == ["RAG retrieval readiness check failed (error_type=RuntimeError)"]  # nosec B101
    assert private_detail not in "\n".join(logged)  # nosec B101
