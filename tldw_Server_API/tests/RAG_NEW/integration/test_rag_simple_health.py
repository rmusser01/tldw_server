"""Exercise the lightweight readiness contract without issuing a user search."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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
    """Mount the real router with the rate limiter replaced and all search work trapped."""
    app = FastAPI()
    app.include_router(rag_unified.router)
    app.dependency_overrides[rag_unified.check_rate_limit] = lambda: None
    search = AsyncMock(return_value=[])
    pipeline = AsyncMock()
    monkeypatch.setattr(rag_unified, "simple_search", search)
    monkeypatch.setattr(unified_pipeline, "unified_rag_pipeline", pipeline)
    with TestClient(app) as test_client:
        yield test_client
    search.assert_not_called()
    pipeline.assert_not_called()


def test_repeated_empty_readiness_does_not_search(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold process and a reachable empty index both permit a healthy response."""
    retriever = Mock()
    retriever.return_value.retrieve_from_plan = AsyncMock(return_value=[])
    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", retriever)
    response = client.get(_PATH)
    assert response.status_code == 200  # nosec B101
    assert response.json() == _HEALTHY  # nosec B101
    probe = Mock(return_value=True)
    coordinator.health_monitor.register_component("retrieval", probe)
    coordinator.health_monitor.components["retrieval"].update_health(True)
    for _ in range(3):
        assert client.get(_PATH).json() == _HEALTHY  # nosec B101
    retriever.assert_not_called()
    probe.assert_not_called()


@pytest.mark.asyncio
async def test_reported_retriever_failure_and_recovery(
    client: TestClient, coordinator: resilience.ErrorRecoveryCoordinator
) -> None:
    """Explicit failure overrides a zero-result search and can recover on the next poll."""
    probe = Mock(return_value=False)
    coordinator.health_monitor.register_component("retrieval", probe)
    assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101
    for _ in range(3):
        await coordinator.health_monitor.check_all_health()
        response = client.get(_PATH)
        assert response.status_code == 200  # nosec B101
        assert response.json() == _UNHEALTHY  # nosec B101
    probe.return_value = True
    await coordinator.health_monitor.check_all_health()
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
    monkeypatch.setattr(coordinator, "circuit_breakers", Mock(get=Mock(side_effect=RuntimeError(private_detail))))
    logger = Mock()
    monkeypatch.setattr(rag_unified, "logger", logger)
    assert client.get(_PATH).json() == _UNHEALTHY  # nosec B101
    assert private_detail not in str(logger.mock_calls)  # nosec B101
