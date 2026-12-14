"""Process-local readiness for the unified retrieval path."""

from . import unified_pipeline
from .resilience import CircuitState, HealthStatus, get_coordinator


def retrieval_readiness() -> HealthStatus:
    """Inspect retrieval bindings and existing signals without starting a search.

    A fresh process can serve an empty corpus before any retrieval monitor or
    circuit breaker has been registered. Never run a monitor callback here.
    """
    if not callable(unified_pipeline.MultiDatabaseRetriever) or not callable(unified_pipeline.RetrievalConfig):
        return HealthStatus.UNHEALTHY

    coordinator = get_coordinator()
    breaker = coordinator.circuit_breakers.get("retrieval")
    if breaker is not None and breaker.state is not CircuitState.CLOSED:
        return HealthStatus.UNHEALTHY

    component = coordinator.health_monitor.components.get("retrieval")
    return component.status if component is not None else HealthStatus.HEALTHY
