import uuid
from dataclasses import replace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_circuit_breakers
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    CircuitBreakerConfig,
    CircuitBreakerRegistry,
    CircuitState,
)
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    registry as circuit_breaker_registry,
)


def test_admin_circuit_breakers_list_and_filters(client_user_only: TestClient):
    prefix = f"it-admin-cb-ui-{uuid.uuid4().hex[:10]}"
    chat_name = f"{prefix}-chat"
    rag_name = f"{prefix}-rag"

    try:
        circuit_breaker_registry.get_or_create(
            chat_name,
            config=CircuitBreakerConfig(
                category="chat",
                service="openai",
                operation="completion",
                emit_metrics=False,
            ),
        )
        rag_breaker = circuit_breaker_registry.get_or_create(
            rag_name,
            config=CircuitBreakerConfig(
                category="rag",
                service="retrieval",
                operation="search",
                emit_metrics=False,
            ),
        )
        rag_breaker.force_open()

        resp = client_user_only.get(
            "/api/v1/admin/circuit-breakers",
            params={"name_prefix": prefix},
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["total"] == 2
        assert [item["name"] for item in payload["items"]] == sorted([chat_name, rag_name])

        filtered = client_user_only.get(
            "/api/v1/admin/circuit-breakers",
            params={
                "name_prefix": prefix,
                "state": "CLOSED",
                "category": "chat",
                "service": "openai",
            },
        )
        assert filtered.status_code == 200, filtered.text
        filtered_payload = filtered.json()
        assert filtered_payload["total"] == 1
        assert filtered_payload["items"][0]["name"] == chat_name
    finally:
        circuit_breaker_registry.remove(chat_name)
        circuit_breaker_registry.remove(rag_name)


@pytest.mark.parametrize("count", [1, 100])
def test_admin_lists_breakers_from_one_bulk_snapshot(client_user_only, monkeypatch, tmp_path, count):
    path = str(tmp_path / "shared.db")
    registry = CircuitBreakerRegistry(persistence_enabled=True, db_path=path)
    remote = CircuitBreakerRegistry(persistence_enabled=True, db_path=path)
    for index in range(count):
        registry.get_or_create(f"local-{index:03}", config=CircuitBreakerConfig(category="infra", service="test"))
    # A second worker changes the registered breaker and adds a persisted-only entry.
    remote.get_or_create("local-000").force_half_open()
    remote.get_or_create("persisted").force_open()
    monkeypatch.setattr(admin_circuit_breakers, "circuit_breaker_registry", registry)
    with (
        patch.object(registry._db, "load_all", wraps=registry._db.load_all) as bulk,
        patch.object(registry._db, "load", wraps=registry._db.load) as single,
        patch.object(registry._db, "count_active_probe_leases", wraps=registry._db.count_active_probe_leases) as counts,
    ):
        resp = client_user_only.get("/api/v1/admin/circuit-breakers")
    assert resp.status_code == 200, resp.text
    rows = resp.json()["items"]
    assert [row["name"] for row in rows] == [*(f"local-{i:03}" for i in range(count)), "persisted"]
    assert (rows[0]["source"], rows[0]["state"], rows[0]["service"]) == ("mixed", "HALF_OPEN", "test")
    assert (rows[-1]["source"], rows[-1]["state"], rows[-1]["settings"]) == ("persistent", "OPEN", {})
    assert (bulk.call_count, single.call_count, counts.call_count) == (1, 0, 0)


def test_admin_snapshot_transitions_due_breaker_and_keeps_memory_only_source(client_user_only, monkeypatch, tmp_path):
    registry = CircuitBreakerRegistry(persistence_enabled=True, db_path=str(tmp_path / "due.db"))
    breaker = registry.get_or_create("due", config=CircuitBreakerConfig(recovery_timeout=10))
    breaker.force_open()
    previous, version = registry._db.load("due")
    version = registry._db.upsert("due", replace(previous, last_failure_time=1.0), expected_version=version)
    monkeypatch.setattr(admin_circuit_breakers, "circuit_breaker_registry", registry)
    resp = client_user_only.get("/api/v1/admin/circuit-breakers", params={"state": "HALF_OPEN"})
    assert resp.status_code == 200, resp.text
    assert [(row["name"], row["source"]) for row in resp.json()["items"]] == [("due", "mixed")]
    saved, current = registry._db.load("due")
    assert (saved.state, current) == (CircuitState.HALF_OPEN.value, version + 1)

    memory = CircuitBreakerRegistry(persistence_enabled=False)
    memory.get_or_create("ephemeral")
    monkeypatch.setattr(admin_circuit_breakers, "circuit_breaker_registry", memory)
    response = client_user_only.get("/api/v1/admin/circuit-breakers")
    assert response.status_code == 200, response.text
    assert [(row["name"], row["source"]) for row in response.json()["items"]] == [("ephemeral", "memory")]


@pytest.mark.parametrize("race", ["none", "recreated", "deleted", "reused_version"])
def test_listing_due_transition_respects_snapshot_membership(tmp_path, race):
    path = str(tmp_path / "removed.db")
    local = CircuitBreakerRegistry(persistence_enabled=True, db_path=path)
    remote = CircuitBreakerRegistry(persistence_enabled=True, db_path=path)
    breaker = local.get_or_create("due", config=CircuitBreakerConfig(emit_metrics=False))
    breaker.force_open()
    state, version = local._db.load("due")
    local._db.upsert("due", replace(state, last_failure_time=1.0), expected_version=version)
    assert breaker.last_failure_time == 1.0  # Local OPEN row is due even when removed remotely.
    if race in ("none", "recreated"):
        remote.remove("due")
    callbacks = []
    breaker.on_state_change.append(lambda _, old, new: callbacks.append((old, new)))
    statements = []
    connect = local._db._connect

    def traced_connect():
        connection = connect()
        connection.set_trace_callback(statements.append)
        return connection

    read_snapshot = local._db.load_all

    def snapshot_then_change():
        rows = read_snapshot()
        if race == "recreated":
            remote.get_or_create("due")
        elif race in ("deleted", "reused_version"):
            remote.remove("due")
            if race == "reused_version":
                replacement = remote.get_or_create("due")
                for _ in range(rows["due"][1] - 1):
                    replacement.reset()
        return rows

    with (
        patch.object(local._db, "load_all", side_effect=snapshot_then_change),
        patch.object(local._db, "_connect", side_effect=traced_connect),
    ):
        status = local.get_all_status(include_sources=True)["due"]
    saved = local._db.load("due")
    if race == "none":
        assert (status["state"], status["source"], saved[0].state) == ("HALF_OPEN", "mixed", CircuitState.HALF_OPEN)
    elif race == "recreated":
        assert (status["state"], status["source"], saved[0].state) == ("OPEN", "memory", CircuitState.CLOSED)
    elif race == "deleted":
        assert (status["state"], status["source"], saved) == ("OPEN", "mixed", None)
    else:
        assert (status["state"], status["source"], saved[0].state) == ("OPEN", "mixed", CircuitState.CLOSED)
    reads = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT ")]
    assert len(reads) == 1
    assert callbacks == ([(CircuitState.OPEN, CircuitState.HALF_OPEN)] if race == "none" else [])
    if race in ("recreated", "reused_version"):
        assert breaker.get_status()["state"] == "CLOSED"
        assert not callbacks


def test_listing_never_combines_recovery_counters_from_two_versions(tmp_path):
    registry = CircuitBreakerRegistry(persistence_enabled=True, db_path=str(tmp_path / "epochs.db"))
    breaker = registry.get_or_create(
        "provider", config=CircuitBreakerConfig(success_threshold=2, half_open_max_calls=2, emit_metrics=False)
    )
    breaker.force_half_open()
    store = registry._db
    for owner in ("a", "b"):
        assert store.acquire_probe_lease("provider", max_calls=2, ttl_seconds=60, owner_id=owner)
    read_snapshot = store.load_all

    def snapshot_then_restart():
        before = read_snapshot()
        breaker.reset()
        breaker.force_half_open()
        breaker.record_success()
        return before

    with patch.object(store, "load_all", side_effect=snapshot_then_restart):
        status = registry.get_all_status(include_sources=True)["provider"]
    assert (status["success_count"], status["half_open_calls"]) == (0, 2)
    assert (breaker.success_count, breaker.half_open_calls) == (1, 0)
