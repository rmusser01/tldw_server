from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.LLM_Calls.routing.decision_store import (
    InMemoryRoutingDecisionStore,
    StoredRoutingDecision,
    maybe_reuse_sticky_decision,
)


@pytest.mark.unit
def test_sticky_decision_is_bypassed_when_tools_become_required():
    store = InMemoryRoutingDecisionStore()
    store.save(
        scope="conv-1",
        fingerprint="chat|no-tools",
        provider="openai",
        model="gpt-4.1-mini",
    )

    reused = maybe_reuse_sticky_decision(
        store=store,
        scope="conv-1",
        fingerprint="chat|tools-required",
    )

    assert reused is None


@pytest.mark.unit
def test_sticky_decision_is_reused_when_fingerprint_matches():
    store = InMemoryRoutingDecisionStore()
    store.save(
        scope="conv-1",
        fingerprint="chat|tools-unchanged",
        provider="openai",
        model="gpt-4.1-mini",
    )

    reused = maybe_reuse_sticky_decision(
        store=store,
        scope="conv-1",
        fingerprint="chat|tools-unchanged",
    )

    assert reused is not None
    assert reused.provider == "openai"
    assert reused.model == "gpt-4.1-mini"


@pytest.mark.unit
def test_stored_routing_decision_metadata_is_immutable():
    stored = StoredRoutingDecision(
        scope="conv-1",
        fingerprint="fp-1",
        provider="openai",
        model="gpt-4.1-mini",
        metadata={"decision_source": "rules_router"},
    )

    with pytest.raises(TypeError):
        stored.metadata["decision_source"] = "llm_router"


@pytest.mark.unit
def test_sticky_store_evicts_oldest_scope_when_capacity_is_exceeded():
    store = InMemoryRoutingDecisionStore(max_entries=2)
    store.save(scope="conv-1", fingerprint="fp-1", provider="openai", model="gpt-4.1-mini")
    store.save(scope="conv-2", fingerprint="fp-2", provider="openai", model="gpt-4.1")

    store.save(scope="conv-3", fingerprint="fp-3", provider="anthropic", model="claude-sonnet-4.5")

    assert store.load("conv-1") is None
    assert store.load("conv-2") is not None
    assert store.load("conv-3") is not None


@pytest.mark.unit
def test_sticky_store_drops_expired_decisions_on_load():
    store = InMemoryRoutingDecisionStore(ttl_seconds=60)
    expired = StoredRoutingDecision(
        scope="conv-expired",
        fingerprint="fp-expired",
        provider="openai",
        model="gpt-4.1-mini",
        updated_at=datetime.now(timezone.utc) - timedelta(minutes=5),
    )
    store._decisions["conv-expired"] = expired

    assert store.load("conv-expired") is None


@pytest.mark.unit
def test_full_store_checks_only_requested_timestamp_and_one_save_candidate():
    class CountingStore(InMemoryRoutingDecisionStore):
        checks = 0

        def _is_expired(self, decision, *, now=None):
            self.checks += 1
            return super()._is_expired(decision, now=now)

    store = CountingStore()
    for index in range(1024):
        store.save(scope=str(index), fingerprint="fp", provider="p", model="m")
    store.checks = 0
    assert store.load("0") is not None
    assert store.checks == 1
    assert store.load("absent") is None
    store.save(scope="new", fingerprint="fp", provider="p", model="m")
    assert store.checks <= 2
    assert store.load("0") is not None
    assert store.load("1") is None
    assert len(store._decisions) == 1024


@pytest.mark.unit
def test_expired_recently_read_scope_is_evicted_before_live_lru(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls.routing import decision_store

    now = datetime.now(timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(decision_store, "datetime", Clock)
    store = InMemoryRoutingDecisionStore(max_entries=2, ttl_seconds=60)

    def save(scope):
        store.save(scope=scope, fingerprint="fp", provider="p", model="m")

    save("expires")
    now += timedelta(seconds=40)
    save("live")
    assert store.load("expires") is not None
    now += timedelta(seconds=25)
    save("new")
    assert store.load("expires") is None
    assert store.load("live") is not None
    save("live")
    store.delete("new")
    save("other")
    save("last")
    assert store.load("live") is None
    assert len(store._decisions) == 2


@pytest.mark.unit
def test_sync_router_validates_stored_pair_before_skipping_runner():
    from tldw_Server_API.app.core.LLM_Calls.routing import RouterRequest, RoutingPolicy, route_model

    store = InMemoryRoutingDecisionStore()
    calls = []

    def choose(prompt):
        calls.append(prompt)
        return prompt["candidates"][-1]

    def select(models):
        return route_model(
            request=RouterRequest(model="auto", surface="chat", scope="thread"),
            policy=RoutingPolicy(
                request_model="auto",
                server_default_provider="p",
                boundary_mode="server_default_provider",
                mode="sticky_session",
            ),
            candidates=({"provider": "p", "model": name} for name in models),
            router_runner=choose,
            sticky_store=store,
        )

    assert select(["a", "b"]).model == "b"
    assert select(["b", "c"]).decision_source == "sticky_reuse"
    assert select(["a", "c"]).model == "c"
    assert len(calls) == 2
