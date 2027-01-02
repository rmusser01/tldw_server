from __future__ import annotations


def test_local_backend_gate_allows_one_generation_at_a_time() -> None:
    from tldw_Server_API.app.core.VN_Assets.concurrency import BackendGenerationGate

    gate = BackendGenerationGate(default_local_limit=1)

    first = gate.try_acquire("stable_diffusion_cpp", model="local-model")
    second = gate.try_acquire("stable_diffusion_cpp", model="local-model")

    assert first.acquired is True
    assert second.acquired is False

    first.release()
    third = gate.try_acquire("stable_diffusion_cpp", model="local-model")

    assert third.acquired is True


def test_backend_gate_shares_capacity_between_models_only_within_one_worker(monkeypatch):
    """Independent worker gates can each admit a request for the same device."""
    from tldw_Server_API.app.core.VN_Assets.concurrency import BackendGenerationGate

    monkeypatch.setenv("VN_ASSETS_BACKEND_CONCURRENCY_STABLE_DIFFUSION_CPP", "1")
    first = BackendGenerationGate()
    second = BackendGenerationGate()
    with first.try_acquire("stable-diffusion-cpp", model="a") as lease:
        assert lease.acquired
        assert not first.try_acquire("stable_diffusion_cpp", model="b").acquired
        with second.try_acquire("stable_diffusion_cpp", model="b") as other:
            assert other.acquired
    with first.try_acquire("stable_diffusion_cpp", model="b") as next_lease:
        assert next_lease.acquired
