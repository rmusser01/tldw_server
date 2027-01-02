"""Unit tests for PromptStudioMetrics dynamic registry re-registration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import cast

import pytest

from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import monitoring
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.monitoring import (
    PromptStudioMetrics,
)


def test_prompt_studio_metrics_reregisters_on_global_registry_replacement(monkeypatch) -> None:
    first = MetricsRegistry()
    second = MetricsRegistry()
    current = {"registry": first}
    monkeypatch.setattr(monitoring, "get_metrics_registry", lambda: current["registry"])

    metrics = PromptStudioMetrics()
    assert metrics.metrics_manager is first
    assert "prompt_studio_executions_total" in first.metrics

    current["registry"] = second
    assert metrics.metrics_manager is second
    assert "prompt_studio_executions_total" in second.metrics


def test_prompt_studio_metrics_registers_once_in_init_and_retries_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FlakyRegistry:
        def __init__(self) -> None:
            self.metrics: dict[str, object] = {}
            self.calls = 0
            self.fail_first = True

        def register_metric(self, definition, persistent: bool = True) -> bool:
            self.calls += 1
            if self.fail_first:
                self.fail_first = False
                raise RuntimeError("transient registration error")
            self.metrics[definition.name] = definition
            return True

    flaky = _FlakyRegistry()
    try:
        PromptStudioMetrics(registry=cast(MetricsRegistry, flaky))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected transient registration error on first init")

    stable = MetricsRegistry()
    register_calls = 0
    orig_register = stable.register_metric

    def counting_register(definition, persistent: bool = True) -> bool:
        nonlocal register_calls
        register_calls += 1
        return orig_register(definition, persistent=persistent)

    monkeypatch.setattr(stable, "register_metric", counting_register)
    metrics = PromptStudioMetrics(registry=stable)
    first_count = register_calls
    assert first_count > 0
    # Accessing metrics_manager again must not re-register.
    assert metrics.metrics_manager is stable
    assert register_calls == first_count

    # Concurrent access after clearing metrics in-place re-registers safely.
    stable.metrics.clear()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: metrics.metrics_manager, range(4)))
    assert all(reg is stable for reg in results)
    assert "prompt_studio_executions_total" in stable.metrics
    assert "prompt_studio_mcts_errors_total" in stable.metrics


def test_prompt_studio_metrics_in_place_partial_failure_retries_and_blocks_readers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    registry = MetricsRegistry()
    metrics = PromptStudioMetrics(registry=registry)
    registry.metrics.clear()

    orig_register = registry.register_metric
    entered_second = threading.Event()
    release_second = threading.Event()
    calls = 0
    fail_on_second = True

    def gated_register(definition, persistent: bool = True) -> bool:
        nonlocal calls, fail_on_second
        calls += 1
        if calls == 2 and fail_on_second:
            entered_second.set()
            release_second.wait(timeout=2.0)
            fail_on_second = False
            raise RuntimeError("mid-reregistration error")
        return orig_register(definition, persistent=persistent)

    monkeypatch.setattr(registry, "register_metric", gated_register)

    reader_saw_all: list[bool] = []
    errors: list[BaseException] = []

    def first_caller() -> None:
        try:
            _ = metrics.metrics_manager
        except RuntimeError as exc:
            errors.append(exc)

    def second_caller() -> None:
        assert entered_second.wait(timeout=2.0)
        reg = metrics.metrics_manager
        reader_saw_all.append("prompt_studio_mcts_errors_total" in reg.metrics)

    t1 = threading.Thread(target=first_caller)
    t2 = threading.Thread(target=second_caller)
    t1.start()
    t2.start()
    assert entered_second.wait(timeout=2.0)
    release_second.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(errors) == 1
    assert reader_saw_all == [True]
    assert "prompt_studio_mcts_errors_total" in registry.metrics
