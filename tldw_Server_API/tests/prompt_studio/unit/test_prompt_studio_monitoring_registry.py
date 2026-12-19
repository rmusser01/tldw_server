"""Unit tests for PromptStudioMetrics dynamic registry re-registration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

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


def test_prompt_studio_metrics_registers_once_in_init_and_retries_after_failure() -> None:
    class _FlakyRegistry:
        def __init__(self) -> None:
            self.metrics: dict[str, object] = {}
            self.calls = 0
            self.fail_first = True

        def register_metric(self, definition) -> None:
            self.calls += 1
            if self.fail_first:
                self.fail_first = False
                raise RuntimeError("transient registration error")
            self.metrics[definition.name] = definition

    flaky = _FlakyRegistry()
    try:
        PromptStudioMetrics(registry=flaky)  # type: ignore[arg-type]
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected transient registration error on first init")

    stable = MetricsRegistry()
    register_calls = 0
    orig_register = stable.register_metric

    def counting_register(definition):
        nonlocal register_calls
        register_calls += 1
        return orig_register(definition)

    stable.register_metric = counting_register  # type: ignore[method-assign]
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
