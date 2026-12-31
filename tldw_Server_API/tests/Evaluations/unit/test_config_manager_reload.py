"""Evaluation configuration reloads publish complete revisions to concurrent readers."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tldw_Server_API.app.core.Evaluations import config_manager as config

pytestmark = pytest.mark.unit


def _revision(limit: int, threshold: int) -> dict[str, Any]:
    return {
        "rate_limiting": {"tiers": {"free": {"evaluations_per_minute": limit}}},
        "circuit_breakers": {"providers": {"default": {"failure_threshold": threshold}}},
    }


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> config.EvaluationsConfigManager:
    path = tmp_path / "evaluations.yaml"
    path.write_text(yaml.safe_dump(_revision(7, 3)), encoding="utf-8")
    monkeypatch.delenv("EVALUATIONS_CONFIG_OVERRIDES", raising=False)
    monkeypatch.setattr(config, "get_config_section", lambda name: {})
    return config.EvaluationsConfigManager(config_path=str(path), environment="testing")


def _read(manager: config.EvaluationsConfigManager) -> tuple[Any, ...]:
    return (
        manager.get_rate_limit_tier_config("free"),
        manager.get_circuit_breaker_config("unlisted"),
        manager.get_all_rate_limit_tiers(),
        manager.get_all_circuit_breaker_configs(),
        manager.get_config_snapshot(),
        manager.get_status(),
    )


@pytest.mark.parametrize(
    "broken",
    [
        {"rate_limiting": []},
        {"rate_limiting": {"tiers": {"free": {"burst_size": float("nan")}}}},
        {"circuit_breakers": {"providers": {"default": {"timeout_seconds": float("inf")}}}},
        {"rate_limiting": {"tiers": {"broken": []}}},
        {"rate_limiting": {"tiers": {"free": {"total_tokens_per_day": "many"}}}},
        {"circuit_breakers": {"providers": {"default": []}}},
        {"circuit_breakers": {"providers": {"default": {"failure_threshold": []}}}},
        {"circuit_breakers": {"providers": {"default": {"expected_exceptions": "Error"}}}},
        {"environments": {"testing": []}},
    ],
)
def test_invalid_reload_is_retryable_without_publishing_partial_state(
    manager: config.EvaluationsConfigManager, broken: dict[str, Any]
) -> None:
    previous = _read(manager)
    manager.config_path.write_text(yaml.safe_dump({**_revision(55, 8), **broken}), encoding="utf-8")
    assert [manager.load_config(), manager.load_config(), manager.reload()] == [False, False, False]
    assert _read(manager) == previous

    manager.config_path.write_text(yaml.safe_dump(_revision(50, 9)), encoding="utf-8")
    assert manager.load_config()
    assert manager.get_config_snapshot()["config"] == _revision(50, 9)
    assert manager.get_rate_limit_tier_config("free").evaluations_per_minute == 50
    assert manager.get_circuit_breaker_config("unlisted").failure_threshold == 9
    status = manager.get_status()
    assert status["last_loaded"] > previous[-1]["last_loaded"]
    assert status["config_hash"] != previous[-1]["config_hash"]
    assert manager.load_config()
    assert manager.get_status() == status


def test_only_valid_override_layers_can_advance_a_revision(
    manager: config.EvaluationsConfigManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = _read(manager)
    monkeypatch.setenv("EVALUATIONS_CONFIG_OVERRIDES", "[invalid")
    assert not manager.reload()
    assert not manager.load_config()
    assert _read(manager) == previous

    monkeypatch.setattr(
        config, "get_config_section", lambda name: {"rate_limiting.tiers.free.evaluations_per_minute": "9"}
    )
    monkeypatch.setenv("EVALUATIONS_CONFIG_OVERRIDES", yaml.safe_dump(_revision(27, 6)))
    assert manager.load_config()
    assert manager.get_status()["config_hash"] != previous[-1]["config_hash"]
    assert manager.get_config("rate_limiting.tiers.free.evaluations_per_minute") == 27
    assert manager.get_rate_limit_tier_config("free").evaluations_per_minute == 27
    assert manager.get_circuit_breaker_config("unlisted").failure_threshold == 6
    assert manager.get_config_snapshot()["sources"]["rate_limiting"]["tiers"]["free"]["evaluations_per_minute"] == "env"


def test_readers_see_complete_previous_revision_until_the_last_view_is_ready(
    manager: config.EvaluationsConfigManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = _read(manager)
    manager.config_path.write_text(yaml.safe_dump(_revision(20, 6)), encoding="utf-8")
    building = threading.Event()
    release = threading.Event()
    parse = config.CircuitBreakerConfig.from_dict

    def slow_parse(provider: str, data: dict[str, Any]) -> config.CircuitBreakerConfig:
        if provider == "default":
            building.set()
            assert release.wait(timeout=5)
        return parse(provider, data)

    monkeypatch.setattr(config.CircuitBreakerConfig, "from_dict", staticmethod(slow_parse))
    with ThreadPoolExecutor(max_workers=2) as pool:
        writing = pool.submit(manager.load_config)
        try:
            assert building.wait(timeout=3)
            assert pool.submit(_read, manager).result(timeout=2) == previous
        finally:
            release.set()
        assert writing.result(timeout=3)

    assert manager.get_config_snapshot()["config"] == _revision(20, 6)
    assert manager.get_rate_limit_tier_config("free").evaluations_per_minute == 20
    assert manager.get_circuit_breaker_config("default").failure_threshold == 6


@pytest.mark.asyncio
async def test_watcher_retries_failed_revision_and_adopts_environment_when_fixed(
    manager: config.EvaluationsConfigManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate three watcher ticks without wall-clock sleeps."""
    previous = _read(manager)
    manager.config_path.write_text("rate_limiting: []", encoding="utf-8")
    outcomes: list[bool] = []
    load = manager.load_config

    def record_load() -> bool:
        outcomes.append(load())
        return outcomes[-1]

    ticks = 0

    async def tick(seconds: int) -> None:
        nonlocal ticks
        ticks += 1
        assert seconds == 5
        if ticks == 4:
            raise asyncio.CancelledError
        assert _read(manager) == previous
        if ticks == 3:
            corrected = {**_revision(10, 4), "environments": {"testing": _revision(16, 8)}}
            manager.config_path.write_text(yaml.safe_dump(corrected), encoding="utf-8")

    monkeypatch.setattr(config, "asyncio", SimpleNamespace(sleep=tick))
    monkeypatch.setattr(manager, "load_config", record_load)
    with pytest.raises(asyncio.CancelledError):
        await manager._start_hot_reload()

    assert outcomes == [False, False, True]
    assert manager.get_rate_limit_tier_config("free").evaluations_per_minute == 16
    assert manager.get_circuit_breaker_config("default").failure_threshold == 8
