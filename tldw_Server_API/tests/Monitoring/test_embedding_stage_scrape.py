"""Exercise embedding control gauges through the actual Prometheus scrape."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import prometheus_client
import pytest

from tldw_Server_API.app.api.v1.endpoints import metrics
from tldw_Server_API.app.api.v1.utils import embeddings_requests as embeddings
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

FLAGS = [(s, f) for s in ("chunking", "embedding", "storage", "content") for f in ("paused", "drain")]
KEYS = [f"embeddings:stage:{stage}:{flag}" for stage, flag in FLAGS]


@pytest.fixture
def scrape(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Use isolated metrics and a controlled monotonic clock for the refresh policy."""
    registry = prometheus_client.CollectorRegistry()
    gauge = prometheus_client.Gauge("embedding_stage_flag", "Flags", ["stage", "flag"], registry=registry)
    monkeypatch.setattr(prometheus_client, "REGISTRY", registry)
    monkeypatch.setattr(embeddings, "embedding_stage_flag", gauge)
    client = SimpleNamespace(mget=AsyncMock(), get=AsyncMock(return_value="0"), close=AsyncMock())
    factory = AsyncMock(return_value=client)
    monkeypatch.setattr(embeddings, "_get_redis_client", factory)
    state = SimpleNamespace(now=100.0, client=client, factory=factory, gauge=gauge)
    monkeypatch.setattr(metrics, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(metrics, "_next_stage_flag_refresh", 0.0)
    monkeypatch.setattr(metrics, "_STAGE_FLAG_REFRESH_TIMEOUT_SECONDS", 0.05)
    return state


async def _snapshot() -> list[float]:
    response = await metrics.build_prometheus_metrics_response()
    assert response.status_code == 200
    values = {}
    for line in response.body.decode().splitlines():
        if line.startswith("embedding_stage_flag{"):
            labels, value = line.split("} ")
            values[labels] = float(value)
    return [values[f'embedding_stage_flag{{flag="{flag}",stage="{stage}"'] for stage, flag in FLAGS]


async def test_one_batch_and_throttled_success(scrape: SimpleNamespace) -> None:
    scrape.client.mget.return_value = ["true", None, "no", b"YES", "1", "false", None, "True"]
    expected = [1, 0, 0, 1, 1, 0, 0, 1]
    assert await _snapshot() == expected
    scrape.now += 4.9
    assert await _snapshot() == expected
    scrape.client.mget.assert_awaited_once_with(KEYS)
    scrape.client.get.assert_not_called()
    scrape.client.close.assert_awaited_once()


@pytest.mark.parametrize("failure", ["short", "error", "timeout"])
async def test_failed_batch_keeps_snapshot_and_retries(scrape: SimpleNamespace, failure: str) -> None:
    for stage, flag in FLAGS:
        scrape.gauge.labels(stage=stage, flag=flag).set(1)

    async def batch(keys: list[str]) -> list[str]:
        if failure == "short":
            return ["0"] * 7
        if failure == "error":
            raise ConnectionError("unavailable")
        await asyncio.Event().wait()
        raise AssertionError("timeout expected")

    scrape.client.mget.side_effect = batch
    assert await asyncio.wait_for(_snapshot(), timeout=0.5) == [1] * 8
    scrape.client.close.assert_awaited_once()
    scrape.client.mget.side_effect = None
    scrape.client.mget.return_value = [None] * 8
    assert await _snapshot() == [1] * 8
    scrape.factory.assert_awaited_once()
    scrape.now += 1.1
    assert await _snapshot() == [0] * 8
    assert scrape.client.mget.await_count == 2


async def test_in_memory_batch_preserves_missing_values_and_order(scrape: SimpleNamespace) -> None:
    client = InMemoryAsyncRedis()
    scrape.factory.return_value = client
    await client.set(KEYS[3], "yes")
    await client.set(KEYS[6], "1")
    assert await client.mget([KEYS[6], KEYS[2], KEYS[6]]) == ["1", None, "1"]
    assert await _snapshot() == [0, 0, 0, 1, 0, 0, 1, 0]
