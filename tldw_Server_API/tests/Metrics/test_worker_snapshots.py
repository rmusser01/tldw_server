"""Counters of several API workers are summed on every scrape (TASK-18720, ADR-375)."""

from __future__ import annotations

import asyncio
import os
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import metrics as metrics_endpoint
from tldw_Server_API.app.core.Metrics import worker_snapshots as ws

pytestmark = pytest.mark.unit


def _text(cost, *, gauge=1, provider="openai", buckets=(1, 2)) -> str:
    return (
        "# HELP llm_cost_dollars Cost\n# TYPE llm_cost_dollars counter\n"
        f'llm_cost_dollars{{provider="{provider}"}} {cost}\n'
        "# HELP queue_size Size\n# TYPE queue_size gauge\n"
        f"queue_size {gauge}\n"
        "# HELP wait_seconds Wait\n# TYPE wait_seconds histogram\n"
        f'wait_seconds_bucket{{le="1"}} {buckets[0]}\nwait_seconds_bucket{{le="+Inf"}} {buckets[1]}\n'
        f"wait_seconds_sum 0.5\nwait_seconds_count {buckets[1]}\n"
    )


def _values(text: str) -> dict[str, float]:
    lines = [line for line in text.split("\n") if line and not line.startswith("#")]
    values = {series: float(value) for series, value in (line.rsplit(" ", 1) for line in lines)}
    assert len(values) == len(lines), "a series appears twice"
    return values


@pytest.fixture
def scrape(monkeypatch, tmp_path):
    """Scrape as a named worker."""
    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))

    def _scrape(worker: str, text: str, kind: str = "app") -> str:
        monkeypatch.setattr(ws, "_worker_id", lambda: worker)
        return ws.export(kind, lambda: text)

    return _scrape


def test_one_worker_output_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.delenv(ws.WORKER_DIR_ENV, raising=False)
    assert ws.export("app", lambda: _text(3)) == _text(3)
    assert ws.shared_directory() is None


def test_counters_and_histograms_are_summed_and_gauges_stay_with_the_answering_worker(scrape):
    scrape("a", _text(1.5, gauge=7, buckets=(1, 2)))
    values = _values(scrape("b", _text(2, gauge=9, buckets=(3, 5))))
    assert values == {
        'llm_cost_dollars{provider="openai"}': 3.5,
        "queue_size": 9,
        'wait_seconds_bucket{le="1"}': 4,
        'wait_seconds_bucket{le="+Inf"}': 7,
        "wait_seconds_sum": 1,
        "wait_seconds_count": 7,
    }


def test_series_and_families_known_only_to_another_worker_are_kept(scrape):
    scrape("a", _text(1, provider="x y\u2028\rz") + "# HELP only_a A\n# TYPE only_a counter\nonly_a 4\n")
    text = scrape("b", _text(2))
    values = _values(text)
    assert values['llm_cost_dollars{provider="x y\u2028\rz"}'] == 1
    assert values['llm_cost_dollars{provider="openai"}'] == 2
    assert values["only_a"] == 4
    assert text.count("# TYPE llm_cost_dollars ") == 1


def test_total_never_falls_whichever_worker_answers(scrape):
    """One rounding step down is a counter reset to Prometheus, so the order of the workers must not matter."""
    costs = {"a": 0.66, "b": 5975052395453689.0, "c": 0.78, "d": 0.06}
    for worker, cost in costs.items():
        scrape(worker, _text(cost))
    series = 'llm_cost_dollars{provider="openai"}'
    totals = {_values(scrape(worker, _text(cost)))[series] for worker, cost in costs.items()}
    assert len(totals) == 1


def test_counts_of_a_dead_worker_stay(scrape):
    scrape("dead", _text(5))
    assert _values(scrape("new", _text(0)))['llm_cost_dollars{provider="openai"}'] == 5


def test_failed_write_never_shows_a_total_that_the_next_worker_cannot_repeat(scrape, monkeypatch):
    series = 'llm_cost_dollars{provider="openai"}'
    scrape("a", _text(1))
    scrape("b", _text(1))
    with monkeypatch.context() as patch:
        patch.setattr(ws.os, "replace", _refuse)
        during = _values(scrape("a", _text(100)))[series]
    assert during == 2
    assert _values(scrape("b", _text(1)))[series] >= during


def _refuse(*_args, **_kwargs):
    raise OSError("refused")


def test_scrape_fails_when_the_first_write_fails(scrape, monkeypatch):
    """Unpublished counts would be missing from the next scrape, which is a fall."""
    scrape("a", _text(1))
    monkeypatch.setattr(ws.os, "replace", _refuse)
    with pytest.raises(OSError, match="refused"):
        scrape("b", _text(100))


def test_scrape_fails_when_the_directory_cannot_be_listed(scrape, monkeypatch):
    scrape("a", _text(100))
    scrape("b", _text(1))
    with monkeypatch.context() as patch:
        # Path.glob() hides this error and finds nothing.
        patch.setattr(ws.os, "scandir", _refuse)
        patch.setattr(ws.os, "listdir", _refuse)
        with pytest.raises(OSError, match="refused"):
            scrape("b", _text(1))


@pytest.mark.parametrize("shared", [False, True])
def test_half_a_rendering_is_never_shared(monkeypatch, tmp_path, shared):
    import prometheus_client

    monkeypatch.delenv(ws.WORKER_DIR_ENV, raising=False)
    if shared:
        monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))

    def broken(_registry):
        raise ValueError("bad collector")

    monkeypatch.setattr(prometheus_client, "generate_latest", broken)
    if shared:
        with pytest.raises(ValueError, match="bad collector"):
            ws.render_own_metrics()
    else:
        assert "# TYPE" in ws.render_own_metrics() or ws.render_own_metrics() == "\n"


def test_app_and_mcp_metrics_are_kept_apart(scrape):
    scrape("a", _text(1), kind="mcp")
    assert _values(scrape("b", _text(2), kind="app"))['llm_cost_dollars{provider="openai"}'] == 2


def test_a_worker_that_is_never_scraped_is_published(monkeypatch, tmp_path):
    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(ws, "PUBLISH_SECONDS", 0.01)
    rounds = threading.Semaphore(0)

    def render() -> str:
        rounds.release()
        return _text(6)

    def broken() -> str:
        raise RuntimeError("one bad exporter must not stop the thread")

    stop = ws.start(str(tmp_path), {"bad": broken, "app": render})
    try:
        assert all(rounds.acquire(timeout=10) for _ in range(3))
    finally:
        stop()
    monkeypatch.setattr(ws, "_worker_id", lambda: "other")
    assert _values(ws.export("app", lambda: _text(1)))['llm_cost_dollars{provider="openai"}'] == 7


def test_api_text_route_sums_the_workers(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Metrics import get_metrics_registry

    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))
    registry = get_metrics_registry()
    registry.increment("llm_cost_dollars", 2, labels={"provider": "task18720", "model": "m"})
    own = next(
        line.rsplit(" ", 1) for line in registry.export_prometheus_format().split("\n") if 'provider="task18720"' in line
    )
    (tmp_path / "other.app.prom").write_text(f"# TYPE llm_cost_dollars counter\n{own[0]} 40\n", encoding="utf-8")
    app = FastAPI()
    app.include_router(metrics_endpoint.router, prefix="/api/v1")
    with TestClient(app, headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY}) as client:
        response = client.get("/api/v1/metrics/text")
    assert response.status_code == 200
    assert _values(response.text)[own[0]] == float(own[1]) + 40


def test_mcp_route_sums_the_workers(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint

    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))
    collector = mcp_unified_endpoint.get_metrics_collector()
    collector.record_rate_limit_hit("task18720")
    series = 'mcp_rate_limit_hits_total{key_type="task18720"}'
    own = _values(collector.get_prometheus_metrics().decode())[series]
    (tmp_path / "other.mcp.prom").write_text(
        f"# TYPE mcp_rate_limit_hits_total counter\n{series} 40\n", encoding="utf-8"
    )
    response = asyncio.run(mcp_unified_endpoint.get_prometheus_metrics(None, None))
    assert _values(response.body.decode())[series] == own + 40


def test_server_startup_publishes_both_kinds_and_shutdown_stops(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services import shutdown_telemetry_services, startup_pre_core

    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))
    startup_pre_core._start_worker_metrics_snapshots()
    try:
        assert app_services().stop_metrics_snapshots is not None
    finally:
        shutdown_telemetry_services._shutdown_telemetry_service()
    assert app_services().stop_metrics_snapshots is None
    assert not [thread for thread in threading.enumerate() if thread.name == "metrics-worker-snapshots"]
    assert sorted(path.name.split(".", 1)[1] for path in tmp_path.iterdir()) == ["app.prom", "mcp.prom"]


@pytest.mark.parametrize(("workers", "shared"), [("1", False), ("3", True)])
def test_launcher_gives_several_workers_one_private_directory(monkeypatch, workers, shared):
    from tldw_Server_API.scripts import run_server_guarded_mcp as launcher

    monkeypatch.delenv(ws.WORKER_DIR_ENV, raising=False)
    seen = {}

    def run(*_args, **_kwargs):
        seen["dir"] = os.environ.get(ws.WORKER_DIR_ENV)
        if seen["dir"]:
            seen["mode"] = os.stat(seen["dir"]).st_mode & 0o777

    monkeypatch.setattr(launcher.uvicorn, "run", run)
    launcher.main(["--workers", workers])
    assert bool(seen["dir"]) is shared
    assert ws.WORKER_DIR_ENV not in os.environ
    if shared:
        assert not os.path.exists(seen["dir"])
        assert os.name == "nt" or seen["mode"] == 0o700


def test_launcher_keeps_a_directory_the_operator_set(monkeypatch, tmp_path):
    from tldw_Server_API.scripts import run_server_guarded_mcp as launcher

    monkeypatch.setenv(ws.WORKER_DIR_ENV, str(tmp_path))
    seen = []
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *_a, **_k: seen.append(os.environ[ws.WORKER_DIR_ENV]))
    launcher.main(["--workers", "2"])
    assert seen == [str(tmp_path)] and tmp_path.exists()
