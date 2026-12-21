from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Sandbox.runners.resource_limits import collect_runner_artifacts
from tldw_Server_API.app.main import app


def _force_docker_preflight_available(monkeypatch) -> None:
    from tldw_Server_API.app.core.Sandbox.models import RuntimeType
    from tldw_Server_API.app.core.Sandbox.runtime_capabilities import RuntimePreflightResult
    from tldw_Server_API.app.core.Sandbox.service import SandboxService

    def _preflights(
        self: SandboxService,
        *,
        network_policy: str | None,
    ) -> dict[RuntimeType, RuntimePreflightResult]:
        del self, network_policy
        return {
            RuntimeType.docker: RuntimePreflightResult(
                runtime=RuntimeType.docker,
                available=True,
                reasons=[],
                execution_mode="mocked",
                enforcement_ready={"deny_all": True, "allowlist": False},
            )
        }

    monkeypatch.setattr(SandboxService, "_collect_runtime_preflights", _preflights)


def _client(monkeypatch) -> TestClient:


    monkeypatch.setenv("TEST_MODE", "1")
    # Allow scaffold execution path and fake docker
    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "true")
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", "1")
    _force_docker_preflight_available(monkeypatch)
    return TestClient(app)


def test_artifacts_list_and_download_roundtrip(monkeypatch) -> None:


    with _client(monkeypatch) as client:
        # Start a run (fake exec)
        body: Dict[str, Any] = {
            "spec_version": "1.0",
            "runtime": "docker",
            "base_image": "python:3.11-slim",
            "command": ["python", "-c", "print('ok')"],
            "timeout_sec": 5,
            "capture_patterns": ["results.txt", "data.bin"],
        }
        r = client.post("/api/v1/sandbox/runs", json=body)
        assert r.status_code == 200
        run = r.json()
        run_id = run["id"]

        # Inject artifacts via service orchestrator
        from tldw_Server_API.app.core.Sandbox import default_service

        payload = {
            "results.txt": b"hello world",
            "data.bin": bytes([0, 1, 2, 3, 4]),
        }
        default_service.sandbox_service._orch.store_artifacts(run_id, payload)  # type: ignore[attr-defined]  # The test uses the concrete sandbox orchestrator behind the service interface.

        # List artifacts
        lr = client.get(f"/api/v1/sandbox/runs/{run_id}/artifacts")
        assert lr.status_code == 200
        items = lr.json().get("items")
        assert isinstance(items, list)
        names = {i.get("path") for i in items}
        assert "results.txt" in names and "data.bin" in names

        # Download and check content
        dr = client.get(f"/api/v1/sandbox/runs/{run_id}/artifacts/results.txt")
        assert dr.status_code == 200
        assert dr.content == b"hello world"


def test_listed_artifact_with_consecutive_periods_supports_ranges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Follow the published URL for an actual captured file, including a partial download."""
    from tldw_Server_API.app.core.Sandbox import default_service

    payload = b"id,value\n1,42\n"
    name = "report..csv"
    (tmp_path / name).write_bytes(payload)
    patterns = ["*.csv"]
    captured = collect_runner_artifacts(str(tmp_path), patterns)
    assert captured.artifacts == {name: payload}

    with _client(monkeypatch) as client:
        run = client.post(
            "/api/v1/sandbox/runs",
            json={
                "spec_version": "1.0",
                "runtime": "docker",
                "base_image": "python:3.11-slim",
                "command": ["echo", "ok"],
                "capture_patterns": patterns,
            },
        )
        assert run.status_code == 200
        run_id = run.json()["id"]
        default_service.sandbox_service._orch.store_artifacts(run_id, captured.artifacts)

        listed = client.get(f"/api/v1/sandbox/runs/{run_id}/artifacts")
        assert listed.status_code == 200
        item = next(item for item in listed.json()["items"] if item["path"] == name)
        assert item["size"] == len(payload)

        full = client.get(item["download_url"])
        assert full.status_code == 200
        assert full.content == payload

        partial = client.get(item["download_url"], headers={"Range": "bytes=3-7"})
        assert partial.status_code == 206
        assert partial.headers["Content-Range"] == f"bytes 3-7/{len(payload)}"
        assert partial.content == b"value"
