from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Sandbox.models import RuntimeType
from tldw_Server_API.app.core.Sandbox.runtime_capabilities import RuntimePreflightResult
from tldw_Server_API.app.core.Sandbox.runners.lima_runner import LimaRunner


def _client(monkeypatch) -> TestClient:
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("MINIMAL_TEST_APP", "1")
    existing_enable = os.environ.get("ROUTES_ENABLE", "")
    parts = [p.strip().lower() for p in existing_enable.split(",") if p.strip()]
    if "sandbox" not in parts:
        parts.append("sandbox")
    monkeypatch.setenv("ROUTES_ENABLE", ",".join(parts))

    from tldw_Server_API.app.api.v1.endpoints.sandbox import router as sandbox_router

    app = FastAPI()
    app.include_router(sandbox_router, prefix="/api/v1")
    return TestClient(app)


def _stub_lima_preflight(
    monkeypatch,
    *,
    available: bool,
    reasons: list[str] | None = None,
    allowlist_ready: bool = False,
    deny_all_ready: bool = True,
) -> None:
    def _fake_preflight(self, network_policy: str | None = None):
        return RuntimePreflightResult(
            runtime=RuntimeType.lima,
            available=available,
            reasons=list(reasons or []),
            host={"os": "linux", "variant": "native"},
            enforcement_ready={
                "deny_all": deny_all_ready,
                "allowlist": allowlist_ready,
            },
        )

    monkeypatch.setattr(LimaRunner, "preflight", _fake_preflight)


def test_lima_policy_unsupported_includes_reasons(monkeypatch) -> None:
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_AVAILABLE", "1")
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_ENFORCER_DENY_ALL_READY", "1")
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_ENFORCER_ALLOWLIST_READY", "0")
    _stub_lima_preflight(monkeypatch, available=True, allowlist_ready=False)

    payload = {
        "spec_version": "1.0",
        "runtime": "lima",
        "base_image": "ubuntu:24.04",
        "command": ["echo", "ok"],
        "network_policy": "allowlist",
    }
    with _client(monkeypatch) as client:
        resp = client.post("/api/v1/sandbox/runs", json=payload)
        assert resp.status_code == 422
        data = resp.json()
        assert data["error"]["code"] == "policy_unsupported"
        details = data["error"]["details"]
        assert details["runtime"] == "lima"
        assert details["requirement"] == "allowlist"
        assert "strict_allowlist_not_supported" in details["reasons"]


def test_lima_runtime_unavailable_includes_permission_denied_reason(monkeypatch) -> None:
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_AVAILABLE", "1")
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_ENFORCER_PERMISSION_DENIED", "1")
    _stub_lima_preflight(
        monkeypatch,
        available=False,
        reasons=["permission_denied_host_enforcement"],
        deny_all_ready=False,
    )

    payload = {
        "spec_version": "1.0",
        "runtime": "lima",
        "base_image": "ubuntu:24.04",
        "command": ["echo", "ok"],
        "network_policy": "deny_all",
    }
    with _client(monkeypatch) as client:
        resp = client.post("/api/v1/sandbox/runs", json=payload)
        assert resp.status_code == 503
        data = resp.json()
        assert data["error"]["code"] == "runtime_unavailable"
        details = data["error"]["details"]
        assert details["runtime"] == "lima"
        assert details["available"] is False
        assert details["suggested"] == []
        assert "permission_denied_host_enforcement" in details["reasons"]


def test_lima_unsupported_image_admission_rejects_runs_and_sessions(monkeypatch) -> None:
    monkeypatch.delenv("TLDW_SANDBOX_LIMA_FAKE_EXEC", raising=False)
    _stub_lima_preflight(monkeypatch, available=True)
    with _client(monkeypatch) as client:
        for endpoint, extras in (("runs", {"command": ["echo", "ok"]}), ("sessions", {})):
            response = client.post(
                f"/api/v1/sandbox/{endpoint}",
                json={"runtime": "lima", "base_image": "alpine:3", **extras},
            )
            assert response.status_code == 422
            error = response.json()["error"]
            assert error["code"] == "policy_unsupported"
            assert error["details"] == {
                "runtime": "lima",
                "requirement": "base_image",
                "reasons": ["unsupported_lima_image"],
            }


def test_lima_session_and_run_roundtrip_the_resolved_source(monkeypatch) -> None:
    """Exercise admission and persisted status independently of the host networking gate."""
    import platform

    from tldw_Server_API.app.core.Sandbox import policy

    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "0")
    monkeypatch.delenv("TLDW_SANDBOX_LIMA_FAKE_EXEC", raising=False)
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    _stub_lima_preflight(monkeypatch, available=True)
    monkeypatch.setattr(policy, "runtime_network_policy_effective_support", lambda runtime, ready: ready)
    expected = "https://cloud-images.ubuntu.com/releases/24.04/release/ubuntu-24.04-server-cloudimg-arm64.img"

    with _client(monkeypatch) as client:
        session = client.post("/api/v1/sandbox/sessions", json={"runtime": "lima", "base_image": "ubuntu:24.04"})
        assert session.status_code == 200
        assert session.json()["base_image"] == expected
        for image in ({"session_id": session.json()["id"]}, {"base_image": "ubuntu:24.04"}, {"base_image": expected}):
            run = client.post("/api/v1/sandbox/runs", json={"runtime": "lima", "command": ["echo", "ok"], **image})
            assert run.status_code == 200
            assert run.json()["base_image"] == expected
            stored = client.get(f"/api/v1/sandbox/runs/{run.json()['id']}")
            assert stored.status_code == 200
            assert stored.json()["base_image"] == expected
            assert stored.json().get("image_digest") is None
