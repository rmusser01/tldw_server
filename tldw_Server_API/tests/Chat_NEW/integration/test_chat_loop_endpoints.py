"""Integration tests for chat-loop endpoint basics."""

from __future__ import annotations

import pytest


@pytest.mark.integration
def test_chat_loop_start_then_replay_events(test_client, auth_headers) -> None:
    start = test_client.post(
        "/api/v1/chat/loop/start",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers=auth_headers,
    )
    assert start.status_code == 200
    run_id = start.json()["run_id"]
    assert run_id

    replay = test_client.get(
        f"/api/v1/chat/loop/{run_id}/events",
        params={"after_seq": 0},
        headers=auth_headers,
    )
    assert replay.status_code == 200
    payload = replay.json()
    assert payload["run_id"] == run_id
    assert len(payload["events"]) >= 1
    assert payload["events"][0]["event"] == "run_started"
    assert payload["events"][0]["seq"] == 1


@pytest.mark.integration
def test_chat_loop_replay_unknown_run_returns_404(test_client, auth_headers) -> None:
    replay = test_client.get(
        "/api/v1/chat/loop/run_missing/events",
        params={"after_seq": 0},
        headers=auth_headers,
    )
    assert replay.status_code == 404


@pytest.mark.integration
def test_independent_workers_can_append_and_replay_after_restart(tmp_path, monkeypatch) -> None:
    from runpy import run_path
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import chat_loop

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))

    def worker(user_id: int) -> TestClient:
        # Each worker imports a fresh router with independent module globals.
        module = run_path(chat_loop.__file__)
        app = FastAPI()
        app.include_router(module["router"])
        app.dependency_overrides[module["get_request_user"]] = lambda: SimpleNamespace(id=user_id)
        return TestClient(app)

    with worker(13) as first, worker(13) as second, worker(99) as other:
        start = first.post("/chat/loop/start", json={"messages": [{"role": "user", "content": "hi"}]})
        assert start.status_code == 200
        path = f"/chat/loop/{start.json()['run_id']}"
        assert other.get(f"{path}/events").status_code == 404
        assert other.post(f"{path}/cancel").status_code == 404
        approval = {"approval_id": "req", "decision": "approve"}
        rejection = {"approval_id": "req-2", "decision": "reject"}
        assert other.post(f"{path}/approve", json=approval).status_code == 404
        assert other.post(f"{path}/reject", json=rejection).status_code == 404
        assert second.post(f"{path}/approve", json=approval).status_code == 200
        assert second.post(f"{path}/reject", json=rejection).status_code == 200
        assert first.post(f"{path}/cancel").status_code == 200

    with worker(13) as restarted:
        replay = restarted.get(f"{path}/events?after_seq=1")
        assert replay.status_code == 200
        assert [(item["seq"], item["event"]) for item in replay.json()["events"]] == [
            (2, "approval_resolved"),
            (3, "approval_resolved"),
            (4, "run_cancelled"),
        ]
        assert restarted.get(f"{path}/events?after_seq={2**64}").json()["events"] == []
