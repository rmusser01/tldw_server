"""Mounted chat-loop contracts for execution, replay and atomic actions."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import chat_loop
from tldw_Server_API.app.core.Chat.chat_loop_store import InMemoryChatLoopStore

pytestmark = pytest.mark.integration
BASE = "/api/v1/chat/loop"
REQUEST = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.3}


@pytest.fixture(autouse=True)
def isolated_runs(monkeypatch):
    monkeypatch.setattr(chat_loop, "_store", InMemoryChatLoopStore())
    monkeypatch.setattr(chat_loop, "_run_owners", {})


@pytest.fixture
def loop_app():
    app = FastAPI()
    app.include_router(chat_loop.router, prefix="/api/v1")
    app.dependency_overrides[chat_loop.get_request_user] = lambda: SimpleNamespace(id=41)
    return app


def test_start_without_runner_is_unavailable(test_client, auth_headers):
    response = test_client.post(f"{BASE}/start", json=REQUEST, headers=auth_headers)
    assert response.status_code == 503
    assert response.json()["detail"] == "chat loop runner unavailable"
    assert not chat_loop._run_owners
    assert not chat_loop._store._events


def test_chat_loop_start_then_replay_events(test_client, auth_headers, monkeypatch):
    received = []

    async def complete(payload, user):
        received.append((payload.model_dump(), str(user.id)))
        return "Hello!"

    monkeypatch.setattr(test_client.app.state, "chat_loop_runner", complete, raising=False)
    start = test_client.post(f"{BASE}/start", json=REQUEST, headers=auth_headers)
    assert start.status_code == 200
    run_id = start.json()["run_id"]
    assert run_id
    path = f"{BASE}/{run_id}/events"
    replay = test_client.get(path, params={"after_seq": 0}, headers=auth_headers)
    assert replay.status_code == 200
    payload = replay.json()
    assert payload["run_id"] == run_id
    events = payload["events"]
    assert received == [(REQUEST, events[0]["data"]["user_id"])]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert [e["event"] for e in events] == [
        "run_started",
        "llm_chunk",
        "llm_complete",
        "assistant_message_committed",
        "run_complete",
    ]
    assert events[1]["data"]["text"] == "Hello!"
    assert events[-2]["data"]["content"] == "Hello!"
    tail = test_client.get(path, params={"after_seq": events[-2]["seq"]}, headers=auth_headers)
    assert tail.json()["events"] == [events[-1]]


def test_chat_loop_replay_unknown_run_returns_404(test_client, auth_headers):
    replay = test_client.get(f"{BASE}/run_missing/events", params={"after_seq": 0}, headers=auth_headers)
    assert replay.status_code == 404


@pytest.mark.parametrize("result", [None, "", RuntimeError("private failure")])
def test_runner_failure_yields_one_safe_terminal_event(loop_app, result):
    async def fail(payload, user):
        if isinstance(result, Exception):
            raise result
        return result

    loop_app.state.chat_loop_runner = fail
    with TestClient(loop_app) as client:
        run_id = client.post(f"{BASE}/start", json=REQUEST).json()["run_id"]
        replay = client.get(f"{BASE}/{run_id}/events")
        assert [e["event"] for e in replay.json()["events"]] == ["run_started", "run_error"]
        assert "private failure" not in replay.text
        assert client.post(f"{BASE}/{run_id}/cancel").status_code == 409


@pytest.fixture
def pending(loop_app):
    chat_loop._run_owners["pending"] = "41"
    chat_loop._store.append("pending", "run_started", {})
    chat_loop._store.append("pending", "approval_required", {"approval_id": "a"})
    with TestClient(loop_app) as client:
        yield client


def action(client, route, *, decision=None, approval_id="a"):
    body = None if route == "cancel" else {"approval_id": approval_id, "decision": decision or route}
    return client.post(f"{BASE}/pending/{route}", json=body)


def replay_actions(client):
    return client.get(f"{BASE}/pending/events", params={"after_seq": 2}).json()["events"]


@pytest.mark.parametrize("route", ["approve", "reject"])
def test_invalid_decisions_do_not_append(pending, route):
    mismatch = "reject" if route == "approve" else "approve"
    assert action(pending, route, decision=mismatch).status_code == 409
    assert action(pending, route, approval_id="missing").status_code == 409
    assert replay_actions(pending) == []


@pytest.mark.parametrize("route", ["approve", "reject", "cancel"])
def test_concurrent_identical_actions_append_once(pending, route):
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: action(pending, route), range(4)))
    assert [r.status_code for r in responses] == [200] * 4
    if route == "cancel":
        assert action(pending, "approve").status_code == 409
        assert [e["event"] for e in replay_actions(pending)] == ["run_cancelled"]
    else:
        opposite = "reject" if route == "approve" else "approve"
        assert action(pending, opposite).status_code == 409
        assert [e["data"] for e in replay_actions(pending)] == [{"approval_id": "a", "decision": route}]


def test_opposite_actions_have_one_winner(pending):
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda route: action(pending, route), ["approve", "reject"]))
    assert sorted(r.status_code for r in responses) == [200, 409]
    assert len(replay_actions(pending)) == 1


@pytest.mark.parametrize("terminal", ["run_complete", "run_error", "run_cancelled"])
def test_terminal_run_cannot_be_changed(pending, terminal):
    chat_loop._store.append("pending", terminal, {})
    assert action(pending, "reject").status_code == 409
    assert action(pending, "cancel").status_code == (200 if terminal == "run_cancelled" else 409)
    assert [e["event"] for e in replay_actions(pending)] == [terminal]


def test_other_owner_cannot_read_or_mutate_run(pending):
    chat_loop._run_owners["pending"] = "42"
    assert pending.get(f"{BASE}/pending/events").status_code == 404
    for route in ("approve", "reject", "cancel"):
        assert action(pending, route).status_code == 404
    assert not chat_loop._store.list_after("pending", 2)


@pytest.mark.asyncio
async def test_cancel_wins_against_late_completion(loop_app):
    started, release = asyncio.Event(), asyncio.Event()

    async def complete(payload, user):
        started.set()
        await release.wait()
        return "late result"

    loop_app.state.chat_loop_runner = complete
    async with AsyncClient(transport=ASGITransport(app=loop_app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(f"{BASE}/start", json=REQUEST))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            (run_id,) = chat_loop._run_owners
            assert (await client.post(f"{BASE}/{run_id}/cancel")).status_code == 200
        finally:
            release.set()
            await request
        replay = await client.get(f"{BASE}/{run_id}/events")
        assert [e["event"] for e in replay.json()["events"]] == ["run_started", "run_cancelled"]


def test_non_async_runner_is_unavailable(loop_app):
    loop_app.state.chat_loop_runner = lambda payload, user: "sync"
    with TestClient(loop_app) as client:
        assert client.post(f"{BASE}/start", json=REQUEST).status_code == 503
        assert not chat_loop._run_owners


@pytest.mark.asyncio
async def test_interrupted_runner_records_cancelled_and_propagates(loop_app):
    async def interrupt(payload, user):
        raise asyncio.CancelledError

    loop_app.state.chat_loop_runner = interrupt
    async with AsyncClient(transport=ASGITransport(app=loop_app), base_url="http://test") as client:
        with pytest.raises(asyncio.CancelledError):
            await client.post(f"{BASE}/start", json=REQUEST)
        (run_id,) = chat_loop._run_owners
        replay = await client.get(f"{BASE}/{run_id}/events")
        assert [e["event"] for e in replay.json()["events"]] == ["run_started", "run_cancelled"]
