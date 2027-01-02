"""Mounted ACP dispatch accounting against both persistent stores."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol, agent_orchestration
from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.Agent_Orchestration import db_factory
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.services import admin_acp_sessions_service as sessions

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_COMPLETE = '<acp-task-completion>{"status":"completed","summary":"Draft ready"}</acp-task-completion>'
_REJECT = '<acp-review-decision>{"approved":false,"feedback":"Revise draft"}</acp-review-decision>'
_APPROVE = '<acp-review-decision>{"approved":true,"feedback":"Looks good"}</acp-review-decision>'


class _Runner:
    """Supply independent session IDs and one scripted transport outcome per turn."""

    is_running = True

    def __init__(self):
        self.replies = []
        self.created = 0

    async def create_session(self, cwd, **kwargs):
        self.created += 1
        return f"turn-{self.created}"

    async def verify_session_access(self, session_id, user_id):
        return session_id == "standalone" and user_id == 1

    async def close_session(self, session_id):
        pass

    async def prompt(self, session_id, prompt, *, on_native_text):
        reply = self.replies.pop(0)
        if reply is None:
            raise RuntimeError("Transport disconnected")
        return reply


def _turn(content, tokens):
    return {"stopReason": "end_turn", "content": content, "usage": {"input_tokens": tokens, "output_tokens": 2}}


@pytest.fixture
async def dispatch(tmp_path, monkeypatch):
    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    session_db = ACPSessionsDB(str(tmp_path / "sessions.db"))
    store = sessions.ACPSessionStore(db=session_db)
    runner = _Runner()
    monkeypatch.setattr(sessions, "_store", store)
    monkeypatch.setattr(runner_client, "_runner_client", runner)
    monkeypatch.setattr(runner_client, "_sandbox_client", runner)
    monkeypatch.setattr(db_factory, "get_orchestration_db", lambda _uid: db)
    app = FastAPI()
    app.include_router(agent_orchestration.router)
    app.include_router(agent_client_protocol.router)
    app.dependency_overrides[agent_orchestration.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[agent_orchestration.get_chacha_db_for_user] = lambda: None
    task = db.create_task(
        db.create_project("Project").id,
        "Write",
        agent_type="producer",
        reviewer_agent_type="reviewer",
        max_review_attempts=2,
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield http, f"/agent-orchestration/tasks/{task.id}", store, runner
    finally:
        db.close()
        session_db.close()


async def test_retry_keeps_each_producer_and_reviewer_exchange_once(dispatch):
    http, url, store, runner = dispatch
    replies = [(_COMPLETE, 3), (_REJECT, 4), (_COMPLETE, 5), (_APPROVE, 6)]
    runner.replies.extend(_turn(*reply) for reply in replies)
    for expected in ("inprogress", "complete"):
        response = await http.post(url + "/run", json={})
        assert response.json()["status"] == expected  # nosec B101

    runs = (await http.get(url)).json()["runs"]
    assert len({run["id"] for run in runs}) == len(runs) == 4  # nosec B101
    by_session = {run["session_id"]: run for run in runs}
    for index, (content, tokens) in enumerate(replies, 1):
        run = by_session[f"turn-{index}"]
        record = await store.get_session(run["session_id"])
        expected_role = "producer" if index % 2 else "reviewer"
        assert record.agent_type == run["agent_type"] == expected_role  # nosec B101
        assert [msg["role"] for msg in record.messages] == ["user", "assistant"]  # nosec B101
        assert run["history"]["prompt"]["preview"] == record.messages[0]["content"].strip()  # nosec B101
        assert run["history"]["result"]["preview"] == record.messages[1]["content"] == content  # nosec B101
        assert run["token_usage"] == {"input_tokens": tokens, "output_tokens": 2}  # nosec B101
        assert (
            record.usage.to_dict()
            == run["session"]["usage"]
            == {  # nosec B101
                "prompt_tokens": tokens,
                "completion_tokens": 2,
                "total_tokens": tokens + 2,
            }
        )

    redacted = (await http.get(url, params={"run_summary_mode": "redacted"})).json()
    for run in redacted["runs"]:
        assert run["history"]["prompt"]["preview"] == run["history"]["result"]["preview"] == "[redacted]"  # nosec B101


@pytest.mark.parametrize("reviewer", [False, True])
@pytest.mark.parametrize("paid", [False, True])
async def test_failed_run_accounts_only_for_settled_turns(dispatch, reviewer, paid):
    http, url, store, runner = dispatch
    if reviewer:
        runner.replies.append(_turn(_COMPLETE, 3))
    tag = "acp-review-decision" if reviewer else "acp-task-completion"
    malformed = f"<{tag}>broken</{tag}>"
    runner.replies.append(_turn(malformed, 7) if paid else None)

    response = await http.post(url + "/run", json={})
    assert response.status_code == (200 if reviewer else 502)  # nosec B101
    runs = (await http.get(url)).json()["runs"]
    (failed,) = [run for run in runs if run["status"] == "failed"]
    record = await store.get_session(failed["session_id"])
    assert record.usage.total_tokens == (9 if paid else 0)  # nosec B101
    assert [m["content"] for m in record.messages if m["role"] == "assistant"] == ([malformed] if paid else [])  # nosec B101
    assert failed["token_usage"] == ({"input_tokens": 7, "output_tokens": 2} if paid else {})  # nosec B101


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ("bad data", {}),
        ({"input_tokens": 7, "detail": "private reply"}, {"input_tokens": 7}),
        ({"copied text": 3, "totalTokens": 9, "outputTokens": 2}, {"totalTokens": 9, "outputTokens": 2}),
        ({"inputTokens": True, "completion_tokens": -1, "prompt_tokens": 0}, {"prompt_tokens": 0}),
    ],
)
async def test_failed_turn_does_not_expose_free_text_as_usage(dispatch, usage, expected):
    http, url, _, runner = dispatch
    runner.replies.append({"content": "Missing marker", "usage": usage})
    response = await http.post(url + "/run", json={})
    assert response.status_code == 502  # nosec B101
    detail = await http.get(url, params={"run_summary_mode": "redacted"})
    assert detail.json()["runs"][0]["token_usage"] == expected  # nosec B101


async def test_standalone_prompt_records_one_exchange(dispatch):
    http, _, store, runner = dispatch
    await store.register_session("standalone", user_id=1)
    runner.replies.append(_turn("Hello", 8))
    response = await http.post(
        "/acp/sessions/prompt",
        json={"session_id": "standalone", "prompt": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200  # nosec B101
    record = await store.get_session("standalone")
    assert [m["content"] for m in record.messages] == ["Hi", "Hello"]  # nosec B101
    assert record.usage.total_tokens == response.json()["usage"]["total_tokens"] == 10  # nosec B101
