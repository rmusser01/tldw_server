"""Persistence and resource-use contracts for ACP session reads."""

from contextlib import closing
from datetime import datetime, timezone
from weakref import WeakValueDictionary

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import execution_health as health
from tldw_Server_API.app.core.DB_Management import ACP_Sessions_DB as storage
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.integration


@pytest.fixture
def store(tmp_path):
    with closing(storage.ACPSessionsDB(str(tmp_path / "sessions.db"))) as db:
        db.register_session("s1", 1)
        yield ACPSessionStore(db)


@pytest.fixture
def api(store, client_user_only):
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoint

    async def _get_store():
        return store

    overrides = client_user_only.app.dependency_overrides
    previous = overrides.get(endpoint._persisted_session_store)
    overrides[endpoint._persisted_session_store] = _get_store
    try:
        yield client_user_only
    finally:
        if previous is None:
            overrides.pop(endpoint._persisted_session_store, None)
        else:
            overrides[endpoint._persisted_session_store] = previous


def test_artifacts_from_prompt_and_structured_result(store, api):
    db = store.get_db()
    first = {"id": "a", "metadata": {"api_key": "synthetic-private-value", "title": "Visible"}}
    second = {"id": "b"}
    third = {"id": "c"}
    db.record_prompt(
        "s1",
        [{"role": "user", "content": {"artifact": first}}],
        {"content": [{"type": "text", "text": "Finished"}, {"artifacts": [second, third]}]},
    )
    db.record_prompt("s1", [], {"content": {"artifact": {"id": "d"}}})
    db.record_prompt("s1", [], {"artifact": {"id": "e"}, "content": "plain text"})
    path = "/api/v1/acp/sessions/s1/artifacts"
    original = api.get(path)
    assert original.status_code == 200
    assert original.json()["artifacts"] == [first, second, third, {"id": "d"}, {"id": "e"}]
    safe = api.get(path, params={"redacted": True})
    assert safe.status_code == 200
    assert "synthetic-private-value" not in safe.text
    assert [item["id"] for item in safe.json()["artifacts"]] == list("abcde")
    assert safe.json()["artifacts"][0]["metadata"]["title"] == "Visible"


def test_event_page_decodes_only_returned_messages(store, api, monkeypatch):
    db = store.get_db()
    db.record_prompt("s1", [{"content": f"entry {i}"} for i in range(9999)], {"content": "last"})
    decoded = []
    decode = storage._message_dict

    def track(row):
        decoded.append(row["content"])
        return decode(row)

    monkeypatch.setattr(storage, "_message_dict", track)
    path = "/api/v1/acp/sessions/s1/events"
    page = api.get(path, params={"limit": 20, "offset": 70})
    assert page.status_code == 200
    payload = page.json()
    assert (payload["total"], payload["next_offset"]) == (10000, 90)
    assert [e["index"] for e in payload["events"]] == list(range(70, 90))
    assert payload["events"][0]["data"] == "entry 70"
    assert len(decoded) <= 20
    decoded.clear()
    last = api.get(path, params={"limit": 20, "offset": 9998, "redacted": True}).json()
    assert [e["index"] for e in last["events"]] == [9998, 9999]
    assert not last["has_more"]
    assert "entry 9998" not in str(last)
    assert len(decoded) <= 2
    decoded.clear()
    beyond = api.get(path, params={"offset": 10001}).json()
    assert beyond["events"] == [] and beyond["total"] == 10000
    assert not decoded


def test_empty_and_legacy_event_pages_obey_durable_owner(store, api):
    db = store.get_db()
    path = "/api/v1/acp/sessions/s1/events"
    assert api.get(path).json()["events"] == []
    with db._get_conn() as conn:
        conn.execute(
            "INSERT INTO session_messages(session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES ('s1', 9, 'assistant', 'old text', 'then', 'legacy')"
        )
    page = api.get(path).json()
    assert page["total"] == 1
    assert page["events"][0]["data"] == "old text"
    db.register_session("other", 2)
    assert api.get("/api/v1/acp/sessions/other/events").status_code == 404


def test_wide_payload_does_not_expand_unvisited_children(monkeypatch):
    monkeypatch.setattr(health, "MAX_REASON_NODES", 6)

    class Wide(list):
        def __iter__(self):
            raise AssertionError("eager traversal")

        def __str__(self):
            raise AssertionError("composite reason formatted")

    payload = Wide([None] * 10000 + [{"code": "Runner_failed"}])
    reasons = set()
    health.collect_reason_codes({"status": payload}, reasons)
    assert reasons == {"runner_failed"}


@pytest.mark.asyncio
async def test_health_stream_matches_legacy_and_has_bounded_reads(store, monkeypatch):
    db = store.get_db()
    since = datetime(2025, 1, 1, tzinfo=timezone.utc)
    db.register_session("old", 1)
    for i in range(31):
        sid = f"row-{i}"
        db.register_session(sid, 1, workspace_id="w", mcp_servers=[{"name": "one"}])
        db.record_prompt(
            sid,
            [{"content": "ignored", "status": "policy_denied"}],
            {"content": [{"status": "runner_failed"}, {"code": "mcp_server_unavailable"}]},
        )
        db.record_prompt(sid, [], {"code": "runner_failed"})
    with db._get_conn() as conn:
        conn.execute("UPDATE sessions SET created_at='2024-01-01', last_activity_at=NULL WHERE session_id='old'")
        conn.execute(
            "UPDATE sessions SET created_at=?, last_activity_at=NULL WHERE session_id='s1'", (since.isoformat(),)
        )
        conn.execute("UPDATE sessions SET status='error' WHERE session_id='row-1'")
        conn.execute("DELETE FROM session_messages WHERE session_id='row-0' AND role='assistant'")
    records = await store.list_sessions_with_messages_since(since=since, page_size=4)
    expected = health.summarize_execution_health(sessions=records, agents=[])
    assert expected["sessions"]["total"] == 32
    assert expected["failure_buckets"]["runner_session_failures"] == 30
    assert expected["failure_buckets"]["governance_denials"] == 0

    class Tracked(dict):
        """Allow retained decoded rows to be observed without keeping them alive."""

    live = WeakValueDictionary()
    decoded = high_water = 0
    decode = storage._message_dict

    def observed(row):
        nonlocal decoded, high_water
        message = Tracked(decode(row))
        live[decoded] = message
        decoded += 1
        high_water = max(high_water, len(live))
        return message

    monkeypatch.setattr(storage, "_message_dict", observed)
    statements = []
    connection = db._get_conn

    def traced():
        conn = connection()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(db, "_get_conn", traced)
    actual = await store.summarize_execution_health(since=since, agents=[])
    assert actual == expected
    assert decoded == 60  # no user messages or dummy rows from the left join
    assert high_water <= 2
    reads = [sql.lower() for sql in statements if sql.strip().lower().startswith("select")]
    assert len(reads) == 1
    assert "count(" not in reads[0]
    assert "content" not in reads[0]
    assert "m.role = 'assistant'" in reads[0]


def test_structured_artifact_projection_does_not_repeat_a_display_copy():
    from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _message_artifacts

    item = {"id": "first"}
    other = {"id": "second"}
    numeric = {"id": 1}
    flag = {"id": True}
    content = {"artifacts": [item, numeric, flag], "artifact": item}
    message = {"role": "assistant", "content": content, "raw_result": {"content": content, "artifact": other}}
    assert _message_artifacts(message) == [item, numeric, flag, other]
    assert _message_artifacts({"content": {"artifact": item}}) == [item]


def test_custom_runner_prefix_and_scalar_reason_values():
    reasons: set[str] = set()
    health.collect_reason_codes(
        {"status": "runner_oom_killed", "code": 503, "error_type": True},
        reasons,
    )
    assert reasons == {"runner_oom_killed", "503", "true"}

    summary = health.summarize_execution_health(
        sessions=[
            {
                "session_id": "s-oom",
                "status": "completed",
                "messages": [{"role": "assistant", "raw_result": {"status": "runner_oom_killed"}}],
            },
            {
                "session_id": "s-missing",
                "status": "completed",
                "messages": [{"role": "assistant", "raw_result": {"status": "runner_missing"}}],
            },
        ],
        agents=[],
    )
    assert summary["failure_buckets"]["runner_session_failures"] == 1
    assert summary["failure_buckets"]["setup_blockers"] == 1


@pytest.mark.asyncio
async def test_streaming_health_ignores_system_prompt_metadata(store: ACPSessionStore) -> None:
    """Only result envelopes provide failure evidence in the persisted session view."""
    db = store.get_db()
    since = datetime(2025, 1, 1, tzinfo=timezone.utc)
    prompt = {"role": "system", "content": "Instructions", "metadata": {"status": "policy_denied"}}
    db.record_prompt("s1", [prompt], {"content": "ok"})
    db.register_session("failed", 1)
    db.record_prompt("failed", [prompt], {"content": [{"status": "runner_failed"}, {"code": "runner_failed"}]})

    records = await store.list_sessions_with_messages_since(since=since)
    expected = health.summarize_execution_health(sessions=records, agents=[])
    assert expected["sessions"]["total"] == 2  # nosec B101 - pytest regression check
    assert expected["failure_buckets"]["governance_denials"] == 0  # nosec B101 - pytest regression check
    assert expected["failure_buckets"]["runner_session_failures"] == 1  # nosec B101 - pytest regression check
    assert await store.summarize_execution_health(since=since, agents=[]) == expected  # nosec B101 - pytest regression check
