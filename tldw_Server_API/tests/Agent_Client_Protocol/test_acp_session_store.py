from __future__ import annotations

import sqlite3

import pytest

from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_register_and_record_prompt_preserve_creation_config_and_bootstrap_ready_transcript(tmp_path):
    _db = ACPSessionsDB(db_path=str(tmp_path / "store_test.db"))
    store = ACPSessionStore(db=_db)

    await store.register_session(
        session_id="session-1",
        user_id=7,
        agent_type="codex",
        name="Seed Session",
        cwd="/tmp/project",
        tags=["alpha"],
        mcp_servers=[{"name": "filesystem", "command": "fs-server"}],
        persona_id="persona-1",
        workspace_id="workspace-1",
        workspace_group_id="group-1",
        scope_snapshot_id="scope-1",
    )

    usage = await store.record_prompt(
        "session-1",
        [{"role": "user", "content": "Hello"}],
        {"content": "World", "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
    )

    record = await store.get_session("session-1")
    assert record is not None
    assert usage is not None
    assert record.mcp_servers == [{"name": "filesystem", "command": "fs-server"}]
    assert record.bootstrap_ready is True
    assert record.needs_bootstrap is False
    assert [msg["content"] for msg in record.messages] == ["Hello", "World"]
    assert record.message_count == 2
    assert record.to_info_dict()["persona_id"] == "persona-1"


@pytest.mark.asyncio
async def test_session_store_preserves_sandbox_context_and_filters_by_workspace(tmp_path):
    _db = ACPSessionsDB(db_path=str(tmp_path / "store_test.db"))
    store = ACPSessionStore(db=_db)

    await store.register_session(
        session_id="session-workspace",
        user_id=7,
        agent_type="codex",
        name="Workspace Session",
        cwd="/tmp/project",
        workspace_id="workspace-1",
        sandbox_session_id="sandbox-session-1",
        sandbox_run_id="sandbox-run-1",
    )
    await store.register_session(
        session_id="session-other",
        user_id=7,
        agent_type="codex",
        name="Other Session",
        cwd="/tmp/project",
        workspace_id="workspace-2",
    )

    record = await store.get_session("session-workspace")
    assert record is not None
    assert record.sandbox_session_id == "sandbox-session-1"
    assert record.sandbox_run_id == "sandbox-run-1"
    assert record.to_info_dict()["sandbox_session_id"] == "sandbox-session-1"

    rows, total = await store.list_sessions(user_id=7, workspace_id="workspace-1")
    assert total == 1
    assert [row.session_id for row in rows] == ["session-workspace"]


@pytest.mark.asyncio
async def test_session_store_exposes_policy_snapshot_fields_in_info_and_detail_dict(tmp_path):
    _db = ACPSessionsDB(db_path=str(tmp_path / "store_test.db"))
    store = ACPSessionStore(db=_db)

    await store.register_session(
        session_id="session-policy",
        user_id=7,
        agent_type="codex",
        name="Policy Session",
        cwd="/tmp/project",
        policy_snapshot_version="v1",
        policy_snapshot_fingerprint="policy-fingerprint",
        policy_snapshot_refreshed_at="2026-03-14T12:00:00+00:00",
        policy_summary={"allowed_tools": 3},
        policy_provenance_summary={"sources": ["mcp_hub"]},
        policy_refresh_error="stale snapshot",
    )

    record = await store.get_session("session-policy")
    assert record is not None
    assert record.policy_snapshot_version == "v1"
    assert record.policy_snapshot_fingerprint == "policy-fingerprint"

    info = record.to_info_dict()
    detail = record.to_detail_dict()
    assert info["policy_snapshot_refreshed_at"] == "2026-03-14T12:00:00+00:00"
    assert info["policy_summary"] == {"allowed_tools": 3}
    assert info["policy_provenance_summary"] == {"sources": ["mcp_hub"]}
    assert detail["policy_refresh_error"] == "stale snapshot"


@pytest.mark.asyncio
async def test_record_prompt_marks_session_non_bootstrappable_when_assistant_text_cannot_be_normalized(tmp_path):
    _db = ACPSessionsDB(db_path=str(tmp_path / "store_test.db"))
    store = ACPSessionStore(db=_db)
    await store.register_session(
        session_id="session-2",
        user_id=7,
        agent_type="codex",
        name="Opaque Session",
        cwd="/tmp/project",
        mcp_servers=[{"name": "filesystem"}],
    )

    await store.record_prompt(
        "session-2",
        [{"role": "user", "content": "Hello"}],
        {"detail": {"structured": True}},
    )

    record = await store.get_session("session-2")
    assert record is not None
    assert record.bootstrap_ready is False
    assert record.messages[-1]["role"] == "assistant"
    assert record.messages[-1]["content"] is None
    assert record.messages[-1]["raw_result"] == {"detail": {"structured": True}}


@pytest.mark.asyncio
async def test_fork_session_copies_lineage_config_and_bootstrap_state(tmp_path):
    _db = ACPSessionsDB(db_path=str(tmp_path / "store_test.db"))
    store = ACPSessionStore(db=_db)
    await store.register_session(
        session_id="session-source",
        user_id=7,
        agent_type="codex",
        name="Seed Session",
        cwd="/tmp/project",
        tags=["alpha"],
        mcp_servers=[{"name": "filesystem"}],
        persona_id="persona-1",
        workspace_id="workspace-1",
        workspace_group_id="group-1",
        scope_snapshot_id="scope-1",
    )
    await store.record_prompt(
        "session-source",
        [{"role": "user", "content": "Hello"}],
        {"content": "World"},
    )

    forked = await store.fork_session(
        source_session_id="session-source",
        new_session_id="session-fork",
        message_index=1,
        user_id=7,
        name="Forked Session",
    )

    assert forked is not None
    assert forked.forked_from == "session-source"
    assert forked.mcp_servers == [{"name": "filesystem"}]
    assert forked.bootstrap_ready is True
    assert forked.needs_bootstrap is True
    assert forked.message_count == 2


@pytest.mark.asyncio
async def test_failed_fork_bootstrap_update_rolls_back_and_retries(tmp_path):
    db = ACPSessionsDB(db_path=str(tmp_path / "fork.db"))
    store = ACPSessionStore(db=db)
    db.register_session("source", user_id=7)
    db.record_prompt("source", [], {"detail": {"opaque": True}})
    conn = db._get_conn()
    conn.execute("""
        CREATE TRIGGER fail_readiness BEFORE UPDATE OF bootstrap_ready ON sessions
        WHEN NEW.session_id = 'child' BEGIN SELECT RAISE(ABORT, 'readiness failed'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="readiness failed"):
        await store.fork_session("source", "child", message_index=0, user_id=7)
    assert db.get_session("child") is None
    assert db.get_messages("child") == []
    assert not conn.in_transaction

    conn.execute("DROP TRIGGER fail_readiness")
    child = await store.fork_session("source", "child", message_index=0, user_id=7)
    assert child.message_count == 1
    assert child.messages[0]["raw_result"] == {"detail": {"opaque": True}}
    assert child.needs_bootstrap and not child.bootstrap_ready
    assert db.get_session("child")["bootstrap_ready"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "question", "answer", "captured", "texts"),
    [
        ("user", "Hello", {"detail": "internal"}, None, ("Hello", None)),
        ("user", "Hello", {"content": [{"type": "image"}]}, "spoken", ("Hello", "spoken")),
        ("user", [{"type": "image"}], {"content": "ok"}, None, (None, "ok")),
        ("user", [{"type": "text", "text": "  "}], {"content": "ok"}, None, (None, "ok")),
        (" ", "Hello", {"content": "ok"}, None, ("Hello", "ok")),
        (
            "user",
            [{"type": "image"}, {"type": "text", "text": "Hi"}],
            {"content": [{"type": "image"}, {"type": "output_text", "text": "Yes"}]},
            "ignored",
            ("Hi", "Yes"),
        ),
    ],
)
async def test_recorded_readiness_matches_reloaded_fork(tmp_path, role, question, answer, captured, texts):
    db = ACPSessionsDB(db_path=str(tmp_path / "fork.db"))
    db.register_session("source", user_id=7)
    prompt = [{"role": role, "content": question}]
    db.record_prompt("source", prompt, answer, assistant_text=captured)
    db.close()
    store = ACPSessionStore(db=db)
    record = await store.get_session("source")
    ready = bool(role.strip()) and all(texts)
    assert record.bootstrap_ready is ready
    assert tuple(msg["content"] for msg in record.messages) == texts
    assert record.messages[0]["raw_prompt"] == prompt[0]
    assert record.messages[1]["raw_result"] == answer
    child = await store.fork_session("source", "child", message_index=1, user_id=7)
    assert child.bootstrap_ready is ready
    if ready:
        assert await store.build_bootstrap_prompt("child", []) == (
            [{"role": role, "content": texts[0]}, {"role": "assistant", "content": texts[1]}],
            True,
        )
    else:
        with pytest.raises(ValueError, match="fork_not_resumable"):
            await store.build_bootstrap_prompt("child", [])
    db.close()


@pytest.mark.asyncio
async def test_record_prompt_commits_readiness_and_usage_with_messages(tmp_path):
    db = ACPSessionsDB(db_path=str(tmp_path / "rollback.db"))
    db.register_session("source", user_id=7)
    store = ACPSessionStore(db=db)
    conn = db._get_conn()
    conn.execute("""
        CREATE TRIGGER reject_readiness BEFORE UPDATE OF bootstrap_ready ON sessions
        WHEN NEW.bootstrap_ready = 0 BEGIN SELECT RAISE(ABORT, 'cannot persist readiness'); END
    """)
    conn.commit()
    result = {"detail": "no text", "usage": {"total_tokens": 7}}
    with pytest.raises(sqlite3.IntegrityError, match="cannot persist readiness"):
        await store.record_prompt("source", [], result)
    assert db.get_messages("source") == []
    assert db.get_session("source")["total_tokens"] == 0
    assert not conn.in_transaction
    conn.execute("DROP TRIGGER reject_readiness")
    conn.commit()
    await store.record_prompt("source", [], result)
    await store.record_prompt("source", [], {"content": "ok"})
    record = await store.get_session("source")
    assert record.message_count == 2
    assert record.usage.total_tokens == 7
    assert record.bootstrap_ready is False
    db.close()


@pytest.mark.asyncio
async def test_record_prompt_avoids_copying_opaque_metadata(tmp_path):
    class LargeMetadata(list):
        def __deepcopy__(self, memo):
            raise AssertionError("Readiness must not copy raw metadata")

    db = ACPSessionsDB(db_path=str(tmp_path / "large.db"))
    db.register_session("source", user_id=7)
    store = ACPSessionStore(db=db)
    metadata = LargeMetadata(range(100_000))
    prompt = [{"role": "user", "content": "hello", "metadata": metadata}]
    result = {"content": "reply", "metadata": metadata, "usage": {"inputTokens": 12, "outputTokens": 4}}
    usage = await store.record_prompt("source", prompt, result)
    assert usage.total_tokens == 16
    record = await store.get_session("source")
    assert record.messages[0]["raw_prompt"] == prompt[0]
    assert record.messages[1]["raw_result"] == result
    db.close()
