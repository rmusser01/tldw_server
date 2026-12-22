"""Exercise mounted RAG batch routes with distinct authenticated MEDIA_READ claims."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline
from tldw_Server_API.tests.RAG_NEW.integration.test_rag_batch_resume_api import (
    _install_recording_runtime,
    _override_principal,
    _override_user,
    _RecordingRuntime,
    _set_checkpoint_dir,
    _user_principal,
)
from tldw_Server_API.tests.RAG_NEW.integration.test_rag_batch_resume_api import (
    client_with_overrides as client_with_overrides,
)

pytestmark = pytest.mark.integration
BASE = "/api/v1/rag/batch"


def login(uid, **claims):
    _override_user(uid)
    _override_principal(_user_principal(uid, **claims))


def resume(client, key):
    return client.post(f"{BASE}/resume/{key}")


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    return _set_checkpoint_dir(monkeypatch, tmp_path).CheckpointManager()


def test_ordinary_users_cannot_probe_another_owners_status_or_run_queries(client_with_overrides, manager, monkeypatch):
    calls = []

    async def fake(query, **kwargs):
        calls.append(query)
        return pipeline.UnifiedSearchResult(documents=[], query=query, errors=["failed"] if query == "bad" else [])

    monkeypatch.setattr(pipeline, "unified_rag_pipeline", fake)
    login(31)
    response = client_with_overrides.post(
        BASE, json={"queries": ["good", "bad"], "user_id": "32", "enable_checkpoint": True}
    )
    assert response.status_code == 200, response.text
    key = response.json()["checkpoint_id"]
    path = manager.get_checkpoint_path(key)
    before = path.read_bytes()
    assert path.parent != manager.checkpoint_dir
    assert json.loads(before)["owner_user_id"] == 31
    from tldw_Server_API.app.api.v1.API_Deps import billing_deps

    calls.clear()
    monkeypatch.setattr(billing_deps, "require_within_limit", lambda *args: pytest.fail("unexpected billing"))
    _install_recording_runtime(monkeypatch)
    login(32)
    missing = resume(client_with_overrides, "rag_batch_00000000")
    assert missing.status_code == 404
    for candidate in (key, "invalid!", "not_found", key.upper()):
        denied = resume(client_with_overrides, candidate)
        assert (denied.status_code, denied.json()) == (404, missing.json())
    assert path.read_bytes() == before
    login(31)
    complete = resume(client_with_overrides, key)
    assert complete.status_code == 200
    assert [complete.json()[name] for name in ("total_queries", "successful", "failed")] == [2, 1, 1]
    assert not calls
    assert not _RecordingRuntime.instances


def test_conflicting_owner_and_credential_evidence_rejected_even_for_admin(client_with_overrides, manager, monkeypatch):
    checkpoint = manager.create(
        "rag_batch",
        0,
        config={"queries": []},
        metadata={"credential_scope": {"owner_user_id": 42, "team_ids": [], "org_ids": []}},
    )
    path = manager.get_checkpoint_path(checkpoint.checkpoint_id)
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), owner_user_id=99)))
    login(42, is_admin=True)
    before = path.read_bytes()
    _install_recording_runtime(monkeypatch)
    assert resume(client_with_overrides, checkpoint.checkpoint_id).status_code == 404
    assert path.read_bytes() == before
    assert not _RecordingRuntime.instances


def test_multi_user_legacy_data_cannot_be_claimed_by_config_or_admin(client_with_overrides, manager, monkeypatch):
    state = manager.create("rag_batch", 0, config={"queries": [], "user_id": "1"})
    login(1, is_admin=True)
    monkeypatch.setattr(settings.get_settings(), "AUTH_MODE", "multi_user")
    assert resume(client_with_overrides, state.checkpoint_id).status_code == 404


def test_concurrent_resume_and_terminal_retry_never_repeat_provider_work(client_with_overrides, manager, monkeypatch):
    cfg = settings.get_settings()
    monkeypatch.setattr(cfg, "AUTH_MODE", "single_user")
    login(int(cfg.SINGLE_USER_FIXED_ID))
    state = manager.create("rag_batch", 3, config={"queries": ["again", "bad", "again"]})
    path = manager.get_checkpoint_path(state.checkpoint_id)
    path.write_text(
        state.model_copy(
            update={"completed_items": 3, "results": [{"query_index": 2, "status": "error"}]}
        ).model_dump_json()
    )
    path.with_suffix(".results.jsonl").write_text('{"query_index":1,"status":"ok"}\n')
    calls = []
    active, release = Event(), Event()

    async def slow_query(query, **kwargs):
        calls.append(query)
        active.set()
        await asyncio.to_thread(release.wait, 8)
        return pipeline.UnifiedSearchResult(documents=[], query=query, errors=[])

    monkeypatch.setattr(pipeline, "unified_rag_pipeline", slow_query)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(resume, client_with_overrides, state.checkpoint_id)
        try:
            assert active.wait(timeout=5)
            competing = resume(client_with_overrides, state.checkpoint_id)
            assert competing.status_code == 409
        finally:
            release.set()
        assert first.result(timeout=10).status_code == 200
    finished = resume(client_with_overrides, state.checkpoint_id)
    assert finished.status_code == 200
    assert [finished.json()[name] for name in ("total_queries", "successful", "failed")] == [3, 2, 1]
    assert calls == ["again"]


@pytest.mark.asyncio
async def test_cancelled_resume_drains_inflight_save_before_releasing_claim(manager, monkeypatch):
    from fastapi import BackgroundTasks, Response
    from starlette.requests import Request

    from tldw_Server_API.app.api.v1.endpoints import rag_unified
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError

    cfg = settings.get_settings()
    monkeypatch.setattr(cfg, "AUTH_MODE", "single_user")
    uid = cfg.SINGLE_USER_FIXED_ID
    cp = manager.create("rag_batch", 2, config={"queries": ["one", "two"]})
    entered, release = Event(), Event()
    save = type(manager).save_progress

    def slow_save(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=10):
            raise TimeoutError
        return save(*args, **kwargs)

    async def dispatch(*, on_query_done, **kwargs):
        await on_query_done(1, "two", None, RuntimeError("private upstream failure"))
        pytest.fail("cancellation should propagate through the callback")

    monkeypatch.setattr(type(manager), "save_progress", slow_save)
    monkeypatch.setattr(pipeline, "unified_batch_pipeline", dispatch)
    task = asyncio.create_task(
        rag_unified.resume_batch_endpoint(
            checkpoint_id=cp.checkpoint_id,
            settings=cfg,
            request_raw=Request({"type": "http", "headers": [], "query_string": b""}),
            response=Response(),
            background_tasks=BackgroundTasks(),
            current_user=User(id=uid, username="owner"),
            principal=_user_principal(uid),
            media_db=None,
            chacha_db=None,
            prompts_db=None,
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        with pytest.raises(LockAcquisitionError), manager.execution_lock(cp.checkpoint_id):
            pytest.fail("checkpoint lock released while a write is pending")
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    with manager.execution_lock(cp.checkpoint_id):
        latest = manager.load_by_id(cp.checkpoint_id)
        assert latest.results == [
            {"query_index": 1, "query": "two", "status": "error", "errors": ["batch_query_failed"]}
        ]
