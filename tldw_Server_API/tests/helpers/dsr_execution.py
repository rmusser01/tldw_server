"""Shared claim and recovery scenarios against real AuthNZ repositories."""

import asyncio

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import (
    AuthnzDataSubjectRequestsRepo,
    DataSubjectRequestConflict,
)
from tldw_Server_API.app.services import admin_data_subject_requests_service as service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


async def exercise_execution(monkeypatch, scenario):
    """Use separate repository instances for every attempted delivery."""
    pool = await get_db_pool()
    uid = await ensure_test_user(pool, "synthetic_subject", "subject@example.test")
    repo = AuthnzDataSubjectRequestsRepo(pool)
    await repo.ensure_schema()
    categories = ["media_records", "chat_messages"]
    intake = {
        "client_request_id": "synthetic-" + scenario,
        "requester_identifier": "subject@example.test",
        "resolved_user_id": uid,
        "request_type": "erasure",
        "status": scenario.removeprefix("legacy_") if scenario.startswith("legacy_") else "recorded",
        "selected_categories": categories,
        "preview_summary": [],
        "coverage_metadata": {"selected_categories": categories},
        "requested_by_user_id": None,
        "notes": "keep this",
        "intake_scope": "fixture-scope",
    }
    record = await repo.create_or_get_request(**intake)

    async def check_intake(expected_status):
        retry = await repo.create_or_get_request(**intake)
        assert retry["id"] == record["id"]
        assert retry["status"] == expected_status
        assert retry["notes"] == "keep this"
        assert "fixture-scope" not in repr(retry["coverage_metadata"])
        progress = retry["coverage_metadata"]["erasure"]
        if expected_status == "failed":
            assert progress["errors"] == {"chat_messages": "Erasure handler failed"}
        else:
            assert "errors" not in progress
        with pytest.raises(DataSubjectRequestConflict):
            await repo.create_or_get_request(**{**intake, "intake_scope": "different-scope"})

    calls = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def first(owner):
        calls.append(("media", owner))
        return 4

    async def second(owner):
        calls.append(("chat", owner))
        if not started.is_set():
            started.set()
            if scenario == "interrupt":
                raise asyncio.CancelledError
            if scenario == "failure":
                raise RuntimeError("temporary")
            if scenario in {"concurrent", "cancel"}:
                await asyncio.wait_for(release.wait(), 10)
        return 3

    monkeypatch.setitem(service._ERASURE_HANDLERS, "media_records", first)
    monkeypatch.setitem(service._ERASURE_HANDLERS, "chat_messages", second)

    async def execute(owner=uid, selection=categories):
        return await service.execute_dsr_erasure(
            request_id=record["id"],
            user_id=owner,
            selected_categories=selection,
            dsr_repo=AuthnzDataSubjectRequestsRepo(pool),
        )

    if scenario.startswith("legacy_"):
        with pytest.raises(HTTPException) as legacy:
            await execute()
        assert legacy.value.status_code == 409
        assert calls == []
        return

    if scenario in {"concurrent", "cancel"}:
        task = asyncio.create_task(execute())
        try:
            await asyncio.wait_for(started.wait(), 10)
            if scenario == "cancel":
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            with pytest.raises(HTTPException) as busy:
                await asyncio.wait_for(execute(), 3)
            assert busy.value.status_code == 409
        finally:
            release.set()
            if scenario == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
        if scenario == "cancel":
            result = await execute()
    elif scenario in {"interrupt", "failure"}:
        if scenario == "interrupt":
            with pytest.raises(asyncio.CancelledError):
                await execute()
        else:
            assert (await execute())["status"] == "failed"
        await check_intake("failed" if scenario == "failure" else "executing")
        result = await execute()
    else:
        for owner, selection in [(uid + 1, categories), (uid, categories[:1])]:
            with pytest.raises(HTTPException) as mismatch:
                await execute(owner, selection)
            assert mismatch.value.status_code == 409
        assert calls == []
        result = await execute()

    assert result["status"] == "completed"
    await check_intake("completed")
    assert result["categories"] == {
        "media_records": {"deleted_count": 4, "status": "ok"},
        "chat_messages": {"deleted_count": 3, "status": "ok"},
    }
    with pytest.raises(HTTPException) as replay:
        await execute()
    assert replay.value.status_code == 409
    assert calls == [("media", uid)] + [("chat", uid)] * (2 if scenario in {"interrupt", "failure"} else 1)
    saved = await repo.get_request_by_id(record["id"])
    assert saved["status"] == "completed"
    assert saved["coverage_metadata"]["selected_categories"] == categories
