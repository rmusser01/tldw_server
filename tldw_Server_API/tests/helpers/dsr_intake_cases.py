"""Shared DSR intake contract checks for native repository fixtures."""

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import DataSubjectRequestConflict


async def check_intake_replay(repo, admin_id: int, subject_id: int) -> None:
    """Exercise collisions, stable retries, and rows predating the scope marker."""
    request = {
        "client_request_id": "dsr-legacy-key",
        "requester_identifier": "fixture@example.test",
        "resolved_user_id": subject_id,
        "request_type": "export",
        "status": "recorded",
        "selected_categories": ["notes", "media_records"],
        "preview_summary": [{"count": 2}],
        "coverage_metadata": {},
        "requested_by_user_id": admin_id,
        "notes": "original notes",
    }
    legacy = await repo.create_or_get_request(**request)
    same = await repo.create_or_get_request(
        **{
            **request,
            "preview_summary": [{"count": 9}],
            "selected_categories": ["media_records", "notes"],
        }
    )
    assert same == legacy
    for changed in (
        {"resolved_user_id": admin_id},
        {"requested_by_user_id": subject_id},
        {"requested_by_user_id": None},
        {"request_type": "erasure"},
        {"selected_categories": ["notes"]},
        {"notes": "different notes"},
    ):
        with pytest.raises(DataSubjectRequestConflict, match="^client_request_id_conflict$"):
            await repo.create_or_get_request(**{**request, **changed})
    assert await repo.get_request_by_id(legacy["id"]) == legacy

    async def submit(**patch):
        return await repo.create_or_get_request(
            **{
                **request,
                "client_request_id": "dsr-concurrent-key",
                "intake_scope": "first",
                **patch,
            }
        )

    first, repeat = await asyncio.gather(submit(), submit())
    assert first == repeat
    assert first["coverage_metadata"] == {}
    with pytest.raises(DataSubjectRequestConflict, match="^client_request_id_conflict$"):
        await submit(intake_scope="second")
    with pytest.raises(DataSubjectRequestConflict, match="^client_request_id_conflict$"):
        await submit(client_request_id=request["client_request_id"])
    outcomes = await asyncio.gather(
        submit(client_request_id="dsr-race"),
        submit(client_request_id="dsr-race", resolved_user_id=admin_id),
        return_exceptions=True,
    )
    assert sum(isinstance(item, dict) for item in outcomes) == 1
    assert [str(item) for item in outcomes if isinstance(item, Exception)] == ["client_request_id_conflict"]
