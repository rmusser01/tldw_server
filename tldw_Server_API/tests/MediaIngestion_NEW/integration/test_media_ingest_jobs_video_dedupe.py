from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient


pytestmark = pytest.mark.integration


def _set_jobs_db(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_ROUTE_HEAVY", "false")


def _allow_url_policy(monkeypatch) -> None:
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Security.egress.evaluate_url_policy",
        lambda *_args, **_kwargs: SimpleNamespace(allowed=True, reason=None),
        raising=True,
    )


@pytest.mark.asyncio
async def test_media_ingest_job_completion_exposes_reserved_video_lite_summary_metadata(
    auth_headers,
    media_database,
    monkeypatch,
    tmp_path,
):
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.main import app
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")

    source_url = "https://www.youtube.com/watch?v=summary123"
    processor_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "transcript": "Transcript content for the test video.",
                    "segments": [],
                    "summary": "A reserved summary for the test video.",
                    "analysis": "Generic analysis should not be used by lite.",
                    "analysis_details": {"transcription_language": "en"},
                    "metadata": {
                        "title": "Reserved Summary Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                        "source": "youtube",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    def _override_media_db():
        return media_database

    def _worker_db_factory(_user_id: str):
        db = MediaDatabase(db_path=media_database.db_path_str, client_id="1")
        db.initialize_db()
        return db

    with TestClient(app) as test_client:
        app.dependency_overrides[get_media_db_for_user] = _override_media_db
        monkeypatch.setattr(worker, "_create_db", _worker_db_factory, raising=True)
        try:
            submit_resp = test_client.post(
                "/api/v1/media/ingest/jobs",
                data={
                    "media_type": "video",
                    "urls": source_url,
                    "transcription_model": "whisper-test",
                },
                headers=auth_headers,
            )
            assert submit_resp.status_code == 200, submit_resp.text
            job_id = int(submit_resp.json()["jobs"][0]["id"])

            jm = JobManager()
            queued_job = jm.get_job(job_id)
            assert queued_job is not None
            acquired_job = jm.acquire_next_job(
                domain="media_ingest",
                queue=str(queued_job.get("queue") or "default"),
                lease_seconds=120,
                worker_id="test-worker",
            )
            assert acquired_job is not None

            result = await worker._handle_job(acquired_job, jm, worker._ProgressState())
            completed = jm.complete_job(
                job_id,
                result=result,
                worker_id="test-worker",
                lease_id=str(acquired_job.get("lease_id")),
                enforce=False,
            )
            assert completed is True

            status_resp = test_client.get(
                f"/api/v1/media/ingest/jobs/{job_id}",
                headers=auth_headers,
            )
            assert status_resp.status_code == 200, status_resp.text
            status_body = status_resp.json()
            assert status_body["status"] == "completed"
            assert status_body["result"]["media_id"]

            media_id = int(status_body["result"]["media_id"])
            detail_resp = test_client.get(f"/api/v1/media/{media_id}", headers=auth_headers)
            assert detail_resp.status_code == 200, detail_resp.text
            detail = detail_resp.json()
            assert detail["content"]["text"] == "Transcript content for the test video."
            assert detail["processing"]["safe_metadata"]["video_lite"]["summary"] == (
                "A reserved summary for the test video."
            )
            assert detail["processing"]["safe_metadata"]["video_lite"]["summary_status"] == "ready"
            assert processor_calls == [source_url]
        finally:
            app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_media_ingest_job_second_submit_reuses_existing_media_id_without_reprocessing(
    auth_headers,
    media_database,
    monkeypatch,
    tmp_path,
):
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.main import app
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")

    source_url = "https://www.youtube.com/watch?v=dedupe123"
    processor_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "transcript": "Reusable transcript.",
                    "segments": [],
                    "summary": "Reusable summary.",
                    "analysis_details": {"transcription_language": "en"},
                    "metadata": {
                        "title": "Reusable Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    def _override_media_db():
        return media_database

    def _worker_db_factory(_user_id: str):
        db = MediaDatabase(db_path=media_database.db_path_str, client_id="1")
        db.initialize_db()
        return db

    with TestClient(app) as test_client:
        app.dependency_overrides[get_media_db_for_user] = _override_media_db
        monkeypatch.setattr(worker, "_create_db", _worker_db_factory, raising=True)
        try:
            job_manager = JobManager()
            media_ids: list[int] = []

            for _ in range(2):
                submit_resp = test_client.post(
                    "/api/v1/media/ingest/jobs",
                    data={
                        "media_type": "video",
                        "urls": source_url,
                        "transcription_model": "whisper-test",
                    },
                    headers=auth_headers,
                )
                assert submit_resp.status_code == 200, submit_resp.text
                job_id = int(submit_resp.json()["jobs"][0]["id"])

                queued_job = job_manager.get_job(job_id)
                assert queued_job is not None
                acquired_job = job_manager.acquire_next_job(
                    domain="media_ingest",
                    queue=str(queued_job.get("queue") or "default"),
                    lease_seconds=120,
                    worker_id=f"test-worker-{job_id}",
                )
                assert acquired_job is not None
                result = await worker._handle_job(acquired_job, job_manager, worker._ProgressState())
                completed = job_manager.complete_job(
                    job_id,
                    result=result,
                    worker_id=f"test-worker-{job_id}",
                    lease_id=str(acquired_job.get("lease_id")),
                    enforce=False,
                )
                assert completed is True
                media_ids.append(int(result["media_id"]))

            assert media_ids[0] == media_ids[1]
            assert processor_calls == [source_url]
        finally:
            app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("second_owner", ["1", "2"])
async def test_video_jobs_reuse_editable_transcripts_only_for_the_same_owner(
    second_owner,
    monkeypatch,
    tmp_path, fresh_services
):
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import (
        create_media_database,
        get_full_media_details_rich,
    )
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()

    source_url = "https://www.youtube.com/watch?v=crossuser123"
    processor_calls: list[str] = []
    analyze_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        call_no = len(processor_calls)
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": "Reusable transcript content." if call_no == 1 else "Fresh transcript.",
                    "segments": [],
                    "analysis": f"processor summary {call_no}",
                    "analysis_details": {"transcription_language": "en"},
                    "metadata": {
                        "title": "Fresh video",
                        "author": "Fresh author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                        "source": "youtube",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    def _fake_analyze(
        _api_name,
        input_data,
        _custom_prompt=None,
        _api_key=None,
        *,
        system_message=None,
    ):
        analyze_calls.append(f"{input_data}|{system_message}")
        return "generated fresh summary"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib.analyze",
        _fake_analyze,
        raising=True,
    )

    job_manager = JobManager()
    captured_details: list[dict[str, Any]] = []

    for index, user_id in enumerate(("1", second_owner)):
        row = job_manager.create_job(
            domain="media_ingest",
            queue="default",
            job_type="media_ingest_item",
            payload={
                "batch_id": f"batch-cross-{index}",
                "media_type": "video",
                "source": source_url,
                "source_kind": "url",
                "input_ref": source_url,
                "options": {
                    "media_type": "video",
                    "transcription_model": "whisper-test",
                    "perform_analysis": True,
                    "overwrite_existing": bool(index),
                    "api_name": "openai",
                    "custom_prompt": "Summarize this transcript.",
                    "perform_chunking": False,
                },
            },
            owner_user_id=user_id,
        )
        job = job_manager.get_job(int(row.get("id")))
        assert job is not None
        result = await worker._handle_job(job, job_manager, worker._ProgressState())
        assert result.get("media_id")

        db = create_media_database(
            client_id=f"test-user-{user_id}",
            db_path=str(DatabasePaths.get_media_db_path(user_id)),
        )
        try:
            if index == 0 and second_owner == "2":
                edited_id, _, _ = db.add_media_with_keywords(
                    url=source_url,
                    title="Private title",
                    author="Private author",
                    media_type="video",
                    content="Owner edit",
                    overwrite=True,
                )
                assert edited_id == int(result["media_id"])
            details = get_full_media_details_rich(db, int(result["media_id"]))
            assert details is not None
            captured_details.append(details)
        finally:
            db.close_connection()

    if second_owner == "2":
        assert processor_calls == [source_url, source_url]
        assert captured_details[0]["content"]["text"] == "Owner edit"
        assert "Private title" in str(captured_details[0])
        assert "Private author" in str(captured_details[0])
        assert captured_details[1]["content"]["text"] == "Fresh transcript."
        assert "Private title" not in str(captured_details[1])
        assert "Private author" not in str(captured_details[1])
        assert "processor summary 1" not in str(captured_details[1])
        assert analyze_calls == []
        return

    assert processor_calls == [source_url]
    assert captured_details[0]["processing"]["safe_metadata"]["video_lite"]["summary"] == (
        "processor summary 1"
    )
    assert captured_details[1]["content"]["text"] == "Reusable transcript content."
    assert captured_details[1]["processing"]["safe_metadata"]["video_lite"]["summary"] == (
        "generated fresh summary"
    )
    assert analyze_calls == ["Reusable transcript content.|None"]


@pytest.mark.asyncio
async def test_media_ingest_dedupe_skips_missing_source_db_path(
    monkeypatch,
    tmp_path, fresh_services
):
    from tldw_Server_API.app.api.v1.schemas.media_request_models import AddMediaForm
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()

    source_url = "https://www.youtube.com/watch?v=missing-source-db"
    missing_source_dir = tmp_path / "missing-source"
    missing_source_dir.mkdir()
    missing_source_db = missing_source_dir / "Media_DB_v2.db"
    processor_calls: list[str] = []

    seed_form = AddMediaForm(
        media_type="video",
        transcription_model="whisper-test",
        perform_analysis=False,
        perform_chunking=False,
    )
    repo = await persistence._get_media_ingest_dedupe_repo()
    for key_type, key_value in persistence._shared_transcript_dedupe_candidates(
        source_path_or_url=source_url,
        source_hash=None,
        form_data=seed_form,
    ):
        await repo.upsert_source(
            dedupe_key=f"{key_type}:{key_value}",
            key_type=key_type,
            media_type="video",
            source_user_id=99,
            source_media_id=123,
            source_url=source_url,
            source_db_path=str(missing_source_db),
        )

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": "Fresh transcript after stale registry hit.",
                    "segments": [],
                    "summary": "Fresh summary.",
                    "metadata": {
                        "title": "Missing Source DB Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    job_manager = JobManager()
    row = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-missing-source-db",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": False,
                "perform_chunking": False,
            },
        },
        owner_user_id="1",
    )
    job = job_manager.get_job(int(row.get("id")))
    assert job is not None
    result = await worker._handle_job(job, job_manager, worker._ProgressState())

    assert result.get("media_id")
    assert processor_calls == [source_url]
    assert not missing_source_db.exists()


@pytest.mark.asyncio
async def test_media_ingest_dedupe_ignores_legacy_registry_entries_with_stale_paths(
    monkeypatch,
    tmp_path, fresh_services
):
    from tldw_Server_API.app.api.v1.schemas.media_request_models import AddMediaForm
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()

    source_url = "https://www.youtube.com/watch?v=stale-source-db"
    stale_source_db = tmp_path / "stale-source" / "Media_DB_v2.db"
    processor_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        call_no = len(processor_calls)
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": f"Reusable transcript content {call_no}.",
                    "segments": [],
                    "analysis": f"processor summary {call_no}",
                    "analysis_details": {"transcription_language": "en"},
                    "metadata": {
                        "title": "Stale Source DB Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                        "source": "youtube",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    job_manager = JobManager()
    seed_form = AddMediaForm(
        media_type="video",
        transcription_model="whisper-test",
        perform_analysis=False,
        perform_chunking=False,
    )

    row1 = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-stale-source-db-1",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": False,
                "perform_chunking": False,
            },
        },
        owner_user_id="1",
    )
    job1 = job_manager.get_job(int(row1.get("id")))
    assert job1 is not None
    first_result = await worker._handle_job(job1, job_manager, worker._ProgressState())

    repo = await persistence._get_media_ingest_dedupe_repo()
    for key_type, key_value in persistence._shared_transcript_dedupe_candidates(
        source_path_or_url=source_url,
        source_hash=None,
        form_data=seed_form,
    ):
        await repo.upsert_source(
            dedupe_key=f"{key_type}:{key_value}",
            key_type=key_type,
            media_type="video",
            source_user_id=1,
            source_media_id=int(first_result["media_id"]),
            source_url=source_url,
            source_db_path=str(stale_source_db),
        )

    row2 = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-stale-source-db-2",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": False,
                "perform_chunking": False,
            },
        },
        owner_user_id="2",
    )
    job2 = job_manager.get_job(int(row2.get("id")))
    assert job2 is not None
    second_result = await worker._handle_job(job2, job_manager, worker._ProgressState())

    default_source_db = DatabasePaths.get_media_db_path("1")
    assert second_result.get("media_id")
    assert default_source_db.exists()
    assert not stale_source_db.exists()
    assert processor_calls == [source_url, source_url]


@pytest.mark.asyncio
async def test_media_ingest_same_owner_dedupe_prefers_transcript_artifact_over_media_content(
    monkeypatch,
    tmp_path, fresh_services
):
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import (
        create_media_database,
        get_full_media_details_rich,
    )
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()

    source_url = "https://www.youtube.com/watch?v=artifact-first"
    processor_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": "media row content that should not be reused",
                    "segments": [],
                    "summary": "processor summary 1",
                    "metadata": {
                        "title": "Artifact First Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                        "source": "youtube",
                    },
                    "normalized_stt": {
                        "text": "canonical transcript artifact text",
                        "segments": [],
                        "metadata": {
                            "model": "whisper-test",
                            "provider": "whisper",
                            "language": "en",
                        },
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    job_manager = JobManager()
    captured_details: list[dict[str, Any]] = []

    user_id = "1"
    for index in range(2):
        row = job_manager.create_job(
            domain="media_ingest",
            queue="default",
            job_type="media_ingest_item",
            payload={
                "batch_id": f"batch-artifact-{index}",
                "media_type": "video",
                "source": source_url,
                "source_kind": "url",
                "input_ref": source_url,
                "options": {
                    "media_type": "video",
                    "transcription_model": "whisper-test",
                    "perform_analysis": False,
                    "overwrite_existing": bool(index),
                    "perform_chunking": False,
                },
            },
            owner_user_id=user_id,
        )
        job = job_manager.get_job(int(row.get("id")))
        assert job is not None
        result = await worker._handle_job(job, job_manager, worker._ProgressState())
        assert result.get("media_id")

        db = create_media_database(
            client_id=f"artifact-user-{user_id}",
            db_path=str(DatabasePaths.get_media_db_path(user_id)),
        )
        try:
            details = get_full_media_details_rich(db, int(result["media_id"]))
            assert details is not None
            captured_details.append(details)
        finally:
            db.close_connection()

    assert processor_calls == [source_url]
    assert captured_details[0]["content"]["text"] == "media row content that should not be reused"
    assert captured_details[1]["content"]["text"] == "canonical transcript artifact text"


@pytest.mark.asyncio
async def test_media_ingest_same_owner_dedupe_skips_reuse_when_clip_options_differ(
    monkeypatch,
    tmp_path, fresh_services
):
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()

    source_url = "https://www.youtube.com/watch?v=clip-diff"
    processor_calls: list[str] = []

    async def _fake_process_videos(**kwargs):
        processor_calls.extend(kwargs.get("inputs") or [])
        call_no = len(processor_calls)
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": f"transcript {call_no}",
                    "segments": [],
                    "summary": f"summary {call_no}",
                    "metadata": {
                        "title": "Clip Differ Video",
                        "author": "Test Author",
                        "source_url": source_url,
                        "url": source_url,
                        "model": "whisper-test",
                        "provider": "whisper",
                        "source": "youtube",
                    },
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
        raising=True,
    )

    job_manager = JobManager()

    row1 = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-clip-1",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": False,
                "perform_chunking": False,
                "start_time": "0",
                "end_time": "60",
                "timestamp_option": False,
            },
        },
        owner_user_id="1",
    )
    job1 = job_manager.get_job(int(row1.get("id")))
    assert job1 is not None
    await worker._handle_job(job1, job_manager, worker._ProgressState())

    row2 = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-clip-2",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": False,
                "perform_chunking": False,
                "start_time": "10",
                "overwrite_existing": True,
                "end_time": "60",
                "timestamp_option": False,
            },
        },
        owner_user_id="1",
    )
    job2 = job_manager.get_job(int(row2.get("id")))
    assert job2 is not None
    await worker._handle_job(job2, job_manager, worker._ProgressState())

    assert processor_calls == [source_url, source_url]


@pytest.fixture
async def cross_user_dedupe(monkeypatch, tmp_path):
    """Per-user media DBs and the shared AuthNZ dedupe registry under tmp_path."""
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool

    _set_jobs_db(monkeypatch, tmp_path)
    _allow_url_policy(monkeypatch)
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    await reset_db_pool()
    yield
    await reset_db_pool()


def _reusable_video_job(job_manager, source_url: str, user_id: str, *, overwrite=False) -> dict:
    row = job_manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": f"batch-refused-reuse-{user_id}-{overwrite}",
            "media_type": "video",
            "source": source_url,
            "source_kind": "url",
            "input_ref": source_url,
            "options": {
                "media_type": "video",
                "transcription_model": "whisper-test",
                "perform_analysis": True,
                "overwrite_existing": overwrite,
                "api_name": "openai",
                "perform_chunking": False,
            },
        },
        owner_user_id=user_id,
    )
    return job_manager.get_job(int(row["id"]))


@pytest.mark.asyncio
async def test_a_job_refused_at_its_start_records_the_refusal_on_a_reused_transcript(
    cross_user_dedupe,
    monkeypatch,
):
    """TASK-13638 row 24 holds for a job refused when it starts (TASK-13864).

    The reused transcript is stored, no LLM call is made, and the item's video_lite
    metadata says why there is no summary.
    """
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import (
        create_media_database,
        get_full_media_details_rich,
    )
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_calls

    source_url = "https://www.youtube.com/watch?v=refusedreuse1"
    analyze_calls: list[object] = []

    async def _fake_process_videos(**kwargs):
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": source_url,
                    "processing_source": source_url,
                    "media_type": "video",
                    "content": "Reusable transcript content.",
                    "segments": [],
                    "analysis": "processor summary",
                    "analysis_details": {"transcription_language": "en"},
                    "metadata": {"title": "Reusable Video", "source_url": source_url, "url": source_url},
                    "warnings": None,
                }
            ],
            "errors_count": 0,
            "errors": [],
        }

    def _refused_analyze(*args, **kwargs):
        """What the check at the call does on dev: refuse before the provider is reached."""
        analyze_calls.append(args)
        raise LLMQuotaExceededError(
            category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib.process_videos",
        _fake_process_videos,
    )
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib.analyze", _refused_analyze)
    job_manager = JobManager()
    await worker._handle_job(_reusable_video_job(job_manager, source_url, "1"), job_manager, worker._ProgressState())
    refuse_llm_calls(monkeypatch)

    result = await worker._handle_job(
        _reusable_video_job(job_manager, source_url, "1", overwrite=True), job_manager, worker._ProgressState()
    )

    db = create_media_database(client_id="test-user-1", db_path=str(DatabasePaths.get_media_db_path("1")))
    try:
        details = get_full_media_details_rich(db, int(result["media_id"]))
    finally:
        db.close_connection()
    assert details["content"]["text"] == "Reusable transcript content."
    assert details["processing"]["safe_metadata"]["video_lite"] == {
        "summary_status": "failed",
        "summary_error": "llm_quota_exceeded",
    }
    assert result["analysis_error"]["code"] == "llm_quota_exceeded"
    assert analyze_calls == []
