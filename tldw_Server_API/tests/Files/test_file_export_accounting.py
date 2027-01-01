"""Run mounted Files and real Jobs/Collections/AuthNZ in the same isolated runtime."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "outcome",
    [
        "recover",
        "exhaust",
        "soft_delete",
        "hard_delete",
        "concurrent",
        "admin_retry",
        "quota",
        "superseded",
        "partial_write",
    ],
)
def test_worker_settles_committed_charge(engine, outcome, request, tmp_path):
    url = request.getfixturevalue("pg_temp_db")["dsn"] if engine == "postgres" else f"sqlite:///{tmp_path / 'auth.db'}"
    env = _runtime_env(tmp_path, url, backend=engine)
    env.update(
        USER_DB_BASE_DIR=str(tmp_path / "users"),
        TLDW_FILE_HANDOFF_ENGINE=engine,
        FILE_HANDOFF_TMP=str(tmp_path),
        FILE_HANDOFF_OUTCOME=outcome,
        SINGLE_USER_FIXED_ID="1",
        TEST_MODE="1",
    )
    script = """
import asyncio, json, traceback
from tldw_Server_API.tests.Files.test_file_export_accounting import exercise_committed_charge
try:
    result = asyncio.run(exercise_committed_charge())
except Exception as exc:
    result = {"error":type(exc).__name__, "frames":[f"{f.name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)]}
print("RUNTIME_RESULT="+json.dumps(result))
"""
    data = _run_runtime(tmp_path, env, script)
    assert "error" not in data, json.dumps(data)  # nosec B101
    if outcome == "superseded":
        assert data == {"registrations": 0, "charged_bytes": 0, "replacement": "updated export"}, data  # nosec B101
        return
    if outcome == "quota":
        assert data == {  # nosec B101
            "attempts": 1,
            "retryable": False,
            "charged_bytes": 1048576,
            "registrations": 0,
            "files": 0,
            "status": "failed",
        }, data
        return
    if outcome in {"exhaust", "soft_delete", "hard_delete"}:
        assert data["registrations"] == data["charged_bytes"] == data["files"] == 0, data  # nosec B101
        if outcome == "exhaust":
            assert data["job_status"] == "failed" and data["attempts"] == 4, data  # nosec B101
        return
    if outcome in {"recover", "partial_write"}:
        assert data["retryable"] is True  # nosec B101
    if outcome == "concurrent":
        assert data["renders"] == 2 and data["same_bytes"]  # nosec B101
    assert data["pending_after_uncertain_charge"] == "pending"  # nosec B101
    assert data["job_status"] == "completed"  # nosec B101
    assert data["expiry_matches"]  # nosec B101
    assert data["registrations"] == 1  # nosec B101
    assert data["charged_bytes"] == data["served_bytes"]  # nosec B101
    assert data["stored_file_count"] == 1  # nosec B101
    assert data["temp_file_count"] == 0  # nosec B101


async def exercise_committed_charge():
    """Lose the acknowledgement after native accounting commits, then run a fresh SDK consumer."""
    import asyncio
    import os

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.files import router
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
    from tldw_Server_API.app.core.File_Artifacts.jobs_worker import _handle_export_job, _record_terminal_failure
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
    from tldw_Server_API.tests.Files.test_file_export_handoff import PAYLOAD

    mode = os.environ["FILE_HANDOFF_OUTCOME"]
    root = Path(os.environ["FILE_HANDOFF_TMP"])
    engine = os.environ["TLDW_FILE_HANDOFF_ENGINE"]
    url = os.environ["DATABASE_URL"]
    assert await setup_database()  # nosec B101
    await bootstrap_single_user_profile()
    pool = await get_db_pool()
    user = int((await pool.fetchone("SELECT id FROM users ORDER BY id LIMIT 1"))["id"])
    if engine == "postgres":
        cfg = DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=url)
        manager = JobManager(backend="postgres", db_url=url)
    else:
        cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(root / "collections.db"))
        manager = JobManager(root / "jobs.db", backend="sqlite")
    backend = DatabaseBackendFactory.create_backend(cfg)
    db = CollectionsDatabase.from_backend(user, backend)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=user, username="files", is_active=True)
    app.dependency_overrides[get_collections_db_for_user] = lambda: db
    original = FileArtifactsService._register_generated_file_export
    errors = []

    async def lose_ack(self, **kwargs):
        await original(self, **kwargs)
        raise OSError("connection closed after storage registration committed")

    async def run_once():
        sdk = WorkerSDK(
            manager, WorkerConfig(domain="files", queue="default", worker_id="file-retry", retry_backoff_seconds=0)
        )

        async def consume(job):
            try:
                return await _handle_export_job(job)
            except Exception as exc:
                errors.append(exc)
                raise
            finally:
                sdk.stop()

        import asyncio

        await asyncio.wait_for(sdk.run(handler=consume, on_failed=_record_terminal_failure), 5)

    try:
        with (
            patch.object(
                CollectionsDatabase,
                "for_user",
                side_effect=lambda user_id: CollectionsDatabase.from_backend(user_id, backend),
            ),
            patch.object(FileArtifactsService, "_get_jobs_manager", return_value=manager),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://files.test"
            ) as client:
                res = await client.post("/api/v1/files/create", json=PAYLOAD)
                assert res.status_code == 202, res.text  # nosec B101
                artifact = res.json()["artifact"]
                job_id = int(artifact["export"]["job_id"])
                if mode == "superseded":
                    with patch.object(FileArtifactsService, "_register_generated_file_export", lose_ack):
                        await run_once()
                    directory = DatabasePaths.get_user_temp_outputs_dir(user)
                    directory.mkdir(parents=True, exist_ok=True)
                    # A replacement can reuse the old reserved path before it was made downloadable.
                    replaced = "file_" + manager.get_job(job_id)["uuid"] + ".md"
                    (directory / replaced).write_text("updated export")
                    db.update_file_artifact_export(
                        artifact["file_id"], export_status="ready", export_format="md", export_storage_path=replaced
                    )
                    await run_once()
                    await FileArtifactsService(db, user_id=user, job_manager=manager).clean_abandoned_exports()
                    return {
                        "registrations": (await pool.fetchone("SELECT COUNT(*) AS n FROM generated_files"))["n"],
                        "charged_bytes": round(
                            (await pool.fetchone("SELECT storage_used_mb FROM users WHERE id = ?", user))[
                                "storage_used_mb"
                            ]
                            * 1048576
                        ),
                        "replacement": (directory / replaced).read_text(),
                    }
                if mode == "quota":
                    from tldw_Server_API.app.services.storage_quota_service import get_storage_service

                    os.environ["USAGE_QUOTAS_ENABLED"] = "1"
                    storage = await get_storage_service()
                    await storage.set_user_quota(user, 1)
                    await storage.update_usage(user, 1048576)
                    await run_once()
                    usage = await pool.fetchone("SELECT storage_used_mb FROM users WHERE id = ?", user)
                    return {
                        "attempts": len(errors),
                        "retryable": errors[0].retryable,
                        "status": manager.get_job(job_id)["status"],
                        "charged_bytes": round(usage["storage_used_mb"] * 1048576),
                        "registrations": (await pool.fetchone("SELECT COUNT(*) AS n FROM generated_files"))["n"],
                        "files": sum(p.is_file() for p in DatabasePaths.get_user_outputs_dir(user).rglob("*")),
                    }
                if mode in {"exhaust", "soft_delete", "hard_delete"}:
                    from tldw_Server_API.app.core.File_Artifacts import file_artifacts_service as files

                    if mode == "exhaust":
                        with patch.object(files, "install_export_file", side_effect=OSError("storage offline")):
                            for _ in range(4):
                                await run_once()
                                if manager.get_job(job_id)["status"] == "failed":
                                    break
                    else:
                        with patch.object(FileArtifactsService, "_register_generated_file_export", lose_ack):
                            await run_once()
                        assert db.delete_file_artifact(artifact["file_id"], hard=mode == "hard_delete")  # nosec B101
                    # Restart the owner reconciliation with no surviving handler or HTTP request.
                    service = FileArtifactsService(db, user_id=user, job_manager=manager)
                    service.recover_pending_exports()
                    await service.clean_abandoned_exports()
                    await service.clean_abandoned_exports()
                    job = manager.get_job(job_id)
                    return {
                        "registrations": (await pool.fetchone("SELECT COUNT(*) AS n FROM generated_files"))["n"],
                        "charged_bytes": round(
                            (await pool.fetchone("SELECT storage_used_mb FROM users WHERE id = ?", user))[
                                "storage_used_mb"
                            ]
                            * 1048576
                        ),
                        "files": sum(
                            p.is_file()
                            for directory in [
                                DatabasePaths.get_user_outputs_dir(user),
                                DatabasePaths.get_user_temp_outputs_dir(user),
                            ]
                            for p in directory.rglob("*")
                        ),
                        "job_status": job["status"],
                        "attempts": len(errors),
                    }
                renders = []
                original_export = FileArtifactsService._export_sync

                async def render(self, adapter, structured, fmt):
                    from dataclasses import replace

                    renders.append(str(len(renders) + 1).encode())
                    content = renders[-1]
                    if len(renders) == 2:
                        both_started.set()
                    await asyncio.wait_for(both_started.wait(), 4)
                    return replace(await original_export(self, adapter, structured, fmt), content=content)

                if mode == "concurrent":
                    both_started = asyncio.Event()
                    with patch.object(FileArtifactsService, "_export_sync", render):
                        await asyncio.gather(run_once(), _handle_export_job(manager.get_job(job_id)))
                    pending = "pending"
                elif mode == "partial_write":
                    from tldw_Server_API.app.core.File_Artifacts import export_job_storage

                    def break_copy(source, target):
                        target.write(source.read(2))
                        raise OSError("disk full after a partial write")

                    with patch.object(export_job_storage.shutil, "copyfileobj", side_effect=break_copy):
                        await run_once()
                    pending = db.get_file_artifact(artifact["file_id"]).export_status
                    assert not list(DatabasePaths.get_user_temp_outputs_dir(user).glob("*.part"))  # nosec B101
                    with patch.object(
                        FileArtifactsService, "_export_sync", side_effect=AssertionError("retried renderer")
                    ):
                        await run_once()
                elif mode == "admin_retry":
                    from unittest.mock import AsyncMock

                    from tldw_Server_API.app.core.exceptions import FileArtifactsValidationError

                    with patch.object(
                        FileArtifactsService,
                        "_export_sync",
                        AsyncMock(side_effect=FileArtifactsValidationError("validation_errors")),
                    ):
                        await run_once()
                    assert manager.get_job(job_id)["status"] == "failed"  # nosec B101
                    stale = manager.get_job(job_id)
                    assert manager.retry_now_jobs(job_id=job_id, domain="files") == 1  # nosec B101
                    assert db.get_file_artifact(artifact["file_id"]).export_status == "none"  # nosec B101
                    pending = "pending"
                    publish = FileArtifactsService.publish_export_job

                    async def deliver_old_failure(self, intent, adapter, structured):
                        await _record_terminal_failure(stale, RuntimeError("delayed failure callback"))
                        assert db.get_file_artifact(intent.file_id).export_status == "pending"  # nosec B101
                        return await publish(self, intent, adapter, structured)

                    with patch.object(FileArtifactsService, "publish_export_job", deliver_old_failure):
                        await run_once()
                else:
                    with patch.object(FileArtifactsService, "_register_generated_file_export", lose_ack):
                        await run_once()
                    pending = db.get_file_artifact(artifact["file_id"]).export_status
                    await run_once()
                row = db.get_file_artifact(artifact["file_id"])
                result = await client.get(f"/api/v1/files/{row.id}/export", params={"format": "md"})
                if result.status_code != 200:
                    import traceback

                    chain = []
                    for failure in errors:
                        while failure is not None:
                            chain.append(
                                (
                                    type(failure).__name__,
                                    getattr(failure, "sqlstate", None),
                                    [(f.name, f.lineno) for f in traceback.extract_tb(failure.__traceback__)[-6:]],
                                )
                            )
                            failure = failure.__cause__ or failure.__context__
                    return {
                        "error": "unpublished",
                        "pending": pending,
                        "row": row.export_status,
                        "job": manager.get_job(job_id)["status"],
                        "worker_exceptions": chain,
                    }
                await _handle_export_job(manager.get_job(job_id))
                ledger = await pool.fetchone("SELECT count(*) AS n FROM generated_files WHERE user_id = ?", user)
                usage = await pool.fetchone("SELECT storage_used_mb FROM users WHERE id = ?", user)
                from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

                registration = await pool.fetchone("SELECT expires_at FROM generated_files WHERE user_id = ?", user)
                return {
                    "expiry_matches": parse_iso_utc(registration["expires_at"]).replace(microsecond=0)
                    == parse_iso_utc(row.export_expires_at),
                    "retryable": errors[0].retryable if errors else None,
                    "renders": len(renders),
                    "same_bytes": result.content in renders
                    and any(
                        p.is_file() and p.read_bytes() == result.content
                        for p in DatabasePaths.get_user_outputs_dir(user).rglob("*")
                    ),
                    "pending_after_uncertain_charge": pending,
                    "job_status": manager.get_job(job_id)["status"],
                    "registrations": ledger["n"],
                    "charged_bytes": round(float(usage["storage_used_mb"]) * 1048576),
                    "served_bytes": len(result.content),
                    "stored_file_count": sum(p.is_file() for p in DatabasePaths.get_user_outputs_dir(user).rglob("*")),
                    "temp_file_count": sum(
                        p.is_file() for p in DatabasePaths.get_user_temp_outputs_dir(user).rglob("*")
                    ),
                }
    finally:
        if engine == "postgres":
            backend.get_pool().close_all()
        await reset_db_pool()
