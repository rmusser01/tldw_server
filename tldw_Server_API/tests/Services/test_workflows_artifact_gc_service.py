import asyncio
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.services import workflows_artifact_gc_service as service

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.binds: list[dict[str, Any]] = []

    def bind(self, **kwargs: Any):
        self.binds.append(kwargs)
        return self

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.infos.append(message.format(*args) if args else message)

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(message.format(*args) if args else message)


async def _run_one_gc_iteration(monkeypatch: pytest.MonkeyPatch, db: Any, logger: _LoggerStub) -> None:
    stop_event = asyncio.Event()
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_INTERVAL_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_RETENTION_DAYS", "1")
    monkeypatch.setattr(service, "logger", logger)
    # The test owns this instance and inspects it after the cycle.
    monkeypatch.setattr(db, "close", lambda: None, raising=False)
    if not hasattr(db, "backend"):
        db.backend = None
    monkeypatch.setattr(service.maintenance, "get_content_backend_instance", lambda: object())
    monkeypatch.setattr(service.maintenance, "create_workflows_database", lambda backend: db)

    async def _fake_wait_for(awaitable: Any, timeout: float) -> None:
        if hasattr(awaitable, "close"):
            awaitable.close()
        stop_event.set()

    monkeypatch.setattr(service.asyncio, "wait_for", _fake_wait_for)

    await service.run_workflows_artifact_gc_worker(stop_event)


@pytest.mark.asyncio
async def test_file_delete_failure_log_is_sanitized(monkeypatch, tmp_path):
    artifact_path = tmp_path / "artifact-secret-token.txt"
    artifact_path.write_text("content", encoding="utf-8")

    class _FakeDB:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def list_artifacts_older_than(self, _cutoff_iso: str, **page: Any) -> list[dict[str, str]]:
            return [{"artifact_id": "artifact-file-id", "uri": f"file://{artifact_path}"}]

        def clean_expired_artifact(self, artifact_id, cutoff, uri, unlink):
            unlink()
            self.deleted.append(artifact_id)
            return True, True

    def _fail_unlink(self: Path) -> None:
        raise OSError(f"cannot unlink {artifact_path} with sk-live-artifact-token")

    logger = _LoggerStub()
    db = _FakeDB()
    monkeypatch.setattr(Path, "unlink", _fail_unlink)

    await _run_one_gc_iteration(monkeypatch, db, logger)

    assert db.deleted == []
    assert "Artifact GC: failed to delete artifact file" in logger.warnings
    assert "Artifact GC: failed to append workflow evidence" not in logger.warnings
    assert {"error_type": "OSError"} in logger.binds
    assert logger.binds == [{"error_type": "OSError"}]
    rendered = "\n".join(logger.infos + logger.warnings)
    assert str(artifact_path) not in rendered
    assert "sk-live-artifact-token" not in rendered
    assert "cannot unlink" not in rendered


@pytest.mark.asyncio
async def test_per_artifact_failure_log_is_sanitized(monkeypatch):
    class _FakeDB:
        def list_artifacts_older_than(self, _cutoff_iso: str, **page: Any) -> list[dict[str, str]]:
            return [{"artifact_id": "artifact-secret-id", "uri": ""}]

        def clean_expired_artifact(self, artifact_id, cutoff, uri, unlink):
            raise RuntimeError(f"delete failed for {artifact_id} at /tmp/workflows-artifact-secret")

    logger = _LoggerStub()

    await _run_one_gc_iteration(monkeypatch, _FakeDB(), logger)

    assert logger.warnings == ["Artifact GC: error deleting artifact"]
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    rendered = "\n".join(logger.infos + logger.warnings)
    assert "artifact-secret-id" not in rendered
    assert "/tmp/workflows-artifact-secret" not in rendered
    assert "delete failed" not in rendered


@pytest.mark.asyncio
async def test_outer_loop_failure_log_is_sanitized(monkeypatch):
    class _FakeDB:
        def list_artifacts_older_than(self, _cutoff_iso: str, **page: Any) -> list[dict[str, str]]:
            raise RuntimeError("artifact list failed at /tmp/workflows-gc-loop-secret")

    logger = _LoggerStub()

    await _run_one_gc_iteration(monkeypatch, _FakeDB(), logger)

    assert logger.warnings == ["Artifact GC loop error"]
    assert logger.binds[-1] == {"error_type": "RuntimeError"}
    rendered = "\n".join(logger.infos + logger.warnings)
    assert "/tmp/workflows-gc-loop-secret" not in rendered
    assert "artifact list failed" not in rendered


@pytest.mark.parametrize("storage", ["sqlite", "postgres"])
@pytest.mark.parametrize("absent_on_retry", [False, True])
@pytest.mark.asyncio
async def test_expired_workflow_file_is_hidden_and_retried_after_unlink_failure(
    storage,
    absent_on_retry,
    request,
    monkeypatch,
    tmp_path,
):
    from types import SimpleNamespace

    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import workflows
    from tldw_Server_API.app.core.DB_Management import Workflows_DB
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if storage == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = Workflows_DB.WorkflowsDatabase(db_path=str(tmp_path / "workflows.db"), backend=backend)
    try:
        monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_ENABLED", "true")
        monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2000-01-01T00:00:00+00:00")
        db.create_run(run_id="run", tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
        path = tmp_path / "report.txt"
        path.write_bytes(b"report")
        db.add_artifact(
            artifact_id="report",
            tenant_id="default",
            run_id="run",
            step_run_id=None,
            type="text",
            uri=path.as_uri(),
            mime_type="text/plain",
            metadata={"workdir": str(tmp_path)},
        )
        logger = _LoggerStub()
        unlink = Path.unlink

        def deny(self, *args, **kwargs):
            if self == path:
                raise PermissionError("private path")
            return unlink(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", deny)
            await _run_one_gc_iteration(patch, db, logger)
            assert path.exists()
            assert [row["artifact_id"] for row in db.list_artifacts_older_than("2020-01-01")] == ["report"]
            assert db.get_artifact("report") is None
            assert db.list_artifacts_for_run("run") == []
            with pytest.raises(HTTPException) as single:
                await workflows.download_artifact("report", current_user=SimpleNamespace(id="1"), db=db, request=None)
            assert single.value.status_code == 404
            with pytest.raises(HTTPException) as denied:
                await workflows.download_run_artifacts_zip("run", current_user=SimpleNamespace(id="1"), db=db)
            assert denied.value.status_code == 404
            assert not db.get_events("run", types=["artifact_gc"])
        if absent_on_retry:
            path.unlink()
        await _run_one_gc_iteration(monkeypatch, db, logger)
        await _run_one_gc_iteration(monkeypatch, db, logger)
        assert not path.exists()
        assert db.list_artifacts_older_than("2020-01-01") == []
        events = db.get_events("run", types=["artifact_gc"])
        assert len(events) == 1
        assert events[0]["payload_json"]["file_deleted"] is (not absent_on_retry)
    finally:
        db.close()


def test_clean_expired_artifact_holds_sqlite_conn_guard_across_unlink(monkeypatch, tmp_path):
    import threading

    from tldw_Server_API.app.core.DB_Management import Workflows_DB

    db = Workflows_DB.WorkflowsDatabase(db_path=str(tmp_path / "workflows.db"), backend=None)
    try:
        monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2000-01-01T00:00:00+00:00")
        db.create_run(run_id="run", tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
        path = tmp_path / "report.txt"
        path.write_bytes(b"report")
        db.add_artifact(
            artifact_id="report",
            tenant_id="default",
            run_id="run",
            step_run_id=None,
            type="text",
            uri=path.as_uri(),
            mime_type="text/plain",
            metadata={"workdir": str(tmp_path)},
        )

        acquired_during_unlink: list[bool] = []

        def probe_lock_from_other_thread() -> None:
            acquired = db._conn_lock.acquire(blocking=False)
            if acquired:
                db._conn_lock.release()
            acquired_during_unlink.append(acquired)

        def fail_unlink() -> None:
            worker = threading.Thread(target=probe_lock_from_other_thread)
            worker.start()
            worker.join(timeout=5)
            raise PermissionError("simulated unlink failure")

        with pytest.raises(PermissionError):
            db.clean_expired_artifact("report", "2020-01-01", path.as_uri(), fail_unlink)

        assert acquired_during_unlink == [False]
        assert [row["artifact_id"] for row in db.list_artifacts_older_than("2020-01-01")] == ["report"]

        # Verify the lock is released after transaction rollback.
        acquired_after: list[bool] = []

        def probe_after() -> None:
            acquired = db._conn_lock.acquire(blocking=False)
            if acquired:
                db._conn_lock.release()
            acquired_after.append(acquired)

        worker = threading.Thread(target=probe_after)
        worker.start()
        worker.join(timeout=5)
        assert acquired_after == [True]
    finally:
        db.close()
