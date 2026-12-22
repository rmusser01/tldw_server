import asyncio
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
    with monkeypatch.context() as patch:
        patch.setenv("WORKFLOWS_ARTIFACT_GC_INTERVAL_SEC", "1")
        patch.setenv("WORKFLOWS_ARTIFACT_RETENTION_DAYS", "1")
        patch.setattr(service, "logger", logger)
        # The test owns this instance and inspects it after the cycle.
        patch.setattr(db, "close", lambda: None, raising=False)
        if not hasattr(db, "backend"):
            patch.setattr(db, "backend", None, raising=False)
        patch.setattr(service.maintenance, "get_content_backend_instance", lambda: object())
        patch.setattr(service.maintenance, "create_workflows_database", lambda backend: db)

        async def _fake_wait_for(awaitable: Any, timeout: float) -> None:
            if hasattr(awaitable, "close"):
                awaitable.close()
            stop_event.set()

        patch.setattr(service.asyncio, "wait_for", _fake_wait_for)

        await service.run_workflows_artifact_gc_worker(stop_event)


@pytest.mark.asyncio
async def test_file_delete_failure_log_is_sanitized(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
    (tmp_path / "step").mkdir()
    artifact_path = tmp_path / "step" / "artifact-secret-token.txt"
    artifact_path.write_text("content", encoding="utf-8")

    class _FakeDB:
        def __init__(self) -> None:
            self.deleted: list[str] = []

        def list_artifacts_older_than(self, _cutoff_iso: str, **page: Any) -> list[dict[str, str]]:
            return [{"artifact_id": "artifact-file-id", "gc_step": "step", "uri": f"file://{artifact_path}"}]

        def clean_expired_artifact(self, artifact_id, cutoff, uri, unlink, *, observed):
            unlink()
            self.deleted.append(artifact_id)
            return True, True

    def _fail_unlink(path) -> None:
        raise OSError(f"cannot unlink {artifact_path} with sk-live-artifact-token")

    logger = _LoggerStub()
    db = _FakeDB()
    monkeypatch.setattr(service, "_unlink_regular_file", _fail_unlink)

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

        def clean_expired_artifact(self, artifact_id, cutoff, uri, unlink, *, observed):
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
        monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
        db.create_step_run(
            step_run_id="step", tenant_id="default", run_id="run", step_id="out", name="out", step_type="pdf",
        )
        (tmp_path / "step").mkdir()
        path = tmp_path / "step" / "report.txt"
        path.write_bytes(b"report")
        db.add_artifact(
            artifact_id="report",
            tenant_id="default",
            run_id="run",
            step_run_id="step",
            type="text",
            uri=path.as_uri(),
            mime_type="text/plain",
            metadata={"workdir": str(tmp_path)},
        )
        logger = _LoggerStub()
        unlink = service._unlink_regular_file

        def deny(self, *args, **kwargs):
            if self == path:
                raise PermissionError("private path")
            return unlink(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(service, "_unlink_regular_file", deny)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["sqlite", "postgres"])
@pytest.mark.parametrize("setting", ["WORKFLOWS_ARTIFACTS_DIR", "WORKFLOWS_ARTIFACT_DIR"])
async def test_gc_checks_persisted_step_ownership(storage, setting, request, monkeypatch, tmp_path):
    """Adapter metadata cannot grant ownership of sibling or external files."""
    import json

    from tldw_Server_API.app.core.DB_Management import Workflows_DB
    from tldw_Server_API.app.core.Workflows.adapters._common import resolve_artifacts_dir

    backend = request.getfixturevalue("pg_restricted_backend") if storage == "postgres" else None
    path = str(tmp_path / "workflows.db")
    monkeypatch.delenv("WORKFLOWS_ARTIFACTS_DIR", raising=False)
    monkeypatch.setenv(setting, str(tmp_path / "custom"))
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path / "temporary"))
    monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2000-01-01T00:00:00+00:00")
    db = Workflows_DB.WorkflowsDatabase(db_path=path, backend=backend)
    for run in ("first", "second"):
        db.create_run(run_id=run, tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
        db.create_step_run(
            step_run_id=f"{run}:output:123", run_id=run, tenant_id="default",
            step_id="output", name="output", step_type="media_ingest",
        )
    step = "first:output:123"
    managed = resolve_artifacts_dir(step)
    other = resolve_artifacts_dir("second:output:123")
    outside = tmp_path / "outside-secret"
    ingest = tmp_path / "temporary" / "workflows" / "ingest_123_0"
    for folder in (managed, other, outside, ingest):
        folder.mkdir(parents=True)
    db.update_step_subprocess(step_run_id=step, workdir=str(ingest))
    (managed / "redirect").symlink_to(outside, target_is_directory=True)
    (managed / "alias").symlink_to(outside / "external.txt")
    files = {
        "owned": managed / "owned.txt",
        "download": ingest / "download.wav",
        "external": outside / "external.txt",
        "linked": managed / "redirect" / "linked.txt",
        "alias": managed / "alias",
        "sibling": other / "untouched.txt",
        "legacy": managed / "no-step.txt",
        "mismatch": other / "wrong-run.txt",
        "traversal": managed / ".." / other.name / "traversal.txt",
        "missing": managed / "gone.txt",
    }
    for key, file in files.items():
        if key not in ("missing", "alias"):
            file.write_bytes(b"example")
        db.add_artifact(
            artifact_id=key, tenant_id="default", run_id="first",
            step_run_id=None if key == "legacy" else "second:output:123" if key == "mismatch" else step,
            type="download" if key == "download" else "text", uri=f"file://{file}",
            metadata={"workdir": str(file.parent)},
        )
    db.add_artifact(
        artifact_id="remote", tenant_id="default", run_id="first", step_run_id=step,
        type="text", uri="https://example.invalid/private-link",
    )
    if backend is None:
        db.close()
    db = Workflows_DB.WorkflowsDatabase(db_path=path, backend=backend)
    try:
        logger = _LoggerStub()
        for _ in range(2):
            await _run_one_gc_iteration(monkeypatch, db, logger)
        assert {key for key, file in files.items() if file.exists()} == files.keys() - {"owned", "download", "missing"}
        assert files["alias"].is_symlink()
        assert db.list_artifacts_older_than("2020-01-01") == []
        events = [row["payload_json"] for row in db.get_events("first", types=["artifact_gc"])]
        assert len(events) == len(files) + 1
        assert {row["artifact_id"] for row in events if row["file_deleted"]} == {"owned", "download"}
        by_id = {row["artifact_id"]: row["file_outcome"] for row in events}
        assert by_id["missing"] == "missing"
        assert by_id["legacy"] == "unverified"
        assert by_id["remote"] == "reference_only"
        evidence = json.dumps([events, logger.warnings, logger.infos])
        assert str(tmp_path) not in evidence and "private-link" not in evidence
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["sqlite", "postgres"])
async def test_gc_skips_replaced_reference_at_same_uri(storage, request, monkeypatch, tmp_path):
    """A scan cannot authorize unlink for a later owner at the same timestamp."""
    from tldw_Server_API.app.core.DB_Management import Workflows_DB

    backend = request.getfixturevalue("pg_restricted_backend") if storage == "postgres" else None
    monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2000-01-01T00:00:00+00:00")
    monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
    output = tmp_path / "original" / "output.txt"
    output.parent.mkdir()
    output.write_text("keep", encoding="utf-8")
    db = Workflows_DB.WorkflowsDatabase(db_path=str(tmp_path / "gc.db"), backend=backend)
    try:
        db.create_run(run_id="run", tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
        db.create_step_run(
            step_run_id="original", run_id="run", tenant_id="default",
            step_id="output", name="output", step_type="media_ingest",
        )
        cutoff = "2020-01-01"

        def register(kind: str) -> None:
            db.add_artifact(
                artifact_id="output", tenant_id="default", run_id="run",
                step_run_id="original", type=kind, uri=f"file://{output}",
            )

        register("text")
        scanned, = db.list_artifacts_older_than(cutoff)
        db.delete_artifact("output")
        register("external")
        assert service._retire_artifact(db, scanned, cutoff) is None
        assert output.exists()
        replacement, = db.list_artifacts_older_than(cutoff)
        assert replacement["type"] == "external"
        db.delete_artifact("output")
        db.add_artifact(
            artifact_id="output", tenant_id="default", run_id="run",
            step_run_id=None, type="text", uri=f"file://{output}",
        )
        assert service._retire_artifact(db, scanned, cutoff) is None
        await _run_one_gc_iteration(monkeypatch, db, _LoggerStub())
        assert output.exists()
        assert db.list_artifacts_older_than(cutoff) == []
        event, = db.get_events("run", types=["artifact_gc"])
        assert event["payload_json"]["file_outcome"] == "unverified"
    finally:
        db.close()


@pytest.mark.parametrize("storage", ["sqlite", "postgres"])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("other_step", [False, True])
def test_gc_preserves_file_referenced_by_newer_artifact(storage, alias, other_step, request, monkeypatch, tmp_path):
    """Expiry of one row must not remove a newer artifact at the same path."""
    from tldw_Server_API.app.core.DB_Management import Workflows_DB

    backend = request.getfixturevalue("pg_restricted_backend") if storage == "postgres" else None
    monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
    output = tmp_path / "original" / "output_100%!.txt"
    output.parent.mkdir()
    output.write_text("keep", encoding="utf-8")
    db = Workflows_DB.WorkflowsDatabase(db_path=str(tmp_path / "gc.db"), backend=backend)
    try:
        db.create_run(run_id="run", tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
        db.create_step_run(
            step_run_id="original", run_id="run", tenant_id="default",
            step_id="output", name="output", step_type="media_ingest",
        )
        if other_step:
            db.create_step_run(
                step_run_id="copy", run_id="run", tenant_id="default",
                step_id="copy", name="copy", step_type="media_ingest",
            )
        for artifact_id, created in (("expired", "2000-01-01"), ("current", "2025-01-01")):
            monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda value=created: value)
            path = str(output)
            if alias and artifact_id == "current":
                path = f"{output.parent}/./{output.name}"
            db.add_artifact(
                artifact_id=artifact_id, tenant_id="default", run_id="run",
                step_run_id="copy" if other_step and artifact_id == "current" else "original",
                type="text", uri=f"file://{path}",
            )
        scanned, = db.list_artifacts_older_than("2020-01-01")
        service._retire_artifact(db, scanned, "2020-01-01")
        current, = db.list_artifacts_older_than("2030-01-01")
        assert current["artifact_id"] == "current"
        assert output.is_file()
        assert output.read_text(encoding="utf-8") == "keep"
        service._retire_artifact(db, current, "2030-01-01")
        # A second step may reference the original file but cannot unlink it.
        assert output.exists() is other_step
    finally:
        db.close()
