from __future__ import annotations

import asyncio
import json
from pathlib import Path
from threading import Event

import pytest

from tldw_Server_API.app.core.CodeGraph import jobs_worker
from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.jobs import (
    CODEGRAPH_INDEX_JOB_TYPE,
    build_codegraph_index_job_payload,
    enqueue_codegraph_index_job,
)
from tldw_Server_API.app.core.CodeGraph.jobs_worker import handle_codegraph_index_job
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.models import WorkspaceResolution
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository
from tldw_Server_API.app.core.exceptions import CodeGraphJobError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerLeaseLost


@pytest.fixture(autouse=True)
def _worker_index_base_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEGRAPH_JOBS_INDEX_BASE_DIR", str(tmp_path / "indexes"))


def _resolution(tmp_path: Path) -> WorkspaceResolution:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    return WorkspaceResolution(
        workspace_root=workspace_root,
        workspace_key="ws_test",
        index_db_path=tmp_path / "indexes" / "ws_test" / "codegraph.db",
        workspace_id="workspace-1",
        source="test",
    )


def _payload(
    tmp_path: Path,
    *,
    operation: str,
    index_db_path: Path | None = None,
) -> dict[str, object]:
    resolution = _resolution(tmp_path)
    if index_db_path is not None:
        resolution = WorkspaceResolution(
            workspace_root=resolution.workspace_root,
            workspace_key=resolution.workspace_key,
            index_db_path=index_db_path,
            workspace_id=resolution.workspace_id,
            source=resolution.source,
        )
    settings = CodeGraphSettings.from_mapping({"index_base_dir": str(tmp_path / "indexes")})
    return build_codegraph_index_job_payload(
        resolution=resolution,
        settings=settings,
        operation=operation,
        force=True,
        languages=["python"],
        max_files=10,
    )


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_indexes_workspace(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")
    workspace_root = Path(str(payload["workspace_root"]))
    (workspace_root / "app.py").write_text(
        "def helper():\n    return 1\n",
        encoding="utf-8",
    )

    result = await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    repo = CodeGraphRepository(Path(str(payload["index_db_path"])))
    assert result["status"] == "complete"
    assert result["workspace_key"] == "ws_test"
    assert result["counters"]["files_indexed"] == 1
    assert repo.find_node_by_symbol("helper") is not None


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_syncs_workspace(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="sync")
    workspace_root = Path(str(payload["workspace_root"]))
    (workspace_root / "app.py").write_text("value = 1\n", encoding="utf-8")

    result = await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert result["status"] == "complete"
    assert result["operation"] == "sync"
    assert result["counters"]["files_indexed"] == 1

    warm = await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})
    assert warm["counters"]["files_unchanged"] == 1
    assert warm["counters"]["files_indexed"] == 0
    rebuilt = await handle_codegraph_index_job({
        "job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": {**payload, "operation": "index", "force": True},
    })
    assert rebuilt["counters"]["files_indexed"] == 1


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_wraps_indexer_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload(tmp_path, operation="index")

    class _ExplodingIndexer:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def index_workspace(self, *_args, **_kwargs):
            raise RuntimeError("indexer exploded")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.CodeGraph.jobs_worker.CodeGraphIndexer",
        _ExplodingIndexer,
    )

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "codegraph_job_execution_failed" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_unsupported_job_type(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": "other", "payload": payload})

    assert excinfo.value.retryable is False
    assert "unsupported job_type" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_missing_operation(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")
    del payload["operation"]

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "unsupported operation: <missing>" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_unsupported_operation(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")
    payload["operation"] = "watch"

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "unsupported operation: watch" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_missing_paths(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")
    del payload["workspace_root"]

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "missing workspace_root" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_unsafe_index_path(tmp_path: Path) -> None:
    payload = _payload(
        tmp_path,
        operation="index",
        index_db_path=tmp_path / "outside" / "codegraph.db",
    )

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "index_db_path_outside_index_base" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_spoofed_payload_index_base(tmp_path: Path) -> None:
    payload = _payload(tmp_path, operation="index")
    settings_payload = payload["settings"]
    assert isinstance(settings_payload, dict)
    settings = dict(settings_payload)
    settings["index_base_dir"] = "/"
    payload["settings"] = settings

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "index_base_dir_mismatch" in str(excinfo.value)


@pytest.mark.asyncio
async def test_codegraph_jobs_worker_rejects_index_base_as_database_path(tmp_path: Path) -> None:
    payload = _payload(
        tmp_path,
        operation="index",
        index_db_path=tmp_path / "indexes",
    )

    with pytest.raises(CodeGraphJobError) as excinfo:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})

    assert excinfo.value.retryable is False
    assert "index_db_path_outside_index_base" in str(excinfo.value)


def _enqueue(tmp_path, monkeypatch, *, force=False):
    """Exercise the same queued payload, lease and local SQLite repository as the worker."""
    ws = _resolution(tmp_path)
    settings = CodeGraphSettings(index_base_dir=tmp_path / "indexes")
    jobs = JobManager(tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: jobs)
    enqueue_codegraph_index_job(
        jm=jobs, resolution=ws, settings=settings, operation="index" if force else "sync",
        force=force, languages=None, max_files=None, owner_user_id="7",
    )
    return ws, settings, jobs


def _acquire(jobs):
    return jobs.acquire_next_job(domain="codegraph", queue="default", lease_seconds=120, worker_id="local")


@pytest.mark.asyncio
async def test_background_job_indexes_over_foreground_limit_in_units(tmp_path, monkeypatch):
    ws, settings, jobs = _enqueue(tmp_path, monkeypatch)
    for n in range(501):
        (ws.workspace_root / f"part_{n:03}.py").write_text(f"def helper_{n}(): pass\n", encoding="utf-8")
    (ws.workspace_root / "part_000.py").write_text(
        "from part_500 import helper_500\ndef first(): helper_500()\n", encoding="utf-8"
    )
    repo = CodeGraphRepository(ws.index_db_path)
    foreground = CodeGraphIndexer(settings=settings, registry=CodeGraphLanguageRegistry())
    refused = foreground.sync_workspace(ws.workspace_root, ws.workspace_key, repo, languages=None, max_files=None)
    assert refused.status == "index_too_large_for_foreground"
    assert repo.counts()["files"] == 0

    progress = []
    publish = jobs.update_job_progress

    def observe(job_id, **kwargs):
        accepted = publish(job_id, **kwargs)
        if accepted:
            row = jobs.get_job(job_id)
            progress.append((row["progress_percent"], repo.counts()["files"]))
        return accepted

    monkeypatch.setattr(jobs, "update_job_progress", observe)
    result = await handle_codegraph_index_job(_acquire(jobs))
    assert result["status"] == "complete"
    assert result["counters"]["files_indexed"] == repo.counts()["files"] == 501
    assert result["counters"]["cross_file_calls_resolved"] == 1
    checkpoints = [count for percent, count in progress if 0 < percent < 100 and 0 < count < 501]
    assert len(checkpoints) >= 3
    assert max(b - a for a, b in zip([0, *checkpoints], [*checkpoints, 501], strict=True)) <= 128
    assert repo.last_index_run().mode == "background_sync"


@pytest.mark.asyncio
async def test_lost_delivery_retries_force_rebuild_with_validated_receipts(tmp_path, monkeypatch):
    ws, settings, jobs = _enqueue(tmp_path, monkeypatch, force=True)
    for n in range(130):
        (ws.workspace_root / f"part_{n:03}.py").write_text(f"def helper_{n}(): pass\n", encoding="utf-8")
    repo = CodeGraphRepository(ws.index_db_path)
    # A force operation must also rebuild files whose old receipts predate this job.
    foreground = CodeGraphIndexer(settings=settings, registry=CodeGraphLanguageRegistry())
    foreground.index_workspace(ws.workspace_root, ws.workspace_key, repo, force=True, languages=None, max_files=None)
    (ws.workspace_root / "part_129.py").unlink()
    first = _acquire(jobs)
    update = jobs.update_job_progress

    def revoke_after_unit(job_id, **kwargs):
        ok = update(job_id, **kwargs)
        if ok and kwargs["progress_percent"] > 0:
            assert jobs.release_job(job_id, lease_id=first["lease_id"], worker_id="local", enforce=True)
            return False
        return ok

    monkeypatch.setattr(jobs, "update_job_progress", revoke_after_unit)
    with pytest.raises(WorkerLeaseLost):
        await handle_codegraph_index_job(first)
    assert repo.counts()["files"] == 130
    assert repo.last_index_run().status != "complete"
    next_attempt = _acquire(jobs)
    assert next_attempt["id"] == first["id"] and next_attempt["lease_id"] != first["lease_id"]
    completed = json.loads(next_attempt["progress_message"])["files_processed"]
    assert completed == 128
    (ws.workspace_root / "part_000.py").write_text("def changed(): pass\n", encoding="utf-8")
    monkeypatch.setattr(jobs, "update_job_progress", update)
    result = await handle_codegraph_index_job(next_attempt)
    assert result["counters"]["files_unchanged"] == completed - 1
    assert result["counters"]["files_indexed"] == 2
    assert repo.counts()["files"] == 129
    assert repo.find_node_by_symbol("changed") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "value"), [("MAX_FILES", "1"), ("MAX_BYTES", "10")])
async def test_worker_policy_refusal_is_terminal_and_not_overridden_by_payload(tmp_path, monkeypatch, limit, value):
    payload = _payload(tmp_path, operation="sync")
    monkeypatch.setenv(f"CODEGRAPH_JOBS_{limit}", value)
    for n in range(2):
        (tmp_path / "workspace" / f"part{n}.py").write_text("value = 1\n", encoding="utf-8")
    with pytest.raises(CodeGraphJobError, match="index_too_large_for_background") as failure:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})
    assert not failure.value.retryable
    repo = CodeGraphRepository(Path(str(payload["index_db_path"])))
    assert repo.counts()["files"] == 0
    assert repo.last_index_run().status == "index_too_large_for_background"


@pytest.mark.asyncio
@pytest.mark.parametrize("force", [True, False])
async def test_worker_timeout_is_retryable_and_retains_only_committed_files(tmp_path, monkeypatch, force):
    ws, _, jobs = _enqueue(tmp_path, monkeypatch, force=force)
    for name in ("a.py", "b.py"):
        (ws.workspace_root / name).write_text("def f(): pass\n", encoding="utf-8")
    job = _acquire(jobs)
    assert job["max_retries"] > 0
    now = 0.0
    extract = CodeGraphIndexer._extract

    def slow_extract(self, *args, **kwargs):
        nonlocal now
        now += 2
        return extract(self, *args, **kwargs)

    monkeypatch.setenv("CODEGRAPH_JOBS_MAX_SECONDS", "1")
    monkeypatch.setattr(CodeGraphIndexer, "_extract", slow_extract)
    monkeypatch.setattr(jobs_worker, "CodeGraphIndexer", lambda **kw: CodeGraphIndexer(**kw, monotonic=lambda: now))
    with pytest.raises(CodeGraphJobError, match="index_timed_out_for_background") as failure:
        await handle_codegraph_index_job(job)
    assert failure.value.retryable
    repo = CodeGraphRepository(ws.index_db_path)
    assert repo.counts()["files"] == 1
    assert repo.last_index_run().status == "index_timed_out_for_background"
    assert jobs.fail_job(job["id"], error=str(failure.value), retryable=True, backoff_seconds=0,
                         worker_id="local", lease_id=job["lease_id"], enforce=True)
    monkeypatch.setattr(CodeGraphIndexer, "_extract", extract)
    resumed = await handle_codegraph_index_job(_acquire(jobs))
    assert resumed["status"] == "complete"
    assert resumed["counters"]["files_unchanged"] == resumed["counters"]["files_indexed"] == 1


@pytest.mark.asyncio
async def test_worker_cancellation_drains_current_extractor_before_return(tmp_path, monkeypatch):
    ws, _, jobs = _enqueue(tmp_path, monkeypatch)
    (ws.workspace_root / "a.py").write_text("def first(): pass\n", encoding="utf-8")
    started = Event()
    resume = Event()
    extract = CodeGraphIndexer._extract

    def hold_extraction(self, *args, **kwargs):
        started.set()
        assert resume.wait(10)
        return extract(self, *args, **kwargs)

    monkeypatch.setattr(CodeGraphIndexer, "_extract", hold_extraction)
    job = asyncio.create_task(handle_codegraph_index_job(_acquire(jobs)))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        job.cancel()
        await asyncio.sleep(0)
        assert not job.done()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await job
    repo = CodeGraphRepository(ws.index_db_path)
    assert repo.last_index_run().status == "interrupted"
    assert repo.counts()["files"] == 0


@pytest.mark.asyncio
async def test_worker_detects_late_resolution_even_on_final_unit(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.CodeGraph.resolver import CodeGraphReferenceResolver

    payload = _payload(tmp_path, operation="index")
    (tmp_path / "workspace" / "item.py").write_text("x = 1\n", encoding="utf-8")
    now = 0
    resolve = CodeGraphReferenceResolver.resolve

    def late_resolution(self, **kwargs):
        nonlocal now
        result = resolve(self, **kwargs)
        now += 2
        return result

    monkeypatch.setenv("CODEGRAPH_JOBS_MAX_SECONDS", "1")
    monkeypatch.setattr(CodeGraphReferenceResolver, "resolve", late_resolution)
    monkeypatch.setattr(jobs_worker, "CodeGraphIndexer", lambda **kw: CodeGraphIndexer(**kw, monotonic=lambda: now))
    with pytest.raises(CodeGraphJobError, match="index_timed_out_for_background") as failure:
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})
    assert failure.value.retryable


@pytest.mark.asyncio
async def test_background_byte_budget_is_independent_and_preserves_explicit_file_limit(tmp_path):
    payload = _payload(tmp_path, operation="sync")
    payload["max_files"] = 1
    for name in ("a.py", "b.py"):
        with (tmp_path / "workspace" / name).open("wb") as fp:
            fp.truncate(26_000_000)
    with pytest.raises(CodeGraphJobError, match="index_too_large_for_background"):
        await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})
    payload["max_files"] = None
    result = await handle_codegraph_index_job({"job_type": CODEGRAPH_INDEX_JOB_TYPE, "payload": payload})
    assert result["status"] == "complete"
    assert result["counters"]["files_too_large"] == 2
