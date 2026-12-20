"""Measure bounded Studio scoring with real storage, dispatch and inference stubbed.

Run with -s for measurements. TLDW_PS_SQLITE_WAL=1 also samples SQLite journal
traffic for one checkpoint. SQL bytes count UTF-8 JSON crossing the bootstrap
state boundary, excluding driver overhead, run evidence and database internals.
"""

import json
import tracemalloc
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import OptimizationCreate
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import ACTOR, MODEL, launch, preview
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_worker import process

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.asyncio]

MIB = 1024 * 1024
PAIRED_SAMPLE = 20


def _selection(db: PromptStudioDatabase) -> dict:
    """Keep the task distinct and short while freezing a large multilingual case revision."""
    project = db.create_project("Scale", user_id="7")["id"]
    original = db.create_prompt(project, "Owner", user_prompt="Review {{q}}")
    rewrite = db.create_prompt_version(original["id"], user_prompt="Who owns {{q}}?", change_description="Clarify")
    ids = []
    with db.transaction():
        for index in range(1000):
            inputs = {"q": str(index), "context": "字" * 2490}
            case = db.create_reviewed_case(
                project,
                {"name": str(index), "inputs": inputs, "expected_outputs": {"response": "Secret answer"}},
                {
                    "grading_mode": "exact_response",
                    "source_prompt_id": original["id"],
                    "capture_uuid": str(uuid4()),
                    "observed_output": "John",
                    "run_inputs": inputs,
                    "provider": "local",
                    "model": "test",
                },
                creator="7",
                limit=1000,
            )
            ids.append(case["id"])
    return {
        "project_id": project,
        "initial_prompt_id": original["id"],
        "rewrite_prompt_id": rewrite["id"],
        "test_case_ids": ids,
        "target_metric": "aggregate_score",
        "model_config": MODEL,
    }


async def _launch_paired(db: PromptStudioDatabase, data: dict) -> int:
    """Use the same 1,000 frozen revisions, grader and model on the original paired path."""
    request = OptimizationCreate(
        project_id=data["project_id"],
        initial_prompt_id=data["initial_prompt_id"],
        test_case_ids=data["test_case_ids"],
        optimization_config={
            "optimizer_type": "bootstrap",
            "target_metric": "aggregate_score",
            "model_config": MODEL,
        },
    )
    plan = (await api.preview_bootstrap(optimization_data=request, db=db, user_context=ACTOR, _=True)).data
    assert len(plan["held_out_ids"]) == 200
    request.preview_digest = plan["digest"]
    receipt = await api.create_optimization(
        optimization_data=request,
        db=db,
        _=True,
        security_config={},
        request=Request({"type": "http", "headers": []}),
        user_context=ACTOR,
        idempotency_key="paired",
    )
    return receipt.data["optimization"]["id"]


@dataclass
class _Costs:
    """Measure checkpoint traffic separately from startup and publication."""

    cells: int = 0
    read_bytes: int = 0
    written_bytes: int = 0
    snapshot_reads: int = 0
    report_writes: int = 0
    max_checkpoint_bytes: int = 0
    lock_seconds: float = 0
    longest_lock_seconds: float = 0
    wal_sample_bytes: int | None = None


@contextmanager
def _measure(
    db: PromptStudioDatabase, backend: str, protocol: str, *, competing: Event | None = None
) -> Iterator[_Costs]:
    """Observe actual state reads, updates and transaction duration inside the Studio write lock."""
    costs = _Costs()
    execute = db._execute
    transaction = db.transaction
    checkpoint = db.checkpoint_bootstrap_side
    in_cell = False
    wal = backend == "sqlite" and execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    @contextmanager
    def timed_transaction() -> Iterator[Any]:
        start = perf_counter()
        with transaction() as conn:
            yield conn
        if in_cell:
            duration = perf_counter() - start
            costs.lock_seconds += duration
            costs.longest_lock_seconds = max(costs.longest_lock_seconds, duration)

    def measured_execute(sql: str, params: tuple, **kwargs: Any) -> Any:
        cursor = execute(sql, params, **kwargs)
        if sql.startswith("SELECT frozen FROM prompt_studio_ablation_snapshots"):
            assert not in_cell, "Frozen examples reread during checkpoint"
        if sql.startswith("SELECT holdout_checkpoint"):
            row = cursor.fetchone()
            frozen = "holdout_snapshot" in sql
            costs.snapshot_reads += int(frozen)
            if in_cell:
                costs.read_bytes += len(row[0].encode()) + (len(row[4].encode()) if frozen else 0)
            return SimpleNamespace(fetchone=lambda: row)
        if sql.startswith("UPDATE prompt_studio_optimizations SET holdout_checkpoint"):
            costs.report_writes += int("final_metrics" in sql)
            costs.max_checkpoint_bytes = max(costs.max_checkpoint_bytes, len(params[0].encode()))
            if in_cell:
                costs.written_bytes += sum(len(value.encode()) for value in params if isinstance(value, str))
                if competing is not None and costs.cells == 399:
                    competing.set()  # Writer begins while the worker still holds its transaction.
        return cursor

    def measured_checkpoint(*args: Any, **kwargs: Any) -> bool:
        nonlocal in_cell
        sample = wal and costs.cells == PAIRED_SAMPLE - 1
        if sample:
            assert execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        in_cell = True
        try:
            saved = checkpoint(*args, **kwargs)
        finally:
            in_cell = False
        costs.cells += int(saved)
        if sample:
            pages = execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[1]
            costs.wal_sample_bytes = pages * execute("PRAGMA page_size").fetchone()[0]
        return saved

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(db, "_execute", measured_execute)
        patch.setattr(db, "transaction", timed_transaction)
        patch.setattr(db, "checkpoint_bootstrap_side", measured_checkpoint)
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        start = perf_counter()
        try:
            yield costs
        finally:
            elapsed = perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
            if not tracing:
                tracemalloc.stop()
            print(backend, protocol, {**asdict(costs), "worker_seconds": elapsed, "peak_python_bytes": peak})


async def test_maximum_ablation(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The largest run must bound state traffic and let an edit and cancellation commit mid-run."""
    backend, db = prompt_studio_dual_backend_db
    data = _selection(db)
    queued = []

    def enqueue(_adapter: Any, **kwargs: Any) -> dict:
        queued.append(kwargs["payload"])
        return {"uuid": str(uuid4())}

    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", enqueue)
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda self, **kwargs: "Secret answer")
    plan = await preview(db, data)
    assert plan["eligible_count"] == 1000 and plan["evaluation_count"] == 800
    oid = (await launch(db, data, plan))["optimization"]["id"]
    paired = await _launch_paired(db, data)
    # Each paired write currently re-fetches a large escaped snapshot. Bound the
    # baseline by ending its lease after ten full pairs rather than moving GiBs.
    with _measure(db, backend, "paired") as baseline:
        with pytest.raises(RuntimeError, match="lease"):
            await process(
                db, queued[1], paired, validate=lambda: baseline.cells < PAIRED_SAMPLE, manage_failure_status=False
            )
    assert baseline.cells == PAIRED_SAMPLE
    assert db.get_optimization(paired)["final_metrics"]["held_out"]["graded_pair_count"] == 10

    competing = Event()

    def edit_and_cancel() -> int:
        """Compete for the write lock from a different thread and DB connection."""
        assert competing.wait(timeout=120)
        start = perf_counter()
        try:
            db.update_project(data["project_id"], {"description": "Edited while scoring"})
            edited = perf_counter()
            db.set_optimization_status(paired, "cancelled", mark_completed=True)
            print(backend, {"edit_seconds": edited - start, "cancel_seconds": perf_counter() - edited})
            return costs.cells
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=1) as pool, _measure(db, backend, "ablation", competing=competing) as costs:
        writer = pool.submit(edit_and_cancel)
        try:
            await process(db, queued[0], oid)
        finally:
            competing.set()
        assert writer.result(timeout=10) < 800
    assert db.get_project(data["project_id"])["description"] == "Edited while scoring"
    assert db.get_optimization(paired)["status"] == "cancelled"
    assert costs.cells == 800
    assert 0 < costs.max_checkpoint_bytes <= MIB
    assert 0 < costs.read_bytes <= 800 * MIB and 0 < costs.written_bytes <= 800 * MIB
    assert costs.snapshot_reads < 20 and costs.report_writes == 0

    frozen, checkpoint, metrics = db._execute(
        "SELECT holdout_snapshot, holdout_checkpoint, final_metrics FROM prompt_studio_optimizations WHERE id = ?",
        (oid,),
    ).fetchone()
    if backend == "sqlite":
        frozen = db._execute(
            "SELECT frozen FROM prompt_studio_ablation_snapshots WHERE optimization_id=?", (oid,)
        ).fetchone()[0]
        if costs.wal_sample_bytes is not None:
            assert 0 < costs.wal_sample_bytes <= MIB
    report = json.loads(metrics) if isinstance(metrics, str) else metrics
    sizes = [len(value.encode()) for value in (frozen, checkpoint, json.dumps(report, ensure_ascii=False))]
    print(backend, "snapshot, checkpoint, final metrics bytes", sizes)
    assert 7.5 * MIB <= sizes[0] <= 8 * MIB
    assert max(sizes[1:]) <= MIB
    assert report["held_out"]["complete_count"] == 200
    db.update_test_case(data["test_case_ids"][-1], {"inputs": {"q": "999", "context": "字" * 300_000}})
    with pytest.raises(HTTPException) as oversized:
        await launch(db, data, plan, "oversize")
    assert oversized.value.status_code == 413 and oversized.value.detail["code"] == "experiment_too_large"
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == len(queued) == 2
