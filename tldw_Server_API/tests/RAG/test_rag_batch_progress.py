"""Crash and process boundaries for bounded RAG checkpoint snapshots."""

import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from tldw_Server_API.app.core.RAG.rag_service.batch_progress import BatchProgress
from tldw_Server_API.app.core.RAG.rag_service.checkpoint import CheckpointManager


def terminal(index, status="ok"):
    return {"query_index": index, "status": status}


def save_in_process(root, checkpoint, index):
    manager = CheckpointManager(root)
    manager.save_progress(checkpoint, terminal(index))


def probe_claim(root, checkpoint_id):
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError

    try:
        with CheckpointManager(root).execution_lock(checkpoint_id):
            return True
    except LockAcquisitionError:
        return False


@pytest.mark.integration
def test_processes_exclude_competing_executors_and_merge_stale_writes(tmp_path):
    manager = CheckpointManager(tmp_path)
    state = manager.create("rag_batch", 3, config={"queries": ["a", "b", "c"]})
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers:
        with manager.execution_lock(state.checkpoint_id):
            assert not workers.submit(probe_claim, tmp_path, state.checkpoint_id).result(timeout=45)
        assert workers.submit(probe_claim, tmp_path, state.checkpoint_id).result(timeout=45)
        writes = [workers.submit(save_in_process, tmp_path, state, i) for i in (2, 1, 1, 0, 2)]
        for job in writes:
            job.result(timeout=45)
    saved = manager.load_by_id(state.checkpoint_id)
    assert saved.completed_items == 3
    assert sorted(item["query_index"] for item in saved.results) == [0, 1, 2]


@pytest.mark.unit
def test_inline_and_sidecar_results_outweigh_stale_counter_and_partial_tail(tmp_path):
    manager = CheckpointManager(tmp_path)
    state = manager.create("rag_batch", 4, config={"queries": ["a", "b", "c", "d"]})
    path = manager.get_checkpoint_path(state.checkpoint_id)
    path.write_text(
        state.model_copy(update={"completed_items": 4, "results": [terminal(2, "error")]}).model_dump_json()
    )
    sidecar = path.with_suffix(".results.jsonl")
    entries = [terminal("1"), terminal(2), terminal(0, "in_progress"), terminal(True), terminal(-1), terminal(7)]
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in entries) + '{"query_index":')
    loaded = manager.load_by_id(state.checkpoint_id)
    assert loaded.completed_items == 2
    assert not loaded.is_complete
    manager.save_progress(loaded, terminal(3))
    manager.save_batch_progress(state, [terminal(0), terminal(1, "error"), terminal(3)])
    reconciled = manager.load_by_id(state.checkpoint_id)
    assert reconciled.completed_items == 4
    assert sorted(reconciled.results, key=lambda row: row["query_index"]) == [
        terminal(0),
        terminal(1),
        terminal(2, "error"),
        terminal(3),
    ]


@pytest.mark.unit
def test_interrupted_atomic_replace_leaves_a_coherent_retryable_snapshot(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path)
    state = manager.create("rag_batch", 2, config={"queries": ["a", "a"]})
    manager.save_progress(state, terminal(1, "error"))

    def crash(*args, **kwargs):
        raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_save_atomic", crash)
        with pytest.raises(OSError):
            manager.save_progress(state, terminal(0))
    loaded = manager.load_by_id(state.checkpoint_id)
    assert loaded.results == [terminal(1, "error")]
    manager.save_batch_progress(state, [terminal(0), terminal(1)])
    assert manager.load_by_id(state.checkpoint_id).completed_items == 2


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("via_callback", [True, False])
async def test_cancelled_duplicate_stays_resumable(tmp_path, via_callback):
    manager = CheckpointManager(tmp_path)
    state = manager.create("rag_batch", 2, config={"queries": ["again", "again"]})
    progress = BatchProgress(manager, state)
    await progress.record(1, "again", None, RuntimeError("completed failure"))
    with pytest.raises(asyncio.CancelledError):
        if via_callback:
            await progress.record(0, "again", None, asyncio.CancelledError())
        else:
            await progress.finish([0], [asyncio.CancelledError()])

    retry = BatchProgress(manager, manager.load_by_id(state.checkpoint_id))
    assert retry.saved == {1}
    assert await retry.finish([0], [{"errors": []}]) == 0
    final = manager.load_by_id(state.checkpoint_id)
    assert [(row["query_index"], row["status"]) for row in final.results] == [(0, "ok"), (1, "error")]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_deferred_and_missing_callbacks_preserve_mapping_failures(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path)
    state = manager.create("rag_batch", 3, config={"queries": ["same", "other", "same"]})
    progress = BatchProgress(manager, state)

    def fail_write(*args):
        raise OSError("temporary write error")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "save_progress", fail_write)
        await progress.record(2, "same", {"errors": ["provider failed"]}, None)
    await progress.record(2, "same", {"errors": []}, None)
    await progress.record(1, "other", {"errors": []}, None)
    outcomes = [{"errors": ["provider failed"]}, {"errors": []}, {"errors": []}]
    assert await progress.finish([0, 1, 2], outcomes) == 2
    final = manager.load_by_id(state.checkpoint_id)
    assert [item.get("errors") for item in final.results] == [["batch_query_failed"], None, ["batch_query_failed"]]
