"""Preflight all input before sending the first billable batch."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.repositories.chunks_repository import (
    VectorChunk,
    VectorSnapshot,
)


def plan(texts, **limits):
    from tldw_Server_API.app.core.Workspaces.vector_limits import plan_batches

    route = SimpleNamespace(**{
        "space": SimpleNamespace(dimensions=4096), "max_batch_bytes": 200000,
        "max_batch_chunks": 64, "timeout_seconds": 90, "validate_text": lambda text: None,
        **limits,
    })
    snapshot = VectorSnapshot(1, "uuid", 1, "rev", tuple(
        VectorChunk(i, text, None, None) for i, text in enumerate(texts)
    ))
    return plan_batches(snapshot, route)


FULL = "é" * 16384


def test_count_and_total_bytes_inclusive_limits():
    assert [len(b) for b in plan(["a"] * 1024)] == [32] * 32
    assert [len(b) for b in plan([FULL] * 128)] == [4] * 32
    assert plan([FULL] * 4 + ["x"]) == [[FULL] * 4, ["x"]]


@pytest.mark.parametrize("texts,reason", [
    ([], "vector_limit"), (["  "], "vector_limit"), (["x"] * 1025, "vector_limit"),
    ([FULL + "a"], "vector_chunk_too_long"), ([FULL] * 128 + ["a"], "vector_limit"),
], ids=["empty", "blank", "count", "chunk-bytes", "total-bytes"])
def test_no_prefix_on_overflow(texts, reason):
    with pytest.raises(ValueError, match=f"^{reason}$"):
        plan(texts)


@pytest.mark.parametrize("dimensions", [0, None, True, 4097])
def test_dimensions(dimensions):
    with pytest.raises(ValueError, match="vector_limit"):
        plan(["x"], space=SimpleNamespace(dimensions=dimensions))


def test_lower_provider_and_deployment_limits(monkeypatch):
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BATCH_CHUNKS", "2")
    assert plan(["é", "a", "b", "x"], max_batch_bytes=3) == [["é", "a"], ["b", "x"]]
    assert plan(["x", "y"], max_batch_chunks=1) == [["x"], ["y"]]
    with pytest.raises(ValueError, match="vector_chunk_too_long"):
        plan(["é"], max_batch_bytes=1)
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BYTES", "3")
    with pytest.raises(ValueError, match="vector_limit"):
        plan(["é", "é"])


def test_deployment_ceilings_apply_to_planning_and_execution(monkeypatch):
    from tldw_Server_API.app.core.Workspaces.vector_limits import call_seconds, execution_seconds

    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_CHUNKS", "2")
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_CHUNK_BYTES", "2")
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_BATCH_BYTES", "3")
    monkeypatch.setenv("WORKSPACE_VECTOR_EXECUTION_SECONDS", "30")
    monkeypatch.setenv("WORKSPACE_VECTOR_CALL_SECONDS", "5")
    assert plan(["é", "é"]) == [["é"], ["é"]]
    assert execution_seconds() == 30
    assert call_seconds(10) == 5
    with pytest.raises(ValueError, match="vector_chunk_too_long"):
        plan(["éa"])
    with pytest.raises(ValueError, match="vector_limit"):
        plan(["a", "b", "c"])
    monkeypatch.setenv("WORKSPACE_VECTOR_MAX_DIMENSIONS", "4095")
    with pytest.raises(ValueError, match="vector_limit"):
        plan(["a"])


def test_validation_checks_last_chunk_and_clamps_call_budget(monkeypatch):
    from tldw_Server_API.app.core.Workspaces.vector_limits import call_seconds, execution_seconds

    seen = []
    plan(["a"] * 32 + ["z"], validate_text=seen.append)
    assert seen[-1] == "z"
    assert call_seconds(61) == 60
    assert call_seconds(4) == 4
    assert execution_seconds() == 600
    monkeypatch.setenv("WORKSPACE_VECTOR_EXECUTION_SECONDS", "601")
    assert execution_seconds() == 600
    monkeypatch.setenv("WORKSPACE_VECTOR_EXECUTION_SECONDS", "5")
    assert execution_seconds() == 5
    with pytest.raises(ValueError):
        call_seconds(float("nan"))
