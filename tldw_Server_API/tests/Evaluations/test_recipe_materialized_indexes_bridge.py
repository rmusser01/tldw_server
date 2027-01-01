"""TASK-13950.222/.221 (R5, M5, B1): retrieval-tuning candidate indexes embed through the runtime, off the loop.

The index build embeds on the recipe worker's thread and the query embeds on a worker thread from ``aretrieve``; both
reach the shared embeddings loop thread. A refusal fails the run with its code; a store outage or a bridge stop is
retried. No test reaches a provider.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import RecipeRunJobError, handle_recipe_run_job
from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_indexes import CandidateIndex
from tldw_Server_API.tests.Evaluations.test_recipe_materialized_indexes import _claim, _config, _insert, _run, _submit
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    UNREADABLE_STORE,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    record_runtime_calls,
)

THREAD = "embeddings-sync-loop"
MODEL_ID = f"huggingface:{DENIED_MODEL}"


@pytest.fixture
def owner_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    # The server default every candidate index embeds with.
    monkeypatch.setitem(settings, "EMBEDDING_CONFIG", {"embedding_provider": "huggingface", "embedding_model": DENIED_MODEL})
    return tmp_path


def _collections() -> set[str]:
    import chromadb

    return {c.name for c in chromadb.EphemeralClient().list_collections()}


# ---- the query embeds off the event loop, after the owner check (M5) ---------------------


def test_candidate_query_embeds_off_the_event_loop(owner_dir, monkeypatch):
    embedded: list[tuple[tuple[str, ...], bool]] = []

    def embed(_index, texts):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            embedded.append((tuple(texts), False))
        else:
            embedded.append((tuple(texts), True))
        return [[1.0, 0.0] if ("amber" in t or "ochre" in t) else [0.0, 1.0] for t in texts]

    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: {})
    monkeypatch.setattr(CandidateIndex, "_embed", embed)
    media_id = _insert("430", "ochre painting")

    (row,) = _run(owner_dir, "430", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]})

    assert row["query_results"][0]["first_pass_hits"][0]["media_id"] == str(media_id)
    assert (("amber",), False) in embedded
    assert [texts for texts, on_loop in embedded if on_loop] == []


def test_aretrieve_checks_the_owner_before_embedding():
    embedded: list[list[str]] = []
    index = CandidateIndex.__new__(CandidateIndex)
    index.owner, index.chunk_count, index.collection = "430", 1, object()
    index._embed = lambda texts: embedded.append(texts) or [[1.0, 0.0]]

    with pytest.raises(ValueError, match="Retrieval tuning index owner mismatch"):
        asyncio.run(index.aretrieve(owner="other", query="amber", mode="vector", limit=1, alpha=0.5))
    index.chunk_count = 0
    assert asyncio.run(index.aretrieve(owner="430", query="amber", mode="hybrid", limit=1, alpha=0.5)) == []

    assert embedded == []


# ---- build and query reach the batch function --------------------------------------------


def test_candidate_index_build_and_query_reach_the_batch_function(owner_dir, monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    media_id = _insert("431", "ochre painting")

    _run(owner_dir, "431", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]})

    assert [(c["texts"], c["provider"], c["model_id"], c["thread"]) for c in runtime_calls] == [
        (["ochre painting"], "huggingface", MODEL_ID, THREAD),
        (["amber"], "huggingface", MODEL_ID, THREAD),
    ]


# ---- a refusal fails the run with its code; a store outage or a bridge stop is retried ---


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_recipe_refusal_fails_the_run_with_the_code(case, owner_dir):
    deny(case)
    media_id = _insert("432", "ochre painting")
    before = _collections()

    with pytest.raises(RecipeRunJobError) as error:
        _run(owner_dir, "432", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]})

    assert str(error.value) == case
    assert error.value.retryable is (case == UNREADABLE_STORE)
    assert _collections() == before  # the private collection is removed


def test_recipe_run_caught_by_a_bridge_stop_is_retried(owner_dir, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import sync_loop_thread

    started = threading.Event()

    async def blocked(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", blocked)
    media_id = _insert("433", "ochre painting")
    db, jobs, _run_record, _job_id = _submit(
        owner_dir, "433", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]}
    )
    job = _claim(jobs)
    outcome: dict[str, BaseException] = {}

    def work() -> None:
        try:
            handle_recipe_run_job(job, db=db)
        except BaseException as exc:  # noqa: BLE001 - the test inspects what the job raised
            outcome["error"] = exc

    worker = threading.Thread(target=work)
    worker.start()
    assert started.wait(10)
    sync_loop_thread.stop()
    worker.join(10)

    error = outcome["error"]
    assert isinstance(error, RecipeRunJobError)
    assert error.retryable is True
    assert str(error) == "shutdown"


# ---- the same on the query path: only the ["amber"] query call is refused or blocked (M6) ---


def _refuse_or_block_only_the_query(monkeypatch, on_query) -> list[list[str]]:
    """The index build embeds with a stub; the ``["amber"]`` query call goes to ``on_query`` (the runtime's own)."""
    seen: list[list[str]] = []

    async def build_or_query(texts, *args, **kwargs):
        seen.append(list(texts))
        if list(texts) == ["amber"]:
            return await on_query(texts, *args, **kwargs)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", build_or_query)
    return seen


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_a_refused_query_fails_the_run_with_the_code(case, owner_dir, monkeypatch):
    seen = _refuse_or_block_only_the_query(monkeypatch, provider_runtime.create_embeddings_batch_async)
    deny(case)
    media_id = _insert("434", "ochre painting")
    before = _collections()

    with pytest.raises(RecipeRunJobError) as error:
        _run(owner_dir, "434", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]})

    assert seen == [["ochre painting"], ["amber"]]  # the build embedded; the query was refused
    assert str(error.value) == case
    assert error.value.retryable is (case == UNREADABLE_STORE)
    assert _collections() == before  # the private collection is removed


def test_a_query_caught_by_a_bridge_stop_is_retried(owner_dir, monkeypatch):
    from tldw_Server_API.app.core.Embeddings import sync_loop_thread

    started = threading.Event()

    async def blocked(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(30)

    seen = _refuse_or_block_only_the_query(monkeypatch, blocked)
    media_id = _insert("435", "ochre painting")
    db, jobs, _run_record, _job_id = _submit(
        owner_dir, "435", _config("vector", [media_id], ["compact"]), "amber", {"relevant_media_ids": [media_id]}
    )
    job = _claim(jobs)
    outcome: dict[str, BaseException] = {}

    def work() -> None:
        try:
            handle_recipe_run_job(job, db=db)
        except BaseException as exc:  # noqa: BLE001 - the test inspects what the job raised
            outcome["error"] = exc

    worker = threading.Thread(target=work)
    worker.start()
    assert started.wait(10)
    sync_loop_thread.stop()
    worker.join(10)

    assert seen == [["ochre painting"], ["amber"]]  # the stop caught the query, not the build
    error = outcome["error"]
    assert isinstance(error, RecipeRunJobError)
    assert error.retryable is True
    assert str(error) == "Retrieval index temporarily unavailable"  # the pipeline's retryable mapping
