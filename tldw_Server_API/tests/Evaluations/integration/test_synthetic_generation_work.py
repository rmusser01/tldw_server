"""Integration checks for bounded, atomic synthetic evaluation generation."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.schemas.synthetic_eval_schemas import SyntheticEvalGenerationRequest
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import synthetic_eval_service
from tldw_Server_API.app.core.Evaluations.synthetic_eval_generation import generate_structured_tuples
from tldw_Server_API.app.core.Evaluations.synthetic_eval_service import SyntheticEvalWorkflowService

pytestmark = pytest.mark.integration

_GENERATE = "/api/v1/evaluations/synthetic/drafts/generate"
_RECIPE = "rag_retrieval_tuning"


@pytest.fixture(params=["sqlite", "postgres"])
def workflow(request, tmp_path):
    """Use the same backend selection and isolation as synthetic transaction tests."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        db = EvaluationsDatabase(str(tmp_path / "drafts.db"), backend=backend)
        yield SyntheticEvalWorkflowService(db=db, user_id="alice")
    finally:
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(("real", "seed"), [(501, 0), (0, 501), (251, 250)])
async def test_oversized_input_rejected_before_service_construction(
    async_api_client, auth_headers, monkeypatch, real, seed
):
    """Count submitted examples even when they would be excluded by the corpus scope."""
    factory = Mock(side_effect=ValueError("unexpected database initialization"))
    monkeypatch.setattr(synthetic_eval_service, "EvaluationsDatabase", factory)
    response = await async_api_client.post(
        _GENERATE,
        headers=auth_headers,
        json={"recipe_kind": _RECIPE, "real_examples": [{}] * real, "seed_examples": [{}] * seed},
    )
    assert response.status_code == 422
    assert factory.call_count == 0


def test_target_is_a_total_including_examples():
    request = SyntheticEvalGenerationRequest(
        recipe_kind=_RECIPE, real_examples=[{}] * 200, seed_examples=[{}] * 300, target_sample_count=500
    )
    assert request.target_sample_count == 500


@pytest.mark.asyncio
async def test_500_drafts_share_one_transaction_while_api_loop_progresses(
    workflow, async_api_client, auth_headers, monkeypatch
):
    """A separate loop task must release the writer while its connection is checked out."""
    loop = asyncio.get_running_loop()
    checked_out = asyncio.Event()
    heartbeat = threading.Event()
    progress = []
    checkouts = []
    factory_threads = []
    connect = workflow.db.get_connection

    def factory(db_path):
        factory_threads.append(threading.get_ident())
        return workflow.db

    @contextmanager
    def observed_connection():
        with connect() as connection:
            tracked = Mock(wraps=connection)
            checkouts.append(tracked)
            loop.call_soon_threadsafe(checked_out.set)
            progress.append(heartbeat.wait(timeout=2))
            yield tracked

    async def tick():
        await checked_out.wait()
        heartbeat.set()

    monkeypatch.setattr(synthetic_eval_service, "EvaluationsDatabase", factory)
    monkeypatch.setattr(workflow.db, "get_connection", observed_connection)
    ticker = asyncio.create_task(tick())
    try:
        response = await async_api_client.post(
            _GENERATE, headers=auth_headers, json={"recipe_kind": _RECIPE, "target_sample_count": 500}
        )
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)

    assert response.status_code == 200
    batch = response.json()
    assert len({item["sample_id"] for item in batch["samples"]}) == 500
    assert batch["source_breakdown"]["synthetic_from_corpus"] == 500
    assert len(checkouts) == 1
    checkouts[0].commit.assert_called_once_with()
    checkouts[0].rollback.assert_not_called()
    assert progress == [True]
    assert len(factory_threads) == 1
    assert threading.get_ident() not in factory_threads


@pytest.mark.parametrize(
    "options",
    [
        {"real_examples": [{}] * 251, "seed_examples": [{}] * 250},
        {"target_sample_count": 501},
    ],
)
def test_service_enforces_bounds_before_generation(workflow, options):
    generator = Mock(return_value=[])
    with pytest.raises(ValueError, match="500"):
        workflow.generate_draft_batch(recipe_kind=_RECIPE, tuple_generator=generator, **options)
    generator.assert_not_called()


def test_generator_cannot_exceed_remaining_batch_capacity(workflow):
    def too_many(**kwargs):
        return generate_structured_tuples(**{**kwargs, "target_count": 500})

    with pytest.raises(ValueError, match="500"):
        workflow.generate_draft_batch(
            recipe_kind=_RECIPE,
            real_examples=[{"source_kind": "media_db"}],
            target_sample_count=500,
            tuple_generator=too_many,
        )
    assert workflow.list_queue()["total"] == 0


def test_invalid_later_example_publishes_nothing(workflow):
    with pytest.raises(ValueError):
        workflow.generate_draft_batch(
            recipe_kind=_RECIPE,
            real_examples=[{"source_kind": "notes"}, {"source_kind": "notes", "recipe_kind": {"bad": True}}],
        )
    assert workflow.list_queue()["total"] == 0


def test_failure_after_first_insert_rolls_back_generation(workflow, monkeypatch):
    transaction = workflow.repository.write_transaction

    @contextmanager
    def failing_transaction():
        with transaction() as cursor:

            def interrupted(sql, rows):
                cursor.executemany(sql, rows[:1])
                raise RuntimeError("interrupted bulk insert")

            tracked = Mock(wraps=cursor)
            tracked.executemany.side_effect = interrupted
            yield tracked

    monkeypatch.setattr(workflow.repository, "write_transaction", failing_transaction)
    with pytest.raises(RuntimeError, match="interrupted bulk insert"):
        workflow.generate_draft_batch(recipe_kind=_RECIPE, target_sample_count=3)
    assert workflow.list_queue()["total"] == 0
