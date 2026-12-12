"""Document and time budgets span every evidence accumulation stage."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service.evidence_accumulator import EvidenceAccumulator
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _doc(key: str) -> Document:
    return Document(id=key, content=key, metadata={"key": key})


@pytest.mark.parametrize("limit", [0, 1, 2])
async def test_admit_first_unique_documents_before_assessment(limit: int) -> None:
    acc = EvidenceAccumulator(max_docs_total=limit)
    acc._assess_evidence = AsyncMock(return_value=(True, "sufficient", []))
    retrieve = AsyncMock()
    docs = [_doc("b"), _doc("b"), _doc("a"), _doc("c")]
    result = await acc.accumulate("query", docs, retrieve)
    assert result.documents == result.rounds[0].documents == [docs[0], docs[2]][:limit]
    assert result.metadata["stop_reason"] == "max_docs_total"
    assert result.metadata["docs_added"] == 0
    assert not result.is_sufficient
    acc._assess_evidence.assert_not_awaited()
    retrieve.assert_not_awaited()


async def test_stop_at_document_cap_mid_round() -> None:
    acc = EvidenceAccumulator(max_docs_total=2, min_docs_per_round=1)
    acc._assess_evidence = AsyncMock(return_value=(False, "gap", ["first", "second"]))
    retrieve = AsyncMock(return_value=[_doc("a"), _doc("b"), _doc("c")])
    result = await acc.accumulate("query", [_doc("a")], retrieve)
    assert result.documents == [_doc("a"), _doc("b")]
    assert result.rounds[1].documents == [_doc("b")]
    acc._assess_evidence.assert_awaited_once()
    retrieve.assert_awaited_once()


@pytest.mark.parametrize("stage", ["initial", "retrieval", "reassessment"])
async def test_timeout_keeps_admitted_docs_and_drains_cancelled_stage(stage: str) -> None:
    stopped = asyncio.Event()
    acc = EvidenceAccumulator(min_docs_per_round=1)
    calls = []

    async def checkpoint(at: str) -> None:
        calls.append(at)
        if stage == at:
            try:
                await asyncio.sleep(2)
            finally:
                stopped.set()

    async def assess(query: str, docs: list[Document]) -> tuple[bool, str, list[str]]:
        await checkpoint("initial" if len(docs) == 1 else "reassessment")
        return False, "gap", ["first", "retrieval", "never"]

    async def retrieve(query: str, excluded: set[str]) -> list[Document]:
        await checkpoint(query)
        return [_doc("b")]

    acc._assess_evidence = assess
    async with asyncio.timeout(1):
        result = await acc.accumulate("q", [_doc("a")], retrieve, time_budget_sec=0.04)
    assert stopped.is_set()
    assert calls[-1] == stage
    assert result.metadata["stop_reason"] == "time_budget"
    assert result.documents == [_doc("a")] + ([] if stage == "initial" else [_doc("b")])
    assert [d for r in result.rounds for d in r.documents] == result.documents


async def test_zero_budget_does_not_start_assessment() -> None:
    acc = EvidenceAccumulator()
    acc._assess_evidence = AsyncMock(return_value=(True, "ok", []))
    result = await acc.accumulate("q", [_doc("a")], AsyncMock(), time_budget_sec=0)
    acc._assess_evidence.assert_not_awaited()
    assert not result.is_sufficient


async def test_caller_cancellation_propagates() -> None:
    acc = EvidenceAccumulator()
    entered = asyncio.Event()

    async def assess(*args: object) -> None:
        entered.set()
        await asyncio.Event().wait()

    acc._assess_evidence = assess
    task = asyncio.create_task(acc.accumulate("q", [_doc("a")], AsyncMock(), 2))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_normal_round_preserves_order_and_reports_unique_additions() -> None:
    acc = EvidenceAccumulator(min_docs_per_round=1)
    acc._assess_evidence = AsyncMock(side_effect=[(False, "gap", ["next"]), (True, "complete", [])])
    result = await acc.accumulate("q", [_doc("b"), _doc("b")], AsyncMock(return_value=[_doc("a")]), 2)
    assert result.documents == [_doc("b"), _doc("a")]
    assert result.total_rounds == 2 and result.is_sufficient
    assert result.metadata["docs_added"] == 1
    assert result.rounds[-1].gap_queries == ["next"]
