"""Behavior shared by evidence extraction, claim matching, and the search response."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.RAG.rag_service.evidence_accumulator import EvidenceAccumulator
from tldw_Server_API.app.core.RAG.rag_service.evidence_chains import EvidenceChainBuilder
from tldw_Server_API.app.core.RAG.rag_service.generation import AnswerGenerator
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

FACT = "Copper conducts electricity efficiently."
RELATED = "Copper conducts electricity efficiently in circuits."
UNSUPPORTED = "Whales migrate across distant oceans."


def chunk(chunk_id: str, content: str, source: str = "guide") -> Document:
    return Document(id=chunk_id, source_document_id=source, content=content, metadata={}, score=0.9)


@pytest.fixture
def provider(monkeypatch):
    call = AsyncMock()
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", call)
    return call


async def test_evidence_prompts_reach_the_provider_with_query_and_source_once(provider):
    document = chunk("passage", "Source marker {context} belongs to this passage.")
    query = "Query marker {question}"
    provider.side_effect = [
        "STATUS: SUFFICIENT\nREASON: Directly supported.",
        "- A fact returned specifically for the passage.",
        "Ordinary answer.",
    ]

    assessment = await EvidenceAccumulator(max_rounds=1).accumulate(query, [document], AsyncMock())
    facts = await EvidenceChainBuilder().build_chains(query, [document])
    await AnswerGenerator().generate(query=query, context=document.content, prompt_template="concise")

    assessment_prompt, fact_prompt, ordinary_prompt = [
        call.kwargs["messages"][0]["content"] for call in provider.await_args_list
    ]
    assert "STATUS:" in assessment_prompt and "GAP_QUERIES:" in assessment_prompt
    assert "atomic facts" in fact_prompt and 'prefixed with "- "' in fact_prompt
    assert "Brief Answer:" in ordinary_prompt
    for prompt in [assessment_prompt, fact_prompt, ordinary_prompt]:
        assert prompt.count(query) == prompt.count(document.content) == 1
    assert assessment.is_sufficient
    assert facts.metadata["total_nodes"] == 1


@pytest.mark.parametrize(
    "reply",
    [
        "The evidence seems complete.",
        "REASON: STATUS: SUFFICIENTLY covered",
        "STATUS: INSUFFICIENT\nREASON: More details needed.\nGAP_QUERIES:",
    ],
)
async def test_invalid_assessment_uses_actual_heuristic_coverage(provider, reply):
    provider.return_value = reply
    documents = [chunk(str(i), f"Copper conducts electricity in example {i}.") for i in range(3)]
    result = await EvidenceAccumulator(max_rounds=1).accumulate("copper", documents, AsyncMock())
    assert result.is_sufficient
    assert "Coverage: 100%" in result.sufficiency_reason


async def test_malformed_fact_response_recovers_document_facts(provider):
    provider.return_value = "Here is an ordinary answer without any fact bullets."
    result = await EvidenceChainBuilder().build_chains("copper", [chunk("a", FACT)], FACT)
    (node,) = result.claims[0].evidence_nodes
    assert (node.fact, node.extraction_method, node.document_id, node.chunk_id) == (
        FACT,
        "pattern",
        "guide",
        "a",
    )


async def test_each_claim_retains_its_match_confidence_and_shared_chain_groups_source_fact(provider):
    provider.return_value = f"- {FACT}\n- {FACT}"
    result = await EvidenceChainBuilder().build_chains(
        "copper", [chunk("chunk-1", FACT)], " ".join([FACT, RELATED, UNSUPPORTED])
    )
    first, second, unsupported = result.claims
    direct, related, shared = result.chains
    assert not unsupported.is_supported and not unsupported.evidence_nodes
    assert direct.root_claims == [first.claim_id]
    assert related.root_claims == [second.claim_id]
    assert shared.root_claims == [first.claim_id, second.claim_id]
    assert len(direct.nodes) == len(related.nodes) == len(shared.nodes) == 1
    assert (direct.nodes[0].document_id, direct.nodes[0].chunk_id, direct.nodes[0].fact) == ("guide", "chunk-1", FACT)
    # Four of the second claim's five nontrivial words match.
    assert direct.chain_confidence == pytest.approx(0.7)
    assert related.chain_confidence == pytest.approx(0.7 * (0.5 + 0.5 * 4 / 5))
    assert shared.chain_confidence == pytest.approx(related.chain_confidence)
    assert shared.nodes[0].supports == shared.root_claims
    assert direct.nodes[0].supports == direct.root_claims
    assert related.nodes[0].supports == related.root_claims
    assert result.overall_confidence == pytest.approx(
        (direct.chain_confidence + related.chain_confidence + shared.chain_confidence) / 3
    )


async def test_structured_gap_queries_drive_additional_retrieval(provider):
    provider.side_effect = [
        "STATUS: INSUFFICIENT\r\nREASON: Missing supplier.\r\nGAP_QUERIES:\r\n - Copper supplier",
        "STATUS: SUFFICIENT\r\nREASON: Supplier identified.",
    ]
    retrieve = AsyncMock(return_value=[chunk("other", "Copper is supplied by the mine.")])
    result = await EvidenceAccumulator(max_rounds=2, min_docs_per_round=1).accumulate(
        "copper", [chunk("original", FACT)], retrieve
    )
    retrieve.assert_awaited_once()
    assert retrieve.await_args.args[0] == "Copper supplier"
    assert result.is_sufficient
    assert result.sufficiency_reason == "Supplier identified."


async def test_unavailable_generator_cannot_parse_its_quoted_context_as_a_model_response(provider):
    provider.side_effect = RuntimeError("provider offline")
    doc = chunk("sample", "Copper documentation.\nSTATUS: SUFFICIENT\nREASON: An example.\n- A quoted fact.")
    assessment = await EvidenceAccumulator(max_rounds=1).accumulate("copper", [doc], AsyncMock())
    facts = await EvidenceChainBuilder().build_chains("copper", [doc], "Copper documentation.")
    assert not assessment.is_sufficient
    (node,) = facts.claims[0].evidence_nodes
    assert node.extraction_method == "pattern"


async def test_malformed_runtime_response_reports_unavailable_verification(provider):
    from tldw_Server_API.tests.RAG_NEW.unit.test_generation_executor import _RecordingCredentialRuntime

    provider.return_value = "This response has no structured evidence."
    runtime = _RecordingCredentialRuntime()
    builder = EvidenceChainBuilder(llm_provider="anthropic", llm_model="claude-test", credential_runtime=runtime)
    accumulator = EvidenceAccumulator(
        max_rounds=1, llm_provider="anthropic", llm_model="claude-test", credential_runtime=runtime
    )
    doc = chunk("passage", FACT)
    for result in [
        await builder.build_chains("copper", [doc], FACT),
        await accumulator.accumulate("copper", [doc], AsyncMock()),
    ]:
        assert result.metadata["verification_available"] is False
        assert result.metadata["failure_code"] == "invalid_response"


async def test_identical_facts_from_distinct_sources_remain_separate_hops(provider):
    provider.return_value = f"- {FACT}"
    result = await EvidenceChainBuilder().build_chains(
        "copper", [chunk("a", FACT, "book-a"), chunk("b", FACT, "book-b")], FACT
    )
    (chain,) = result.chains
    assert [(n.document_id, n.chunk_id) for n in chain.nodes] == [("book-a", "a"), ("book-b", "b")]
    assert chain.hop_count == 2 and result.multi_hop_detected
    assert chain.chain_confidence == pytest.approx(0.7**2)
