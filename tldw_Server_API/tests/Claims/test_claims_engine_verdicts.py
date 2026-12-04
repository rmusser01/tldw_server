"""Public claim verification keeps source rank, judging and retrieval relevance independent."""

import json
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Claim, ClaimsEngine
from tldw_Server_API.app.core.RAG.rag_service.types import Document, SourceAuthority, VerificationStatus

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

FACT = "The observatory has a copper roof."


def document(index=0, *, primary=False, content=FACT):
    return Document(
        id=f"doc-{index}",
        content=content,
        score=0.99,
        metadata={"source_type": "primary"} if primary else {},
    )


def local(engine, label, confidence):
    engine.verifier._nli = Mock(return_value=[[{"label": label, "score": confidence}]])


async def verify(engine, documents, *, mode="hybrid", claim=None):
    result = await engine.verify_claims_only(
        [claim or Claim("c1", FACT)],
        "What covers the roof?",
        documents,
        claim_verifier=mode,
        doc_only_mode=True,
    )
    return result.verifications[0]


@pytest.mark.parametrize(
    "count,primary,rank",
    [
        (0, False, SourceAuthority.SECONDARY),
        (1, True, SourceAuthority.PRIMARY),
        (2, False, SourceAuthority.SECONDARY),
        (3, True, SourceAuthority.PRIMARY),
    ],
)
@pytest.mark.parametrize("mode", ["hybrid", "llm"])
async def test_public_paths_preserve_authority_type_and_serialized_rank(count, primary, rank, mode):
    analyze = Mock(return_value='{"label":"supported","confidence":0.99}')
    engine = ClaimsEngine(analyze)
    local(engine, "entailment", 0.99)
    documents = [document(i, primary=primary and i == count - 1) for i in range(count)]
    row = await verify(engine, documents, mode=mode)
    run = await engine.run(FACT, "What covers the roof?", documents, claim_extractor="heuristic", claim_verifier=mode)
    serialized = json.loads(json.dumps(run["claims"]))[0]
    assert row.source_authority is rank
    assert type(serialized["source_authority"]) is int
    assert serialized["source_authority"] == rank.value
    assert serialized["label"] == row.label == ("supported" if count else "nei")
    assert serialized["status"] == ("verified" if count else "unverified")
    if mode == "hybrid" or not count:
        analyze.assert_not_called()


@pytest.mark.parametrize("mode", ["nli", "hybrid"])
@pytest.mark.parametrize(
    "label,status",
    [
        ("neutral", VerificationStatus.UNVERIFIED),
        ("entailment", VerificationStatus.VERIFIED),
        ("contradiction", VerificationStatus.REFUTED),
    ],
)
async def test_confident_local_three_way_judgment(mode, label, status):
    analyze = Mock()
    engine = ClaimsEngine(analyze)
    local(engine, label, 0.99)
    row = await verify(engine, [document()], mode=mode)
    assert row.status is status
    assert row.confidence == 0.99
    if label == "neutral":
        assert row.label == "nei"
        assert row.citations == []
    analyze.assert_not_called()


@pytest.mark.parametrize(
    "reply,reason",
    [
        ('{"label":"nei","confidence":0.95}', "evidence"),
        ('{"label":"refuted","confidence":0.15}', "confidence"),
        ('{"label":"supported","confidence":0.65}', "confidence"),
        ('{"label":"supported","confidence":"n/a"}', "unavailable"),
        ('{"label":"refuted","confidence":1.4}', "unavailable"),
        ('{"label":"refuted","confidence":true}', "unavailable"),
        ('{"label":"perhaps","confidence":0.99}', "unavailable"),
        ("{}", "unavailable"),
        ("unparseable", "unavailable"),
        (RuntimeError("provider failed"), "unavailable"),
    ],
)
async def test_relevant_retrieval_cannot_supply_a_missing_judgment(reply, reason):
    analyze = Mock(side_effect=reply) if isinstance(reply, Exception) else Mock(return_value=reply)
    row = await verify(ClaimsEngine(analyze), [document(primary=True)], mode="llm")
    assert row.status is VerificationStatus.UNVERIFIED
    assert row.label == "nei"
    assert reason in row.rationale.lower()
    assert row.citations == []


@pytest.mark.parametrize("mode", ["nli", "llm", "hybrid"])
@pytest.mark.parametrize("documents", [[], [document(content="   ")]], ids=["none", "empty-excerpt"])
async def test_document_only_missing_evidence_never_runs_judges(mode, documents):
    analyze = Mock(return_value='{"label":"supported","confidence":1}')
    engine = ClaimsEngine(analyze)
    local(engine, "entailment", 1)
    row = await verify(engine, documents, mode=mode)
    assert row.status is VerificationStatus.CITATION_NOT_FOUND
    assert row.label == "nei"
    assert row.citations == []
    analyze.assert_not_called()
    engine.verifier._nli.assert_not_called()


@pytest.mark.parametrize(
    "text,source,status,label",
    [
        ('She said "the lake froze".', "Notes say the lake froze yesterday.", VerificationStatus.VERIFIED, "supported"),
        ('She said "the lake froze".', "Notes say it was warm.", VerificationStatus.MISQUOTED, "refuted"),
        ("The cost increased by 80%.", "The cost increased by 20%.", VerificationStatus.NUMERICAL_ERROR, "refuted"),
    ],
)
async def test_deterministic_checks_survive_an_unavailable_judge(text, source, status, label):
    row = await verify(
        ClaimsEngine(Mock(side_effect=RuntimeError("offline"))),
        [document(content=source)],
        mode="llm",
        claim=Claim("check", text),
    )
    assert row.status is status
    assert row.label == label
    assert [cite["doc_id"] for cite in row.citations] == ["doc-0"]
    assert row.rationale and "unavailable" not in row.rationale.lower()


@pytest.mark.parametrize("shape", ["flat", "nested"])
async def test_directional_evidence_outweighs_neutral_on_another_document(shape):
    analyze = Mock()
    engine = ClaimsEngine(analyze)
    neutral = [{"label": "neutral", "score": 0.999}]
    support = [{"label": "entailment", "score": 0.91}]
    engine.verifier._nli = Mock(side_effect=[neutral, support] if shape == "flat" else [[neutral], [support]])
    row = await verify(engine, [document(0), document(1, primary=True)])
    assert row.status is VerificationStatus.VERIFIED
    assert row.confidence == 0.91
    assert [cite["doc_id"] for cite in row.citations] == ["doc-1"]
    analyze.assert_not_called()


@pytest.mark.parametrize("output", [[{"label": "LABEL_0", "score": 0.99}], [{"label": "entailment", "score": 1.3}], []])
async def test_unusable_nli_output_is_unavailable_and_can_use_hybrid_fallback(output):
    analyze = Mock(return_value='{"label":"refuted","confidence":0.98}')
    engine = ClaimsEngine(analyze)
    engine.verifier._nli = Mock(return_value=[output])
    row = await verify(engine, [document()], mode="nli")
    assert row.status is VerificationStatus.UNVERIFIED
    assert "unavailable" in row.rationale.lower()
    analyze.assert_not_called()
    row = await verify(engine, [document()], mode="hybrid")
    assert row.status is VerificationStatus.REFUTED
    analyze.assert_called_once()


async def test_low_confidence_local_direction_remains_distinct_from_no_model():
    engine = ClaimsEngine(Mock())
    local(engine, "entailment", 0.35)
    row = await verify(engine, [document(primary=True)], mode="nli")
    assert (row.status, row.confidence) == (VerificationStatus.UNVERIFIED, 0.35)
    assert "below confidence threshold" in row.rationale.lower()
    assert row.source_authority is SourceAuthority.PRIMARY


async def test_caller_confidence_threshold_controls_remote_decision():
    engine = ClaimsEngine(Mock(return_value='{"label":"supported","confidence":0.65}'))
    result = await engine.verify_claims_only(
        [Claim("c1", FACT)],
        "What covers the roof?",
        [document()],
        claim_verifier="llm",
        claims_conf_threshold=0.6,
    )
    assert result.verifications[0].status is VerificationStatus.VERIFIED


@pytest.mark.parametrize("throttled", [False, True], ids=["budget", "provider-health"])
async def test_authority_survives_a_skipped_remote_judge(monkeypatch, throttled):
    import tldw_Server_API.app.core.Claims_Extraction.claims_engine as module

    monkeypatch.setattr(module, "should_throttle_claims_provider", lambda **kwargs: (throttled, "test"))
    budget = Mock(exhausted_reason="tokens")
    budget.remaining_ratio.return_value = 0.0
    budget.reserve.return_value = False
    analyze = Mock()
    verifier = ClaimsEngine(analyze).verifier
    row = await verifier.verify(
        Claim("c1", FACT), "What covers the roof?", [document(primary=True)], mode="llm", budget=budget
    )
    assert row.source_authority is SourceAuthority.PRIMARY
    assert row.label == "nei"
    analyze.assert_not_called()
