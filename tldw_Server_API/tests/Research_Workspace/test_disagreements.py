"""Phase 3 characterization tests and the offline release gate. No production Explorer is assumed."""

from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Claims_Extraction import artifact_verification as verification
from tldw_Server_API.app.core.Claims_Extraction import claims_engine
from tldw_Server_API.app.core.Claims_Extraction.adjudicator import ClaimAdjudicator
from tldw_Server_API.app.core.RAG.rag_service.types import Document, VerificationStatus
from tldw_Server_API.app.core.Research.models import ResearchEvidenceNote
from tldw_Server_API.app.core.Research.synthesizer import _extract_contradictions
from tldw_Server_API.app.core.Research_Workspace import claim_evidence
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
    Head,
    ReviewConflict,
    ReviewUnavailable,
    canonical,
    digest,
)
from tldw_Server_API.app.core.Sync_Contracts import research_studio


@pytest.fixture
def selection():
    """An owner's live workspace with two selected documents and an out-of-scope distractor."""
    links = [
        {"id": key, "selected": key != "other", "media_id": mid, "version": 1, "source_type": "media"}
        for mid, key in enumerate(("left", "right", "other"), 1)
    ]
    rows = {
        mid: {"id": mid, "uuid": f"doc-{mid}", "version": 1, "owner_user_id": 101, "content": text}
        for mid, text in enumerate(("Experienced staff output rose 13%.", "Trainee output fell 8%.", "PRIVATE"), 1)
    }
    db = SimpleNamespace(owner_user_id="101", workspace_store=SimpleNamespace(list_workspace_sources=lambda _: links))
    media = SimpleNamespace(get_media_by_id=Mock(side_effect=lambda mid, **kw: rows.get(mid)))
    head = Head("101", "ws", "card", "ledger", 1, "v1", digest("table"), "s1", 1, "run")
    return SimpleNamespace(db=db, media=media, head=head, rows=rows, links=links)


def _resolve(selection):
    return claim_evidence.resolve(selection.db, selection.media, selection.head)


@pytest.mark.asyncio
async def test_source_local_verification_uses_only_one_document_and_preserves_contested_status(selection, monkeypatch):
    evidence = _resolve(selection)
    assert [call.args[0] for call in selection.media.get_media_by_id.call_args_list] == [1, 2]
    left = evidence.documents["left"]

    async def judge(self, *, claims, documents, retrieve_fn, doc_only_mode, **options):
        assert documents == [left] and retrieve_fn is None and doc_only_mode
        (claim,) = claims
        return claims_engine.VerificationResult(
            verifications=[
                claims_engine.ClaimVerification(
                    claim=claim,
                    status=VerificationStatus.CONTESTED,
                    confidence=0.9,
                    rationale="mixed",
                    evidence=[claims_engine.Evidence(doc_id=left.id, snippet=left.content)],
                )
            ],
            summary={"total": 1},
        )

    monkeypatch.setattr(claims_engine.ClaimsEngine, "verify_claims_only", judge)
    result = await verification.verify_generated_artifact_against_sources(
        artifact_type="comparison_position",
        units=[verification.ArtifactVerificationUnit("p1", left.content, claims=[left.content])],
        source_documents=[left],
        generation_provider=None,
        generation_model=None,
    )
    (item,) = result.report["claims"]
    assert result.report["contested_count"] == 1
    assert result.unit_results[0].claim_ids == [item["claim_id"]]
    assert result.unit_results[0].statuses == [item["status"]] == ["contested"]
    (ref,) = evidence.passages(item["evidence"])
    assert ref.source_id == "left"
    assert "PRIVATE" not in str(result.report)


def test_ledger_accepts_other_selected_sources_so_an_attribution_must_narrow_the_document_map(selection):
    evidence = _resolve(selection)
    foreign = evidence.documents["right"]
    raw = [{"doc_id": foreign.id, "snippet": foreign.content}]
    assert evidence.passages(raw)[0].source_id == "right"
    local = replace(evidence, documents={"left": evidence.documents["left"]})
    assert not local.passages(raw)
    assert not local.passages([{"doc_id": "media:3", "snippet": "PRIVATE"}])


def test_ledger_distinguishes_media_ids_but_identical_documents_need_deduplication(selection):
    selection.rows[2]["content"] = selection.rows[1]["content"]
    first, copy = _resolve(selection).inputs.sources
    assert first.media_id != copy.media_id and first.content_digest == copy.content_digest
    selection.links[1]["media_id"] = 1
    with pytest.raises(ReviewUnavailable):
        _resolve(selection)


@pytest.mark.parametrize("loss", ["owner", "trash", "missing", "workspace"])
def test_evidence_reresolution_fails_closed_after_loss(selection, loss):
    _resolve(selection)
    if loss == "missing":
        del selection.rows[2]
    elif loss == "workspace":
        selection.db.owner_user_id = "202"
    elif loss == "owner":
        selection.rows[2]["owner_user_id"] = 202
    else:
        selection.rows[2]["is_trash"] = True
    with pytest.raises(ReviewUnavailable):
        _resolve(selection)


def test_repeated_quote_needs_exact_offsets_and_replacement_invalidates_the_proof(selection):
    selection.rows[1]["content"] = "測定 13% / 13%"
    old = _resolve(selection)
    raw = {"doc_id": "media:1", "snippet": "13%"}
    assert not old.passages([raw])
    assert not old.passages([dict(raw, start_offset=8, end_offset=11)])
    (ref,) = old.passages([dict(raw, start_offset=9, end_offset=12)])
    encoded = canonical([asdict(ref)])
    row = {"evidence_json": encoded, "evidence_digest": digest(encoded), "issues_json": "[]"}
    assert old.present(row)["evidence"][0]["snippet"] == "13%"
    selection.rows[1]["content"] = "測定 13% / 31%"
    fresh = _resolve(selection)
    assert old.inputs != fresh.inputs
    with pytest.raises(ReviewConflict):
        fresh.present(row)


def test_research_marker_is_a_single_note_hint_even_without_opposing_positions():
    note = ResearchEvidenceNote("n", "left", "output", "finding", "However, both groups agree.", None, 1.0, {})
    hints = _extract_contradictions([note])
    assert hints[0]["marker"] == "however"
    assert (
        _extract_contradictions(
            [replace(note, text="Output rose."), replace(note, source_id="right", text="Output fell.")]
        )
        == []
    )


@pytest.mark.asyncio
async def test_model_free_adjudication_can_be_contested_even_for_identical_passages():
    """A regression witness for why an aggregate verdict alone cannot establish a pair label."""
    claim = claims_engine.Claim("x", "Output rose.")
    docs = [Document(id=str(i), content=claim.text, metadata={}) for i in (1, 2)]
    result = await ClaimAdjudicator().adjudicate(claim, docs[:1], docs[1:], claims_engine.ClaimVerification(claim))
    assert result.final_status == VerificationStatus.CONTESTED
    assert result.support_score == result.contradict_score


def test_private_positions_do_not_fit_portable_compare_sources():
    legacy = {
        "artifact_type": "compare_sources",
        "title": "Old comparison",
        "content_type": "text/markdown",
        "content": "Two reports",
        "preview_text": None,
        "summary": None,
        "source_ids": [],
        "metadata": {},
        "data": {},
    }
    assert research_studio.validate_artifact(legacy, portable=True) == legacy
    for proposed in (dict(legacy, artifact_type="disagreement"), dict(legacy, data={"positions": ["private"]})):
        with pytest.raises(ValueError):
            research_studio.validate_artifact(proposed, portable=True)


def test_frozen_pairs_have_distinct_inputs_and_hide_answers():
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import cases, evaluate, inputs

    assert evaluate(_perfect())["fixture_sha256"] == "97263f884d6ff7d00e7f555a7502038d60cf0b5f3fad519ff517f149690e57e5"
    blind = inputs()
    assert len(blind) == len(cases()) == 30
    assert Counter(row["label"] for row in cases()) == {
        "direct_conflict": 10,
        "context_difference": 10,
        "unresolved": 10,
    }
    assert len({frozenset((row["left"], row["right"])) for row in blind}) == 30
    assert all(set(row) == {"id", "question", "left", "right"} for row in blind)
    assert all(row["reason"] for row in cases())
    assert {"population", "period", "method", "unit", "denominator", "definition"} <= {
        tag for row in cases() for tag in row["tags"]
    }


def _perfect():
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import cases

    return [{"id": row["id"], "label": row["label"]} for row in cases()]


@given(missed=st.integers(0, 10), false_conflicts=st.integers(0, 20))
def test_release_threshold_is_exact_and_order_independent(missed, false_conflicts):
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate

    predictions = _perfect()
    positives = [row for row in predictions if row["label"] == "direct_conflict"]
    negatives = [row for row in predictions if row["label"] != "direct_conflict"]
    for row in positives[:missed]:
        row["label"] = "unresolved"
    for row in negatives[:false_conflicts]:
        row["label"] = "direct_conflict"
    report = evaluate(predictions[::-1])
    assert report["meets_pair_target"] == (missed <= 1 and false_conflicts == 0)
    assert report["confusion"]["direct_conflict"]["direct_conflict"] == 10 - missed
    assert len(report["errors"]) == missed + false_conflicts


@pytest.mark.parametrize("bad", ["missing", "duplicate", "foreign", "unknown"])
def test_pair_gate_rejects_unaccounted_results(bad):
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate

    predictions = _perfect()
    if bad == "missing":
        predictions.pop()
    elif bad == "duplicate":
        predictions[-1] = predictions[0]
    elif bad == "foreign":
        predictions[-1]["id"] = "alien"
    else:
        predictions[-1]["label"] = "verified"
    with pytest.raises(ValueError):
        evaluate(predictions)


@pytest.mark.parametrize(
    ("grounded", "differences", "unknown", "opposite", "label"),
    [
        (True, (), (), True, "direct_conflict"),
        (True, (), (), False, "agreement"),
        (True, (), (), None, "unresolved"),
        (False, (), (), True, "unresolved"),
        (True, (), ("denominator",), True, "unresolved"),
        (True, ("population",), (), True, "context_difference"),
        (True, ("method", "period"), ("unit",), True, "context_difference"),
        (True, ("definition", "unit"), (), False, "context_difference"),
        (False, ("method",), (), True, "unresolved"),
    ],
)
def test_comparison_rule(grounded, differences, unknown, opposite, label):
    from tldw_Server_API.app.core.Research_Workspace.disagreements import classify

    assert classify(grounded=grounded, differences=differences, unknown=unknown, opposite=opposite) == label


def test_requested_subset_precedes_media_reads(selection):
    from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import resolve_selection

    selection.links[2]["selected"] = True
    result = resolve_selection(selection.db, selection.media, "ws", ("left", "right"))
    assert list(result.documents) == ["left", "right"]
    assert {call.args[0] for call in selection.media.get_media_by_id.call_args_list} == {1, 2}
    assert "PRIVATE" not in str(result.manifest)


def test_copies_are_one_input(selection):
    from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import resolve_selection

    selection.rows[2]["content"] = selection.rows[1]["content"]
    result = resolve_selection(selection.db, selection.media, "ws", ("left", "right"))
    assert result.can_run is False
    assert [item.state for item in result.coverage] == ["usable", "duplicate"]
