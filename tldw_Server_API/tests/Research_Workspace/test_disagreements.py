"""Phase 3 characterization tests and the offline release gate. No production Explorer is assumed."""

import json
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Claims_Extraction import artifact_verification as verification
from tldw_Server_API.app.core.Claims_Extraction import claims_engine
from tldw_Server_API.app.core.Claims_Extraction.adjudicator import ClaimAdjudicator
from tldw_Server_API.app.core.RAG.rag_service.types import Document, VerificationStatus
from tldw_Server_API.app.core.Research.models import ResearchEvidenceNote
from tldw_Server_API.app.core.Research.synthesizer import _extract_contradictions
from tldw_Server_API.app.core.Research_Workspace import claim_evidence
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
    CannotCheck,
    Head,
    ReviewConflict,
    ReviewUnavailable,
    canonical,
    digest,
)
from tldw_Server_API.app.core.Research_Workspace.disagreements import STATUSES
from tldw_Server_API.app.core.Sync_Contracts import research_studio


def test_the_pair_rules_know_every_verification_status():
    assert {status.value for status in VerificationStatus} == STATUSES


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
    with pytest.raises(CannotCheck, match="duplicate_document"):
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
    refused = pytest.raises(ReviewUnavailable) if loss == "workspace" else pytest.raises(CannotCheck, match="^source_unavailable$")
    with refused:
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


def test_release_threshold_is_exact_and_order_independent():
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate

    for missed, false_conflicts in product(range(11), range(21)):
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


# What a careful reader takes from each frozen pair: the two directions, the details both texts state alike, and
# those that only one text states or that differ. A detail in none of them is stated by neither text.
_REMOTE = {"period": "2025", "comparator": "office", "measure": "tasks", "unit": "%", "denominator": "hour"}
_READINGS = {
    "pair-01": (
        ("decrease", "increase"),
        {"setting": "plant B", "period": "2024", "comparator": "2023", "measure": "rejected parts"},
        {"denominator": "thousand inspected"},
        {"denominator": "thousand produced"},
    ),
    "pair-02": (
        ("yes", "no"),
        {"setting": "Oak Library", "period": "2022", "measure": "copies of edition 8", "method": "final shelf audit"},
        {},
        {},
    ),
    "pair-03": (
        ("yes", "no"),
        {},
        {"setting": "Lake Council", "period": "6 May 2024", "measure": "motion 17", "method": "signed minutes"},
        {"period": "Tuesday"},
    ),
    "pair-04": (
        ("yes", "no"),
        {"setting": "east entrance at Station S", "period": "10:00 UTC on 1 June 2025", "method": "security log"},
        {},
        {},
    ),
    "pair-05": (
        ("decrease", "increase"),
        {
            "population": "adult walk-ins",
            "setting": "Clinic A",
            "period": "Q2 2024",
            "comparator": "Q1",
            "measure": "median wait",
            "unit": "minutes",
            "method": "ticket logs",
        },
        {},
        {},
    ),
    "pair-06": (
        ("decrease", "increase"),
        {
            "setting": "plant B",
            "period": "2024",
            "comparator": "2023",
            "measure": "rejected parts",
            "denominator": "thousand inspected",
            "method": "register",
        },
        {},
        {},
    ),
    "pair-07": (
        ("yes", "unknown"),
        {"measure": "copies of edition 8"},
        {"setting": "Oak Library", "period": "2022", "method": "final audit"},
        {},
    ),
    "pair-08": (
        ("decrease", "increase"),
        {"period": "2024", "measure": "rejection rate"},
        {"setting": "plant B", "comparator": "2023", "denominator": "thousand inspected"},
        {},
    ),
    "pair-09": (
        ("decrease", "increase"),
        {
            "population": "adults",
            "setting": "Clinic A",
            "period": "Q2 2024",
            "comparator": "Q1",
            "method": "ticket logs",
        },
        {"measure": "median wait"},
        {"measure": "mean wait"},
    ),
    "pair-10": (
        ("increase", "unknown"),
        {},
        {**_REMOTE, "population": "experienced staff", "method": "randomized trial"},
        {},
    ),
    "pair-11": (
        ("increase", "decrease"),
        {"measure": "daily use", "unit": "%"},
        {"setting": "meter R", "period": "April 2024", "comparator": "March"},
        {},
    ),
    "pair-12": (
        ("increase", "decrease"),
        {
            "setting": "North Club",
            "period": "July 2025",
            "comparator": "June 2025",
            "measure": "active members",
            "method": "register",
        },
        {"definition": "a login in 30 days"},
        {"definition": "a purchase in 30 days"},
    ),
    "pair-13": (
        ("yes", "no"),
        {"setting": "Lake Council", "period": "6 May 2024", "measure": "motion 17", "method": "signed minutes"},
        {},
        {},
    ),
    "pair-14": (
        ("yes", "unknown"),
        {},
        {"setting": "east entrance at Station S", "period": "10:00 UTC on 1 June 2025"},
        {},
    ),
    "pair-15": (
        ("yes", "no"),
        {"setting": "team Q", "period": "FY2026", "measure": "travel", "definition": "adopted operating budget"},
        {},
        {},
    ),
    "pair-16": (
        ("decrease", "increase"),
        {
            "population": "adults",
            "setting": "Trial K",
            "period": "2023",
            "comparator": "placebo",
            "measure": "mean fever duration",
        },
        {"method": "thermometer readings"},
        {"method": "self-reports"},
    ),
    "pair-17": (
        ("increase", "decrease"),
        {
            "setting": "building R",
            "period": "April 2024",
            "comparator": "March 2024",
            "measure": "mean daily use",
            "unit": "kWh",
            "method": "meter",
        },
        {},
        {},
    ),
    "pair-18": (
        ("decrease", "increase"),
        {"setting": "Clinic A", "period": "Q2 2024", "measure": "wait"},
        {"population": "adult walk-ins", "comparator": "Q1"},
        {},
    ),
    "pair-19": (
        ("yes", "no"),
        {"period": "10:00 UTC on 1 June 2025"},
        {"setting": "east entrance at Station S"},
        {"setting": "west entrance at Station S"},
    ),
    "pair-20": (
        ("decrease", "increase"),
        {"comparator": "office", "measure": "tasks", "denominator": "hour"},
        {"population": "trainees", "period": "January 2024", "method": "randomized trial"},
        {"population": "senior engineers", "period": "March 2025", "method": "survey"},
    ),
    "pair-21": (
        ("yes", "no"),
        {"setting": "Lake Council", "measure": "motion 17"},
        {"period": "6 May 2024"},
        {"period": "6 May 2025"},
    ),
    "pair-22": (
        ("increase", "decrease"),
        {
            "population": "paid members",
            "setting": "North Club",
            "period": "July 2025",
            "comparator": "June 2025",
            "definition": "a login in the past 30 days",
            "method": "annual register",
        },
        {},
        {},
    ),
    "pair-23": (
        ("yes", "unknown"),
        {"measure": "travel"},
        {"setting": "team Q", "period": "FY2026", "definition": "adopted operating budget"},
        {"definition": "draft"},
    ),
    "pair-24": (
        ("decrease", "increase"),
        {
            "population": "adults",
            "setting": "Trial K",
            "period": "2023",
            "comparator": "placebo",
            "measure": "mean fever duration",
            "unit": "hours",
            "method": "thermometer",
        },
        {},
        {},
    ),
    "pair-25": (
        ("decrease", "unknown"),
        {"measure": "fever duration"},
        {"population": "adults", "setting": "Trial K", "comparator": "placebo", "unit": "hours"},
        {},
    ),
    "pair-26": (
        ("increase", "decrease"),
        {**_REMOTE, "method": "randomized trial"},
        {"population": "experienced staff"},
        {"population": "trainees"},
    ),
    "pair-27": (
        ("increase", "unknown"),
        {},
        {"population": "paid members", "setting": "North Club", "period": "July", "method": "register"},
        {"measure": "active membership"},
    ),
    "pair-28": (
        ("increase", "decrease"),
        {
            "setting": "the agency",
            "period": "2025",
            "comparator": "2024",
            "measure": "total grants",
            "method": "accounts",
        },
        {"unit": "current dollars"},
        {"unit": "inflation-adjusted dollars"},
    ),
    "pair-29": (
        ("increase", "decrease"),
        {**_REMOTE, "population": "experienced staff", "method": "randomized trial"},
        {},
        {},
    ),
    "pair-30": (
        ("unknown", "unknown"),
        {"setting": "probe 9", "period": "noon UTC on 1 April 2025", "measure": "temperature"},
        {"unit": "degrees Fahrenheit"},
        {"unit": "degrees Celsius"},
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "outcome"), [('{"positions": []}', ("label", "unresolved")), ("no JSON", None)])
async def test_the_evaluation_shows_the_model_only_the_question_and_the_texts(reply, outcome):
    from tldw_Server_API.app.core.Research_Workspace.disagreements import DIMENSIONS
    from tldw_Server_API.tests.Research_Workspace.disagreement_run import predict

    asked = []

    def ask(endpoint, data, prompt, *args, **kwargs):
        asked.append(json.loads(prompt))
        return reply

    if outcome is None:
        # A source that could not be read must never count as a correct "unresolved".
        with pytest.raises(Exception, match="could be read"):
            await predict("Did it rise?", "It rose.", "It fell.", analyze_fn=ask)
    else:
        assert outcome in (await predict("Did it rise?", "It rose.", "It fell.", analyze_fn=ask)).items()
    assert [(a.pop("question"), a.pop("excerpt")) for a in asked] == [
        ("Did it rise?", "It rose."),
        ("Did it rise?", "It fell."),
    ]
    assert asked == [{"scope": dict.fromkeys(DIMENSIONS)}] * 2


def test_a_conflict_between_any_two_findings_decides_the_pair():
    from tldw_Server_API.tests.Research_Workspace.disagreement_run import pair_label

    assert pair_label(["agreement", "direct_conflict", "context_difference"]) == "direct_conflict"
    assert pair_label(["unresolved", "agreement"]) == "agreement"
    assert pair_label([]) == "unresolved"


@pytest.mark.parametrize("words", [{}, {"increase": "yes", "decrease": "no"}], ids=["measured", "yes or no"])
def test_the_pair_rules_can_meet_the_release_gate_on_a_correct_reading(words):
    """No model runs here. If this fails, no model can pass, however well it reads."""
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import Passage
    from tldw_Server_API.app.core.Research_Workspace.disagreements import (
        DIMENSIONS,
        Position,
        Scope,
        Wording,
        compare,
        pair_key,
    )
    from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate

    def position(side, direction, stated):
        refs = (Passage(side, 0, 6, digest("quoted")),)
        return Position(
            id=side,
            source_id=side,
            proposition="question",
            assertion="A finding.",
            direction=words.get(direction, direction),
            scope=Scope(**stated),
            status="verified",
            passages=refs,
            scope_passages=tuple((name, refs) for name in stated),
            scope_gaps=tuple((name, "not_stated") for name in DIMENSIONS if name not in stated),
        )

    def label(a, b, same, left, right):
        """Every detail that both texts give in other words differs in these readings."""
        first, second = position("a", a, {**same, **left}), position("b", b, {**same, **right})
        differs = tuple(name for name in left if name in right)
        return compare(first, second, Wording(pair_key(first, second), different=differs)).label

    report = evaluate(
        [{"id": key, "label": label(a, b, same, left, right)} for key, ((a, b), same, left, right) in _READINGS.items()]
    )
    assert report["meets_pair_target"], report["errors"]
    assert report["confusion"]["direct_conflict"]["direct_conflict"] == 10
    assert report["confusion"]["context_difference"]["context_difference"] == 10
