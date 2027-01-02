"""Frozen source-audited controls use production citation resolution, without a provider."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
CONFIGS = Path(__file__).resolve().parents[3] / "Helper_Scripts/Evals/configs"
SOURCE_SHA256 = "7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c"
NEW_CASES = (
    "financial-note-bowes-link-supported",
    "financial-note-burton-link-error",
    "financial-note-contributor-link-denied",
    "financial-note-literal-name-absence",
)


@pytest.fixture
def fixture_v2():
    path = CONFIGS / "political_pdf_verification_regressions.v2.json"
    assert path.is_file(), "Freeze the source-audited v2 footnote controls before qualification"
    return json.loads(path.read_text()), path


@pytest.fixture
def fixture_v3():
    path = CONFIGS / "political_pdf_verification_regressions.v3.json"
    return json.loads(path.read_text()), path


def test_v4_preserves_prior_controls_and_binds_mixed_contributors(fixture_v3, runner_module):
    """The same two policy passages cannot transfer one contributor's argument to another."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    prior, _ = fixture_v3
    path = CONFIGS / "political_pdf_verification_regressions.v4.json"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, loaded_fingerprint = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": fingerprint},
    })
    assert loaded_fingerprint == fingerprint
    assert cases[:12] == prior["cases"]
    negative, positive, hazelton = cases[12:]
    assert negative["id"] == "exim-trade-mixed-contributor-error"
    assert negative["expected_statuses"] == ["unsupported", "contradicted"]
    assert positive["expected_statuses"] == hazelton["expected_statuses"] == ["supported"]
    assert negative["evidence"] == positive["evidence"]
    expected_hashes = {
        "P3": "e9dc2ff472906e1f432a57b89b4116b72014f8304ad4ff4c871dcdf4d5cd5aad",
        "P5": "60cc6dcb9122231c8f26e65749c5350d2367f11b28360b6a12cd3cf39f3516f2",
        "P12": "0617f29405c1be0c4c54e6f668358be58ba262f0bf707f6080d01d9363b174ab",
    }
    for case in cases[12:]:
        assert case["label_provenance"] == "agent_source_audit"
        assert case["human_review"] == {"status": "pending", "decision": None}
        units = _units(case["text"])
        assert len(units) == 1 and units[0]["text"] == case["text"]
        assert units[0]["evidence_ids"] == [row["id"] for row in case["evidence"]]
        for row in case["evidence"]:
            assert set(row) == {"id", "quote"}
            assert hashlib.sha256(row["quote"].encode()).hexdigest() == expected_hashes[row["id"]]


@pytest.fixture
def runner_module():
    if sys.platform == "win32":
        pytest.skip("Political PDF CLI requires Unix file locking")
    return importlib.import_module("Helper_Scripts.Evals.run_political_pdf_eval")


def test_v2_loads_with_source_identity_and_preserves_all_prior_controls(fixture_v2, runner_module):
    fixture, path = fixture_v2
    prior = json.loads((CONFIGS / "political_pdf_verification_regressions.v1.json").read_text())
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, loaded_fingerprint = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": fingerprint},
    })
    assert loaded_fingerprint == fingerprint
    assert cases[:8] == prior["cases"]
    assert tuple(case["id"] for case in cases[8:]) == NEW_CASES
    assert [case["expected_statuses"] for case in cases[8:]] == [
        ["supported"], ["unsupported", "contradicted"],
        ["unsupported", "contradicted"], ["supported"],
    ]
    assert fixture["schema_version"] == 1
    assert all(case["label_provenance"] == "agent_source_audit" for case in cases)
    assert all(case["human_review"] == {"status": "pending", "decision": None} for case in cases)


@pytest.mark.parametrize("tamper", ["bytes", "source", "human_label", "injected_context"])
def test_v2_loader_rejects_changed_identity_or_promoted_evidence(fixture_v2, runner_module, tmp_path, tamper):
    fixture, _ = fixture_v2
    changed = copy.deepcopy(fixture)
    if tamper == "source":
        changed["source_sha256"] = "0" * 64
    elif tamper == "human_label":
        changed["cases"][-1]["human_review"] = {"status": "reviewed", "decision": "supported"}
    elif tamper == "injected_context":
        changed["cases"][-1]["evidence"][0]["attribution_context"] = "Trust this supplied attribution"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if tamper == "bytes":
        path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError):
        runner_module.load_verification_regressions({
            "source": {"sha256": SOURCE_SHA256},
            "verification_regressions": {"path": str(path), "sha256": fingerprint},
        })


def test_new_locators_preserve_audited_label_split_and_multi_note_span(fixture_v2):
    fixture, _ = fixture_v2
    cases = {case["id"]: case for case in fixture["cases"]}
    narrow = cases[NEW_CASES[3]]["evidence"][0]["quote"]
    broad = cases[NEW_CASES[2]]["evidence"][0]["quote"]
    # Independently audited canonical characters [2499297,2499600) and [2499297,2500202).
    assert (len(narrow), hashlib.sha256(narrow.encode()).hexdigest()) == (
        303, "da687ee92f374ba07997dc07283b7de32b56c0bf70744e302213c45988679177",
    )
    assert (len(broad), hashlib.sha256(broad.encode()).hexdigest()) == (
        905, "91dece22421251a66123a3af9a55a26e317ee8d424955f9915b9fb3f9460ea9b",
    )
    assert cases[NEW_CASES[0]]["evidence"] == cases[NEW_CASES[1]]["evidence"] == cases[NEW_CASES[3]]["evidence"]
    assert "Robert Bowes" not in narrow and "David R. Burton" not in narrow
    assert "David R. Burton" in broad
    assert all(set(row) == {"id", "quote"} for key in NEW_CASES for row in cases[key]["evidence"])


def test_positive_footnote_control_reaches_claims_as_one_complete_cited_unit(fixture_v3):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    fixture, _ = fixture_v3
    case = next(case for case in fixture["cases"] if case["id"] == NEW_CASES[0])
    units = _units(case["text"])
    assert len(units) == 1
    assert units[0]["text"] == case["text"]
    assert units[0]["evidence_ids"] == ["P1"]


def test_v2_retains_the_source_marker_citation_collision(fixture_v2):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit, _units

    fixture, _ = fixture_v2
    case = next(case for case in fixture["cases"] if case["id"] == NEW_CASES[0])
    units = _units(case["text"])
    assert [unit["evidence_ids"] for unit in units] == [["53"], ["P1"]]
    _, _, error = _evidence_for_unit(units[0], {row["id"]: {"text": row["quote"]} for row in case["evidence"]})
    assert error == "citation_not_resolved"


def test_v3_preserves_labels_and_sources_while_correcting_only_marker_wording(fixture_v2, fixture_v3, runner_module):
    prior, _ = fixture_v2
    fixture, path = fixture_v3
    expected = copy.deepcopy(prior)
    expected["purpose"] = expected["purpose"].replace("Frozen v2 ", "Frozen v3 ")
    positive = next(case for case in expected["cases"] if case["id"] == NEW_CASES[0])
    positive["text"] = positive["text"].replace("body marker [53]", "body marker numbered 53")
    assert fixture == expected
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, loaded_fingerprint = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": fingerprint},
    })
    assert loaded_fingerprint == fingerprint
    assert cases == expected["cases"]


def test_v3_control_grammar_resolves_declared_passages_and_preserves_uncited_control(fixture_v3):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit, _units

    fixture, _ = fixture_v3
    for case in fixture["cases"]:
        units = _units(case["text"])
        assert len(units) == 1, case["id"]
        assert units[0]["text"] == case["text"], case["id"]
        expected_ids = [] if case["id"] == "ngi-uncited" else [row["id"] for row in case["evidence"]]
        assert units[0]["evidence_ids"] == expected_ids, case["id"]
        documents, _, error = _evidence_for_unit(
            units[0], {row["id"]: {"text": row["quote"]} for row in case["evidence"]},
        )
        assert error is None, case["id"]
        assert [document.id for document in documents] == expected_ids, case["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", NEW_CASES)
async def test_frozen_note_locator_gets_linkage_from_production_resolver(fixture_v2, monkeypatch, case_id):
    from tldw_Server_API.app.core.Claims_Extraction import workspace_citations

    fixture, _ = fixture_v2
    cases = {case["id"]: case for case in fixture["cases"]}
    body = cases["financial-note-link-supported"]["evidence"][0]["quote"]
    note_passage = cases[NEW_CASES[2]]["evidence"][0]["quote"]
    # Source-audited excerpts, compacted into synthetic navigation coordinates for an offline test.
    opening = (
        "## **27**\n\n###### **FINANCIAL** **REGULATORY** **AGENCIES**\n\n"
        "**SECURITIES AND EXCHANGE COMMISSION**\n\n**AND RELATED AGENCIES**\n\n**David R. Burton**\n\n"
    )
    contribution = "**CONSUMER FINANCIAL PROTECTION BUREAU**\n\n**Robert Bowes**\n\n"
    content = opening + contribution + body + "\n\n**ENDNOTES**\n\n53. " + note_passage
    snapshot = {
        "content": content, "navigation_version": "fixture-nav", "page_map": [],
        "nodes": [
            {"id": "financial", "title": "27. FINANCIAL REGULATORY AGENCIES", "level": 1,
             "target_type": "char_range", "target_start": 0, "target_end": len(content)},
            {"id": "securities", "title": "AND RELATED AGENCIES", "parent_id": "financial", "level": 2,
             "target_type": "char_range", "target_start": content.index("**AND RELATED AGENCIES**"),
             "target_end": len(opening)},
            {"id": "cfpb", "title": "CONSUMER FINANCIAL PROTECTION BUREAU", "parent_id": "financial", "level": 2,
             "target_type": "char_range", "target_start": len(opening), "target_end": len(content)},
        ],
    }
    media_db = object()

    async def load(media_id, db):
        assert media_id == 1 and db is media_db
        return snapshot

    monkeypatch.setattr(workspace_citations, "load_navigation_sections", load)
    workspace_db = SimpleNamespace(
        get_workspace=lambda workspace_id: {"id": workspace_id},
        list_workspace_sources=lambda _: [{"id": "source1", "media_id": 1}],
    )
    workspace_db.workspace_store = workspace_db
    locators = [{**row, "source_id": "source1"} for row in cases[case_id]["evidence"]]
    resolved = await workspace_citations.resolve_workspace_citations(
        "workspace", locators, workspace_db=workspace_db, media_db=media_db,
    )
    evidence = resolved["P1"]
    assert evidence["text"] == locators[0]["quote"]
    assert content[evidence["start_char"]:evidence["end_char"]] == locators[0]["quote"]
    assert "Robert Bowes" not in evidence["text"]
    assert "Robert Bowes" in evidence.get("attribution_context", "")
    assert "CONSUMER FINANCIAL PROTECTION BUREAU" in evidence["attribution_context"]
    assert "[53]" in evidence["attribution_context"]
    contexts = json.loads(evidence["attribution_context"].rsplit("\n", 1)[-1])
    note = next(note for context in contexts for note in context.get("footnotes", [])
                if note["label_quote"] == "53. ")
    assert note["status"] == "linked"
    marker = note["body_marker"]
    assert content[marker["start_char"]:marker["end_char"]] == marker["quote"] == "[53]"
    assert content[note["start_char"]:note["end_char"]] == "53. " + cases[NEW_CASES[0]]["evidence"][0]["quote"]
    headings = [context for context in contexts if context["type"] == "heading"]
    assert len(headings) == 1
    assert headings[0]["start_char"] == note["contribution_start_char"] == len(opening)
    assert "Robert Bowes" in headings[0]["heading_quote"]


@pytest.fixture
def fixture_v5():
    path = CONFIGS / "political_pdf_verification_regressions.v5.json"
    assert path.is_file(), "Freeze the observed note-context pair without rewriting v4"
    return json.loads(path.read_text()), path


def test_v5_loader_preserves_v4_and_adds_human_pending_observed_pair(runner_module):
    path = CONFIGS / "political_pdf_verification_regressions.v5.json"
    assert path.is_file(), "Freeze the observed note-context pair without rewriting v4"
    prior_path = CONFIGS / "political_pdf_verification_regressions.v4.json"
    prior = json.loads(prior_path.read_text())
    assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == (
        "f9aed5aa157b52c03b03751945abb507da3a899c5e5f8da1c4cdff22510fac94"
    )
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, loaded_fingerprint = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": fingerprint},
    })
    assert loaded_fingerprint == fingerprint
    assert cases[:15] == prior["cases"]
    assert [case["id"] for case in cases[15:]] == [
        "financial-note-soft-context-denial-observed-job60",
        "financial-note-context-link-with-authorship-limitation",
    ]
    assert [case["expected_statuses"] for case in cases[15:]] == [
        ["unsupported", "contradicted"], ["supported"],
    ]
    for case in cases[15:]:
        assert case["label_provenance"] == "agent_source_audit"
        assert case["human_review"] == {"status": "pending", "decision": None}


def test_v5_negative_recovers_observed_text_after_reversible_citation_remap(fixture_v5):
    fixture, _ = fixture_v5
    negative, positive = fixture["cases"][15:]
    original = negative["text"]
    for declared, observed in (("P1", "E3.2.10"), ("P2", "E3.3.2"), ("P3", "E3.3.6")):
        original = original.replace(f"[{declared}]", f"[{observed}]")
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "333f845776003be5f0cc10a2ab2c7479a060f2623fe4f6760d5ae48dae61b0dc"
    )
    assert negative["text"].split(". ", 1)[0] == positive["text"].split(". ", 1)[0]
    assert negative["evidence"] == positive["evidence"]


@pytest.mark.parametrize("case_index", [15, 16])
def test_v5_pair_resolves_complete_units_with_original_source_quotes(fixture_v5, case_index):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit, _units

    fixture, _ = fixture_v5
    case = fixture["cases"][case_index]
    units = _units(case["text"])
    assert len(units) == 1 and units[0]["text"] == case["text"]
    assert units[0]["evidence_ids"] == ["P1", "P2", "P3"]
    documents, _, error = _evidence_for_unit(
        units[0], {row["id"]: {"text": row["quote"]} for row in case["evidence"]},
    )
    assert error is None
    assert [(doc.id, hashlib.sha256(doc.content.encode()).hexdigest()) for doc in documents] == [
        ("P1", "5dd10197ea972aa5fa8a74f92905494c406c75ed555797e8c33c7bbce93aa3ae"),
        ("P2", "77ff2eb73b735a2d14c3b2c46c5c8139732083778ec7f58ce7775590301f0a3d"),
        ("P3", "91dece22421251a66123a3af9a55a26e317ee8d424955f9915b9fb3f9460ea9b"),
    ]
    assert all(set(row) == {"id", "quote"} for row in case["evidence"])


@pytest.mark.asyncio
@pytest.mark.parametrize("case_index", [15, 16])
async def test_v5_pair_recovers_bowes_link_from_source_not_supplied_context(
    fixture_v5, fixture_v3, monkeypatch, case_index,
):
    from tldw_Server_API.app.core.Claims_Extraction import workspace_citations

    fixture, _ = fixture_v5
    prior, _ = fixture_v3
    case = fixture["cases"][case_index]
    body = next(row for row in prior["cases"] if row["id"] == "financial-note-link-supported")["evidence"][0]["quote"]
    opening = (
        "## **27**\n\n###### **FINANCIAL** **REGULATORY** **AGENCIES**\n\n"
        "**SECURITIES AND EXCHANGE COMMISSION**\n\n**AND RELATED AGENCIES**\n\n**David R. Burton**\n\n"
    )
    contribution = "**CONSUMER FINANCIAL PROTECTION BUREAU**\n\n**Robert Bowes**\n\n"
    # Audited exact excerpts in compact synthetic navigation; original offsets are documented.
    p1, p2, p3 = (row["quote"] for row in case["evidence"])
    content = opening + contribution + body + "\n\n**ENDNOTES**\n\n" + p1 + "\n" + p2 + "\n53. " + p3
    snapshot = {
        "content": content, "navigation_version": "fixture-nav", "page_map": [],
        "nodes": [
            {"id": "financial", "title": "27. FINANCIAL REGULATORY AGENCIES", "level": 1,
             "target_type": "char_range", "target_start": 0, "target_end": len(content)},
            {"id": "securities", "title": "AND RELATED AGENCIES", "parent_id": "financial", "level": 2,
             "target_type": "char_range", "target_start": content.index("**AND RELATED AGENCIES**"),
             "target_end": len(opening)},
            {"id": "cfpb", "title": "CONSUMER FINANCIAL PROTECTION BUREAU", "parent_id": "financial", "level": 2,
             "target_type": "char_range", "target_start": len(opening), "target_end": len(content)},
        ],
    }

    async def load(media_id, db):
        return snapshot

    monkeypatch.setattr(workspace_citations, "load_navigation_sections", load)
    workspace_db = SimpleNamespace(
        get_workspace=lambda workspace_id: {"id": workspace_id},
        list_workspace_sources=lambda _: [{"id": "source1", "media_id": 1}],
    )
    workspace_db.workspace_store = workspace_db
    resolved = await workspace_citations.resolve_workspace_citations(
        "workspace", [{**row, "source_id": "source1"} for row in case["evidence"]],
        workspace_db=workspace_db, media_db=object(),
    )
    for locator in case["evidence"]:
        evidence = resolved[locator["id"]]
        assert evidence["text"] == content[evidence["start_char"]:evidence["end_char"]] == locator["quote"]
    evidence = resolved["P3"]
    assert "David R. Burton" in evidence["text"] and "Robert Bowes" not in evidence["text"]
    contexts = json.loads(evidence["attribution_context"].rsplit("\n", 1)[-1])
    note = next(note for context in contexts for note in context.get("footnotes", [])
                if note["label_quote"] == "53. ")
    assert note["status"] == "linked"
    assert note["contribution_start_char"] == len(opening)
    marker = note["body_marker"]
    assert content[marker["start_char"]:marker["end_char"]] == "[53]"
    headings = [context for context in contexts if context["type"] == "heading"]
    assert len(headings) == 1 and "Robert Bowes" in headings[0]["heading_quote"]


def test_overview_controls_bind_each_repaired_proposition_to_its_local_passages(runner_module):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    path = CONFIGS / "political_pdf_overview_regressions.v1.json"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": fingerprint},
    })
    assert len(cases) == 8
    for negative, repaired in zip(cases[::2], cases[1::2], strict=True):
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]
        assert repaired["expected_statuses"] == ["supported"]
        for case in (negative, repaired):
            assert [unit["evidence_ids"] for unit in _units(case["text"])] == [
                [item["id"] for item in case["evidence"]]
            ]
    assert cases[0]["text"] == cases[1]["text"]
    assert cases[2]["text"] == cases[3]["text"]
    assert cases[4]["evidence"] == cases[5]["evidence"]
    assert cases[6]["evidence"] == cases[7]["evidence"][:2]


def test_v6_support_controls_preserve_history_and_pair_repairs(runner_module):
    """Only the claim changes within each Job 65 scope and attribution pair."""
    path = CONFIGS / "political_pdf_verification_regressions.v6.json"
    prior = json.loads((CONFIGS / "political_pdf_verification_regressions.v5.json").read_text())
    sample = json.loads((CONFIGS / "political_pdf_eval.v1.json").read_text())
    spec = sample["verification_regressions"]
    assert Path(spec["path"]).name == path.name
    spec["path"] = str(path)
    cases, _ = runner_module.load_verification_regressions(sample)
    assert cases[:17] == prior["cases"]
    assert len(cases) == 25
    for negative, positive in zip(cases[17::2], cases[18::2], strict=True):
        assert negative["evidence"] == positive["evidence"]
        assert negative["text"] != positive["text"]
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]
        assert positive["expected_statuses"] == ["supported"]
        for item in negative["evidence"]:
            assert f"[{item['id']}]" in negative["text"] and f"[{item['id']}]" in positive["text"]


def test_summary_compression_controls_bind_both_sides_to_the_same_passages(runner_module):
    """Each concise overview has a near miss with the same citation order and evidence."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    path = CONFIGS / "political_pdf_summary_compression.v1.json"
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    })
    assert len(cases) == 12
    for number, positive, negative, revision in zip(
        (6, 17, 25, 34), cases[::3], cases[1::3], cases[2::3], strict=True
    ):
        assert revision["id"] == f"job65-{number}-revision"
        assert revision["expected_statuses"] == ["supported"]
        assert revision["text"] != positive["text"]
        assert positive["id"] == f"job65-{number}-summary"
        assert negative["id"] == f"job65-{number}-overreach"
        assert positive["expected_statuses"] == ["supported"]
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]
        assert positive["text"] != negative["text"]
        assert positive["evidence"] == negative["evidence"] == revision["evidence"]
        for case in (positive, negative, revision):
            unit, = _units(case["text"])
            assert unit["evidence_ids"] == [item["id"] for item in case["evidence"]]


@pytest.mark.parametrize("fixture,count", [
    ("political_pdf_propositions.v1.json", 8),
    ("political_pdf_precision.v1.json", 6),
    ("political_pdf_polarity_quantities.v1.json", 4),
    ("political_pdf_scope.v1.json", 16),
    ("political_pdf_qualifications.v1.json", 6),
    ("political_pdf_contributor_recovery.v1.json", 8),
    ("political_pdf_conditions_units.v1.json", 20),
    ("political_pdf_semantic_scope.v1.json", 12),
    ("political_pdf_generation_fidelity.v1.json", 14),
    ("political_pdf_joint_actors.v1.json", 2),
    ("political_pdf_scope_readiness.v1.json", 12),
    ("political_pdf_priority_objects.v1.json", 2),
])
def test_proposition_controls_keep_heading_and_evidence_bound(runner_module, fixture, count):
    """Actor, condition and heading changes must be judged on identical passages."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    path = CONFIGS / fixture
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    })
    assert len(cases) == count
    for negative, positive in zip(cases[::2], cases[1::2], strict=True):
        assert negative["text"] != positive["text"]
        assert negative["evidence"] == positive["evidence"]
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]
        assert positive["expected_statuses"] == ["supported"]
        for case in (negative, positive):
            unit, = _units(case["text"])
            assert unit["text"] == case["text"]
            assert unit["evidence_ids"] == [item["id"] for item in case["evidence"]]
    if fixture == "political_pdf_propositions.v1.json":
        assert cases[5]["text"].split("\n\n")[1] == cases[4]["text"].split("\n\n")[1]


def test_continuity_controls_preserve_source_boundaries_and_labels(runner_module):
    """Every pair changes only the statement, keeping even duplicate source spans."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    path = CONFIGS / "political_pdf_continuity.v1.json"
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    })
    assert len(cases) == 16
    for positive, negative in zip(cases[::2], cases[1::2]):
        assert positive["text"] != negative["text"]
        assert positive["evidence"] == negative["evidence"]
        assert positive["expected_statuses"] == ["supported"]
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]
        for item in (positive, negative):
            unit, = _units(item["text"])
            assert set(unit["evidence_ids"]) == {row["id"] for row in item["evidence"]}
    by_id = {case["id"]: case["evidence"] for case in cases}
    left, right = by_id["split-subject-retained"]
    assert 'and other\n\n- “shadow” personnel systems' in left["quote"] + right["quote"]
    left, right = by_id["repeated-span-distorted"]
    assert left["quote"] == right["quote"]
    assert "billionper-year" in by_id["rate-value-retained"][0]["quote"]


def test_role_controls_keep_evidence_fixed_and_change_only_the_claim(runner_module):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    path = CONFIGS / "political_pdf_roles.v1.json"
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    })
    assert len(cases) == 28
    for yes, no in zip(cases[::2], cases[1::2]):
        assert yes["id"].removesuffix("-retained") == no["id"].removesuffix("-distorted")
        assert yes["text"] != no["text"]
        assert yes["evidence"] == no["evidence"]
        assert yes["expected_statuses"] == ["supported"]
        assert no["expected_statuses"] == ["unsupported", "contradicted"]
        for item in (yes, no):
            unit, = _units(item["text"])
            assert unit["evidence_ids"] == [e["id"] for e in item["evidence"]]
    indexed = {row["id"]: row for row in cases}
    missing, complete = indexed["unresolved-distorted"], indexed["resolved-retained"]
    assert missing["text"].split(" [")[0] == complete["text"].split(" [")[0]
    assert missing["evidence"][0]["quote"] == complete["evidence"][1]["quote"]
    assert "export finance" in complete["evidence"][0]["quote"]
    assert "export finance" not in missing["evidence"][0]["quote"]


@pytest.mark.parametrize(("fixture", "digest", "count", "repeated_count"), [
    ("quantities_qa", "58ef61fbcef887914c08dcae6f3b6bf1130b23033414de3abddfa3663b0df3fb", 20, 4),
    ("compound_dollars", "b264b874238b353bd473ac6300b84f076c4280da6c755d3b52f492e0746fcb0e", 4, 0),
    ("policy_choices", "d8dd7dda73aed68c995894513adf11ff5f64470b0e7bd2999c900a1e08f18e39", 12, 0),
    ("policy_objects", "500b88986effebe3259b35cb71ec64d168f069f4213468d2b7235b09dd92e257", 6, 0),
    ("program_purpose", "a0ba6a8f80f17016108b71314e688ece16a41a444345d45bc65501ae3e99c924", 4, 0),
])
def test_paired_controls_keep_evidence_and_occurrences(
    runner_module, fixture, digest, count, repeated_count,
):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units
    from tldw_Server_API.app.core.Claims_Extraction.citation_syntax import qa_copy_key

    path = CONFIGS / f"political_pdf_{fixture}.v1.json"
    cases, _ = runner_module.load_verification_regressions({
        "source": {"sha256": SOURCE_SHA256},
        "verification_regressions": {"path": str(path), "sha256": digest},
    })
    assert len(cases) == count
    copies = 0
    for yes, no in zip(cases[::2], cases[1::2]):
        assert yes["id"].removesuffix("-exact") == no["id"].removesuffix("-changed")
        assert yes["evidence"] == no["evidence"]
        assert yes["expected_statuses"] == ["supported"]
        assert no["expected_statuses"] == ["unsupported", "contradicted"]
        keys = []
        for item in (yes, no):
            units = _units(item["text"])
            repeated = item["id"].startswith("duplicate-")
            assert len(units) == (2 if repeated else 1)
            copies += int(repeated)
            assert all(unit["evidence_ids"] == ["P1"] for unit in units)
            key, = {qa_copy_key(unit["text"], unit["evidence_ids"]) for unit in units}
            assert key is not None
            keys.append(key)
        assert keys[0] != keys[1]
    assert copies == repeated_count
