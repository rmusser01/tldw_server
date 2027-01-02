"""Source selection, validation and correction for short briefs."""
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Research_Workspace.source_briefs import (
    adopt_revision,
    apply_rewrites,
    brief_requested,
    candidate_prompt,
    correction_prompt,
    evidence_plan,
    flagged_sentences,
    planning_prompt,
    repair_issues,
    rewrite_prompt,
)

pytestmark = pytest.mark.unit
QUESTION = "Summarize the housing rules in 80–140 words for a general reader."
SOURCE = {"P1": "Tenants of new units may ask for a grant if approved by the board.",
          "P2": "The city reviews applications."}
ROW = {"source": "P1", "actor": "Tenants of new units", "action": "may ask for a grant",
       "condition": "if approved by the board", "role": "point"}


def test_only_short_summary_requests_enable_extra_work():
    assert brief_requested(QUESTION)
    assert brief_requested("Write a short summary for beginners.")
    assert not brief_requested("Does the executive summary give an example?")
    assert not brief_requested("Summarize in 400–500 words for beginners.")
    assert not brief_requested("Which tenants apply in 80–140 words?")


def test_picker_retains_conditions_deduplicates_and_rejects_cross_passage_facts():
    plan = evidence_plan(json.dumps({"claims": [
        ROW, ROW, dict(ROW, source="P2"), dict(ROW, action="may evict tenants"),
        dict(ROW, condition="if approved by the city"), dict(ROW, actor="The city"),
    ]}), SOURCE)
    assert plan == [ROW]
    assert "source" in planning_prompt(QUESTION, SOURCE)
    draft = candidate_prompt(QUESTION, plan, SOURCE)
    assert SOURCE["P1"] in draft and SOURCE["P2"] not in draft
    assert "if approved by the board" in draft


@given(text=st.text(max_size=100))
def test_invalid_evidence_never_becomes_an_instruction(text):
    assert not evidence_plan(json.dumps({"claims": [dict(ROW, source="P7", action=text)]}), SOURCE)


def test_repair_needs_completed_assessment_and_uses_only_flagged_evidence():
    report = {"findings": [
        {"status": "supported", "text": "The city reviews applications."},
        {"status": "unsupported", "text": "All tenants qualify.", "reason": "wrong scope"},
    ]}
    metrics = {"integrity_valid": True, "all_claims_evaluated": True}
    assert not repair_issues({}, {}, report)
    assert not repair_issues({}, dict(metrics, integrity_valid=False), report)
    issues = repair_issues({"summary_length_valid": False}, metrics, report)
    assert len(issues) == 2 and "wrong scope" in str(issues)
    assert "reviews applications" not in str(issues)
    prompt = correction_prompt(QUESTION, "All tenants qualify [P1].", SOURCE, issues)
    assert "wrong scope" in prompt and SOURCE["P1"] in prompt
    assert "Keep supported" in prompt
    assert not repair_issues({}, metrics, {"findings": report["findings"][:1]})


def test_noncontiguous_selection_does_not_offer_a_dropped_id_in_format_examples():
    """The writer and the separate correction must share the exact selected vocabulary."""
    sources = {"P7": SOURCE["P1"]}
    plan = [dict(ROW, source="P7")]
    for prompt in (candidate_prompt(QUESTION, plan, sources),
                   correction_prompt(QUESTION, "A draft [P7].", sources, [])):
        assert "P1" not in prompt
        assert '"source_span_ids":["P7"]' in prompt


def test_rejects_spliced_subject_and_action_while_allowing_decimals():
    sources = {"P3": "Owners may charge 5.5 percent. Tenants may request a hearing."}
    good = dict(ROW, source="P3", actor="Owners", action="may charge 5.5 percent", condition="")
    splice = dict(good, actor="Tenants")
    assert evidence_plan(json.dumps({"claims": [good, splice]}), sources) == [good]


def test_writer_preserves_scope_and_selects_a_requested_missing_topic():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    question = "Write a short summary of grants. Include the appeal deadline."
    sources = {**SOURCE, "P3": "The appeal deadline is Friday."}
    selected = writer_sources(question, [ROW], sources)
    assert list(selected) == ["P1", "P3"]
    prompt = candidate_prompt(question, [ROW], selected)
    assert sources["P3"] in prompt and sources["P2"] not in prompt
    assert '"actor": "Tenants of new units"' in prompt
    assert "exact subject" in prompt and "appeal deadline" in prompt


def test_check_only_flags_observed_drift_and_missing_requirements():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import brief_warnings

    question = "Write a short summary of grants. Include the appeal deadline."
    passages = {**SOURCE, "P3": "The appeal deadline is Friday."}
    changed = "Tenants may ask for a grant [P1]."
    issues = brief_warnings(question, changed, passages, [ROW])
    assert {issue["kind"] for issue in issues} == {"actor", "condition", "coverage"}
    correct = SOURCE["P1"][:-1] + " [P1]. Appeals are due Friday [P3]."
    assert not brief_warnings(question, correct, passages, [ROW])
    assert not brief_warnings(question, changed, SOURCE, [])
    assert not brief_warnings(question, "The city may ask for a grant [P2].", SOURCE, [ROW])


def test_missing_question_part_can_trigger_separate_review_after_positive_support():
    metrics = {"integrity_valid": True, "all_claims_evaluated": True}
    warning = {"kind": "coverage", "reason": "Check the missing deadline", "source": "P3"}
    checks = {"brief_warnings": [warning]}
    assert repair_issues(checks, metrics, {"findings": []}) == [warning]
    assert not repair_issues(checks, {}, {"findings": []})


def test_an_unrelated_condition_cannot_be_grafted_onto_a_later_action():
    source = {"P1": "Tours must stop if the tide rises. Ferries may cross the channel."}
    row = dict(ROW, actor="Ferries", action="may cross the channel", condition="if the tide rises")
    assert evidence_plan(json.dumps({"claims": [row]}), source) == []


def test_unique_requested_term_survives_selection_without_exact_bigrams():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    question = "Give a short summary of garden rules. Explain the treatment of seedlings."
    sources = {**SOURCE, "P9": "After a frost, seedlings qualify for garden grants."}
    assert "P9" in writer_sources(question, [ROW], sources)


def test_subject_can_contain_initials_without_splicing_new_sentences():
    source = {"P1": "The U.S. Forest Service may issue permits."}
    row = dict(ROW, actor="The U.S. Forest Service", action="may issue permits", condition="")
    assert evidence_plan(json.dumps({"claims": [row]}), source) == [row]


@pytest.mark.parametrize("actor", ["Their reports", "They", "Its members", "Her decisions"])
def test_outline_excludes_unresolved_subjects_instead_of_reassigning_duties(actor):
    source = {"P1": f"All clubs hire staff. Senior auditors sign reports. {actor} must be independent."}
    exact = dict(ROW, actor="Senior auditors", action="sign reports", condition="")
    unresolved = dict(ROW, actor=actor, action="must be independent", condition="")
    assert evidence_plan(json.dumps({"claims": [unresolved, exact]}), source) == [exact]


@pytest.mark.parametrize(("actor", "action"), [
    ("You", "must renew the permit each spring"),
    ("Your landlord", "may inspect the garden twice a year"),
    ("you", "must have held a permit for two seasons"),
])
def test_guides_that_address_the_reader_keep_their_rules_in_the_outline(actor, action):
    source = {"P1": "You must renew the permit each spring. Your landlord may inspect the garden twice a year. "
                    "First, you must have held a permit for two seasons."}
    row = dict(ROW, actor=actor, action=action, condition="")
    assert evidence_plan(json.dumps({"claims": [row]}), source) == [row]


@pytest.mark.parametrize("actor", ["operators", "licensed operators", "Only licensed operators", ""])
def test_scope_limited_subject_is_kept_whole_in_the_outline(actor):
    source = {"P1": "Only licensed operators in coastal districts may apply."}
    row = dict(ROW, actor=actor, action="may apply", condition="")
    full = dict(row, actor="Only licensed operators in coastal districts")
    assert evidence_plan(json.dumps({"claims": [row, full]}), source) == [full]


def test_explicit_possessive_and_passive_clauses_remain_supported():
    source = {"P1": "Clubs and their members may apply. Records must be retained."}
    first = dict(ROW, actor="Clubs and their members", action="may apply", condition="")
    second = dict(first, actor="", action="Records must be retained")
    assert evidence_plan(json.dumps({"claims": [first, second]}), source) == [first, second]


@pytest.mark.parametrize("actor", ["", "proposals"])
def test_pronoun_cannot_be_hidden_by_shortening_the_subject(actor):
    source = {"P1": "Applicants meet a panel. Their proposals require approval."}
    row = dict(ROW, actor=actor, action="require approval", condition="")
    assert evidence_plan(json.dumps({"claims": [row]}), source) == []


@given(low=st.integers(60, 200), delta=st.integers(32, 95))
def test_both_brief_writers_get_a_feasible_prose_budget_independent_of_outline_size(low, delta):
    """The planned sentence totals must fit the prose field before adding citations."""
    import re

    high = low + delta
    question = f"Summarize tenant eligibility in {low} to {high} words."
    for prompt in (candidate_prompt(question, [ROW] * 8, SOURCE),
                   correction_prompt(question, "A draft [P1].", SOURCE, [])):
        assert f"{low}–{high} prose words" in prompt
        match = re.search(r"Plan (\d+) sentences of (\d+)–(\d+)", prompt)
        assert match
        count, minimum, maximum = map(int, match.groups())
        assert low <= minimum * count <= maximum * count < high
        assert "citation" in prompt and "count" in prompt
    assert "optional" in candidate_prompt(question, [ROW] * 8, SOURCE)


def test_writer_respects_sentence_count_and_ambiguous_length():
    for request in ("in two sentences, 70–110 words", "in 50–70 words or 100–120 words"):
        prompt = candidate_prompt(f"Summarize the rules {request}.", [ROW], SOURCE)
        assert "Plan " not in prompt


@pytest.mark.parametrize("chosen", ["P9", "P3"])
def test_brief_restores_both_halves_of_a_verified_sentence_in_source_order(chosen):
    """Selection must survive the second pass that builds the actual writer prompt."""
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    left = "A field team tested the dye. The findings were\n\n"
    right = "later used to select a new coating."
    sources = {"P3": left, "P9": right, "P10": "Some other results."}
    spans = {}
    start = 41
    for key, text in sources.items():
        spans[key] = {"source_id": "manual", "navigation_version": "rev1", "start_char": start,
                      "end_char": start + len(text), "text": text}
        start += len(text)
    plan = [dict(ROW, source=chosen)]
    selected = writer_sources(QUESTION, plan, sources, spans=spans)
    assert list(selected) == ["P3", "P9"]
    prompt = candidate_prompt(QUESTION, plan, sources, spans=spans)
    payload = json.loads(prompt.splitlines()[-1])
    assert payload["passages"] == selected
    assert payload["continuations"] == [["P3", "P9"]]
    assert "cite both" in prompt


@pytest.mark.parametrize("change", [
    {"source_id": "other"}, {"navigation_version": "rev2"}, {"media_id": 4},
    {"contributor_heading": "New author"}, {"start_char": False}, {"end_char": -1},
    {"resolution_error": "unavailable"}, {"text": "changed"}, {"navigation_version": ""},
])
def test_brief_does_not_bridge_unverified_or_mismatched_locations(change):
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    left, right = "The samples were ", "accepted."
    base = {"source_id": "study", "navigation_version": "rev1", "media_id": 2}
    spans = {"P1": dict(base, start_char=0, end_char=len(left), text=left),
             "P2": dict(base, start_char=len(left), end_char=len(left + right), text=right)}
    spans["P2"].update(change)
    sources = {"P1": left, "P2": right}
    assert list(writer_sources(QUESTION, [ROW], sources, spans=spans)) == ["P1"]


@given(st.integers(1, 5000))
def test_brief_never_fills_a_source_gap_using_consecutive_ids(gap):
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    left, right = "The study was ", "replicated."
    at = len(left) + gap
    base = {"source_id": "study", "navigation_version": "rev1"}
    spans = {"P1": dict(base, start_char=0, end_char=len(left), text=left),
             "P2": dict(base, start_char=at, end_char=at + len(right), text=right)}
    assert writer_sources(QUESTION, [ROW], {"P1": left, "P2": right}, spans=spans) == {"P1": left}


def test_brief_does_not_guess_which_overlapping_continuation_is_correct():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    sources = {"P1": "Access was ", "P2": "limited.", "P3": "limited. Extra text."}
    spans = {}
    for key, value in sources.items():
        start = 0 if key == "P1" else len(sources["P1"])
        spans[key] = {"text": value, "source_id": "archive", "navigation_version": "v1",
                      "start_char": start, "end_char": start + len(value)}
    assert list(writer_sources(QUESTION, [ROW], sources, spans=spans)) == ["P1"]
    plan = [ROW, dict(ROW, source="P2")]
    assert '"continuations"' not in candidate_prompt(QUESTION, plan, sources, spans=spans)


@pytest.mark.parametrize(("next_line", "include"), [
    ("She later joined the harbor acoustics group for sonar acoustic trials.", True),
    ("They also ran sonar (autonomous survey) trials at the coast.", True),
    ("The team ran sonar acoustic trials. A new project followed.", False),
    ("She handled correspondence. Other teams ran sonar acoustic trials.", False),
    ("She led unrelated fieldwork.", False),
    ("### They studied sonar acoustic trials", False),
])
def test_complete_sentence_follow_up_uses_a_requested_detail(next_line, include):
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    question = "Describe the engineer's career and the sonar trials."
    sources = {"P1": "Ellis worked at the coastal center. ", "P8": next_line}
    spans = {}
    for key, text in sources.items():
        start = 20 if key == "P1" else 20 + len(sources["P1"])
        spans[key] = {"source_id": "archive", "navigation_version": "v2", "text": text,
                      "start_char": start, "end_char": start + len(text)}
    selected = writer_sources(question, [ROW], sources, spans=spans)
    assert ("P8" in selected) is include
    if include:
        prompt = candidate_prompt(question, [ROW], sources, spans=spans)
        assert "P8" in prompt and '"continuations"' in prompt
        reverse = writer_sources(question, [dict(ROW, source="P8")], sources, spans=spans)
        assert reverse == sources
    spans["P8"]["navigation_version"] = "newer"
    assert list(writer_sources(question, [ROW], sources, spans=spans)) == ["P1"]


def test_coverage_map_surfaces_omitted_steps_and_qualifications_without_rewriting_the_source():
    question = "Write a 90–130 word summary of how to assemble the receiver and when it is ready."
    rows = [dict(ROW, source="P7", actor="Sensors", action="detect a pulse", condition=""),
            dict(ROW, source="P7", actor="The receiver", action="is ready", condition="")]
    text = ("Sensors detect a pulse. The relay then closes and supplies power. "
            "The receiver is ready. A faint glow may remain.")
    data = json.loads(candidate_prompt(question, rows, {"P7": text}).splitlines()[-1])
    assert data["passages"] == {"P7": text}
    assert data["outline"] == rows
    assert data["review_details"] == {"P7": [
        "The relay then closes and supplies power.", "A faint glow may remain.",
    ]}


def test_coverage_map_is_bounded_and_excludes_other_documents_tables_and_complete_rows():
    text = SOURCE["P1"] + " Only authorized crews may file. " + "Further detail. " * 500
    sources = {"P1": text, "P8": "Internal draft.", "P9": "| Staff | Seats |\n| East | 4 |"}
    rows = [ROW, dict(ROW, source="P9", action="East", actor="", condition="")]
    data = json.loads(candidate_prompt(QUESTION, rows, sources).splitlines()[-1])
    assert data["review_details"] == {"P1": ["Only authorized crews may file."]}
    assert "Internal draft" not in str(data)


def test_coverage_map_keeps_linked_clause_and_imperative_list_items():
    text = ("Adjust flow to demand.\n- Check the valve.\n- Inspect the joint.\n"
            "- Record pressure after the motor stops.")
    rows = [dict(ROW, actor="", action="Check the valve", condition=""),
            dict(ROW, actor="", action="Record pressure", condition="")]
    data = json.loads(candidate_prompt(QUESTION, rows, {"P1": text}).splitlines()[-1])
    assert data["review_details"] == {"P1": [
        "Adjust flow to demand.", "- Inspect the joint.", "- Record pressure after the motor stops.",
    ]}


def test_review_details_check_requested_topic_outside_the_outline_and_keep_its_exception():
    question = "Summarize how to check readiness, calibrate and store the device."
    text = ("Readiness is indicated by the green light. A dim red light may still be visible. "
            "Store in a dry cabinet. Technicians calibrate the dial annually.")
    row = dict(ROW, actor="Technicians", action="calibrate the dial annually", condition="")
    data = json.loads(candidate_prompt(question, [row], {"P1": text}).splitlines()[-1])
    assert data["review_details"]["P1"][:2] == [
        "Readiness is indicated by the green light.", "A dim red light may still be visible.",
    ]


FLAGGED = "Growers receive water [P1]. Permits last 3.5 years [P2]. Growers receive water [P2]."


def _flagged_report(text, *wrong):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    return {"findings": [{**unit, "status": "unsupported" if index in wrong else "supported",
                          "reason": "Omits the limit to small farms."} for index, unit in enumerate(_units(text))]}


def _rewrites(*texts):
    return json.dumps({"rewrites": [{"id": index, "text": text} for index, text in enumerate(texts, 1)]})


def test_rewrite_changes_only_the_flagged_sentence_and_its_evidence_row():
    answer = {"summary": FLAGGED, "evidence": [
        {"claim": "Growers receive water.", "source_span_ids": ["P1"]},
        {"claim": "Permits last 3.5 years", "source_span_ids": ["P2"]},
        {"claim": "Growers receive water", "source_span_ids": ["P2"]}]}
    report = _flagged_report(FLAGGED, 0)
    revised = apply_rewrites(answer, report, _rewrites("Growers on small farms receive water."))
    assert revised["summary"] == FLAGGED.replace("Growers", "Growers on small farms", 1)
    assert revised["evidence"] == [
        {"claim": "Growers on small farms receive water", "source_span_ids": ["P1"]}, *answer["evidence"][1:]]
    assert answer["summary"] == FLAGGED and answer["evidence"][0]["claim"] == "Growers receive water."


def test_rewrite_ids_may_come_back_as_text():
    answer, report = {"summary": FLAGGED, "evidence": []}, _flagged_report(FLAGGED, 0)
    reply = _rewrites("Growers on small farms receive water.")
    quoted = json.dumps({"rewrites": [{**row, "id": str(row["id"])} for row in json.loads(reply)["rewrites"]]})
    assert quoted != reply
    assert apply_rewrites(answer, report, quoted) == apply_rewrites(answer, report, reply) is not None
    assert apply_rewrites(answer, report, '{"rewrites": [{"id": 1e999, "text": "Growers receive water."}]}') is None


def test_rewrite_prompt_sends_one_copy_of_each_flagged_sentence_and_only_its_passages():
    report = _flagged_report("Permits last 3.5 years [P2].\n\nPermits last 3.5 years. [P2]", 0, 1)
    flagged = flagged_sentences(report)
    assert flagged == [{"id": 1, "text": "Permits last 3.5 years", "evidence_ids": ["P2"],
                        "reason": "Omits the limit to small farms."}]
    prompt = rewrite_prompt("How long?", FLAGGED, flagged, SOURCE)
    assert SOURCE["P2"] in prompt and SOURCE["P1"] not in prompt
    assert "small farms" in prompt and "How long?" in prompt


@pytest.mark.parametrize("reply", [
    "not json", "[]", "{}", '{"rewrites": [7]}', '{"rewrites": [{"id": 1, "text": 7}]}',
    _rewrites(" "), _rewrites("Growers receive water."), _rewrites("One.\n\nTwo."),
    _rewrites("Growers receive water [P9]"), json.dumps({"rewrites": [{"id": 4, "text": "Something else"}]}),
])
def test_unusable_or_unchanged_rewrites_leave_no_revision(reply):
    answer = {"summary": FLAGGED, "evidence": []}
    assert apply_rewrites(answer, _flagged_report(FLAGGED, 0), reply) is None


def test_only_disputed_claims_are_offered_for_rewriting():
    report = _flagged_report(FLAGGED, 1)
    for status in ("supported", "uncited", "error", "not_checked"):
        report["findings"][1]["status"] = status
        assert flagged_sentences(report) == []
    report["findings"][1]["status"] = "contradicted"
    assert flagged_sentences(report)[0]["text"] == "Permits last 3.5 years"


@pytest.mark.parametrize("new,kept", [
    ("Growers on small farms receive water.", False), ("Yes, growers on small farms receive water.", False),
    ("No. Growers on small farms receive water.", True), ("no, growers on small farms receive water", True),
])
def test_rewrite_cannot_drop_or_reverse_the_direct_answer(new, kept):
    """A recheck of the remaining claims cannot notice that the answer itself went missing."""
    text = "No\u2014growers do not receive water [P1]"
    result = apply_rewrites({"summary": text, "evidence": []}, _flagged_report(text, 0), _rewrites(new))
    assert (result is not None) == kept
    assert "Yes or No" in rewrite_prompt("Do they?", text, flagged_sentences(_flagged_report(text, 0)), SOURCE)


@pytest.mark.parametrize("new,kept", [
    ("The cited passage does not state how long permits last.", False), ("Permits last several years.", False),
    ("Permits last 4.5 years.", True), ("Permits on small farms last 3.5 years.", True),
    ("The source does not state whether permits last 3.5 years.", False),
])
def test_rewrite_cannot_trade_a_stated_detail_for_its_absence(new, kept):
    """The checker can be wrong. A correction may change a figure but not lose it."""
    answer = {"summary": FLAGGED, "evidence": []}
    assert (apply_rewrites(answer, _flagged_report(FLAGGED, 1), _rewrites(new)) is not None) == kept


def test_rewrite_can_narrow_an_existing_statement_of_absence():
    text = "The report does not name a buyer [P1]"
    new = "The cited passage does not name a buyer"
    assert apply_rewrites({"summary": text, "evidence": []}, _flagged_report(text, 0), _rewrites(new))


def test_revision_is_adopted_only_if_every_newly_written_sentence_passes():
    first = _flagged_report(FLAGGED, 0)
    revised = FLAGGED.replace("Growers", "Growers on small farms", 1)
    assert adopt_revision(first, _flagged_report(revised))
    assert not adopt_revision(first, _flagged_report(revised, 0))
    # A second opinion on a sentence that was already approved does not discard the correction.
    assert adopt_revision(first, _flagged_report(revised, 1))
    incomplete = _flagged_report(revised)
    incomplete["findings"][0]["status"] = "error"
    assert not adopt_revision(first, incomplete)
    assert not adopt_revision(first, {"findings": []})


def test_writer_preserves_distinct_requests_sharing_one_source():
    prompt = candidate_prompt(
        "Summarize the filing period, the appeal deadline and the review process.", [ROW],
        {**SOURCE, "P4": "The review process follows the appeal deadline. The filing period lasts ten days."},
    )
    data = json.loads(prompt.splitlines()[-1])
    assert data["requested_phrases"]["P4"] == ["filing period", "appeal deadline", "review process"]


def test_writer_prefers_distinct_requests_to_incidental_matches_when_space_is_limited():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    sources = {"P1": SOURCE["P1"], "P2": "These are instructions.", "P3": "General information.",
               "P4": "The filing period ends in May. The appeal deadline is June."}
    selected = writer_sources(
        "Summarize the instructions and information. Include the filing period and appeal deadline.",
        [ROW], sources,
    )
    assert "P4" in selected
    assert len(selected) == 3


def test_coverage_warning_cannot_lose_one_request_when_another_was_answered():
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import brief_warnings

    issues = brief_warnings("Include the filing period and appeal deadline.", "The appeal deadline is July [P1].",
                            {"P2": "The filing period ends in June. The appeal deadline is July."}, [])
    assert len(issues) == 1 and "filing period" in issues[0]["reason"]


@pytest.mark.parametrize("status", ["error", "not_checked", "contradicted", "uncited"])
def test_prior_approval_cannot_override_incomplete_checks_or_a_contradiction(status):
    second = _flagged_report(FLAGGED.replace("Growers", "Selected growers", 1))
    second["findings"][1]["status"] = status
    assert not adopt_revision(_flagged_report(FLAGGED, 0), second)


@pytest.mark.parametrize("condition", [
    "If the customer applies", "Provided the river falls", "Unless the permit expires",
    "Because the shelter is full",
])
def test_auto_adoption_cannot_spread_one_approved_condition_to_a_second_duty(condition):
    first = f"{condition}, a manager may release the hold [P1]. Clerks must log requests [P2]."
    second = first.replace("Clerks", f"Clerks—{condition.lower()}—")
    assert not adopt_revision(_flagged_report(first, 1), _flagged_report(second))


def test_auto_adoption_allows_existing_shared_conditions_and_independent_corrections():
    first = "If the bridge closes, ferries may run [P1]. If the bridge closes, buses stop [P2]."
    other = "Unless the track floods, trains run [P3]."
    report = _flagged_report(first, 1)
    assert adopt_revision(report, _flagged_report(first.replace("buses stop", "buses may stop")))
    assert adopt_revision(report, _flagged_report(first.split(" [P1]")[0] + " [P1]. " + other))
    assert adopt_revision(report, _flagged_report(first + "\n\n" + first))


def test_auto_adoption_compares_whole_condition_words():
    first = "If the gate is open, visitors can enter [P1]. Shipments are recorded [P2]."
    revised = first.replace("Shipments", "If the gate is opened, shipments")
    assert adopt_revision(_flagged_report(first, 1), _flagged_report(revised))
