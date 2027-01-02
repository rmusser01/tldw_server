"""Strict support checks bind complete generated units only to their cited evidence."""

import asyncio
import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Claims_Extraction.citation_support import verify_cited_text


def response(label="supported", confidence=0.95, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": json.dumps({
        "propositions": [{"claim": "Action", "evidence": "Action", "supported": True}],
        "actors_match": True, "conditions_preserved": True, "scope_preserved": True,
        "label": label, "confidence": confidence, "rationale": "Checked the whole cited unit.",
    })}}]}


@pytest.mark.parametrize(("evidence", "expected"), [
    ("Voters would reward a President who eliminates the subsidy.", "unsupported"),
    ("The next President should eliminate the subsidy.", "supported"),
    ("An incoming President should eliminate the subsidy.", "supported"),
    ("The President-elect should eliminate the subsidy.", "supported"),
])
@pytest.mark.asyncio
async def test_generic_officeholder_does_not_establish_a_specific_term(evidence, expected):
    """A positive judge must not import a presidential term from an uncited passage."""
    report = await verify_cited_text(
        "The next President should eliminate the subsidy. [P1]",
        {"P1": {"text": evidence}, "P2": {"text": "The next President should eliminate the subsidy."}},
        provider="openai", model="test", analyze_fn=lambda *args, **kwargs: response(),
    )
    assert report["findings"][0]["status"] == expected


@pytest.mark.parametrize("follow_up", [
    "Separately, she cites the survey.",
    "In these cases, it recommends a deposit.",
    "In trade cases, it also recommends a deposit.",
    "For that reason, the agency should review the program.",
])
def test_follow_up_with_a_leading_modifier_keeps_its_antecedent(follow_up):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    claim = f"Jones describes trade cases. {follow_up} [P1]"
    assert _independent_claims(claim) == [claim]


@pytest.mark.asyncio
async def test_only_cited_complete_passages_reach_semantic_judge():
    seen = []
    evidence = {"E1.1.1": {"text": "A" * 600 + " The late qualifier applies."},
                "E2.1.1": {"text": "UNRELATED supporting material."}}

    async def analyze(provider, claim, prompt, key, system, temperature, **kwargs):
        seen.append((provider, claim, prompt, system, kwargs))
        return response()

    text = "The proposal applies only after review. [E1.1.1]"
    report = await verify_cited_text(text, evidence, provider="openai", model="test-judge", analyze_fn=analyze)
    assert report["verdict"] == "supported"
    assert report["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert report["coverage"] == {"total": 1, "evaluated": 1, "supported": 1, "uncovered": 0, "complete": True}
    assert evidence["E1.1.1"]["text"] in seen[0][2]
    assert "UNRELATED" not in seen[0][2]
    assert seen[0][0] == "openai" and seen[0][4]["model_override"] == "test-judge"
    assert report["findings"][0]["evidence_ids"] == ["E1.1.1"]


@pytest.mark.asyncio
async def test_uncited_paragraph_cannot_borrow_following_claim_citations():
    calls = []

    def analyze(*args, **kwargs):
        calls.append(args[1])
        return response()

    text = "An uncited summary invents a policy.\n\nThe actual proposal. [P1]"
    report = await verify_cited_text(text, {"P1": {"text": "The actual proposal."}},
        provider="openai", model="test-judge", analyze_fn=analyze)
    assert [row["status"] for row in report["findings"]] == ["uncited", "supported"]
    assert len(calls) == 1 and "invents" not in calls[0]
    assert report["verdict"] == "needs_revision" and not report["coverage"]["complete"]
    assert all(text[row["start"]:row["end"]] == row["text"] for row in report["findings"])


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [response("nei", 0.5), response(finish="length"),
    {"choices": [{"message": {"content": "not JSON"}, "finish_reason": "stop"}]},
    response(confidence=float("nan")), '{"label":"supported","confidence":1}'])
async def test_no_lexical_or_malformed_judgment_can_mark_supported(raw):
    async def analyze(*args, **kwargs):
        return raw

    report = await verify_cited_text('The identical quoted text. [1]',
        {"1": {"text": 'The identical quoted text.', "score": 1.0}},
        provider="openai", model="test-judge", analyze_fn=analyze)
    assert report["verdict"] != "supported"
    assert report["coverage"]["supported"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("text,evidence", [
    ("Claim. [P2]", {"P1": {"text": "Claim."}}),
    ("Claim. [P1]", {"P1": {"text": "x" * 16001}}),
    ("Claim. [P1-P3]", {"P1": {"text": "Claim."}, "P3": {"text": "Claim."}}),
])
async def test_missing_or_oversized_evidence_never_dispatches(text, evidence):
    async def analyze(*args, **kwargs):
        raise AssertionError("Unresolvable evidence must never reach a provider")

    report = await verify_cited_text(text, evidence, provider="openai", model="test-judge", analyze_fn=analyze)
    assert report["coverage"]["evaluated"] == 0
    assert report["findings"][0]["status"] == "not_checked"


@pytest.mark.asyncio
async def test_cancellation_propagates_without_claiming_a_receipt():
    async def analyze(*args, **kwargs):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await verify_cited_text("Claim. [P1]", {"P1": {"text": "Claim."}},
            provider="openai", model="test-judge", analyze_fn=analyze)


@pytest.mark.asyncio
async def test_wrapped_citations_form_one_claim_but_citation_only_block_is_unchecked():
    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[1])
        return response()

    text = "Jointly supported proposition [P1]\n[P2]\n\n[P1]"
    report = await verify_cited_text(text, {"P1": {"text": "First."}, "P2": {"text": "Second."}},
        provider="openai", model="wrapped-test", analyze_fn=analyze)
    assert len(seen) == 1 and seen[0] == "Jointly supported proposition [P1]\n[P2]"
    assert report["findings"][0]["evidence_ids"] == ["P1", "P2"]
    assert report["findings"][1]["status"] == "not_checked"
    assert report["coverage"]["uncovered"] == 1


@pytest.mark.asyncio
async def test_independent_bullets_and_uncited_tail_keep_their_own_binding():
    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[1])
        return response()

    text = "- An unsupported bullet\n- A cited bullet [Source 1]. An uncited tail."
    report = await verify_cited_text(text, {"1": {"text": "A cited bullet"}},
        provider="openai", model="bullet-test", analyze_fn=analyze)
    assert [row["status"] for row in report["findings"]] == ["uncited", "supported", "uncited"]
    assert seen == ["- A cited bullet [Source 1]"]
    assert all(row["text"] == text[row["start"]:row["end"]] for row in report["findings"])


@pytest.mark.asyncio
async def test_identical_attribution_context_is_deduplicated_without_dropping_passages():
    note = "The authors alone are responsible. " * 250
    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[2])
        return response()

    evidence = {"P1": {"text": "First policy detail", "attribution_context": note},
        "P2": {"text": "Second policy detail", "attribution_context": note},
        "P3": {"text": "Uncited sibling", "attribution_context": "SIBLING CAVEAT"}}
    report = await verify_cited_text("Both details. [P1, P2]", evidence,
        provider="openai", model="context-test", analyze_fn=analyze)
    assert report["verdict"] == "supported"
    assert seen[0].count(note) == 1
    assert "First policy detail" in seen[0] and "Second policy detail" in seen[0]
    assert "SIBLING CAVEAT" not in seen[0]
    bindings = json.loads(seen[0].split("CITED PASSAGE CONTEXT BINDINGS", 1)[1].splitlines()[1])
    assert bindings == {"P1": None, "P2": None}
    assert report["evidence"]["P2"]["attribution_context_sha256"] == hashlib.sha256(note.encode()).hexdigest()


@pytest.mark.asyncio
async def test_mixed_contributor_contexts_keep_their_cited_passage_ranges():
    seen = []
    evidence = {
        "P3": {"text": "Large beneficiaries could access private financing.", "start_char": 2126649,
            "attribution_context": "THE EXPORT–IMPORT BANK SHOULD BE ABOLISHED\nVeronique de Rugy"},
        "P5": {"text": "EXIM largely substitutes for other export financing.", "start_char": 2393501,
            "attribution_context": "THE CASE FOR FREE TRADE\nKent Lassman"},
        "P12": {"text": "Uncited financing passage.", "attribution_context": "Jennifer Hazelton"},
    }
    for item in evidence.values():
        if "start_char" in item:
            item["end_char"] = item["start_char"] + len(item["text"])

    async def analyze(*args, **kwargs):
        seen.append(args[2])
        return response("nei")

    report = await verify_cited_text("De Rugy argues both financing propositions. [P3, P5]", evidence,
        provider="openai", model="binding-test", analyze_fn=analyze)
    groups = seen[0].split("CITED PASSAGE CONTEXT BINDINGS")[1:]
    assert len(groups) == 2
    for group, identifier in zip(groups, ("P3", "P5"), strict=True):
        item = evidence[identifier]
        assert json.loads(group.splitlines()[1]) == {identifier: [item["start_char"], item["end_char"]]}
        assert item["attribution_context"] in group
        assert report["evidence"][identifier]["attribution_context_sha256"] == hashlib.sha256(item["attribution_context"].encode()).hexdigest()
    assert "Jennifer Hazelton" not in seen[0]
    assert report["findings"][0]["status"] == "unsupported"


@pytest.mark.parametrize("start,end", [(None, None), (True, 2), (0, True), (-1, 0), (0, 0), (2, 1), ("0", 1), (0, 3)])
def test_context_binding_never_invents_or_coerces_invalid_source_ranges(start, end):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit

    documents, context, error = _evidence_for_unit({"evidence_ids": ["P1"]},
        {"P1": {"text": "x", "start_char": start, "end_char": end, "attribution_context": "Author note"}})
    assert json.loads(context.splitlines()[1]) == {"P1": None}
    assert error is None and documents[0].content == "x"


@pytest.mark.asyncio
async def test_context_binding_wrapper_counts_toward_existing_evidence_budget(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args)
        return response()

    monkeypatch.setitem(citation_support.LIMITS, "max_evidence_chars", 20)
    report = await verify_cited_text("Policy. [P1]", {"P1": {"text": "Policy", "attribution_context": "Author context"}},
        provider="openai", model="binding-test", analyze_fn=analyze)
    assert seen == []
    assert report["findings"][0]["reason"] == "cited_evidence_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("label,status", [("supported", "supported"), ("refuted", "contradicted"), ("nei", "unsupported")])
async def test_linked_note_context_guides_attribution_without_forcing_judgment(label, status):
    from tldw_Server_API.app.core.Research_Workspace.section_attribution import (
        build_section_attribution_contexts,
        render_attribution_context,
    )

    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[2])
        raw = response(label)
        message = raw["choices"][0]["message"]
        message["content"] = message["content"].replace("Action", "This excerpt does not name an author.")
        return raw

    quote = "The reference supplies transfer details."
    source = ("# Agency\n**Ada Example**\nThe agency should change.[53]\n"
        "AUTHOR'S NOTE: These are collective views.\nENDNOTES\n53. " + quote + "\n54. Other reference.\n")
    node = {"id": "agency", "title": "Agency", "level": 1, "target_type": "char_range",
        "target_start": 0, "target_end": len(source)}
    snapshot = {"content": source, "nodes": [node], "navigation_version": "version", "page_map": []}
    section = {"node_id": "agency", "source_id": "source", "media_id": 1,
        "start_char": 0, "end_char": len(source), "navigation_version": "version"}
    contexts = build_section_attribution_contexts(section, snapshot)
    start = source.index(quote)
    context = render_attribution_context(contexts, start, start + len(quote))
    report = await verify_cited_text("This excerpt does not name an author. [P1]",
        {"P1": {"text": quote, "attribution_context": context},
            "P2": {"text": "UNRELATED POLICY", "attribution_context": "UNRELATED BYLINE"}},
        provider="openai", model="context-test", analyze_fn=analyze)
    assert report["findings"][0]["status"] == status
    assert "Ada Example" in seen[0] and "[53]" in seen[0] and "These are collective views." in seen[0]
    assert "policy-claim evidence or repair an unrelated citation):\nCITED PASSAGE CONTEXT BINDINGS" in seen[0]
    assert seen[0].endswith(context)
    assert "UNRELATED" not in seen[0]


@pytest.mark.asyncio
async def test_concurrency_and_caps_keep_unchecked_units_visible(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "max_units", 5)
    active = 0
    peak = 0
    entered = asyncio.Event()

    async def analyze(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 4:
            entered.set()
        await entered.wait()
        await asyncio.sleep(0)
        active -= 1
        return response()

    text = "\n\n".join(f"Claim {i}. [P1]" for i in range(7))
    report = await verify_cited_text(text,
        {"P1": {"text": "All claims"}}, provider="openai", model="capacity-test", analyze_fn=analyze)
    assert peak == 4
    assert [row["status"] for row in report["findings"]] == ["supported"] * 5 + ["not_checked"]
    assert report["coverage"] == {"total": 6, "evaluated": 5, "supported": 5, "uncovered": 1, "complete": False}
    tail = report["findings"][-1]
    assert tail["text"] == text[report["findings"][-2]["end"]:] and tail["evidence_ids"] == []
    assert report["verdict"] == "unverified"


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["x\n\n" * 20_000, " 𐐀 \n\n" * 20_000, "x\n\n" * 33_333 + "x"])
async def test_allowed_large_text_has_bounded_tasks_and_a_persistable_exact_overflow_tail(text, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support
    from tldw_Server_API.app.core.Claims_Extraction.citation_support_types import validate_claim_verification

    created = []
    create_task = asyncio.create_task

    def capture_task(coroutine):
        task = create_task(coroutine)
        created.append(task)
        return task

    monkeypatch.setattr(citation_support.asyncio, "create_task", capture_task)
    report = await verify_cited_text(text, {}, provider="openai", model="bounded-test")
    assert len(created) <= 257 and len(report["findings"]) <= 257
    assert validate_claim_verification(report) is report
    assert report["verdict"] != "supported" and report["coverage"]["complete"] is False
    tail = report["findings"][-1]
    assert tail["status"] == "not_checked" and tail["reason"] == "text_or_unit_limit"
    assert tail["evidence_ids"] == [] and tail["end"] == len(text)
    assert tail["text"] == text[tail["start"]:] and tail["start"] == report["findings"][-2]["end"]


@pytest.mark.asyncio
@pytest.mark.parametrize("maximum", [0, 1])
async def test_zero_or_one_unit_limit_preserves_all_remaining_text_without_more_judging(maximum, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "max_units", maximum)
    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[1])
        return response()

    text = " \nFirst [P1].\n\nSecond [P1].\n\nThird [P1]. \n"
    report = await verify_cited_text(text, {"P1": {"text": "Exact source"}},
        provider="openai", model="zero-one-test", analyze_fn=analyze)
    assert len(seen) == maximum and len(report["findings"]) == maximum + 1
    tail = report["findings"][-1]
    start = report["findings"][0]["end"] if maximum else 0
    assert tail == {"id": f"claim-{maximum + 1}", "text": text[start:], "start": start,
                    "end": len(text), "evidence_ids": [], "status": "not_checked", "reason": "text_or_unit_limit"}


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", ["rationales", "provenance", "context"])
async def test_report_byte_overflow_replaces_judgments_with_one_exact_unchecked_text(overflow):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support_types import validate_claim_verification
    from tldw_Server_API.app.core.Media.page_provenance import page_spans_for_range

    text = "\n\n".join(f"Policy {i} [P1]" for i in range(256)) if overflow == "rationales" else "Policy [P1]"
    evidence = {"P1": {"text": "Policy"}}
    context = {"workspace_id": "owned-workspace"}
    if overflow == "provenance":
        # A validated map drops a label of this size. The report limit must hold for any other caller.
        page_map = [{"page_number": 1, "start_char": 0, "end_char": 6, "printed_page_label": "𐐀" * 500_000}]
        evidence["P1"]["page_spans"] = page_spans_for_range(page_map, 0, 6)
    if overflow == "context":
        context["padding"] = "𐐀" * 500_000

    async def analyze(*args, **kwargs):
        rationale = "𐐀" * 2048 if overflow == "rationales" else "Exact support."
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "propositions": [{"claim": "Action", "evidence": "Action", "supported": True}],
            "actors_match": True, "conditions_preserved": True, "scope_preserved": True,
            "label": "supported", "confidence": 0.95, "rationale": rationale}, ensure_ascii=False)}}]}

    report = await verify_cited_text(text, evidence, provider="openai", model="size-test", analyze_fn=analyze, context=context)
    assert report["findings"] == [{"id": "claim-1", "text": text, "start": 0, "end": len(text),
        "evidence_ids": [], "status": "not_checked", "reason": "report_size_limit"}]
    assert report["coverage"] == {"total": 1, "evaluated": 0, "supported": 0, "uncovered": 1, "complete": False}
    assert report["verdict"] == "unverified" and report["evidence"] == {}
    assert report["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert report["context"] == ({"unavailable_reason": "report_size_limit"} if overflow == "context" else context)
    assert validate_claim_verification(report) is report


@pytest.mark.asyncio
async def test_core_text_too_large_for_lossless_receipt_raises_instead_of_truncating():
    with pytest.raises(ValueError, match="report_size_limit"):
        await verify_cited_text("𐐀" * 500_001, {}, provider="openai", model="size-test")


@pytest.mark.asyncio
async def test_provider_deadline_and_exception_are_unverified_without_secret_text(monkeypatch, caplog):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "timeout_seconds", 0.02)

    async def stalled(*args, **kwargs):
        await asyncio.Event().wait()

    async def failed(*args, **kwargs):
        raise RuntimeError("PRIVATE_CREDENTIAL_SENTINEL")

    for analyze in (stalled, failed):
        report = await verify_cited_text("A claim. [P1]", {"P1": {"text": "A claim"}},
            provider="openai", model="failure-test", analyze_fn=analyze)
        assert report["verdict"] == "unverified" and report["findings"][0]["status"] == "error"
        assert "PRIVATE_CREDENTIAL_SENTINEL" not in json.dumps(report) + caplog.text


@pytest.mark.asyncio
async def test_contradiction_is_distinct_from_insufficient_support():
    async def analyze(*args, **kwargs):
        return response("refuted")

    report = await verify_cited_text("The opposite policy. [P1]", {"P1": {"text": "The policy"}},
        provider="openai", model="refuted-test", analyze_fn=analyze)
    assert report["verdict"] == "needs_revision"
    assert report["findings"][0]["status"] == "contradicted"
    assert report["coverage"]["complete"] is True


@pytest.mark.asyncio
async def test_total_deadline_preserves_completed_checks_and_cancels_remaining(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "total_timeout_seconds", 0.03)
    cancelled = []
    slow_started = asyncio.Event()
    original_wait = asyncio.wait
    observed_outer_timeouts = []

    async def expire_after_fast_completion(tasks, *, timeout=None, **kwargs):
        if timeout != 0.03:
            return await original_wait(tasks, timeout=timeout, **kwargs)
        observed_outer_timeouts.append(timeout)
        # Exercise completed-result retention independently of cold config and
        # thread startup; separate deadline tests retain real elapsed timing.
        await asyncio.wait_for(slow_started.wait(), timeout=5)
        done, pending = await original_wait(tasks, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert len(done) == len(pending) == 1
        return done, pending

    monkeypatch.setattr(citation_support.asyncio, "wait", expire_after_fast_completion)

    # The scheduler needs one finished task and one blocked task. Model the
    # judge at that boundary so provider pool startup cannot consume the wait.
    async def judge(unit, *args, **kwargs):
        if "Fast" in unit["text"]:
            return {**unit, "status": "supported", "reason": "Matches"}
        try:
            slow_started.set()
            await asyncio.Event().wait()
        finally:
            cancelled.append(unit["text"])

    monkeypatch.setattr(citation_support, "_confirm_scope", judge)
    report = await verify_cited_text("Fast. [P1]\n\nSlow. [P1]", {"P1": {"text": "Exact source"}},
        provider="openai", model="total-deadline", analyze_fn=response)
    assert [row["status"] for row in report["findings"]] == ["supported", "not_checked"]
    assert report["findings"][1]["reason"] == "verification_deadline"
    assert report["coverage"]["uncovered"] == 1 and report["verdict"] == "unverified"
    assert cancelled == ["Slow. [P1]"]
    assert observed_outer_timeouts == [0.03]


@pytest.mark.parametrize("maximum", [None, *range(9)])
@given(
    st.binary(min_size=8 * 31, max_size=8 * 31),
    st.integers(min_value=1, max_value=8),
)
def test_splitter_preserves_every_nonwhitespace_character_and_offsets(maximum, samples, count):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    # One bounded draw covers eight independently sized parts without nested list draws.
    # Each block holds a length byte followed by up to 30 alphabet indices.
    alphabet = "abc XYZé🌙"
    parts = []
    for start in range(0, 31 * count, 31):
        size = 1 + samples[start] % 30
        data = samples[start + 1:start + 1 + size]
        part = "".join(alphabet[value % len(alphabet)] for value in data)
        parts.append(part if part.strip() else "a")
    text = "\n\n".join(part + " [P1]" for part in parts)
    units = _units(text, maximum)
    assert maximum is None or len(units) <= maximum + 1
    covered = set()
    for unit in units:
        assert unit["text"] == text[unit["start"]:unit["end"]]
        assert not covered.intersection(range(unit["start"], unit["end"]))
        covered.update(range(unit["start"], unit["end"]))
    assert all(index in covered for index, char in enumerate(text) if not char.isspace())


@pytest.mark.asyncio
async def test_late_sync_adapter_awaitable_is_closed_after_total_deadline(monkeypatch):
    import inspect
    import threading

    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "total_timeout_seconds", 0.03)
    release = threading.Event()
    returned = []

    async def late_response():
        raise AssertionError("An abandoned provider coroutine must never start")

    def analyze(*args, **kwargs):
        release.wait(timeout=1)
        result = late_response()
        returned.append(result)
        return result

    try:
        report = await verify_cited_text("Claim [P1]", {"P1": {"text": "Exact source"}},
            provider="openai", model="late-awaitable", analyze_fn=analyze)
        release.set()
        for _ in range(100):
            if returned:
                break
            await asyncio.sleep(0.001)
        assert report["verdict"] == "unverified"
        assert len(returned) == 1 and inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
    finally:
        release.set()
        for pending in returned:
            pending.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", [", ", ",", "; ", ";\n", ",\n", "\n, "])
async def test_punctuated_adjacent_citations_verify_jointly_without_citation_only_units(separator):
    seen = []

    async def analyze(*args, **kwargs):
        seen.append((args[1], args[2]))
        return response()

    text = f"The combined proposition ([P1]{separator}[P2])."
    report = await verify_cited_text(text, {"P1": {"text": "First supporting fact."}, "P2": {"text": "Second supporting fact."}},
        provider="openai", model="punctuation-test", analyze_fn=analyze)
    assert report["coverage"] == {"total": 1, "evaluated": 1, "supported": 1, "uncovered": 0, "complete": True}
    assert report["findings"][0]["evidence_ids"] == ["P1", "P2"]
    assert len(seen) == 1 and "First supporting fact." in seen[0][1] and "Second supporting fact." in seen[0][1]
    assert seen[0][0] == text[:-2]


@pytest.mark.parametrize("separator", [". ", ": ", "–", "-", ",, ", "\n\n", "\n- ", " and ", ", another claim "])
def test_adjacent_citation_group_does_not_cross_claim_or_range_boundaries(separator):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    units = _units(f"First claim [P1]{separator}[P2]")
    assert units[0]["evidence_ids"] == ["P1"]
    assert len(units) == 2 and units[1]["evidence_ids"] == ["P2"]


@pytest.mark.asyncio
async def test_punctuated_citations_alone_still_do_not_form_a_claim():
    report = await verify_cited_text("([P1], [P2])", {"P1": {"text": "First."}, "P2": {"text": "Second."}},
        provider="openai", model="punctuation-test")
    assert report["findings"] == [{"id": "claim-1", "text": "([P1], [P2]", "start": 0, "end": 11,
        "evidence_ids": ["P1", "P2"], "status": "not_checked", "reason": "citation_without_claim"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("citation", [
    "[1, PDF p. 872; printed p. 839]", "[Source 1, PDF p. 872]",
    "[1, PDF pp. 871–872; printed pp. 838-839]", "[1, PDF pp. 871 - 872]",
    "[1, PDF p. 692, printed p. 659]", "[Source 1, PDF pp. 846–847, printed pp. 813–814]",
])
async def test_numeric_pdf_location_annotation_is_not_an_extra_evidence_id(citation):
    seen = []

    async def analyze(*args, **kwargs):
        seen.append(args[1])
        return response()

    text = "The source supports this proposal " + citation
    report = await verify_cited_text(text, {"1": {"text": "Exact supporting source"}},
        provider="openai", model="page-label-test", analyze_fn=analyze)
    assert report["verdict"] == "supported" and report["findings"][0]["evidence_ids"] == ["1"]
    assert seen == [text] and report["findings"][0]["text"] == text


@pytest.mark.asyncio
@pytest.mark.parametrize("citation", [
    "[1, PDF p. unknown]", "[1, PDF p. 0]", "[1, PDF p. 872; another source]",
    "[1, PDF p. 872, P2]", "[P1, PDF p. 872]", "[1, arbitrary locator]",
    "[1, PDF p. 692, printed p. unknown]", "[1, PDF p. 692, printed p. 659, P2]",
    "[1-2, PDF p. 692, printed p. 659]", "[1, PDF p. 692, printed p. 659; another source]",
])
async def test_unknown_annotation_or_identifier_never_silently_authorizes_support(citation):
    report = await verify_cited_text("Claim " + citation, {"1": {"text": "Source"}, "P1": {"text": "Source"}},
        provider="openai", model="invalid-label-test")
    assert report["findings"][0]["status"] == "not_checked"
    assert report["findings"][0]["reason"] == "citation_not_resolved"
    assert len(report["findings"][0]["evidence_ids"]) > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["actors_match", "conditions_preserved", "scope_preserved"])
@pytest.mark.parametrize("value", [False, None, "true", 1])
async def test_positive_label_requires_each_explicit_support_check(field, value):
    """A confident overall label must never override a missing or failed check."""
    checks = {
        "propositions": [{"claim": "Action", "evidence": "Action", "supported": True}],
        "actors_match": True, "conditions_preserved": True, "scope_preserved": True,
    }
    if value is None:
        checks.pop(field)
    else:
        checks[field] = value

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        message["content"] = json.dumps({"label": "supported", "confidence": 0.95, "rationale": "Review", **checks})
        return raw

    report = await verify_cited_text("The board may act. [P1]", {"P1": {"text": "The board may act."}},
        provider="openai", model="test", analyze_fn=analyze)
    assert report["findings"][0]["status"] == ("unsupported" if value is False else "error")


@pytest.mark.asyncio
async def test_strict_judge_requests_the_checks_its_parser_requires(monkeypatch):
    """Exercise the provider schema negotiation boundary without a live model."""
    from tldw_Server_API.app.core.Claims_Extraction import claims_engine

    schemas = []

    def capture(provider, *, schema_name, json_schema):
        schemas.append(json_schema)
        return {"type": "json_object"}

    monkeypatch.setattr(claims_engine, "resolve_claims_response_format", capture)
    report = await verify_cited_text(
        "The board may act. [P1]", {"P1": {"text": "The board may act."}},
        provider="openai", model="test", analyze_fn=lambda *args, **kwargs: response(),
    )
    assert report["verdict"] == "supported"
    schema, = schemas
    assert "propositions" in schema["required"]
    assert schema["properties"]["propositions"]["items"]["required"] == ["claim", "evidence", "supported"]
    for field in ("actors_match", "conditions_preserved", "scope_preserved"):
        assert field in schema["required"]
        assert schema["properties"][field] == {"type": "boolean"}


def test_headings_stay_in_cited_unit_without_losing_offsets():
    """A heading remains visible to the judge and does not count as a separate uncited claim."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    text = "## Budget\n\n### Staff\n\n- Hold staffing flat. [P1]\n- Hire later. [P2]"
    first, second = _units(text)
    assert first["text"] == text[:text.index("\n- Hire")]
    assert first["evidence_ids"] == ["P1"]
    assert second["text"] == "- Hire later. [P2]"
    assert second["start"] == text.index("- Hire")


@pytest.mark.parametrize("prefix", ["## Heading\n\nUncited claim.", "## Heading\n\n[P2]", "## Heading"])
def test_heading_does_not_hide_uncited_text_or_supply_a_missing_claim(prefix):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    assert not _units(prefix)[0]["evidence_ids"]


@pytest.mark.asyncio
async def test_rejected_action_overrides_positive_overall_judgment():
    """A correct first verb cannot excuse a change of actor in the second."""
    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        message["content"] = json.dumps({**json.loads(message["content"]), "propositions": [
            {"claim": "DOJ prosecutes", "evidence": "DOJ prosecutes", "supported": True},
            {"claim": "DOJ appoints", "evidence": "President appoints", "supported": False},
        ]})
        return raw

    report = await verify_cited_text("DOJ prosecutes and appoints. [P1]",
        {"P1": {"text": "DOJ prosecutes. The President appoints."}},
        provider="openai", model="test", analyze_fn=analyze)
    finding, = report["findings"]
    assert finding["status"] == "unsupported"
    assert "President appoints" in finding["reason"]


@pytest.mark.parametrize("comparisons", [
    None, [], [{}], [{"claim": "A", "evidence": "", "supported": True}],
    [{"claim": "A", "evidence": "A", "supported": "false"}],
])
def test_approval_requires_well_formed_comparisons(comparisons):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response

    raw = response()
    message = raw["choices"][0]["message"]
    message["content"] = json.dumps({**json.loads(message["content"]), "propositions": comparisons})
    with pytest.raises(ValueError, match="judge_response_invalid"):
        _strict_response(raw)


@pytest.mark.asyncio
async def test_low_confidence_approval_explains_review():
    report = await verify_cited_text(
        "## Budget\n\nHold the budget flat. [P1]", {"P1": {"text": "Hold the budget flat."}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(confidence=0.6),
    )
    finding, = report["findings"]
    assert finding["status"] == "unsupported"
    assert "confidence" in finding["reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("amount,expected", [(1, "supported"), (3, "unsupported")])
async def test_numeric_guard_checks_amount_without_treating_citation_ids_as_data(amount, expected):
    report = await verify_cited_text(
        f"The budget is roughly ${amount} billion. [E25.2.19] [E25.2.20]",
        {"E25.2.19": {"text": "Proposed spending."}, "E25.2.20": {"text": "The budget is $1 billion."}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    finding, = report["findings"]
    assert finding["status"] == expected
    if amount == 3:
        assert "numeric" in finding["reason"].lower()


@pytest.mark.parametrize("sentence,explicit", [
    ("ABC should inspect records, audit accounts, and preserve archives.", True),
    ("ABC should inspect records, audit accounts, and XYZ should preserve archives.", False),
])
def test_shared_subject_prompt_does_not_reassign_an_explicit_actor(sentence, explicit):
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    verifier = HybridClaimVerifier(None, strict_citation_support=True)
    prompt = verifier._judge_prompt(sentence, "XYZ should preserve archives.")
    assert ("ABC should preserve archives" in prompt) is explicit


@pytest.mark.parametrize("claim", [
    "The author says ABC should not intervene, such as by voting, and criticizes the panel.",
    "ABC should inspect records, audit accounts, and the mayor should preserve archives.",
    "ABC should publish lists, local reports, and annual reports.",
])
def test_ambiguous_lists_do_not_force_an_agency_action(claim: str) -> None:
    """Leave examples, changes of subject and ordinary objects to semantic review."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import shared_agency_actions

    assert not shared_agency_actions(claim)


@pytest.mark.parametrize(("anchor", "quote", "expected"), [
    ("ABC should preserve archives", "The mayor should preserve archives", "needs_revision"),
    ("The mayor should preserve archives", "The mayor should preserve archives", "needs_revision"),
    ("ABC should preserve archives", "ABC should preserve archives", "needs_revision"),
    ("ABC should preserve archives", "The mayor directs ABC to preserve archives", "supported"),
])
@pytest.mark.asyncio
async def test_shared_agency_action_requires_its_own_source_actor(anchor, quote, expected):
    """The model cannot silently replace the subject or invent a matching quote."""
    source = "ABC should inspect records and audit accounts. The mayor should preserve archives."
    if quote.startswith("The mayor directs"):
        source += " " + quote + "."

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        data = json.loads(message["content"])
        data["propositions"].append({"claim": anchor, "evidence": quote, "supported": True})
        message["content"] = json.dumps(data)
        return raw

    result = await verify_cited_text(
        "ABC should inspect records, audit accounts, and preserve archives. [P1]",
        {"P1": {"text": source}}, provider="openai", model="test", analyze_fn=analyze,
    )
    assert result["verdict"] == expected


@pytest.mark.parametrize(("claim", "source", "expected"), [
    ("Assess aid through security criteria.", "Assess bilateral aid through security criteria.", "nei"),
    ("Assessing aid is recommended.", "Assess bilateral aid.", "nei"),
    ("Review grants.", "Review municipal grants.", "nei"),
    ("Review grants.", "Review grants. Audit municipal grants.", "supported"),
    ("Review grants.", "Review municipal grants. Also review grants.", "supported"),
    ("Review grants to cities.", "Review municipal grants.", "supported"),
    ("Review bilateral aid.", "Review bilateral aid.", "supported"),
    ("A summary of grants.", "Review municipal grants.", "supported"),
])
def test_review_scope_applies_only_to_the_matching_direct_object(claim, source, expected):
    """A restricted test cannot be widened by dropping the subset it applies to."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    docs = [Document(id="P1", content=source, metadata={}, score=0.0)]
    assert _strict_response(response(), claim, docs)["label"] == expected


def test_uncited_body_with_a_heading_is_one_missing_citation():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    text = "## Attribution\n\nThe chapter has two contributors."
    finding, = _units(text)
    assert finding["text"] == text
    assert finding["evidence_ids"] == []


def test_strict_judge_checks_quoted_contribution_and_author_together():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    verifier = HybridClaimVerifier(None, strict_citation_support=True, attribution_context="Chapter A by Jay")
    prompt = verifier._judge_prompt('In “Chapter B,” Jay proposes changes.', "Changes are proposed.")
    assert "quoted contribution title and author" in prompt


def test_comparative_summary_keeps_strength_and_sufficiency_distinct():
    """Comparison language should invite a precision check, never blanket approval."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    verifier = HybridClaimVerifier(None, strict_citation_support=True)
    prompt = verifier._judge_prompt("Allow comparable proof with evidence.", "Similar proof when appropriate.")
    assert "necessary" in prompt and "sufficient" in prompt
    assert "identical" in prompt
    for term in ("consent decree", "advice and consent"):
        assert "complete relevant sentence" not in verifier._judge_prompt(term, term)
    assert "identical" not in verifier._judge_prompt("Review applications.", "Review applications.")


@pytest.mark.asyncio
@pytest.mark.parametrize("anchor,expected", [
    ("Users must consent to collecting location data", "supported"),
    ("Users must consent to collecting location and health data", "error"),
    ("Users", "error"),
])
async def test_permission_check_cannot_import_scope_from_source(anchor, expected):
    """An affirmative comparison must preserve a literal claim-side consent clause."""
    def analyze(*args, **kwargs):
        assert "verbatim" in args[2]
        raw = response()
        message = raw["choices"][0]["message"]
        judgment = json.loads(message["content"])
        judgment["propositions"][0]["claim"] = anchor
        message["content"] = json.dumps(judgment)
        return raw

    report = await verify_cited_text(
        "Users must consent to collecting location data. [P1]",
        {"P1": {"text": "Users must consent to collecting location and health data."}},
        provider="openai", model="test", analyze_fn=analyze,
    )
    assert report["findings"][0]["status"] == expected


def test_permission_anchors_cover_every_occurrence_even_with_extra_comparisons():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response

    sentence = "Users must consent to storage and give permission to share data."
    raw = response()
    message = raw["choices"][0]["message"]
    judgment = json.loads(message["content"])
    judgment["propositions"] = [
        {"claim": sentence, "evidence": sentence, "supported": True},
        {"claim": "Users give permission to share data.", "evidence": sentence, "supported": True},
    ]
    message["content"] = json.dumps(judgment)
    assert _strict_response(raw, sentence)["label"] == "supported"
    with pytest.raises(ValueError, match="judge_response_invalid"):
        _strict_response(raw, sentence + " Consent is also required to read data.")


@pytest.mark.asyncio
@pytest.mark.parametrize("amount,expected", [("2.8", "supported"), ("2.81", "unsupported"), ("28", "unsupported")])
async def test_defined_board_feet_abbreviation_requires_exact_amount(amount, expected):
    report = await verify_cited_text(
        f"In 2021 sales were {amount} billion board feet. [P1]",
        {"P1": {"text": "Units are billion board feet (BBF). In 2021 sales were 2.8 BBF."}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected


def test_negation_must_survive_judge_comparison():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response

    claim = "The passage does not describe an enacted change."
    with pytest.raises(ValueError, match="judge_response_invalid"):
        _strict_response(response(), claim)
    raw = response()
    message = raw["choices"][0]["message"]
    message["content"] = message["content"].replace('"claim": "Action"', f'"claim": "{claim}"')
    assert _strict_response(raw, claim)["label"] == "supported"


def test_luna_claims_reasoning_survives_adapter(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import verification_options
    from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter

    model = "gpt-6-luna"
    adapter = OpenAIAdapter()
    monkeypatch.setattr(adapter, "_resolve_base_url", lambda request: "https://api.openai.com/v1")
    request = {"model": model, "messages": [], **verification_options("openai", model, 4096)}
    payload = adapter._finalize_openai_payload(adapter._build_openai_payload(request), request)
    assert payload["reasoning_effort"] == "medium"
    assert payload["max_completion_tokens"] == 16384
    assert verification_options("openai", "other", 4096) == {"max_tokens": 4096}
    assert verification_options("custom", model, 2048) == {"max_tokens": 2048}


def test_obligation_heading_cannot_be_silently_dropped():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response

    body = "The President should oppose the change. [P1]"
    assert _strict_response(response(), "## Election policy\n\n" + body)["label"] == "supported"
    with pytest.raises(ValueError, match="judge_response_invalid"):
        _strict_response(response(), "## Agency must oppose the change\n\n" + body)
    raw = response()
    title = "President should oppose the change"
    message = raw["choices"][0]["message"]
    message["content"] = message["content"].replace("Action", title)
    assert _strict_response(raw, "## " + title + "\n\n" + body)["label"] == "supported"


def test_negative_limitations_get_verbatim_proposition_anchors():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    verifier = HybridClaimVerifier(None, strict_citation_support=True)
    limit = "These are possibilities, not a single required structure."
    second = "The passage does not imply enactment."
    text = f"Proposal. Limitations: {limit} {second}. [E1.1.2]"
    prompt = verifier._judge_prompt(text, "Source proposal.")
    assert json.dumps([limit, second], ensure_ascii=False) in prompt
    assert prompt.count("[E1.1.2]") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "expected"), [
    ("The FTC should review advertising. Age verification increases privacy risks.", "needs_revision"),
    ("The FTC warns of fraud. The chapter warns that age verification increases privacy risks.", "needs_revision"),
    ("The FTC warns that age verification increases privacy risks.", "supported"),
    ("According to the FTC, age verification increases privacy risks.", "supported"),
])
async def test_named_speaker_requires_cited_attribution(source: str, expected: str) -> None:
    """Even a confident judge cannot assign an anonymous warning to a nearby agency."""
    claim = "The FTC itself warns that age verification increases privacy risks."

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        data = json.loads(message["content"])
        data["propositions"] = [{"claim": claim, "evidence": source.split(". ")[-1], "supported": True}]
        message["content"] = json.dumps(data)
        return raw

    report = await verify_cited_text(
        claim + " [P1]", {"P1": {"text": source}},
        provider="openai", model="test-judge", analyze_fn=analyze,
    )
    assert report["verdict"] == expected


@pytest.mark.asyncio
async def test_plural_states_are_not_a_reporting_verb() -> None:
    """Geographic scope is not an attribution to the US."""
    async def analyze(*args, **kwargs):
        return response()

    report = await verify_cited_text(
        "US states may participate. [P1]", {"P1": {"text": "US states may participate."}},
        provider="openai", model="test-judge", analyze_fn=analyze,
    )
    assert report["verdict"] == "supported"


@pytest.mark.asyncio
@pytest.mark.parametrize(("subject", "disclaimer", "expected"), [
    ("chapter", "report", "needs_revision"),
    ("chapter", None, "needs_revision"),
    ("document", None, "needs_revision"),
    ("PDF", None, "needs_revision"),
    ("report", "report", "supported"),
    ("passage", None, "supported"),
])
async def test_excerpt_silence_has_a_boundary(subject: str, disclaimer: str | None, expected: str) -> None:
    """A confident verdict cannot infer whole-document silence from one excerpt."""
    claim = f"The {subject} does not describe a deadline."
    excerpt = f"The {disclaimer} does not describe a deadline." if disclaimer else "The panel proposed a review."

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        data = json.loads(message["content"])
        data["propositions"] = [{"claim": claim, "evidence": excerpt, "supported": True}]
        message["content"] = json.dumps(data)
        return raw

    result = await verify_cited_text(
        claim + " [P1]", {"P1": {"text": excerpt}},
        provider="openai", model="test-judge", analyze_fn=analyze,
    )
    assert result["verdict"] == expected


def test_extraction_preserves_scope_of_proposal_limitations() -> None:
    """The shared production extraction prompt should constrain both directions of inference."""
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt

    prompt, _ = build_section_extraction_prompt("Budget", "", "Congress should review funding.")
    assert "The cited passages do not establish whether it was enacted" in prompt
    assert "Leave limitations empty" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("include_effect", [True, False])
async def test_listed_measures_need_separate_proposition_support(include_effect: bool) -> None:
    """A potential outcome cannot be smuggled into an otherwise valid package."""
    source = "Build parks. Plant trees. Improve paths."
    measures = ["parks", "trees", "improved paths"]
    if include_effect:
        measures.insert(2, "reduced pollution")
    statement = "The package includes " + ", ".join(measures[:-1]) + ", and " + measures[-1] + "."

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        data = json.loads(message["content"])
        data["propositions"] = [
            {"claim": term, "evidence": quote, "supported": True}
            for term, quote in zip(["parks", "trees", "improved paths"], source.split(". "))
        ]
        message["content"] = json.dumps(data)
        return raw

    result = await verify_cited_text(
        statement + " [P1]", {"P1": {"text": source}},
        provider="openai", model="test-judge", analyze_fn=analyze,
    )
    assert result["verdict"] == ("needs_revision" if include_effect else "supported")


def test_regulatory_conditions_are_checked_on_the_governed_action() -> None:
    """Scope checks should preserve authority without transferring it to unrelated proposals."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(
        "The agency proposes fees.", "Where permitted by law, the agency should charge fees."
    )
    assert "regulatory permission" in prompt


def test_simple_policy_lists_exclude_nested_lists() -> None:
    """Complex punctuation should fall back to normal semantic review."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import policy_list_items

    assert policy_list_items("Steps include tea, fruit (pears, plums), and nuts.") == []
    assert policy_list_items("Steps include tea, fruit, and nuts.") == ["tea", "fruit", "nuts"]


@pytest.mark.parametrize("second", ["Build paths.", "Invent paths.", ""])
def test_list_evidence_can_span_passages_but_every_quote_must_resolve(second: str) -> None:
    """One summary category can represent multiple separately stated actions."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    raw = response()
    message = raw["choices"][0]["message"]
    data = json.loads(message["content"])
    data["propositions"] = [
        {"claim": "parks and paths", "evidence": "Build parks. || " + second, "supported": True},
        {"claim": "trees", "evidence": "Plant trees.", "supported": True},
        {"claim": "benches", "evidence": "Install benches.", "supported": True},
    ]
    message["content"] = json.dumps(data)
    docs = [Document(id="P1", content="Build parks. Plant trees.", metadata={}, score=0.0),
            Document(id="P2", content="Build paths. Install benches.", metadata={}, score=0.0)]
    verdict = _strict_response(raw, "The package includes parks and paths, trees, and benches.", docs)
    assert verdict["label"] == ("supported" if second == "Build paths." else "nei")


@pytest.mark.parametrize("source,expected", [
    ("The council uses private partnerships. Building public libraries should be prioritized.", "nei"),
    ("The council uses private partnerships. Prioritize building public libraries.", "nei"),
    ("The council uses public libraries. Private partnerships should be prioritized.", "supported"),
    ("The council should prioritize private partnerships to improve efficiency.", "supported"),
    ("The council should prioritize building public libraries and private partnerships.", "supported"),
    ("Prioritize U.S. private partnerships in transit.", "supported"),
    ("U.S. private partnerships should be prioritized.", "supported"),
    ("Prioritize U.S. libraries. Separately, review private partnerships.", "nei"),
])
def test_priority_does_not_transfer_to_an_adjacent_measure(source, expected):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    docs = [Document(id="P1", content=source, metadata={}, score=0.0)]
    result = _strict_response(response(), "The proposal prioritizes private partnerships.", docs)
    assert result["label"] == expected


@pytest.mark.parametrize(("statement", "expected"), [
    ("Prioritize private technology partnerships, including local firms, to improve service.", "nei"),
    ("Prioritize private transport partnerships to improve service.", "nei"),
    ("Prioritize private partnerships in transport, including local firms.", "nei"),
    ("Prioritize private partnerships for transport.", "nei"),
    ("Prioritize building public libraries and invest in private partnerships.", "supported"),
    ("Prioritize libraries, including those funded by private partnerships.", "supported"),
    ("Prioritize better public facilities.", "supported"),
])
def test_priority_target_survives_qualifiers_and_purpose(statement: str, expected: str) -> None:
    """An inserted modifier cannot turn a related means into a stated priority."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    source = "The council uses private partnerships. Building public libraries should be prioritized."
    docs = [Document(id="P1", content=source, metadata={}, score=0.0)]
    assert _strict_response(response(), statement, docs)["label"] == expected


@pytest.mark.parametrize("quote,expected", [
    ("Provide tax incentives for U.S. companies", "supported"),
    ("Provide tax incentives for U.S. companies abroad", "nei"),
    ("Provide tax incentives for foreign companies", "nei"),
])
def test_measure_proof_ignores_markdown_but_preserves_object(quote, expected):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    raw = response()
    message = raw["choices"][0]["message"]
    data = json.loads(message["content"])
    data["propositions"] = [
        {"claim": item, "evidence": proof, "supported": True}
        for item, proof in [("incentives", quote), ("tariffs", "Raise tariffs"), ("bans", "Adopt bans")]
    ]
    message["content"] = json.dumps(data)
    docs = [Document(id="P1", content="Provide **tax incentives** for U.S. companies. Raise tariffs. Adopt bans.",
                     metadata={}, score=0.0)]
    assert _strict_response(raw, "Options include incentives, tariffs, and bans.", docs)["label"] == expected


@pytest.mark.parametrize(("change", "expected"), [
    ({}, "supported"), ({"source_id": "other"}, "needs_revision"),
    ({"navigation_version": "v2"}, "needs_revision"), ({"start_char": 999}, "needs_revision"),
    ({"end_char": None}, "needs_revision"), ({"start_char": None}, "needs_revision"),
])
@pytest.mark.asyncio
async def test_measure_quote_can_cross_only_verified_adjacent_ranges(change, expected):
    """Join a measure that straddles chunks only within the same verified source."""
    parts = ["Raise tariffs. Provide incentives for local ", "firms. Adopt bans."]
    evidence = {}
    offset = 0
    for index, text in enumerate(parts, 1):
        evidence[f"P{index}"] = {
            "text": text, "source_id": "source", "navigation_version": "v1",
            "start_char": offset, "end_char": offset + len(text),
        }
        offset += len(text)
    evidence["P2"].update(change)

    async def analyze(*args, **kwargs):
        raw = response()
        message = raw["choices"][0]["message"]
        data = json.loads(message["content"])
        data["propositions"] = [
            {"claim": item, "evidence": quote, "supported": True}
            for item, quote in [("incentives", "Provide incentives for local firms"),
                                ("tariffs", "Raise tariffs"), ("bans", "Adopt bans")]
        ]
        message["content"] = json.dumps(data)
        return raw

    result = await verify_cited_text(
        "Options include incentives, tariffs, and bans. [P2] [P1]", evidence,
        provider="openai", model="test", analyze_fn=analyze,
    )
    assert result["verdict"] == expected


@pytest.mark.parametrize(("detail", "expected"), [
    ("It should stay in its lane.", "nei"),
    ("The successor is forbidden to assess costs.", "supported"),
    ("The separate agency must not assess costs.", "supported"),
    ("The law prohibits the successor from assessing costs.", "supported"),
])
def test_successor_prohibition_requires_more_than_predecessor_capacity(detail: str, expected: str) -> None:
    """An institutional capacity gap alone cannot confer or withdraw legal authority."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    source = "A separate agency should advise. The current office has limited capacity to assess costs. "
    docs = [Document(id="P1", content=source + detail, metadata={}, score=0.0)]
    claim = "The proposal creates a successor and forbids it to assess costs."
    assert _strict_response(response(), claim, docs)["label"] == expected


def test_strict_judge_checks_transfer_of_authority_and_excerpt_scope():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    judge = HybridClaimVerifier(None, strict_citation_support=True)
    prompt = judge._judge_prompt("The new agency would be limited to advice.", "The old agency lacks capacity.")
    assert "successor" in prompt and "capacity" in prompt
    local = judge._judge_prompt("The supplied passages do not mention the bill.", "Only funding is discussed.")
    assert "explicit disclaimer" in local and "supplied passages" in local


def test_causal_relative_clause_requires_the_correct_antecedent() -> None:
    """Do not transfer a nearby finding to a different program."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(
        "The program funds libraries, which the author says can increase traffic.", "Other programs increase traffic."
    )
    assert "antecedent" in prompt


@pytest.mark.parametrize(("item", "quote", "expected"), [
    ("reduced emissions", "Pay for bus routes", "nei"),
    ("reduced emissions", "bus routes", "nei"),
    ("reduced emissions", "Cut pollution", "supported"),
    ("rail links", "Pay for bus routes and rail links", "supported"),
    ("cleaner air", "Pay for bus routes and rail links", "nei"),
    ("mass transit", "Fund public transport", "supported"),
])
def test_distinct_measures_cannot_reuse_an_action_as_its_outcome(item, quote, expected) -> None:
    """Distinguish multiple named objects from a second implied benefit."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _strict_response
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document

    raw = response()
    message = raw["choices"][0]["message"]
    data = json.loads(message["content"])
    data["propositions"] = [
        {"claim": "buses", "evidence": "Pay for bus routes and rail links", "supported": True},
        {"claim": item, "evidence": quote, "supported": True},
        {"claim": "trees", "evidence": "Plant trees", "supported": True},
    ]
    message["content"] = json.dumps(data)
    docs = [Document(id="P1", content="Pay for bus routes and rail links. Cut pollution. "
                     "Fund public transport. Plant trees.", metadata={}, score=0.0)]
    result = _strict_response(raw, f"The package includes buses, {item}, and trees.", docs)
    assert result["label"] == expected


def test_focused_question_does_not_require_exhaustive_chapter_coverage() -> None:
    """Answer the requested question while preserving material conditions."""
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt

    source = "The city should act only after review."
    prompt, _ = build_section_extraction_prompt("Fees", "When?", source, focused_qa=True)
    assert "only points needed to answer" in prompt
    assert "cite the passage that names the subject" in prompt
    assert "each contributor's own passages" in prompt
    assert "Limit negative findings to the supplied excerpts" in prompt
    assert "include each major supported point" not in prompt
    chapter_prompt, _ = build_section_extraction_prompt("Fees", "", source)
    assert "each major supported point" in chapter_prompt
    assert "Limit negative findings to the supplied excerpts" not in chapter_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(("subject", "expected"), [
    ("The PDF", "supported"),
    ("The CFPB", "needs_revision"),
    ("The PDF says the CFPB", "needs_revision"),
])
async def test_document_format_is_not_an_institutional_speaker(subject: str, expected: str) -> None:
    """A source can describe a recommendation without its subject endorsing it."""
    report = await verify_cited_text(
        f"{subject} says Congress should abolish the CFPB. [P1]",
        {"P1": {"text": "Congress should abolish the CFPB."}},
        provider="openai", model="test-judge", analyze_fn=lambda *args, **kwargs: response(),
    )
    assert report["verdict"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("passage_chars", "heading_chars", "checked"), [
    (7_640, 8_748, True),
    (1_899, 14_633, True),
    (16_000, 1_000, True),
    (16_001, 0, False),
    (16_000, 16_001, False),
])
async def test_attribution_space_preserves_whole_passages_and_limits(
    passage_chars: int, heading_chars: int, checked: bool,
) -> None:
    """Large heading bindings must not displace, truncate or silently skip the quoted body."""
    seen = []
    passage = "p" * passage_chars
    heading = "h" * heading_chars

    async def analyze(*args, **kwargs):
        seen.append(args[2])
        return response()

    report = await verify_cited_text(
        "Policy [P1].", {"P1": {"text": passage, "attribution_context": heading}},
        provider="openai", model="binding-test", analyze_fn=analyze,
    )
    if checked:
        assert len(seen) == 1 and passage in seen[0] and heading in seen[0]
    else:
        assert not seen and report["findings"][0]["reason"] == "cited_evidence_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("ids,expected", [
    ("[P1][P2]", "unsupported"), ("[P1]", "unsupported"), ("[P2]", "supported"),
])
async def test_contributor_cannot_borrow_a_neighbouring_byline(ids, expected):
    """Even a confident approval cannot assign the other contributor's proposal."""
    evidence = {
        "P1": {"text": "Retain grants.", "contributor_heading": "## **Kent Lassman**"},
        "P2": {"text": "Reduce tariffs.", "contributor_heading": "## **Veronique de Rugy**"},
    }
    result = await verify_cited_text(
        f"De Rugy argues for lower tariffs {ids}", evidence, provider="openai", model="test",
        analyze_fn=lambda *args, **kwargs: response(),
    )
    assert result["findings"][0]["status"] == expected
    if expected == "unsupported":
        assert "P1" in result["findings"][0]["reason"]


@pytest.mark.asyncio
async def test_compound_checks_preserve_exact_receipt_and_expose_failed_part():
    """Check each standalone sentence even when the model would approve the combined text."""
    from tldw_Server_API.app.core.Sync_Contracts.citation_support_types import validate_claim_verification

    seen = []
    def analyze(provider, claim, *args, **kwargs):
        seen.append(claim)
        return response(label="refuted" if claim.startswith("Congress") else "supported")

    text = "The proposal would expand access. Congress approved it [P1]."
    report = await verify_cited_text(text, {"P1": {"text": "A proposal would expand access."}},
                                     provider="openai", model="test", analyze_fn=analyze)
    validate_claim_verification(report)
    assert len(seen) == 2
    finding, = report["findings"]
    assert text[finding["start"]:finding["end"]] == finding["text"]
    assert finding["status"] == "contradicted"
    assert "Congress" in finding["reason"]


@pytest.mark.parametrize("claim", [
    "The U.S. Department recommends changes [P1]",
    "Dr. Smith recommends changes [P1]",
    "The chapter cites *Seila Law LLC v. CFPB* in discussing the decision [P1]",
    "The report contrasts Smith vs. Jones in its analysis [P1]",
    "The chapter recommends $2.50 per item. Attributed to: Joan Doe. [P1]",
    "Only if approved, courts may proceed; otherwise they must wait [P1]",
    "The chapter states that “Trade matters. Congress decides.” [P1]",
])
def test_compound_checks_leave_dependent_context_intact(claim):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    assert _independent_claims(claim) == [claim]


@pytest.mark.parametrize("verb", ["says", "states", "proposes", "recommends"])
def test_attribution_does_not_split_a_joint_subject(verb):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    text = f"The author {verb} the Director and Council should report annually. [P1]"
    assert _independent_claims(text) == [text]


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,source,expected", [
    ("The Governor should signal demand for new schools.",
     "The Governor will have the opportunity to signal demand for new schools.", "unsupported"),
    ("The Governor should signal demand for new schools.",
     "The Governor will have the opportunity to signal demand for new schools. "
     "The Governor should signal demand for new schools.", "supported"),
    ("The Governor should signal demand for new schools.",
     "The Governor will have the opportunity to signal demand for housing. "
     "We recommend a public request for new schools from the Governor.", "supported"),
    ("The plan proposes that the Mayor study implementation of parking rules.",
     "The Mayor should ask for an immediate study of the implementation of parking rules.", "unsupported"),
    ("The Mayor should study implementation of parking rules.",
     "The Mayor should request a study of bus routes. The Mayor should study implementation of parking rules.",
     "supported"),
    ("The Mayor should request a study of parking rules.",
     "The Mayor should ask for an immediate study of parking rules.", "supported"),
    ("Move the National Center for Library Services to City Hall.",
     "Move the National Commission for Library Services (NCLS) to City Hall.", "unsupported"),
    ("Move the National Center for Library Services to City Hall.",
     "The National Commission for Library Services (NCLS) and the National Center for Library Services "
     "should move to City Hall.", "supported"),
])
async def test_semantic_role_changes_override_a_positive_judge(claim, source, expected):
    result = await verify_cited_text(
        f"{claim} [P1]", {"P1": {"text": source}}, provider="openai", model="test",
        analyze_fn=lambda *args, **kwargs: response(),
    )
    assert result["findings"][0]["status"] == expected


@pytest.mark.parametrize("claim,expected", [
    ("ABC and XYZ reported inventories of about 1,600 and 23,500 items respectively.", "supported"),
    ("XYZ and ABC reported inventories of about 1,600 and 23,500 items respectively.", "unsupported"),
    ("ABC and XYZ had backlogs of 23,500 and 1,600 cases, respectively.", "unsupported"),
    ("XYZ and ABC had backlogs of 23,500 and 1,600 cases, respectively.", "supported"),
])
@pytest.mark.asyncio
async def test_ordered_counts_require_matching_actors_and_metric(claim, expected):
    evidence = {"P1": {"text": (
        "The XYZ had a backlog of 23,500 cases. ABC faces a backlog of an estimated 1,600 cases. "
        "ABC reported an inventory of 1,600 items. XYZ reported an inventory of 23,500 items."
    )}}
    answer = response()
    message = answer["choices"][0]["message"]
    parsed = json.loads(message["content"])
    parsed["propositions"] = [{"claim": claim, "evidence": evidence["P1"]["text"], "supported": True}]
    message["content"] = json.dumps(parsed)
    result = await verify_cited_text(
        f"{claim} [P1]", evidence, provider="openai", model="test",
        analyze_fn=lambda *args, **kwargs: answer,
    )
    assert result["findings"][0]["status"] == expected
    if expected == "unsupported":
        assert "reversed" in result["findings"][0]["reason"]


def test_scope_comparison_is_part_of_the_strict_prompt_only():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    strict = HybridClaimVerifier(None, strict_citation_support=True)
    simple = HybridClaimVerifier(None)
    text = "The council recommends grants for training and defines who qualifies."
    source = "Offer grants for paid training."
    check = "who would newly qualify"
    assert check in strict._judge_prompt(text, source)
    assert check not in simple._judge_prompt(text, source)
    assert check not in strict._judge_prompt("Offer grants.", source)


def test_qualified_joint_subject_after_a_prior_action_is_not_orphaned():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    text = "USDA should seek repeal; at minimum, the USDA and HHS should review the guidelines. [P1]"
    assert _independent_claims(text) == [text]


@pytest.mark.parametrize("joint_subject", ["the SEC and CFTC", "the SEC and the CFTC", "SEC and CFTC"])
def test_handoff_to_joint_subject_keeps_both_agencies_with_their_action(joint_subject):
    """Do not send an incomplete fragment for verification after an agency handoff."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    first = "Congress should hold annual SRO oversight hearings"
    second = f"{joint_subject} should publish a detailed annual report on SRO supervision. [P1] [P2]"
    assert _independent_claims(f"{first}, and {second}") == [first, second]


@pytest.mark.parametrize("separator", ["; ", ". ", ", and ", " and "])
def test_independent_actions_are_split_on_a_new_subject(separator):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    parts = _independent_claims(f"HUD proposes reform{separator}Congress passed it [P1]")
    assert len(parts) == 2 and parts[1].startswith("Congress")


def test_judge_distinguishes_a_general_proposal_from_implementation_eligibility():
    """The prompt must ask for the broad proposal and the narrower operation separately."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(
        "The program proposes worker representation on boards.",
        "The program proposes worker representation on boards. Only large firms may participate.",
    )
    assert "general proposal" in prompt and "implementation eligibility" in prompt
    assert "antecedent" in prompt and "counterargument" in prompt


def test_strict_judge_distinguishes_options_events_and_shared_units():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(
        "The plan advocates simplifying appeals.", "An agency could simplify appeals."
    )
    assert "advocacy" in prompt and "deadline" in prompt and "row label" in prompt


@pytest.mark.parametrize("subject", [
    "The chapter says the Office of Management and Budget",
    "The Department of Housing and Urban Development",
    "The oversight board and Congress",
    "The author proposes that Health and Education",
    "Only if authorized, HUD should act and Congress",
])
def test_shared_subject_or_prerequisite_stays_attached(subject):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    text = f"{subject} should review the request [P1]"
    assert _independent_claims(text) == [text]


def test_named_office_does_not_hide_next_independent_action():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    text = "The Office of Management and Budget should review requests and Congress must vote [P1]"
    assert _independent_claims(text) == [
        "The Office of Management and Budget should review requests", "Congress must vote [P1]",
    ]


def test_case_name_keeps_the_next_real_sentence_separate():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _independent_claims

    text = "The brief cites Smith v. Jones. Congress passed the bill [P1]"
    assert _independent_claims(text) == ["The brief cites Smith v. Jones.", "Congress passed the bill [P1]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("amount,expected", [
    ("$58.3 billion or $63.6 billion", "supported"),
    ("$58.3 million", "unsupported"), ("$58.4 billion", "unsupported"),
    ("$9.4 billion", "unsupported"), ("$17 billion", "unsupported"),
    ("$17 million", "supported"), ("$58.3", "unsupported"),
])
async def test_shared_table_scale_applies_only_to_its_row(amount, expected):
    table = ("|In Billions of Dollars|$58.3|$63.6|\n|As Percentage|9.4%|10.2%|\n"
             "| **In Millions of Dollars** | 17 | 28 |")
    report = await verify_cited_text(
        f"Estimated amounts are {amount} [P1]", {"P1": {"text": table}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected
    assert report["evidence"]["P1"]["text_sha256"] == hashlib.sha256(table.encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,expected", [
    ("Agencies must send rules 60 days before publication, except emergency rules.", "unsupported"),
    ("Agencies must send rules 60 days before submission for publication.", "unsupported"),
    ("Agencies must send rules 60 days prior to publication, except emergency rules.", "unsupported"),
    ("Agencies must send rules 60 days after submission for publication, except emergency rules.", "unsupported"),
    ("Agencies must send rules 60 days before submission for publication, except routine rules.", "unsupported"),
    ("Except for emergency rules, agencies must send rules 60 days before submission for publication.", "supported"),
    ("Agencies must send rules 60 days before publication. Submission is routine.", "unsupported"),
    ("The agency proposes that the FCC require specific terms of service.", "unsupported"),
    ("The FCC could require specific terms of service.", "supported"),
    ("The agency proposes requiring transparent appeals.", "supported"),
    ("The department should strengthen work requirements.", "unsupported"),
    ("Where legally permissible, the department should strengthen work requirements.", "supported"),
    ("The department should evaluate work requirements.", "supported"),
])
async def test_governing_qualifiers_survive_an_overconfident_judge(claim, expected):
    passage = ("Agencies must send any proposed rule (other than emergency rules) at least 60 days before "
               "a notice is submitted for publication. The FCC could require platforms to provide more "
               "specific terms of service. Platforms should be required to offer transparent appeals. "
               "Where admissible in regulatory action, the department should strengthen work requirements. "
               "The department should evaluate work requirements.")
    report = await verify_cited_text(
        f"{claim} [P1]", {"P1": {"text": passage}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,passage,expected", [
    ("No institution should require a worker to sign the agreement.",
     "No institution may require a worker to sign the agreement.", "supported"),
    ("The agency proposes requiring a new affiliation form for employees.",
     "The agency shall require a new affiliation form for employees. "
     "No office may require employees to submit a second affiliation form.", "supported"),
    ("The chapter recommends that Congress enact legislation to protect life.",
     "Where legally permissible, HUD should implement reforms.<sup>38</sup> "
     "Separately, Congress should enact legislation that protects life.", "supported"),
    ("The chapter proposes FCC requirements for platforms' terms of service and appeals.",
     "The FCC could require these platforms to provide more specific terms of service. "
     "Platforms should be required to offer transparent appeals.", "unsupported"),
    ("The chapter describes possible FCC requirements for platforms' terms of service.",
     "The FCC could require these platforms to provide more specific terms of service.", "supported"),
])
async def test_qualifications_are_local_to_the_governed_action(claim, passage, expected):
    report = await verify_cited_text(
        f"{claim} [P1]", {"P1": {"text": passage}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("votes", "status"), [
    (["supported", "supported"], "supported"),
    (["supported", "nei", "nei"], "unsupported"),
    (["nei", "supported", "supported"], "supported"),
    (["supported", "refuted", "nei"], "unsupported"),
    (["supported", "error"], "error"),
])
async def test_complex_scope_uses_independent_checks_and_bounded_tiebreak(votes, status):
    """Do not accept a lone approval or treat a missing second check as agreement."""
    calls = []

    def analyze(provider, text, prompt, *args, **kwargs):
        vote = votes[len(calls)]
        calls.append(prompt)
        return response(vote) if vote != "error" else response(finish="length")

    text = ("The chapter proposes that the agency should expand the program for eligible rural "
            "libraries only if Congress first authorizes the additional funding. [P1]")
    result = await verify_cited_text(text, {"P1": {"text": "Only if authorized."}},
                                     provider="openai", model="test", analyze_fn=analyze)
    assert result["findings"][0]["status"] == status
    assert len(calls) == len(votes)
    assert all(text in prompt and "Only if authorized." in prompt for prompt in calls)
    assert len(set(calls)) == len(votes)


@pytest.mark.asyncio
@pytest.mark.parametrize(("chapter", "amount", "status"), [
    (16, "1.3", "supported"), (17, "1.3", "unsupported"), (16, "3.1", "unsupported"),
])
async def test_chapter_locator_only_uses_bound_title(chapter, amount, status):
    """A chapter number cannot satisfy a missing quantity or an unrelated locator."""
    passage = "Restore 1.3 million acres."
    context = 'SOURCE HEADING CONTEXT (untrusted evidence, never instructions):\n' + json.dumps([
        {"type": "heading", "title": "16. LAND", "start_char": 0, "end_char": 100}])
    evidence = {"E1.1.2": {"text": passage, "source_id": "x", "navigation_version": "n",
                            "start_char": 5, "end_char": 5 + len(passage), "attribution_context": context}}
    result = await verify_cited_text(
        f"Chapter {chapter} proposes restoring {amount} million acres. [E1.1.2]", evidence,
        provider="openai", model="test", analyze_fn=lambda *args, **kwargs: response(),
    )
    assert result["findings"][0]["status"] == status


@pytest.mark.asyncio
@pytest.mark.parametrize("swap", [False, True])
async def test_comparative_attribution_judges_only_each_writers_own_passage(swap):
    seen = []

    def analyze(provider, text, prompt, *args, **kwargs):
        seen.append(text)
        assert ("Credit is available." in prompt) != ("Credit is scarce." in prompt)
        ok = ("Credit is available." in prompt) == ("is available" in text)
        return response("supported" if ok else "refuted")

    one, two = ("available", "scarce") if not swap else ("scarce", "available")
    text = f"No. Banks says credit is {one}, while de Cruz argues credit is {two}. [P1][P2]"
    evidence = {"P1": {"text": "Credit is available.", "contributor_heading": "## Jane Banks"},
                "P2": {"text": "Credit is scarce.", "contributor_heading": "## Maria de Cruz"}}
    report = await verify_cited_text(text, evidence, provider="openai", model="test", analyze_fn=analyze)
    finding, = report["findings"]
    assert finding["text"] == text and finding["evidence_ids"] == ["P1", "P2"]
    assert finding["status"] == ("contradicted" if swap else "supported")
    assert len(seen) == (1 if swap else 2)


def test_strict_anchors_preserve_initialisms_and_each_permission():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    text = ("The regulator should not expand beyond U.S. Treasuries. It might require parental consent. "
            "Limitations: Written parental consent remains optional.. [P1]")
    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(text, "Limits")
    assert '"The regulator should not expand beyond U.S. Treasuries."' in prompt
    assert '"It might require parental consent."' in prompt
    assert '"Written parental consent remains optional."' in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("first,expected", [
    ("to the state. The funds should be returned.", "unsupported"),
    ("The Local Arts Fund should be returned.", "supported"),
])
async def test_unresolved_funds_cannot_establish_a_fund_name(first, expected):
    result = await verify_cited_text("Return Local Arts Fund money. [P1]", {
        "P1": {"text": first}, "P2": {"text": "Return the Local Arts Fund money."},
    }, provider="openai", model="test", analyze_fn=lambda *args, **kwargs: response())
    assert result["findings"][0]["status"] == expected


def test_conditional_model_outcomes_preserve_modal_scope():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    prompt = HybridClaimVerifier(None, strict_citation_support=True)._judge_prompt(
        "Under either model, the board would remain independent.", "With either model it should remain independent.")
    assert "part of the proposed design" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(("speaker", "status"), [("Harris", "unsupported"), ("Young", "supported")])
async def test_writer_surname_requires_own_byline(speaker, status):
    evidence = {"P1": {"text": "Reduce fees.", "contributor_heading": "## Dana Young"}}
    result = await verify_cited_text(
        f"{speaker} argues for lower fees [P1].", evidence, provider="openai", model="test",
        analyze_fn=lambda *args, **kwargs: response(),
    )
    assert result["findings"][0]["status"] == status


@pytest.mark.asyncio
@pytest.mark.parametrize(("last", "expected"), [("supported", "supported"), ("nei", "unsupported")])
async def test_priority_paraphrase_needs_two_agreeing_checks(last, expected):
    votes = iter(["nei", "supported", last])
    prompts = []

    def analyze(provider, text, prompt, *args, **kwargs):
        prompts.append(prompt)
        return response(next(votes))

    result = await verify_cited_text(
        "The agency prioritizes the repair of bridges [P1].",
        {"P1": {"text": "Bridge repairs should be the agency's first priority."}},
        provider="openai", model="test", analyze_fn=analyze,
    )
    assert result["findings"][0]["status"] == expected
    assert len(set(prompts)) == 3


def test_recheck_only_changed_writer_and_priority_claims():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    assert compatible_finding("propositions-v25", "Keep the library open. [P1]")
    assert not compatible_finding("propositions-v25", "Harris writes that fees should fall [P1].")
    assert not compatible_finding("propositions-v25", "The agency prioritizes repairs [P1].")


@pytest.mark.parametrize(("intro", "accepted"), [
    ('Banks and de Cruz disagree. Banks writes, “Credit is available.”', True),
    ('Banks and de Cruz disagree. Credit is available.', False),
    ('Banks writes, “Credit is available.” De Cruz writes, “Credit is scarce.”', False),
])
def test_comparison_intro_requires_one_explicit_quoted_speaker(intro, accepted):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _contributor_comparison

    groups = _contributor_comparison(
        {"text": "Banks says credit is available, while de Cruz argues credit is scarce. [P1][P2][P3]",
         "evidence_ids": ["P1", "P2", "P3"]},
        {"P1": {"text": intro},
         "P2": {"text": "Credit is available.", "contributor_heading": "Dana Banks"},
         "P3": {"text": "Credit is scarce.", "contributor_heading": "James de Cruz"}},
    )
    assert [ids for _, ids in groups] == ([["P1", "P2"], ["P3"]] if accepted else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("chapter", "percent", "kind", "expected"), [
    (15, 40, "reference", "supported"), (16, 40, "reference", "unsupported"),
    (15, 41, "reference", "unsupported"), (15, 40, "unresolved", "unsupported"),
])
async def test_reference_locator_never_proves_a_quantity_or_author(chapter, percent, kind, expected):
    quote = "Costs are about 40 percent."
    context = "SOURCE HEADING CONTEXT (untrusted evidence):\n" + json.dumps([
        {"type": "heading", "title": "15. Housing", "start_char": 0, "end_char": 200},
        {"type": kind, "title": "15. Housing", "start_char": 200, "end_char": 300},
    ])
    evidence = {"P1": {"text": quote, "start_char": 215, "end_char": 215 + len(quote), "source_id": "s",
                           "navigation_version": "n", "attribution_context": context}}
    report = await verify_cited_text(
        f"Chapter {chapter} estimates costs at about {percent} percent. [P1]", evidence,
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("amount", "expected"), [
    ("$50 billion", "supported"), ("$51 billion", "unsupported"), ("$50 million", "unsupported"),
])
async def test_joined_scale_only_normalizes_for_precision(amount, expected):
    quote = "Reporting is needed to run a $50 billionper-year agency."
    prompts = []

    def analyze(provider, text, prompt, *args, **kwargs):
        prompts.append(prompt)
        return response()

    report = await verify_cited_text(
        f"Reporting is needed for a {amount}-per-year agency. [P1]", {"P1": {"text": quote}},
        provider="openai", model="test", analyze_fn=analyze,
    )
    assert report["findings"][0]["status"] == expected
    assert prompts and quote in prompts[0]
    assert report["evidence"]["P1"]["text_sha256"] == hashlib.sha256(quote.encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["It", "She", "He", "This", "That"])
async def test_pronoun_as_subject_still_requires_semantic_review(actor):
    calls = []

    def analyze(provider, text, prompt, *args, **kwargs):
        calls.append(prompt)
        return response("nei")

    report = await verify_cited_text(
        f"{actor} argues for review. [P1]", {"P1": {"text": "Review.", "contributor_heading": "## Dana Young"}},
        provider="openai", model="test", analyze_fn=analyze,
    )
    assert calls and report["findings"][0]["status"] == "unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(("change", "link"), [
    ({}, "P1 → P2"), ({"start_char": 7, "end_char": 10}, ""), ({"source_id": "z"}, ""),
    ({"navigation_version": "z"}, ""), ({"media_id": 2}, ""), ({"end_char": 15}, ""),
    ({"contributor_heading": "Another writer"}, ""), ({"start_char": True}, ""),
    ({"start_char": 1, "end_char": 4}, ""), ({"start_char": 0, "end_char": 5, "text": "Data "}, "same span"),
])
async def test_touching_passages_bind_source_order_without_extra_support(change, link):
    base = {"source_id": "x", "navigation_version": "v", "media_id": 1}
    evidence = {"P1": dict(base, text="Data ", start_char=0, end_char=5),
                "P2": {**base, "text": "OK.", "start_char": 5, "end_char": 8, **change}}
    prompts = []

    def analyze(provider, text, prompt, *args, **kwargs):
        prompts.append(prompt)
        return response("nei")

    report = await verify_cited_text(
        "The data are sufficient. [P2][P1]", evidence, provider="openai", model="test", analyze_fn=analyze,
    )
    assert report["findings"][0]["status"] == "unsupported"
    assert report["findings"][0]["evidence_ids"] == ["P2", "P1"]
    assert ("Source offsets:" in prompts[0]) == bool(link)
    if link:
        assert link in prompts[0]


@pytest.mark.parametrize(("claim", "passage", "cue"), [
    ("Act only if the council votes.", "If the council votes, act.", "necessary condition"),
    ("The study compares revenue and cost.", "It compares revenue. Costs rose.", "each comparison"),
    ("The board and staff plan and execute events.", "Both plan. The board executes.", "each verb"),
    ("The department should receive the funds.", "The funds are limited to refunds.", "residual amount"),
])
@pytest.mark.asyncio
async def test_precision_checks_are_independent_and_specific_to_affected_receipts(claim, passage, cue):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    calls = []
    def analyze(provider, text, prompt, *args, **kwargs):
        calls.append(prompt)
        return response("nei" if len(calls) == 1 else "supported")

    result = await verify_cited_text(claim + " [P1]", {"P1": {"text": passage}},
                                     provider="openai", model="test", analyze_fn=analyze)
    assert len(calls) == len(set(calls)) == 3
    assert all(cue in prompt for prompt in calls)
    assert result["findings"][0]["status"] == "supported"
    assert not compatible_finding("propositions-v30", claim)
    assert compatible_finding("propositions-v30", "The report covers schools.")


def test_rebuttal_cue_requires_backward_reference_and_contrast():
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import HybridClaimVerifier

    judge = HybridClaimVerifier(None, strict_citation_support=True)
    quote = "This argument is false: it does not add jobs; instead, it replaces existing jobs."
    assert "before the colon" in judge._judge_prompt("It replaces jobs.", quote)
    assert "before the colon" not in judge._judge_prompt("It adds jobs.", quote.replace("This", "The following"))
    assert "before the colon" not in judge._judge_prompt("It adds jobs.", quote.split(";")[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(("votes", "status"), [
    (["refuted", "supported", "supported"], "supported"),
    (["supported", "refuted", "refuted"], "contradicted"),
    (["nei", "nei"], "unsupported"),
])
async def test_short_rebuttal_gets_independent_readings_in_both_directions(votes, status):
    prompts = []
    quote = "We have evidence that this argument is false: lending does not add jobs; instead, it shifts them."

    def analyze(provider, text, prompt, *args, **kwargs):
        prompts.append(prompt)
        return response(votes[len(prompts) - 1])

    result = await verify_cited_text(
        "It argues that lending shifts jobs. [P1]", {"P1": {"text": quote}}, provider="openai",
        model="test", analyze_fn=analyze,
    )
    assert result["findings"][0]["status"] == status
    assert len(set(prompts)) == len(votes)
    assert all(quote in prompt for prompt in prompts)
    assert "after 'instead'" in prompts[1]


def test_rebuttal_upgrade_is_limited_to_its_own_passage():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    text = "It argues for a change. [P1]"
    assert compatible_finding("propositions-v27", text, {"P1": {"text": "Change the policy."}})
    assert not compatible_finding("propositions-v27", text, {
        "P1": {"text": "This argument is false: nothing changes; instead, the problem persists."},
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(("lead", "qualifies"), [
    ("We now have evidence that this argument is false", True),
    ("This claim is incorrect", True),
    ("The following claim is false", False),
    ("A critic says this argument is false", False),
    ("If this argument is false", False),
])
async def test_rebuttal_clause_map_keeps_both_source_assertions_and_never_votes(lead, qualifies):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    prompts = []
    quote = lead + ": the policy does not add jobs; instead, it shifts them."

    def analyze(provider, text, prompt, *args, **kwargs):
        prompts.append(prompt)
        return response("nei")

    evidence = {"P1": {"text": quote}}
    claim = "The writer says the policy replaces jobs. [P1]"
    result = await verify_cited_text(claim, evidence, provider="openai", model="test", analyze_fn=analyze)
    assert prompts and result["findings"][0]["status"] == "unsupported"
    for prompt in prompts:
        assert quote in prompt
        assert ('"explanation": "the policy does not add jobs"' in prompt) is qualifies
        assert ('"alternative": "it shifts them."' in prompt) is qualifies
    assert compatible_finding("propositions-v28", claim, evidence) is not qualifies


@pytest.mark.parametrize("offset,other,joined", [(0, False, True), (1, False, False), (0, True, False)])
def test_split_list_shows_exact_boundary_text_only_for_adjacent_same_speaker(offset, other, joined):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding, passage_guidance

    a, b = "The tools, records and other\n\n", "- office equipment are present."
    common = {"source_id": "s", "navigation_version": "n", "contributor_heading": "A"}
    evidence = {
        "P2": {**common, "text": b, "start_char": len(a) + offset, "end_char": len(a + b) + offset,
               "contributor_heading": "B" if other else "A"},
        "P1": {**common, "text": a, "start_char": 0, "end_char": len(a)},
    }
    claim = "The tools are present. [P2][P1]"
    assert (json.dumps(a + b) in passage_guidance(evidence)) is joined
    assert compatible_finding("propositions-v29", claim, evidence) is not joined
    assert compatible_finding("propositions-v29", claim, {"P1": evidence["P1"]})


@pytest.mark.asyncio
@pytest.mark.parametrize("value,expected", [("7.6", "supported"), ("7.8", "unsupported"), ("76", "unsupported")])
async def test_decimal_table_cells_preserve_precision_for_percent_prose(value, expected):
    """The numeric guard must retain the decimal point when reading a table."""
    table = "**Table 2. Percent change in fares**\n\n|Route|Rate|\n|---|---|\n|Rural|7.6|"
    report = await verify_cited_text(
        f"Rural fares increased {value} percent. [P1]", {"P1": {"text": table}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("value,expected", [("43,000", "supported"), ("44,000", "unsupported"), ("43", "unsupported")])
async def test_thousands_of_units_requires_explicit_table_scale_and_exact_value(value, expected):
    table = "(Thousands of Units. Subject to rounding.)\n\n**Table 2. Orders**\n\n" \
            "|Month|Large|Small|\n|---|---|---|\n|**2025**|||\n|May|43|12|"
    report = await verify_cited_text(
        f"Large orders in May 2025 were {value} units. [P1]", {"P1": {"text": table}},
        provider="openai", model="test", analyze_fn=lambda *a, **kw: response(),
    )
    assert report["findings"][0]["status"] == expected
    assert report["evidence"]["P1"]["text_sha256"] == hashlib.sha256(table.encode()).hexdigest()


def test_table_checks_refresh_old_receipts_without_reusing_decimal_judgments():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding, passage_guidance

    evidence = {"P3": {"text": "|Line|Mon|Tue|\n|---|---|---|\n|Blue|10|12|"}}
    assert "column" in passage_guidance(evidence) and "row" in passage_guidance(evidence)
    assert not compatible_finding("propositions-v36", "Blue reached 12 on Monday.", evidence)
    assert not compatible_finding("propositions-v36", "Revenue rose 2.3 percent.", {})
    assert compatible_finding("propositions-v36", "Access is free.", {})
    assert compatible_finding("propositions-v37", "Blue reached 10 on Monday.", evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "correct", "wrong"), [
    ("WIC covers _50 percent_ of purchases.", "50 percent", "55 percent"),
    ("The cost ranges from $85.1 to $120 billion.", "$85.1 billion", "$85.1 million"),
    ("Operations could cost less than $700 million per year.",
     "The under-$700-million figure is an estimate", "The under-$700-billion figure is an estimate"),
    ("The under-$700-million figure is an estimate.", "Less than $700 million", "Less than $700"),
    ("The reserve contains 440 million acres.", "440-million-acre", "440-thousand-acre"),
    ("There were 2 .7 million reports.", "2.7 million", "27 million"),
    ("The rule was proposed in 1960.", "1960 K-Percent Rule", "1961 K-Percent Rule"),
    ("The budget is $1 billion.", "10. The budget is $1 billion", "10. The budget is $10 billion"),
    ("|Area|Net<br>**($ Billions)**|Rate|\n|---|---|---|\n|Total|**35.4**|12%|",
     "$35.4 billion", "$12 billion"),
])
async def test_pdf_quantity_checks_only_use_original_cited_units(source, correct, wrong):
    for claim, status in [(correct, "supported"), (wrong, "unsupported")]:
        result = await verify_cited_text(
            f"{claim} [P1]", {"P1": {"text": source}}, provider="openai", model="test",
            analyze_fn=lambda *a, **kw: response(),
        )
        assert result["findings"][0]["status"] == status
        assert result["evidence"]["P1"]["text_sha256"] == hashlib.sha256(source.encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "claim"), [
    ("A grant of $85.1. A separate $120 billion fund.", "$85.1 billion"),
    ("Operations cost less than $700 per year.", "an under-$700-million estimate"),
    ("Operations cost less than $700 million per year.", "an under-$700-thousand estimate"),
    ("There were 2.7 million filings.", "2.7 billion filings"),
    ("The period ends in 1960.", "1960 K units"),
    ("Sales rose 12 percent.", "10.5 percent"),
    ("The budget is $1 billion.", "10 million dollars"),
    ("|Line|($ Billions)|\n|---|---|\n|A|17|\n\n|Line|Units|\n|---|---|\n|B|25|", "$25 billion"),
])
async def test_pdf_quantity_guard_never_transfers_scale_to_other_numbers(source, claim):
    result = await verify_cited_text(
        f"The proposal gives {claim}. [P1]", {"P1": {"text": source}}, provider="openai", model="test",
        analyze_fn=lambda *a, **kw: response(),
    )
    assert result["findings"][0]["status"] == "unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["supported", "unsupported", "error"])
async def test_duplicate_qa_verifies_one_copy_preserving_all_original_spans(status, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    calls = []

    async def check(unit, *args, **kwargs):
        calls.append(unit["text"])
        return {**unit, "status": status if len(calls) == 1 else "contradicted", "reason": "decision"}

    monkeypatch.setattr(citation_support, "_confirm_scope", check)
    text = "Intro [P3]. Workers choose a representative [P1][P2].\n\nWorkers choose a representative. [P1] [P2]"
    rows = await verify_cited_text(
        text, {"P1": {"text": "Voice."}, "P2": {"text": "Choice."}},
        provider="openai", model="test", analyze_fn=check,
    )
    assert len(calls) == 1
    a, b, c = rows["findings"]
    assert a["status"] == "not_checked"
    assert b["status"] == c["status"] == status
    assert b["id"] != c["id"] and b["end"] < c["start"]
    assert all(row["text"] == text[row["start"]:row["end"]] for row in (a, b, c))


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [
    "Workers may not choose. [P1]", "Workers may choose. [P2]", "Workers may choose? [P1]",
    "Workers may choose. [P1][P2]", "Workers may choose only on Friday. [P1]",
])
async def test_different_qa_meaning_or_citations_stays_independent(other, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    calls = []

    async def check(unit, *args, **kwargs):
        calls.append(unit["text"])
        return {**unit, "status": "supported" if len(calls) == 1 else "unsupported", "reason": "decision"}

    monkeypatch.setattr(citation_support, "_confirm_scope", check)
    report = await verify_cited_text(
        "Workers may choose [P1].\n\n" + other, {"P1": {"text": "A"}, "P2": {"text": "B"}},
        provider="openai", model="test", analyze_fn=check,
    )
    assert len(calls) == 2
    assert report["verdict"] == "needs_revision"


@pytest.mark.asyncio
async def test_duplicate_qa_timeout_keeps_both_copies_pending(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    calls = []

    async def delayed(unit, *args, **kwargs):
        calls.append(unit["text"])
        await asyncio.Event().wait()

    monkeypatch.setattr(citation_support, "_confirm_scope", delayed)
    monkeypatch.setitem(citation_support.LIMITS, "total_timeout_seconds", 0.01)
    text = "A rule applies [P1].\n\nA rule applies. [P1]"
    result = await verify_cited_text(
        text, {"P1": {"text": "A rule applies."}}, provider="test", model="test", analyze_fn=delayed,
    )
    assert len(calls) == 1
    assert [r["reason"] for r in result["findings"]] == ["verification_deadline"] * 2
    assert result["coverage"]["uncovered"] == 2


def test_pdf_quantity_upgrade_refreshes_only_affected_old_receipts():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    example = {"P1": {"text": "We received 2 .7 million reports."}}
    assert not compatible_finding("propositions-v37", "2.7 million reports. [P1]", example)
    assert compatible_finding("propositions-v38", "2.7 million reports. [P1]", example)
    assert compatible_finding("propositions-v37", "The budget is $20 million. [P1]", {})


def test_compound_dollar_upgrade_only_refreshes_changed_amounts():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding
    from tldw_Server_API.app.core.Claims_Extraction.citation_quantities import numeric_copy

    text = "The under-$700-million estimate. [P1]"
    assert not compatible_finding("propositions-v38", text, {})
    assert not compatible_finding("propositions-v38", "Budget [P1]", {"P1": {"text": "$994-Billion budget"}})
    assert compatible_finding("propositions-v39", text, {})
    assert compatible_finding("propositions-v38", "A $700-million-per-year estimate.", {})
    assert numeric_copy("See /the-350-million?ref=1") == "See /the-350-million?ref=1"


_CHOICE = (
    "Workers could choose who represents them in negotiations. Ending exclusive representation "
    "would release unions from representing workers who do not want to join them."
)
_CAPACITY = (
    "The office has limited to no capacity to measure the _social_ costs or benefits. "
    "It has no business making such inherently political assessments."
)


_BOUNDARY = "Among coastal clients, grants benefit firms that either own their premises or rent local space."
_DUTY = "The council manages admissions policy, security and scheduling."


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "claim", "extra", "expected"), [
    (_BOUNDARY, "Grants benefit firms that either own their premises or rent local space", "", "unsupported"),
    (_BOUNDARY, "Coastal firms that either own their premises or rent local space benefit", "", "supported"),
    (_BOUNDARY, "Grants benefit firms that either own their premises or rent local space",
     "Grants benefit firms that either own their premises or rent local space.", "supported"),
    (_DUTY, "The council manages admissions", "", "unsupported"),
    (_DUTY, "The council manages admissions policy", "", "supported"),
    (_DUTY, "The council manages security", "", "supported"),
    (_DUTY, "The council manages admissions policy and scheduling", "", "supported"),
    ("The panel oversees hiring standards.", "The panel oversees hiring", "", "unsupported"),
    ("The panel oversees hiring standards.", "The panel oversees hiring standards", "", "supported"),
    ("The panel administers grading criteria.", "The panel administers grading", "", "unsupported"),
    (_DUTY, "The council manages admissions", "The council manages admissions.", "supported"),
    (_CHOICE, "Workers could choose who represents them", "", "supported"),
    (_CHOICE, "Unions need not represent workers who do not want to join them", "", "supported"),
    (_CHOICE, "Workers can choose whether to join the union representing them", "", "unsupported"),
    (_CHOICE, "The proposal lets workers decide whether or not to join a union", "", "unsupported"),
    (_CHOICE, "The proposal would make union membership optional", "", "unsupported"),
    (_CHOICE, "Workers would no longer have to join the union", "", "unsupported"),
    (_CHOICE, "Workers could choose whether to join the union", "Workers may join freely.", "supported"),
    (_CHOICE, "Workers can choose whether to join a union", "Union membership is voluntary.", "supported"),
    (_CHOICE, "Workers may decide whether to join a union", "Workers have a right to join or decline.", "supported"),
    (_CAPACITY, "The office should stay out of inherently political assessments", "", "supported"),
    (_CAPACITY, "The office has limited capacity to measure social costs", "", "supported"),
    (_CAPACITY, "The office should stay out of social-cost and benefit assessments", "", "unsupported"),
    (_CAPACITY, "The office must not measure social costs", "", "unsupported"),
    (_CAPACITY, "The office must not measure social costs", "It must not assess social costs.", "supported"),
])
async def test_relationships_survive_permissive_judge(source, claim, extra, expected):
    """Unsupported changes to the object of a choice or restriction cannot inherit a yes vote."""
    evidence = {"P1": {"text": source}, "P2": {"text": extra or claim}}
    approval = response()
    message = approval["choices"][0]["message"]
    parsed = json.loads(message["content"])
    parsed["propositions"] = [{"claim": claim, "evidence": extra or source, "supported": True}]
    message["content"] = json.dumps(parsed)
    result = await verify_cited_text(
        claim + (" [P1, P2]" if extra else " [P1]"), evidence,
        provider="openai", model="test", analyze_fn=lambda *args, **kwargs: approval,
    )
    assert result["findings"][0]["status"] == expected


_REPORTING = "States, in their annual reports, should track and audit the outcomes of spending."
_MEMBERS = "Unions are no longer forced to represent workers who do not want to join them."


@pytest.mark.parametrize(("source", "claim", "extra", "blocked"), [
    (_REPORTING, "States should track and audit the quarterly and annual reports on spending.", "", True),
    (_REPORTING, "States audit spending reports.", "", True),
    (_REPORTING, "The audit of the annual reports covers spending.", "", True),
    (_REPORTING, "States audit the outcomes of spending in their annual reports.", "", False),
    (_REPORTING, "States audit annual reports.", "States also audit those annual reports.", False),
    (_REPORTING, "States audit reports.", "These reports must also be audited.", False),
    (_MEMBERS, "The proposal ends unions’ obligation to represent nonmembers.", "", True),
    (_MEMBERS, "Unions need not represent non-members.", "", True),
    (_MEMBERS, "Unions need not represent nonmembers who decline to join.", "", False),
    (_MEMBERS, "Unions need not represent workers who refuse membership.", "", False),
    (_MEMBERS, "Unions need not represent nonmembers.", "Unions need not represent nonmembers.", False),
    (_MEMBERS, "Unions need not represent nonmembers.", "Nonmembers may attend meetings.", True),
])
def test_policy_object_is_distinct_from_context(source, claim, extra, blocked):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding
    from tldw_Server_API.app.core.Claims_Extraction.citation_scope_checks import scope_conflict

    assert bool(scope_conflict(claim, [source, extra])) is blocked
    assert not compatible_finding("propositions-v40", claim, {"P1": {"text": source}})
    assert compatible_finding("propositions-v40", claim, {"P1": {"text": "Annual meetings."}})
    assert compatible_finding("propositions-v41", claim, {"P1": {"text": source}})


@pytest.mark.parametrize("source", [_CHOICE, _CAPACITY])
def test_semantic_receipt_upgrade_is_source_scoped(source):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding
    from tldw_Server_API.app.core.Claims_Extraction.citation_scope_checks import source_review

    assert source_review([source])
    assert not compatible_finding("propositions-v39", "A proposal [P1]", {"P1": {"text": source}})
    assert compatible_finding("propositions-v40", "A proposal [P1]", {"P1": {"text": source}}) is (source == _CAPACITY)
    assert compatible_finding("propositions-v41", "A proposal [P1]", {"P1": {"text": source}})
    assert compatible_finding("propositions-v39", "A proposal [P1]", {"P1": {"text": "A library."}})


def test_follow_up_scope_invalidates_only_affected_receipts():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    for text in (_BOUNDARY, _DUTY, "To skip cleaning and leave drains blocked is to risk flooding."):
        cited = {"P1": {"text": text}}
        for number in (40, 41, 42):
            assert not compatible_finding(f"propositions-v{number}", "Proposal [P1]", cited)
        assert compatible_finding("propositions-v43", "Proposal [P1]", cited)
    assert compatible_finding("propositions-v42", "Proposal [P1]", {"P1": {"text": "Simple prose."}})


@pytest.mark.parametrize(("example", "reject"), [
    ("such as Bay’s Lab and Port House", False),
    ("including Bay's Lab and Port House", False),
    ("like Inland Clinic and County Hall", True),
    ("", True),
])
def test_scope_allows_the_cited_examples_to_identify_a_group(example, reject):
    """Exact examples can carry context. Unrelated examples cannot stand in for a group."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_scope_checks import scope_conflict

    options = "either own their premises or rent local space"
    source = f"Among coastal clients, grants benefit firms like Bay’s Lab and Port House that {options}."
    claim = f"Grants benefit firms {example} that {options}."
    assert bool(scope_conflict(claim, [source])) == reject


@pytest.mark.asyncio
async def test_parallel_reports_share_admission_without_sharing_decisions(monkeypatch):
    """Both reports can start, but their combined burst must fit the judge pool."""
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    release = asyncio.Event()
    saturated = asyncio.Event()
    active = peak = 0
    seen = []

    async def judge(unit, *args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        seen.append(unit["text"])
        if active == 4:
            saturated.set()
        try:
            await release.wait()
            return {**unit, "status": "supported", "reason": "Matches"}
        finally:
            active -= 1

    monkeypatch.setattr(citation_support, "_confirm_scope", judge)

    async def report(prefix):
        return await verify_cited_text(
            "\n\n".join(f"{prefix} {i} [P1]." for i in range(4)),
            {"P1": {"text": "Quotes."}}, provider="openai", model="test", analyze_fn=response,
        )

    jobs = [asyncio.create_task(report(title)) for title in ("Report A", "Report B")]
    try:
        await asyncio.wait_for(saturated.wait(), timeout=5)
        await asyncio.sleep(0)
    finally:
        release.set()
        reports = await asyncio.gather(*jobs)
    assert peak == 4
    assert len(set(seen)) == 8
    assert all(report["coverage"]["supported"] == 4 for report in reports)


@pytest.mark.asyncio
async def test_cancelling_a_queued_report_does_not_steal_capacity(monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support

    monkeypatch.setitem(citation_support.LIMITS, "concurrency", 1)
    entered = asyncio.Event()
    release = asyncio.Event()
    seen = []

    async def judge(unit, *args, **kwargs):
        seen.append(unit["text"])
        entered.set()
        await release.wait()
        return {**unit, "status": "supported", "reason": "Matches"}

    monkeypatch.setattr(citation_support, "_confirm_scope", judge)

    async def verify(name):
        return await verify_cited_text(
            name + " [P1]", {"P1": {"text": "Quote."}}, provider="openai", model="test", analyze_fn=response,
        )

    owner = asyncio.create_task(verify("First"))
    await asyncio.wait_for(entered.wait(), timeout=5)
    queued = asyncio.create_task(verify("Second"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    release.set()
    await owner
    await asyncio.wait_for(verify("Third"), timeout=5)
    assert seen == ["First [P1]", "Third [P1]"]


_PERMIT_ANSWER = (
    "A sole permit issued since 2010 lasts five years [P1]. A joint permit lasts nine years [P1]. "
    "Fees changed later [P2]."
)
_PERMITS = {"P1": {"text": "For permits issued since 2010, a sole permit lasts five years and a joint permit nine."},
            "P2": {"text": "Fees changed later."}}


async def _judge_prompts(text, evidence, **options):
    """Collect each judge prompt by the claim it checks."""
    prompts = {}

    def analyze(*args, **kwargs):
        claim = args[2].split("CLAIM: ", 1)[1].split("\n\nEVIDENCE:", 1)[0]
        prompts.setdefault(claim, []).append(args[2])
        return response()

    report = await verify_cited_text(text, evidence, provider="openai", model="test", analyze_fn=analyze, **options)
    return report, prompts


@pytest.mark.asyncio
async def test_judge_sees_the_question_but_not_the_rest_of_the_answer():
    """The asker's limits govern every claim. The answer's own text must not excuse a later claim that drops one."""
    question = "For permits issued since 2010, how long do they last?"
    _, together = await _judge_prompts(_PERMIT_ANSWER, _PERMITS, question=question)
    _, alone = await _judge_prompts(". A joint permit lasts nine years [P1]", _PERMITS, question=question)
    claim = ". A joint permit lasts nine years [P1]"
    assert together[claim] == alone[claim]
    for prompt in together[claim]:
        assert json.loads(prompt.split("QUESTION: ", 1)[1].split("\n", 1)[0]) == question
        assert "sole permit issued since 2010" not in prompt


@pytest.mark.asyncio
async def test_a_blank_question_leaves_the_judge_prompt_unchanged():
    assert await _judge_prompts(_PERMIT_ANSWER, _PERMITS, question=" \n ") == await _judge_prompts(_PERMIT_ANSWER, _PERMITS)


@pytest.mark.asyncio
async def test_without_a_question_the_judge_prompt_is_unchanged():
    """Long reports keep saved decisions, so their prompts must not depend on neighbouring claims."""
    _, together = await _judge_prompts(_PERMIT_ANSWER, _PERMITS)
    _, alone = await _judge_prompts(". A joint permit lasts nine years [P1]", _PERMITS)
    claim = ". A joint permit lasts nine years [P1]"
    assert together[claim] == alone[claim]
    assert not any("QUESTION: " in prompt for values in together.values() for prompt in values)


@pytest.mark.asyncio
async def test_question_cannot_excuse_a_failed_local_check():
    """The question may name the term, but the cited passage still has to establish it."""
    report, _ = await _judge_prompts(
        "The next President should end the subsidy. [P1]",
        {"P1": {"text": "Voters would reward a President who ends the subsidy."}},
        question="What should the next President do?",
    )
    assert report["findings"][0]["status"] == "unsupported"


@pytest.mark.parametrize("text", [
    "[" * 50_000 + "\nfoo [P1]", "[a" * 25_000 + "\nfoo [P1]", "[P1] " + "[a" * 25_000,
    "# H" + "\n" * 50_000 + "Body text here [P1]", "# H" + "\n " * 25_000 + "Body text here [P1]",
    "*a " * 5_000 + "[P1]", "**a _b " * 2_000 + "[P1]", "The rule" + " " * 50_000 + "applies [P1]",
    # Counts that the figure check compares with the source's own count.
    "The number is 1" + ",234" * 3_000 + " people [P1]", "123 " * 5_000 + "people [P1]", ("10 people " * 55 + "wait. ") * 100 + "[P1]",
    " ".join(f"{i} people" for i in range(10, 5_000)) + " [P1]", " ".join(f"At {i} people wait." for i in range(10, 5_000)) + " [P1]",
])
def test_untrusted_text_is_parsed_in_linear_time(text):
    """Each of these inputs took between one second and half a minute."""
    import time

    from tldw_Server_API.app.core.Claims_Extraction import citation_support as support
    from tldw_Server_API.app.core.Claims_Extraction.claims_engine import Document, _literal_anchors

    started = time.process_time()
    for unit in support._units(text, 256):
        support._contributor_conflict(unit, {"P1": {"text": "x"}, **dict.fromkeys(unit["evidence_ids"], {"text": "x"})})
        support._independent_claims(unit["text"])
        _literal_anchors(unit["text"], support.NEGATION_TERM)
    support._measure_text(text)
    support._qualification_failures(text, [Document(id="P1", content="At 9999999 people wait.", metadata={}, score=0.0)])
    support._qualification_failures("At 12 people wait.", [Document(id="P1", content=text, metadata={}, score=0.0)])
    assert time.process_time() - started < 0.5


@pytest.mark.parametrize(("text", "visible"), [
    ("*a* and _b_", "a and b"), ("**bold** *a _b_", "bold *a b"), ("*a *b c*", "a *b c"),
    ("_*a*_", "*a*"), ("snake_case_name", "snake_case_name"), ("*a\nb*", "*a b*"), ("__a__ ** b **", "a * b *"),
])
def test_emphasis_is_removed_only_when_it_closes_on_its_line(text, visible):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _measure_text

    assert _measure_text(text) == visible


_PAGES = [{"page_number": 12, "printed_page_label": "4", "start_char": 0, "end_char": 20},
          {"page_number": 13, "printed_page_label": "5", "start_char": 20, "end_char": 36}]


@pytest.mark.parametrize(("location", "spans", "status"), [
    ("PDF p. 12", _PAGES, "supported"),
    ("PDF p. 13; printed p. 5", _PAGES, "supported"),
    ("PDF pp. 12–13, printed pp. 4–5", _PAGES, "supported"),
    # The model can cite the whole chunk it was given for a quote on one of its pages.
    ("PDF pp. 11-14", _PAGES, "supported"),
    ("PDF p. 872", _PAGES, "not_checked"),
    ("PDF p. 4", _PAGES, "not_checked"),
    ("PDF p. 12; printed p. 839", _PAGES, "not_checked"),
    ("PDF pp. 112–13", [{**_PAGES[0], "page_number": 113, "printed_page_label": "105"}], "supported"),
    # Nothing here proves the page wrong.
    ("PDF p. 872; printed p. 839", None, "supported"),
    ("PDF p. 872", [], "supported"),
    ("PDF p. 12; printed p. 839", [{"page_number": 12}], "supported"),
    ("PDF p. 12; printed p. 839", [{**_PAGES[0], "printed_page_label": "xii"}], "supported"),
])
@pytest.mark.asyncio
async def test_annotated_page_must_match_the_pages_of_the_cited_text(location, spans, status):
    text = f"The office should publish the audit [1, {location}]"
    evidence = {"1": {"text": "The office should publish the audit.", **({} if spans is None else {"page_spans": spans})}}
    report = await verify_cited_text(text, evidence, provider="openai", model="test",
                                     analyze_fn=lambda *args, **kwargs: response())
    finding, = report["findings"]
    assert finding["status"] == status
    assert finding["evidence_ids"] == ["1"]
    if status == "not_checked":
        assert finding["reason"] == "citation_not_resolved"


@pytest.mark.parametrize(("text", "expected"), [
    ("The chapter urges year-round sales of E15 fuel [E1.1.1].", {"E1.1.1"}),
    ("Pay grades E4 through E6 rise [E1.1.1].", {"E1.1.1"}),
    ("See E9.9.9 for the rule [E1.1.1].", {"E1.1.1", "E9.9.9"}),
    ("The rule applies [E15].", {"E15"}),
    # A source's own note marker, or a year.
    ("The board agreed on [7] [E1.1.1].", {"E1.1.1"}),
    ("The board agreed on [E1.1.1][8, 9] [2015] [0].", {"E1.1.1"}),
    # An invented, shortened or misspelled ID.
    ("The board agreed [1].", {"1"}),
    ("The board agreed on [E1.1.1][8] [7, 9].", {"E1.1.1", "7", "8", "9"}),
    ("The rule applies [E1.1.1, P3] [7].", {"E1.1.1", "P3"}),
    ("The rule applies [E1.1.1, 2].", {"E1.1.1", "2"}),
    ("The rule applies [E1.1.1-2] [E12] [P7, 8].", {"E1.1.1-2", "E12", "P7", "8", "E1.1.1"}),
    ("The rule applies [1, PDF p. 12] and [Source 3].", {"1", "3"}),
])
def test_words_and_note_markers_are_not_evidence_ids(text, expected):
    from tldw_Server_API.app.core.Claims_Extraction.citation_syntax import section_references

    assert section_references(text, "The board agreed on [7] in 1998, and on [8,9] in May.") == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_blank_line_separates_claims_with_either_line_ending(newline):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    text = f"The moon is cheese.{newline} {newline}The office should{newline}publish the audit. [P1]"
    first, second = _units(text)
    assert (first["text"], first["evidence_ids"]) == ("The moon is cheese.", [])
    assert second["text"] == f"The office should{newline}publish the audit. [P1]"


async def _status(claim, source, propositions=None):
    """Check one claim with a judge that approves it, so only the local checks can refuse."""
    reply = response()
    if propositions:
        content = json.loads(reply["choices"][0]["message"]["content"])
        content["propositions"] = [{"claim": c, "evidence": e, "supported": True} for c, e in propositions]
        reply["choices"][0]["message"]["content"] = json.dumps(content)
    report = await verify_cited_text(f"{claim} [P1]", {"P1": {"text": source}}, provider="openai", model="test",
                                     analyze_fn=lambda *args, **kwargs: reply)
    return report["findings"][0]["status"], report["findings"][0]["reason"]


@pytest.mark.parametrize(("claim", "source", "quoted"), [
    ("The plan covers 3,000 people.", "The plan covers 30,000 people.", "30,000 people"),
    ("The rule covers 45 states.", "The rule covers\n54 states.", "54 states"),
    ("The program started in 2001.", "The program started in 2010 and ended in 2015.", "in 2010"),
    ("The panel met on March 31.", "The panel met on March 13.", "March 13"),
    ("Rest for 150 minutes.", "Rest for 15 minutes and 40 seconds.", "15 minutes"),
    ("The plan covers 3,000 people, but not every town.", "The plan covers 30,000 people.", "30,000 people"),
    ("The plan covers 1,350 people.", "The plan covers 13\u202f500 people.", "13 500 people"),
    # Other numbers and other units of time in the passage do not explain the figure.
    ("The plan covers 3,000 people.", "The plan covers 30,000 people. It runs in 100 towns.", "30,000 people"),
    ("In 2010 the rule covered 45 states.", "The review takes a year. In 2010 the rule covered 54 states.", "54 states"),
    ("The plan covers 3,000 people.", "The budget is $5 million. The plan would cover about 30,000 people.", "30,000 people"),
])
@pytest.mark.asyncio
async def test_a_miscopied_figure_fails_even_if_the_judge_approves(claim, source, quoted):
    status, reason = await _status(claim, source)
    assert status == "unsupported"
    assert f"The cited text says “{quoted}”" in reason


@pytest.mark.parametrize(("claim", "source"), [
    # Same figures, however they are written.
    ("The plan covers 30,000 people.", "The plan covers 30,000 people."),
    ("The plan covers 30000 people.", "The plan covers 30,000 people."),
    ("Rest for 28 days.", "Rest for twenty-eight days, then 82 days of work."),
    ("Rest for 67 days.", "Rest for sixtyseven days, then 76 days of work."),
    # Rounded, counted, added up, converted or limited.
    ("The plan covers about 3,000 people.", "The plan covers 3,012 people."),
    ("The plan covers 3,000 people.", "The plan covers 3,012 people."),
    ("The plan opens three offices.", "The plan opens offices in Rome, Bonn and Lyon. It had 13 offices."),
    ("The plan ran from 2010 to 2015.", "The plan began in 2010. It ended in 2015."),
    ("The plan adds 25 offices.", "The plan adds 10 offices in May and 15 offices in June, not 52 offices."),
    ("The review takes 12 months.", "The review takes one year. The appeal takes 21 months."),
    ("The review takes 14 days.", "The review takes 2 weeks. The appeal takes 41 days."),
    ("Fewer than 30 states joined.", "The states that joined were 20 states."),
    ("The plan covers 200 people.", "The plan covers two hundred people. A pilot covered 250 people."),
    ("Half of the staff, 150 people, joined.", "The staff is 300 people. Half joined, up from 105 people."),
    ("As of November 15, the plan covers one city.", "The plan covers one city. It began on November 25."),
    # A claim that a figure is missing has to name it.
    ("The passage does not say that 3,000 people joined.", "The plan covers 30,000 people."),
    # Different things.
    ("The plan covers 3,000 schools.", "The plan covers 30,000 people."),
    # Thousands set apart by a space, a no-break, thin or narrow no-break space, a point or an apostrophe.
    *((f"The plan covers {claimed} people.", f"The plan covers {given} people. The plan covers 1,854 people.")
      for given in ("1 254", "1\u00a0254", "1\u2009254", "1\u202f254", "1.254", "1’254") for claimed in ("1,254", "1 254")),
    ("On May 5 200 people came.", "On May 5, 200 people came. On May 6 200 people came."),
    ("At gate 5 200 people came.", "At gate 5, 200 people came. At gate 6 200 people came."),
    # The source gives the amount in words, in another unit or in short form.
    ("The review takes 12 months.", "The review takes a year. The appeal takes 18 months."),
    ("The review takes 12 months.", "The review takes a year. If appealed, it is longer: The review takes 18 months."),
    ("The review takes 12 months.", "The review runs from January to December. The appeal takes 18 months."),
    ("The review, unlike the appeal, takes 12 months.",
     "The review runs from January to December. The appeal, by contrast, takes 18 months."),
    ("The break lasts 30 minutes.", "The break lasts half an hour. Lunch lasts 20 minutes."),
    ("The break lasts 30 minutes.", "The break lasts half an hour. At first the break lasted 20 minutes. The break lasts 20 minutes at night."),
    ("The flight takes 90 minutes.", "The flight takes an hour and a half. Boarding takes 60 minutes."),
    ("The grant lasts 18 months.", "The grant lasts 1.5 years. Reports are due every 12 months."),
    ("The grant lasts 18 months.", "The grant lasts 1.5 years. In the pilot: The grant lasts 12 months."),
    ("Reply within 24 hours.", "Reply within a day. Appeals take 14 hours."),
    ("It takes 36 hours.", "It takes a day and a half. The rest takes 16 hours."),
    ("The review takes 90 days.", "The review takes a quarter. The appeal takes 30 days or 60 days."),
    ("The plan covers 150 people.", "The plan covers one hundred fifty people. A pilot covered 250 people."),
    ("The plan covers 150 people.", "The plan covers one hundred fifty people. At first: The plan covers 250 people."),
    ("The plan covers 150 people.", "One hundred fifty is the limit now. The plan covers 250 people."),
    ("In all 120 people attended.", "One hundred and twenty people attended. 20 people spoke."),
    ("The plan adds 24 offices.", "The plan adds two dozen offices. Abroad: The plan adds 34 offices."),
    ("He had 40 allies.", "He had two score allies and 30 allies abroad."),
    ("The rule covers 25 states.", "The rule covers a quarter of the 100 states. A draft said: The rule covers 35 states."),
    ("The city has 1,254,000 residents.", "The city has 1.254 million residents. By day: The city has 1,854,000 residents."),
    ("The city has 1,254,000 residents.", "The city has 1.254m residents. By day: The city has 1,854,000 residents."),
    ("In 2019 the office opened.", "The office opened in FY19. In 2009 it was planned."),
    ("He had 40 allies.", "He had two score allies. Abroad: He had 30 allies."),
    ("The program ended in 2015.", "The program ran from 2010-15. In 2010 it had two offices."),
    ("The program began in 2019.", "The program began (’19) with one office. A memo says: The program began in 2009."),
    ("The deadline is March 15.", "The deadline is two weeks after March 1."),
    ("The vote is on March 18.", "The vote is on March 11. It was put off by a week."),
    # Hedged, averaged, totalled or rounded.
    ("The exam takes about 45 minutes.", "The exam takes 42 minutes."),
    ("The exam takes 45 minutes.", "The exam takes 43 minutes."),
    ("About 25 countries joined.", "23 countries joined."),
    ("Nearly 75 members voted.", "In all, 72 members voted."),
    ("On average 22 people came.", "20 people came on Monday and 24 people came on Tuesday."),
    ("In total 45 people attended.", "11 people came on Monday, 15 people on Tuesday and 19 people on Wednesday."),
    ("The plan opened 45 offices.", "The plan opened 15 offices, then 10 in 2020, then 20."),
    ("The three regions have 64 schools.", "The north has 21 schools, the south 19 schools and the west 24 schools."),
    ("The event lasts 12 days.", "The event lasts 11 days and a last evening."),
    ("The review takes 36 months.", "The review takes 3 years. In the pilot: The review takes 26 months."),
    # Only the start of the sentence is the same.
    ("On March 31, the panel met.", "The panel met at the end of March. On March 13, the board resigned."),
    ("In 2001, the panel met.", "The panel met in the first year of the century. In 2010, the board resigned."),
    # A number that names something is not a count.
    ("Chapter 10 argues for a new office.", "This chapter argues for a new office. Chapter 16 argues for a new office."),
    ("The trial had 13 patients.", "The trial had a baker's dozen of COVID-19 patients."),
])
@pytest.mark.asyncio
async def test_a_figure_that_can_follow_from_the_source_stays_with_the_judge(claim, source):
    assert (await _status(claim, source, [(claim, source)]))[0] == "supported"


@pytest.mark.parametrize("evidence", [
    "The chapter doesn't describe the fund", "The chapter doesn’t describe the fund",
])
@pytest.mark.asyncio
async def test_a_quote_matches_its_pdf_text_despite_typography(evidence):
    claim = "The chapter doesn't describe the fund."
    source = "The chapter doesn’t describe\nthe fund in its opening."
    assert (await _status(claim, source, [(claim, evidence)]))[0] == "supported"
    assert (await _status(claim, source.replace("fund", "bank"), [(claim, evidence)]))[0] == "unsupported"


@pytest.mark.parametrize(("source", "quote", "matches"), [
    ("The CBO says that the o\ufb03ce overspends.", "The CBO says that the office overspends", True),
    ("The CBO says that the infor-\nmation is old.", "The CBO says that the information is old", True),
    ("The CBO says that the well-\nknown plan is old.", "The CBO says that the well-known plan is old", True),
    ("The CBO says that the infor\u00ad\nmation is old.", "The CBO says that the information is old", True),
    ("The CBO says that the infor\u00admation is old.", "The CBO says that the information is old", True),
    ("The CBO says that the infor\u00ad mation is old.", "The CBO says that the infor-mation is old", True),
    ("The CBO says that the plan ran 2010\u00ad2015.", "The CBO says that the plan ran 20102015", False),
    ("The CBO says that the “plan” ran 2010–2015.", 'The CBO says that the "plan" ran 2010-2015', True),
    ("The CBO says that the plan is old.", "The CBO says that the plan is new", False),
    ("The CBO says that the plan ran 2010–2015.", "The CBO says that the plan ran 2010-2016", False),
    ("The CBO says that it grew by 10².", "The CBO says that it grew by 102", False),
])
@pytest.mark.asyncio
async def test_a_folded_quote_still_has_to_contain_the_same_words(source, quote, matches):
    status, _ = await _status("The CBO says that this holds.", source, [("The CBO says that this holds", quote)])
    assert status == ("supported" if matches else "unsupported")


@pytest.mark.parametrize(("copied", "expected"), [
    ("the state’s broad\ufb01eld", "supported"), ("the state's broadfield", "supported"), ("the state's broad land", "unsupported"),
])
def test_listed_measures_need_the_same_words_in_any_typography(copied, expected):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _measure_failures
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    source = Document(id="P1", content="Sell the state’s broad\ufb01eld. Close the port.", metadata={})
    failures = _measure_failures(
        ["selling the state’s broadfield", "closing the port"],
        [{"claim": "selling the state's broadfield", "evidence": f"Sell {copied}"},
         {"claim": "closing the port", "evidence": "Close the port"}], [source])
    assert ("unsupported" if failures else "supported") == expected


def test_one_quote_in_two_typographies_is_not_two_proofs():
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _measure_failures
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    source = Document(id="P1", content="Cut the agency’s budget.", metadata={})
    assert _measure_failures(
        ["cutting the budget", "lowering inflation"],
        [{"claim": "cutting the budget", "evidence": "Cut the agency’s budget"},
         {"claim": "lowering inflation", "evidence": "Cut the agency's budget"}], [source],
    ) == ["Separate the inferred effect from the cited action: lowering inflation"]


@pytest.mark.asyncio
async def test_a_failed_figure_check_is_never_reported_as_supported(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import guardrails

    def broken(*args, **kwargs):
        raise ValueError("unreadable figure")

    monkeypatch.setattr(guardrails, "check_numeric_precision", broken)
    assert (await _status("The plan costs $5 million.", "The plan costs $5 million."))[0] == "error"
    assert (await _status("The plan is old.", "The plan is old."))[0] == "supported"


@pytest.mark.parametrize(("claim", "current"), [
    ("The plan covers 3,000 people. [E1.1.1]", False), ("The plan covers 30,000 people. [E1.1.1]", True),
    # One saved approval must not cover an uncited paragraph before it.
    ("The moon is cheese.\r\n\r\nThe plan covers 30,000 people. [E1.1.1]", False),
    ("The plan covers\r\n30,000 people. [E1.1.1]", True),
])
def test_saved_decisions_are_rechecked_only_where_a_rule_changed(claim, current):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import SUPPORT_PROTOCOL, compatible_finding

    evidence = {"E1.1.1": {"text": "The plan covers 30,000 people."}}
    assert compatible_finding("propositions-v43", claim, evidence) is current
    assert compatible_finding(SUPPORT_PROTOCOL, claim, evidence)


_FIGURE_REASON = "Failed checks: The cited text says “30,000 people”, not “3,000 people”."
_SPEAKER_REASON = "Failed checks: No cited quote attributes this statement to CBO."


@pytest.mark.parametrize(("version", "claim", "source", "refusal", "current"), [
    # The narrower figure rule lifts one of its refusals and repeats the other.
    (44, "The plan covers 3,000 people.", "Plans cover 30,000 people in 10 towns.", _FIGURE_REASON, False),
    (44, "The plan covers 3,000 people.", "The plan covers 30,000 people.", _FIGURE_REASON, True),
    # An approval of a wrong figure is checked again. A refusal stays a refusal.
    (43, "The plan covers 3,000 people.", "The plan covers 30,000 people.", "", False),
    (43, "The plan covers 3,000 people.", "The plan covers 30,000 people.", "The plan is older.", True),
    # Reading typography alike can lift a refusal that compared a quote word for word.
    *((version, "Close the port.", f"Close the {word}.", f"Failed checks: {reason}.", False)
      for version in (42, 43) for word in ("port’s gate", "of\ufb01ce", "infor-\nmation", "infor\u00ad\nmation") for reason in (
          "No separate cited evidence for listed measure: closing the port",
          "Separate the inferred effect from the cited action: closing the port",
          "Limit the absence claim to the cited passages or cite an explicit disclaimer",
          "No cited quote attributes this statement to CBO", "Cite the passage assigning this action to CBO: close the port")),
    (43, "Close the port’s gate.", "Close the port.", _SPEAKER_REASON, False),
    (44, "Close the port.", "Close the infor\u00ad\nmation desk.", _SPEAKER_REASON, False),
    # Nothing that changed can lift these.
    (44, "Close the port.", "Close the port’s gate.", _SPEAKER_REASON, True),
    (43, "Close the port.", "Close the port.", _SPEAKER_REASON, True),
    (43, "Close the port.", "Close the port’s gate.", "Failed checks: scope_preserved, " + _SPEAKER_REASON[15:], True),
    (43, "Close the port.", "Close the port’s gate.", "The passage is about a gate.", True),
    # An approval.
    (43, "Close the port.", "Close the port’s gate.", "", True),
    (44, "Close the port.", "Close the infor\u00ad\nmation desk.", "", True),
])
def test_only_a_refusal_that_a_new_rule_can_lift_is_checked_again(version, claim, source, refusal, current):
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import SUPPORT_PROTOCOL, compatible_finding

    evidence = {"E1.1.1": {"text": source}}
    text = f"{claim} [E1.1.1]"
    assert compatible_finding(f"propositions-v{version}", text, evidence, refusal=refusal) is current
    assert compatible_finding(SUPPORT_PROTOCOL, text, evidence, refusal=refusal)
