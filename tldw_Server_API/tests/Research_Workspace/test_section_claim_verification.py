"""Strict Claims findings must survive the existing section Job lifecycle."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Research_Workspace import section_summaries as mod
from tldw_Server_API.tests.Research_Workspace.test_section_summary_jobs import args, request

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("source", "retried"), [("Exact source.", True), ("Exact source [1].", False)])
@pytest.mark.asyncio
async def test_a_small_bracketed_number_is_retried_unless_the_source_has_it(monkeypatch, source, retried):
    async def snapshot(*args, **kwargs):
        return {"content": source, "navigation_version": "v1", "nodes": [], "page_map": []}

    async def chat(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        content = "Source claim [E1.1.1]."
        if "SOURCE:" in prompt:
            content = json.dumps({"summary": "S", "evidence": [{"claim": "Source claim", "source_span_ids": ["P1"]}]})
        elif "Summarize all portions" in prompt and "Citation retry" not in prompt:
            content = "Source claim [E1.1.1]. It covers everyone [1]."
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    monkeypatch.setattr(mod, "load_navigation_sections", snapshot)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    options = args(request().settings.model_copy(update={"sections": []}))
    await mod.process_section_summary(**options)
    analysis = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert analysis["sections"][0]["status"] == "completed"
    assert ("[1]" in analysis["sections"][0]["content"]) is not retried
    assert [f["unknown_ids"] for f in analysis.get("generation_failures", [])] == ([["1"]] if retried else [])


def test_note_link_context_preserves_policy_evidence_and_invalidates_older_checks():
    from tldw_Server_API.app.core.Research_Workspace.section_attribution import build_section_attribution_contexts
    from tldw_Server_API.app.core.Research_Workspace.section_verification import evidence_digest, section_evidence_map
    from tldw_Server_API.tests.Research_Workspace.test_section_attribution import footnote_fixture

    section, snapshot = footnote_fixture()
    source = snapshot["content"]
    start = source.index("Transfer details.")
    end = start + len("Transfer details.")
    section["batches"] = [{"evidence": [{"id": "E1.1.1", "quote": source[start:end], "start_char": start, "end_char": end}]}]
    section["attribution_contexts"] = build_section_attribution_contexts(section, snapshot)
    linked = section_evidence_map(section, snapshot)
    assert list(linked) == ["E1.1.1"] and linked["E1.1.1"]["text"] == "Transfer details."
    projected = json.loads(linked["E1.1.1"]["attribution_context"].rsplit("\n", 1)[-1])
    assert next(item for item in projected if item["type"] == "reference")["footnotes"][0]["body_marker"]["quote"] == "[53]"
    assert "Robert Bowes" in linked["E1.1.1"]["attribution_context"]
    section["attribution_contexts"][-1].pop("footnotes")
    previous = section_evidence_map(section, snapshot)
    assert previous["E1.1.1"]["text"] == linked["E1.1.1"]["text"]
    assert evidence_digest(previous) != evidence_digest(linked)


@pytest.mark.asyncio
async def test_note_links_reach_extraction_chapter_and_every_verification_stage(monkeypatch):
    from tldw_Server_API.tests.Research_Workspace.test_section_attribution import footnote_fixture

    _, snapshot = footnote_fixture()
    snapshot["navigation_version"] = "v1"
    snapshot["nodes"][0]["id"] = "dsi:1"
    snapshot["nodes"][1]["parent_id"] = "dsi:1"
    prompts, verified_evidence = [], []

    async def load(*args, **kwargs):
        return snapshot

    async def chat(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        prompts.append(prompt)
        content = json.dumps({"summary": "The note is linked to a contribution.", "evidence": [{
            "claim": "Transfer details.", "source_span_ids": ["P1"], "author": "Robert Bowes",
        }]}) if "SOURCE:" in prompt else "The note is linked to the Bowes contribution [E1.1.1]."
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    async def verify(text, evidence_by_id, **kwargs):
        verified_evidence.append(copy.deepcopy(evidence_by_id))
        return report(text, status="supported", evidence=evidence_by_id)

    monkeypatch.setattr(mod, "load_navigation_sections", load)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(mod, "verify_section_text", verify)
    options = args(request().settings.model_copy(update={"provider": "openai", "model": "test-model"}))
    await mod.process_section_summary(**options)
    row = options["workspace_db"].row
    assert row["status"] == "complete"
    for prompt in (prompts[0], next(value for value in prompts if value.startswith("Summarize all portions"))):
        context = prompt.split("SOURCE:\n", 1)[0]
        assert '"label_quote":"53. "' in context and '"quote":"[53]"' in context
    assert len(verified_evidence) == 3
    for evidence in verified_evidence:
        assert list(evidence) == ["E1.1.1"]
        assert evidence["E1.1.1"]["text"] == snapshot["content"]
        assert '"label_quote":"53. "' in evidence["E1.1.1"]["attribution_context"]
    section = row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]["sections"][0]
    assert section["batches"][0]["evidence"][0]["author"] == ""
    chapter_prompt = next(value for value in prompts if value.startswith("Summarize all portions"))
    projected = json.loads(next(line for line in chapter_prompt.splitlines() if line.startswith('[{"type":')))
    reference = next(item for item in projected if item["type"] == "reference")
    assert reference["evidence_ranges"] == {"E1.1.1": [0, len(snapshot["content"])]}
    overview_prompt = next(value for value in prompts if value.startswith("Synthesize the completed"))
    assert "The note is linked to the Bowes contribution [E1.1.1]." in overview_prompt
    assert "evidence_ranges" not in overview_prompt
    prompts.clear()
    await mod.process_section_summary(**options)
    assert prompts == []


@pytest.fixture
def generation(monkeypatch):
    text = "The chapter proposes buying at least 64 Next Generation Interceptors."
    snapshot = {
        "content": text, "navigation_version": "v1", "page_map": [],
        "nodes": [{"id": "dsi:1", "title": "Defense", "level": 1,
                   "target_type": "char_range", "target_start": 0, "target_end": len(text)}],
    }

    async def load(*args, **kwargs):
        return snapshot

    async def chat(**kwargs):
        content = (
            json.dumps({"summary": "A purchase is proposed.", "evidence": [{
                "claim": "Buy at least 64 Next Generation Interceptors.", "source_span_ids": ["P1"],
            }]})
            if "SOURCE:" in kwargs["messages_payload"][0]["content"]
            else "Maintain 64 interceptors [E1.1.1]."
        )
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    monkeypatch.setattr(mod, "load_navigation_sections", load)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    return args(request().settings.model_copy(update={"provider": "openai", "model": "test-model"})), text


def report(text, *, status="unsupported", reason="Buying at least 64 is not maintaining 64.", evidence=None):
    evaluated = status in {"supported", "unsupported", "contradicted"}
    evidence = evidence or {"E1.1.1": {"text": "The chapter proposes buying at least 64 Next Generation Interceptors."}}
    return {
        "version": 1, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "verdict": "needs_revision" if status in {"unsupported", "contradicted", "uncited"} else "supported" if evaluated else "unverified",
        "provider": "openai", "model": "test-model",
        "coverage": {"total": 1, "evaluated": int(evaluated), "supported": int(status == "supported"),
                     "uncovered": int(not evaluated), "complete": evaluated},
        "findings": [{"id": "C1", "text": text, "start": 0, "end": len(text),
                      "evidence_ids": list(evidence) if evaluated else [], "status": status, "reason": reason}],
        "evidence": {key: {"text_sha256": hashlib.sha256(value["text"].encode()).hexdigest()} for key, value in evidence.items()},
        "limits": {}, "context": {"support_protocol": "propositions-v21"},
    }


@pytest.mark.asyncio
async def test_job_checks_extracted_claims_chapter_and_overview_and_exports_findings(generation, monkeypatch):
    options, source = generation
    calls = []

    async def verify(text, evidence_by_id, **kwargs):
        calls.append((text, copy.deepcopy(evidence_by_id)))
        return report(text)

    monkeypatch.setattr(mod, "verify_section_text", verify, raising=False)
    await mod.process_section_summary(**options)
    row = options["workspace_db"].row
    analysis = row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    section = analysis["sections"][0]
    assert section.get("claim_verification", {}).get("verdict") == "needs_revision"
    assert section["batches"][0]["claim_verification"]["coverage"]["complete"] is True
    assert analysis["synthesis_verification"]["verdict"] == "needs_revision"
    assert row["status"] == "complete"  # Generation completion is not semantic acceptance.
    assert len(calls) == 3
    assert all(call[1]["E1.1.1"]["text"] == source for call in calls)
    assert all(call[1]["E1.1.1"]["source_id"] == "source" for call in calls)
    assert "Buying at least 64 is not maintaining 64." in row["content"]
    assert "needs review" in row["content"].lower()


@pytest.mark.asyncio
async def test_verifier_failure_retains_generated_draft_as_unverified(generation, monkeypatch):
    options, _ = generation

    async def unavailable(*args, **kwargs):
        raise TimeoutError("provider details must not appear in findings")

    monkeypatch.setattr(mod, "verify_section_text", unavailable, raising=False)
    await mod.process_section_summary(**options)
    row = options["workspace_db"].row
    analysis = row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert analysis.get("synthesis_verification", {}).get("verdict") == "unverified"
    assert analysis["sections"][0]["status"] == "completed"
    assert "Maintain 64" in row["content"]
    assert "provider details" not in row["content"]


@pytest.mark.asyncio
async def test_retry_incomplete_checks_reuses_all_generated_text(generation, monkeypatch):
    options, _ = generation

    async def unavailable(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(mod, "verify_section_text", unavailable)
    await mod.process_section_summary(**options)

    async def no_generation(**kwargs):
        pytest.fail("Retrying checks must not generate another answer.")

    async def checked(text, evidence_by_id, **kwargs):
        return report(text)

    monkeypatch.setattr(mod, "perform_chat_api_call_async", no_generation)
    monkeypatch.setattr(mod, "verify_section_text", checked)
    await mod.process_section_summary(**options)
    analysis = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert analysis["synthesis_verification"]["verdict"] == "needs_revision"


@pytest.mark.asyncio
@pytest.mark.parametrize("spent", [True, False])
async def test_only_spent_quota_stops_new_calls_until_next_verification_job(generation, monkeypatch, spent):
    from tldw_Server_API.app.core.exceptions import ChatRateLimitError
    from tldw_Server_API.tests.Claims.test_citation_support import response

    options, _ = generation
    with monkeypatch.context() as initial:
        async def unavailable(*args, **kwargs):
            raise TimeoutError()

        initial.setattr(mod, "verify_section_text", unavailable)
        await mod.process_section_summary(**options)

    calls = []

    async def limited(**kwargs):
        assert kwargs.get("response_format")
        calls.append(kwargs)
        raise ChatRateLimitError("private billing detail", provider="openai", quota_exhausted=spent)

    monkeypatch.setattr(mod, "perform_chat_api_call_async", limited)
    await mod.process_section_summary(**options)
    assert len(calls) == (1 if spent else 3)
    data = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]
    assert "private billing detail" not in json.dumps(data)
    assert data["sectionAnalysis"]["synthesis_verification"]["findings"][0]["status"] == "error"

    async def restored(**kwargs):
        return response("refuted")

    monkeypatch.setattr(mod, "perform_chat_api_call_async", restored)
    await mod.process_section_summary(**options)
    data = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]
    assert data["sectionAnalysis"]["synthesis_verification"]["findings"][0]["status"] == "contradicted"


@pytest.mark.asyncio
async def test_a_reached_usage_limit_is_named_and_stops_new_calls(generation, monkeypatch):
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError

    options, _ = generation
    calls = []

    async def refused(**kwargs):
        calls.append(kwargs)
        raise LLMQuotaExceededError(
            category="llm_calls_per_day", current=5, limit=5, message="private limit detail", retry_after=60,
        )

    monkeypatch.setattr(mod, "perform_chat_api_call_async", refused)
    await mod.process_section_summary(**options)
    data = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]
    failed = [
        batch for section in data["sectionAnalysis"]["sections"] for batch in section["batches"]
        if batch["status"] == "failed"
    ]
    assert len(calls) == 1
    assert {batch["error_code"] for batch in failed} == {"usage_limit_reached"}
    assert "usage limit" in failed[0]["error"] and "credentials" not in failed[0]["error"]
    assert "private limit detail" not in json.dumps(data)


@pytest.mark.asyncio
async def test_resume_checks_old_completed_chapters_without_regenerating_them(generation, monkeypatch):
    options, _ = generation
    seen = []

    async def verify(text, evidence_by_id, **kwargs):
        seen.append(text)
        return report(text)

    monkeypatch.setattr(mod, "verify_section_text", verify, raising=False)
    await mod.process_section_summary(**options)
    saved = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    saved["sections"][0].pop("claim_verification", None)
    saved["sections"][0]["batches"][0].pop("claim_verification", None)
    seen.clear()
    original_chat = mod.perform_chat_api_call_async

    async def overview_only(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        assert "SOURCE:" not in prompt
        assert not prompt.startswith("Summarize all portions")
        return await original_chat(**kwargs)

    monkeypatch.setattr(mod, "perform_chat_api_call_async", overview_only)
    await mod.process_section_summary(**options)
    assert len(seen) == 2  # The identical overview retains its completed receipt.
    assert saved["sections"][0]["content"] == "Maintain 64 interceptors [E1.1.1]."


@pytest.mark.parametrize("context", [None, "", "A wrote the chapter."])
def test_attribution_binding_protocol_invalidates_only_context_bearing_legacy_receipts(context):
    from tldw_Server_API.app.core.Research_Workspace.section_verification import (
        evidence_digest,
        verification_is_current,
    )

    text = "A proposal [E1]."
    evidence = {"E1": {"text": "A proposal"}}
    if context is not None:
        evidence["E1"]["attribution_context"] = context
    legacy_digest = hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    receipt = {**report(text, evidence=evidence), "evidence_sha256": legacy_digest}
    assert verification_is_current(receipt, text, evidence, provider="openai", model="test-model") is not bool(context)
    receipt["evidence_sha256"] = evidence_digest(evidence)
    assert verification_is_current(receipt, text, evidence, provider="openai", model="test-model")


def test_changed_source_or_attribution_invalidates_completed_verification():
    from tldw_Server_API.app.core.Research_Workspace.section_verification import (
        evidence_digest,
        verification_is_current,
    )

    text = "A proposal [E1]."
    evidence = {"E1": {"text": "A proposal", "attribution_context": "A wrote the chapter."}}
    receipt = {**report(text, evidence=evidence), "evidence_sha256": evidence_digest(evidence)}
    assert verification_is_current(receipt, text, evidence, provider="openai", model="test-model")
    for context in ({}, {"support_protocol": "propositions-v1"}, {"support_protocol": "propositions-v16"},
                    {"support_protocol": "propositions-v18"}, {"support_protocol": "propositions-v19"}):
        legacy = {**receipt, "context": context}
        assert not verification_is_current(legacy, text, evidence, provider="openai", model="test-model")
    evidence["E1"]["attribution_context"] = "The chapter disclaims individual responsibility."
    assert not verification_is_current(receipt, text, evidence, provider="openai", model="test-model")


@pytest.mark.parametrize(("claim", "current"), [
    ("The city proposes libraries.", True),
    ("Prioritise public libraries.", False),
    ("The city prioritizes private partnerships.", False),
    ("The rule forbids it to decide.", False),
    ("The proposal bars the successor from deciding.", False),
    ("The city prohibits the agency from deciding.", False),
    ("The proposal bans it.", False),
])
def test_v20_receipts_recheck_both_v21_rule_families(claim: str, current: bool) -> None:
    from tldw_Server_API.app.core.Research_Workspace.section_verification import (
        evidence_digest,
        verification_is_current,
    )

    text = claim + " [E1]."
    evidence = {"E1": {"text": "The city proposes libraries."}}
    saved = {**report(text, evidence=evidence), "evidence_sha256": evidence_digest(evidence),
             "context": {"support_protocol": "propositions-v20"}}
    assert verification_is_current(saved, text, evidence, provider="openai", model="test-model") is current
    evidence["E1"]["text"] = "Changed."
    assert not verification_is_current(saved, text, evidence, provider="openai", model="test-model")


@pytest.mark.asyncio
@pytest.mark.parametrize("version,expected", [
    ("propositions-v20", {2, 3, 4, 5}),
    ("propositions-v21", {2, 3, 4, 5}),
    ("propositions-v22", {2, 4, 5}),
    ("propositions-v23", {2, 4}),
    ("propositions-v24", {2, 4}),
    ("propositions-v25", {2, 4}),
    ("propositions-v26", {4}),
    ("propositions-v27", {4}),
    ("propositions-v28", {4}),
    ("propositions-v29", {4}),
    ("propositions-v30", {4}),
    ("propositions-v31", {4}),
    ("propositions-v32", {4}),
    ("propositions-v33", {4}),
    ("propositions-v34", {4}),
    ("propositions-v35", {4}),
    ("propositions-v36", {4}),
    ("propositions-v37", {4}),
    ("propositions-v38", {4}),
    ("propositions-v39", {4}),
    ("propositions-v40", {4}),
    ("propositions-v41", {4}),
    ("propositions-v42", {4}),
    ("propositions-v43", {4}),
    ("propositions-v44", {4}),
    ("propositions-v45", {4}),
    ("propositions-v19", {0, 1, 2, 3, 4, 5}),
])
async def test_protocol_upgrade_rechecks_only_affected_or_pending_units(version, expected, monkeypatch):
    from tldw_Server_API.app.core.Claims_Extraction import citation_support as support
    from tldw_Server_API.app.core.Research_Workspace import section_verification as checks

    text = "\n\n".join(f"{claim} [P1]" for claim in (
        "Open the library.", "Reject funding.", "Prioritize grants.",
        "The author says the Director and Council should report annually.", "Extend hours.",
        "ABC and XYZ had backlogs of 20 and 30 cases respectively.",
    ))
    evidence = {"P1": {"text": "Library plans."}}
    calls = []

    async def verify(unit, *args, **kwargs):
        calls.append(unit["text"])
        status = "unsupported" if "Reject" in unit["text"] else "supported"
        return {**unit, "status": status, "reason": f"Decision {len(calls)}"}

    monkeypatch.setattr(support, "_verify_unit", verify)
    saved = await support.verify_cited_text(
        text, evidence, provider="openai", model="test", analyze_fn=verify, context={"support_protocol": version},
    )
    saved["evidence_sha256"] = checks.evidence_digest(evidence)
    rows = saved["findings"]
    assert len(rows) == 6
    identity = {"provider": "openai", "model": "test"}
    assert checks.verification_is_current(saved, text, evidence, **identity) is (
        version in {f"propositions-v{number}" for number in range(26, 46)}
    )
    rows[4].update(status="error", reason="judge_timeout")
    saved["coverage"].update(evaluated=5, supported=4, uncovered=1, complete=False)
    calls.clear()
    from types import SimpleNamespace

    async def resume():
        return await checks.verify_section_text(
            text, evidence, settings=SimpleNamespace(**identity), provider_credentials=None,
            chat_fn=None, previous_report=saved,
        )

    result = await resume()
    # A stale priority decision needs two independent votes. Current ones are retained.
    def expected_calls(indices):
        return sorted(rows[i]["text"] for i in indices for _ in range(2 if i == 2 else 1))

    assert sorted(calls) == expected_calls(expected)
    assert result["context"]["support_protocol"] == "propositions-v45"
    for i in set(range(6)) - expected:
        assert result["findings"][i] == rows[i]
    calls.clear()
    saved["evidence"]["P1"]["text_sha256"] = "0" * 64
    await resume()
    assert sorted(calls) == expected_calls(range(6))


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "rechecked"), [
    ("propositions-v43", {1, 2}), ("propositions-v44", {2}), ("propositions-v45", set()),
])
async def test_a_saved_refusal_is_checked_again_only_if_a_new_rule_can_lift_it(version, rechecked, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Claims_Extraction import citation_support as support
    from tldw_Server_API.app.core.Research_Workspace import section_verification as checks

    decisions = [
        ("The CBO says the port’s gate is open.", "supported", "Supported."),
        ("The CBO says that fees rise.", "unsupported", "Failed checks: No cited quote attributes this statement to CBO."),
        ("The plan covers 3,000 people.", "unsupported",
         "Failed checks: The cited text says “30,000 people”, not “3,000 people”."),
        ("The port’s gate is closed.", "unsupported", "The passage says that it is open."),
    ]
    text = "\n\n".join(f"{claim} [P1]" for claim, *_ in decisions)
    evidence = {"P1": {"text": "The CBO’s view is that fees rise. The port’s gate is open. Plans cover 30,000 people in 10 towns."}}
    calls = []

    async def verify(unit, *args, **kwargs):
        calls.append(unit["id"])
        status, reason = next((s, r) for claim, s, r in decisions if unit["text"].startswith(claim))
        return {**unit, "status": status, "reason": reason}

    monkeypatch.setattr(support, "_verify_unit", verify)
    saved = await support.verify_cited_text(
        text, evidence, provider="openai", model="test", analyze_fn=verify, context={"support_protocol": version},
    )
    saved["evidence_sha256"] = checks.evidence_digest(evidence)
    assert [row["status"] for row in saved["findings"]] == [status for _, status, _ in decisions]
    identity = {"provider": "openai", "model": "test"}
    assert checks.verification_is_current(saved, text, evidence, **identity) is (not rechecked)
    assert checks.can_resume_verification(saved, text, evidence, **identity) is (not rechecked)
    calls.clear()
    await checks.verify_section_text(text, evidence, settings=SimpleNamespace(**identity), provider_credentials=None,
                                     chat_fn=None, previous_report=saved)
    assert set(calls) == {saved["findings"][i]["id"] for i in rechecked}


def test_an_old_finding_without_a_status_or_reason_is_read_as_no_refusal():
    from tldw_Server_API.app.core.Research_Workspace.section_verification import _compatible_unit

    row = {"text": "Close the port’s gate. [P1]", "evidence_ids": ["P1"]}
    evidence = {"P1": {"text": "Close the port’s gate."}}
    for extra in ({}, {"status": "unsupported"}, {"status": "unsupported", "reason": None}):
        assert _compatible_unit("propositions-v43", {**row, **extra}, evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("echo", ["[P1–P2]", "[P1, P2]"])
async def test_resumed_passage_labels_are_repaired_in_rendered_evidence(echo: str) -> None:
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Research_Workspace.section_summaries import render_section_analysis
    from tldw_Server_API.app.core.Research_Workspace.section_verification import verify_section_batches

    items = [
        {"id": f"E1.1.{i}", "quote": letter, "start_char": i - 1, "end_char": i,
         "claim": f"Two points. {echo}", "source_span_id": f"P{i}"}
        for i, letter in enumerate("ab", 1)
    ]
    batch = {"status": "completed", "evidence": items}
    section = {"source_id": "s", "media_id": 1, "navigation_version": "v1", "title": "Intro",
               "status": "completed", "batches": [batch], "start_char": 0, "end_char": 2}
    verify = AsyncMock()
    await verify_section_batches(section, {"content": "ab"}, verify)
    assert batch["verification_text"] == "Two points. [E1.1.1] [E1.1.2]"
    rendered = render_section_analysis({"title": "Draft", "sections": [section]})
    assert echo not in rendered
    assert "[E1.1.2] Two points." in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("status,reason", [("supported", "supported"), ("unsupported", "not entailed"),
    ("contradicted", "contradicted"), ("uncited", "missing_citation"),
    *(('not_checked', reason) for reason in ("text_or_unit_limit", "cited_evidence_limit", "report_size_limit"))])
async def test_resume_retains_terminal_receipts_without_rejudging(generation, monkeypatch, status, reason):
    options, _ = generation
    if status == "uncited":
        original_chat = mod.perform_chat_api_call_async

        async def with_uncited_claim(**kwargs):
            response = await original_chat(**kwargs)
            message = response["choices"][0]["message"]
            if "SOURCE:" in kwargs["messages_payload"][0]["content"]:
                parsed = json.loads(message["content"])
                parsed["evidence"][0]["claim"] = "A separate uncited assertion.\n\n" + parsed["evidence"][0]["claim"]
                message["content"] = json.dumps(parsed)
            else:
                message["content"] = "A separate uncited assertion.\n\n" + message["content"]
            return response

        monkeypatch.setattr(mod, "perform_chat_api_call_async", with_uncited_claim)

    async def verify(text, evidence_by_id, **kwargs):
        if status == "uncited":
            from tldw_Server_API.app.core.Claims_Extraction.citation_support import verify_cited_text

            async def judge(*args, **kwargs):
                return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                    "label": "refuted", "confidence": 0.98, "rationale": "Buying differs from maintaining.",
                })}}]}

            return await verify_cited_text(
                text, evidence_by_id, provider="openai", model="test-model", analyze_fn=judge,
                context={"support_protocol": "propositions-v21"},
            )
        return report(text, status=status, reason=reason, evidence=evidence_by_id)

    monkeypatch.setattr(mod, "verify_section_text", verify)
    await mod.process_section_summary(**options)
    before = copy.deepcopy(options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"])
    if status == "uncited":
        assert before["synthesis_verification"]["coverage"]["uncovered"] == 1
        assert before["synthesis_verification"]["findings"][0]["status"] == "uncited"

    async def no_provider_calls(*args, **kwargs):
        pytest.fail("Unchanged terminal receipts and drafts must not call a provider again.")

    monkeypatch.setattr(mod, "verify_section_text", no_provider_calls)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", no_provider_calls)
    await mod.process_section_summary(**options)
    after = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert after == before  # Includes the exact negative/uncovered verdicts and coverage.


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["text_sha256", "evidence_sha256", "provider", "model"])
async def test_resume_rechecks_receipts_with_changed_bindings(generation, monkeypatch, changed):
    options, _ = generation
    calls = []

    async def verify(text, evidence_by_id, **kwargs):
        calls.append(text)
        return report(text, evidence=evidence_by_id)

    monkeypatch.setattr(mod, "verify_section_text", verify)
    await mod.process_section_summary(**options)
    analysis = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    section = analysis["sections"][0]
    for receipt in (section["batches"][0]["claim_verification"], section["claim_verification"], analysis["synthesis_verification"]):
        receipt[changed] = "0" * 64 if changed.endswith("sha256") else "old-identity"
    calls.clear()
    await mod.process_section_summary(**options)
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_failed_portion_resume_does_not_recheck_retained_terminal_batch(generation, monkeypatch):
    options, _ = generation
    original_load = mod.load_navigation_sections
    original_chat = mod.perform_chat_api_call_async
    tail_failed = False
    checked_stages = []

    async def load(*args, **kwargs):
        snapshot = copy.deepcopy(await original_load(*args, **kwargs))
        snapshot["content"] = snapshot["content"].ljust(24_000) + "A continuation proposes review."
        snapshot["nodes"][0]["target_end"] = len(snapshot["content"])
        return snapshot

    async def chat(**kwargs):
        nonlocal tail_failed
        prompt = kwargs["messages_payload"][0]["content"]
        if "SOURCE:\n" in prompt and "A continuation" in prompt.split("SOURCE:\n", 1)[1] and not tail_failed:
            tail_failed = True
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "summary": "A continuation is present.", "evidence": [],
            })}}]}
        return await original_chat(**kwargs)

    async def verify(text, evidence_by_id, **kwargs):
        checked_stages.append(kwargs["context"]["stage"])
        return report(text, status="not_checked", reason="cited_evidence_limit", evidence=evidence_by_id)

    monkeypatch.setattr(mod, "load_navigation_sections", load)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(mod, "verify_section_text", verify)
    await mod.process_section_summary(**options)
    first = copy.deepcopy(options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"])
    assert first["sections"][0]["status"] == "failed"
    checked_stages.clear()
    await mod.process_section_summary(**options)
    after = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert after["sections"][0]["status"] == "completed"
    assert "Defense, extracted claims in portion 1" not in checked_stages
    assert len(checked_stages) == 3  # Newly completed tail, chapter, overview only.
    assert after["sections"][0]["batches"][0] == first["sections"][0]["batches"][0]
    assert after["generation_failures"] == first["generation_failures"]


@pytest.mark.parametrize("change", ["text", "evidence", "provider", "model", "missing", "empty findings",
    "error", "unknown limit", "deadline", "malformed counts", "missing evidence hash", "wrong slice", "uncovered text"])
def test_terminal_receipt_requires_current_complete_bindings(change):
    from tldw_Server_API.app.core.Research_Workspace.section_verification import (
        evidence_digest,
        verification_is_current,
    )

    text = "A proposal [E1]."
    evidence = {"E1": {"text": "A proposal"}}
    receipt = {**report(text, evidence=evidence), "evidence_sha256": evidence_digest(evidence)}
    provider, model = "openai", "test-model"
    if change == "text":
        text += " Another claim."
    elif change == "evidence":
        evidence["E1"]["text"] = "A different proposal"
    elif change == "provider":
        provider = "deepseek"
    elif change == "model":
        model = "another-model"
    elif change == "missing":
        receipt = None
    elif change == "empty findings":
        receipt.update(findings=[], coverage={"total": 0, "evaluated": 0, "supported": 0, "uncovered": 0, "complete": False}, verdict="unverified")
    elif change in {"error", "unknown limit", "deadline"}:
        receipt = {**report(text, status="error" if change == "error" else "not_checked", reason=change, evidence=evidence),
                   "evidence_sha256": evidence_digest(evidence)}
    elif change == "malformed counts":
        receipt["coverage"]["evaluated"] = True
    elif change == "missing evidence hash":
        receipt["evidence"]["E1"] = {}
    elif change == "wrong slice":
        receipt["findings"][0]["text"] = "Z" * len(text)
    else:
        receipt["findings"][0].update(text=text[2:], start=2)
    assert not verification_is_current(receipt, text, evidence, provider=provider, model=model)


@given(st.text(alphabet=st.characters(whitelist_categories=("L", "N")), min_size=1, max_size=40))
def test_terminal_receipt_cannot_hide_substantive_unicode_gap(prefix):
    from tldw_Server_API.app.core.Research_Workspace.section_verification import (
        evidence_digest,
        verification_is_current,
    )

    text = prefix + " A proposal [E1]."
    evidence = {"E1": {"text": "A proposal"}}
    receipt = {**report(text, evidence=evidence), "evidence_sha256": evidence_digest(evidence)}
    start = len(prefix) + 1
    receipt["findings"][0].update(text=text[start:], start=start)
    assert not verification_is_current(receipt, text, evidence, provider="openai", model="test-model")


def test_batch_verification_retains_interpretations_and_shared_claim_passages():
    from tldw_Server_API.app.core.Research_Workspace.section_verification import batch_claim_text

    item = {"claim": "Buy at least 64.", "author": "Author A", "interpretation": "A purchase is proposed",
            "limitations": "Not enacted"}
    text = batch_claim_text({"evidence": [{**item, "id": "E1"}, {**item, "id": "E2"}]})
    assert text == "Buy at least 64. Attributed to: Author A. Interpretation: A purchase is proposed. Limitations: Not enacted. [E1] [E2]"


def test_stale_saved_quote_cannot_authorize_a_citation():
    from tldw_Server_API.app.core.Research_Workspace.section_verification import section_evidence_map

    evidence = section_evidence_map({"batches": [{"evidence": [{"id": "E1", "start_char": 0, "end_char": 3, "quote": "old"}]}]},
                                    {"content": "new"})
    assert evidence == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["valid", "empty", "foreign", "cancel"])
async def test_extraction_without_passage_ids_gets_one_clean_retry(generation, monkeypatch, replacement):
    options, source = generation
    original = mod.perform_chat_api_call_async
    prompts = []

    async def extract(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        if "SOURCE:" not in prompt:
            return await original(**kwargs)
        prompts.append(prompt)
        if len(prompts) == 2:
            if replacement == "valid":
                return await original(**kwargs)
            assert replacement != "cancel"
        ids = ["P999"] if len(prompts) == 2 and replacement == "foreign" else []
        raw = {"summary": "Untrusted draft", "evidence": [{"claim": "Discard this claim", "source_span_ids": ids}]}
        return {"choices": [{"message": {"content": json.dumps(raw)}, "finish_reason": "stop"}]}

    def progress(*args, progress_message, **kwargs):
        if replacement == "cancel" and "Retrying portion" in progress_message:
            options["job_manager"].cancelled = True

    async def verify(text, evidence_by_id, **kwargs):
        assert "Discard this claim" not in text
        return report(text, evidence=evidence_by_id)

    monkeypatch.setattr(mod, "verify_section_text", verify)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", extract)
    monkeypatch.setattr(options["job_manager"], "update_job_progress", progress)
    if replacement == "cancel":
        with pytest.raises(mod.SectionSummaryCancelled):
            await mod.process_section_summary(**options)
        assert len(prompts) == 1
        return
    result = await mod.process_section_summary(**options)
    assert result["partial"] is (replacement != "valid")
    assert len(prompts) == 2 and "Discard this claim" not in prompts[1]
    assert prompts[1].split("SOURCE:\n")[1] == prompts[0].split("SOURCE:\n")[1]
    data = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    assert data["generation_failures"][0]["error_code"] == "invalid_evidence_shape"
    batch = data["sections"][0]["batches"][0]
    if replacement == "valid":
        assert batch["evidence"][0]["quote"] == source
        assert batch["claim_verification"]["findings"][0]["status"] == "unsupported"
    else:
        assert batch["error_code"] == ("invalid_evidence_shape" if replacement == "empty" else "unknown_source_span")
        assert not batch.get("evidence") and "claim_verification" not in batch


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["recover", "stall", "cancel", "exhaust"])
async def test_automatic_verification_recovery_only_checks_gaps(generation, monkeypatch, mode):
    """Reproduce repeated deadlines using the real parser, receipts, worker and checkpoint adapter."""
    from collections import Counter

    from tldw_Server_API.app.core.Claims_Extraction import citation_support as support

    options, _ = generation
    jobs = options["job_manager"]
    calls, messages = Counter(), []
    original = mod.perform_chat_api_call_async
    written = []

    async def chat(**kwargs):
        if "SOURCE:" in kwargs["messages_payload"][0]["content"]:
            return await original(**kwargs)
        written.append("Chapter" if not written else "Overview")
        return {"choices": [{"message": {"content": "\n\n".join(
            f"{written[-1]} item {n} [E1.1.1]" for n in range(4)
        )}, "finish_reason": "stop"}]}

    async def check(unit, *args, **kwargs):
        text = unit["text"]
        calls[text] += 1
        if not text.startswith(("Chapter", "Overview")):
            return {**unit, "status": "supported", "reason": "checked"}
        if "item 0" in text:
            return {**unit, "status": "contradicted", "reason": "wrong object"}
        if "item 1" in text and calls[text] == 1:
            return {**unit, "status": "error", "reason": "judge_provider_failed"}
        if mode == "stall" or calls[text] <= int(text.split()[2]):
            return {**unit, "status": "not_checked", "reason": "verification_deadline"}
        return {**unit, "status": "supported", "reason": "checked"}

    def progress(*args, progress_message, **kwargs):
        if "remaining citation" in progress_message:
            messages.append(progress_message)
            if mode == "cancel":
                jobs.cancelled = True

    monkeypatch.setattr(jobs, "update_job_progress", progress)
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(support, "_confirm_scope", check)
    if mode == "exhaust":
        monkeypatch.setattr(mod, "_MAX_VERIFICATION_RETRIES", 2)
    if mode == "cancel":
        with pytest.raises(mod.SectionSummaryCancelled):
            await mod.process_section_summary(**options)
        assert messages and max(calls.values()) == 1
        assert options["workspace_db"].row["status"] == "failed"
        return
    await mod.process_section_summary(**options)
    assert written == ["Chapter", "Overview"]
    saved = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
    for receipt in [saved["sections"][0]["claim_verification"], saved["synthesis_verification"]]:
        first, *rest = receipt["findings"]
        assert first["status"] == "contradicted" and calls[first["text"]] == 1
        assert [calls[f["text"]] for f in rest] == {
            "recover": [2, 3, 4], "stall": [2, 2, 2], "exhaust": [2, 3, 3],
        }[mode]
        assert receipt["coverage"]["complete"] is (mode == "recover")
        assert receipt["verdict"] != "supported"
    assert messages


@pytest.mark.asyncio
async def test_job_keeps_mixed_results_through_failed_retry_then_repairs_only_gap(generation, monkeypatch):
    """Exercise persisted jobs, including a retry failing before it can return a report."""
    from tldw_Server_API.tests.Claims.test_citation_support import response

    options, _ = generation
    original_chat = mod.perform_chat_api_call_async
    original_verify = mod.verify_section_text
    calls = []

    async def chat(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        if "SOURCE:" in prompt:
            return await original_chat(**kwargs)
        if kwargs.get("response_format"):
            calls.append(prompt)
            if "Second proposal" in prompt and not retry:
                return response(finish="length")
            return response("supported" if retry else "refuted")
        assert not retry, "A verification retry regenerated the draft"
        return {"choices": [{"finish_reason": "stop", "message": {
            "content": "First proposal [E1.1.1]. Second proposal [E1.1.1]."}}]}

    def chapter():
        analysis = options["workspace_db"].row["version_metadata"]["workspaceClient"]["data"]["sectionAnalysis"]
        return analysis["sections"][0]["claim_verification"]

    retry = False
    monkeypatch.setattr(mod, "perform_chat_api_call_async", chat)
    await mod.process_section_summary(**options)
    first = copy.deepcopy(chapter())
    assert [row["status"] for row in first["findings"]] == ["contradicted", "error"]

    async def fail_retry(*args, **kwargs):
        raise TimeoutError("interrupted")

    retry = True
    monkeypatch.setattr(mod, "verify_section_text", fail_retry)
    await mod.process_section_summary(**options)
    assert chapter() == first
    monkeypatch.setattr(mod, "verify_section_text", original_verify)
    calls.clear()
    await mod.process_section_summary(**options)
    assert len(calls) == 2  # One gap each in the chapter and the overview.
    assert all("Second proposal" in prompt for prompt in calls)
    assert chapter()["findings"][0] == first["findings"][0]
    assert chapter()["coverage"]["complete"] and chapter()["verdict"] == "needs_revision"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["none", "text", "context", "model", "provider", "protocol", "ids", "hash", "offset"])
async def test_partial_retry_keeps_only_exact_server_bound_decisions(change):
    """A failed third check must never flip an unchanged approval or rejection."""
    from tldw_Server_API.app.core.Research_Workspace.section_verification import evidence_digest, verify_section_text
    from tldw_Server_API.app.core.Sync_Contracts.citation_support_types import validate_claim_verification
    from tldw_Server_API.tests.Claims.test_citation_support import response

    text = "Alpha proposes change [P1]. Beta proposes change [P2]. Gamma proposes change [P3]."
    evidence = {f"P{i}": {"text": f"Passage {i}"} for i in range(1, 4)}
    settings = request().settings.model_copy(update={"provider": "openai", "model": "test-model"})
    calls = []

    async def chat(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        calls.append(prompt)
        if "Passage 3" in prompt and not retry:
            return response(finish="length")
        return response("refuted" if ("Passage 2" in prompt) != retry else "supported")

    retry = False
    first = await verify_section_text(text, evidence, settings=settings, provider_credentials=None, chat_fn=chat)
    first["evidence_sha256"] = evidence_digest(evidence)
    assert [r["status"] for r in first["findings"]] == ["supported", "contradicted", "error"]
    if change == "text":
        text = text.replace("Alpha", "Delta")
    elif change == "context":
        evidence["P1"]["contributor_heading"] = "Different author"
    elif change in {"model", "provider"}:
        first[change] = "other"
    elif change == "protocol":
        first["context"]["support_protocol"] = "obsolete"
    elif change == "ids":
        first["findings"][0]["evidence_ids"] = ["P2"]
    elif change == "hash":
        first["evidence"]["P1"]["text_sha256"] = "0" * 64
    elif change == "offset":
        first["findings"][0]["start"] += 1
    before = copy.deepcopy(first)
    calls.clear()
    retry = True
    result = await verify_section_text(text, evidence, settings=settings, provider_credentials=None,
                                       chat_fn=chat, previous_report=first)
    validate_claim_verification(result)
    assert first == before
    if change == "none":
        assert len(calls) == 1 and "Passage 3" in calls[0]
        assert result["findings"][:2] == before["findings"][:2]
        assert result["coverage"] == {"total": 3, "evaluated": 3, "supported": 1, "uncovered": 0, "complete": True}
        assert result["verdict"] == "needs_revision"
    else:
        assert len(calls) == 3


@pytest.mark.asyncio
async def test_retry_deadline_keeps_approval_and_evidence_limit(monkeypatch):
    """Only the incomplete unit should run on either retry, even across a deadline."""
    from tldw_Server_API.app.core.Claims_Extraction import citation_support
    from tldw_Server_API.app.core.Research_Workspace.section_verification import evidence_digest, verify_section_text
    from tldw_Server_API.tests.Claims.test_citation_support import response

    text = "First [P1]. Too large [P2]. Last [P3]."
    evidence = {"P1": {"text": "First"}, "P2": {"text": "a" * (citation_support.LIMITS["max_passage_chars"] + 1)},
                "P3": {"text": "Last"}}
    settings = request().settings.model_copy(update={"provider": "openai", "model": "test-model"})
    calls = []

    async def chat(**kwargs):
        prompt = kwargs["messages_payload"][0]["content"]
        calls.append(prompt)
        return response(finish="length") if "Last" in prompt and first_pass else response()

    async def check(previous=None):
        result = await verify_section_text(text, evidence, settings=settings, provider_credentials=None,
                                           chat_fn=chat, previous_report=previous)
        result["evidence_sha256"] = evidence_digest(evidence)
        return result

    first_pass = True
    first = await check()
    assert first["findings"][0]["status"] == "supported"
    assert first["findings"][1]["reason"] == "cited_evidence_limit"
    assert first["findings"][2]["status"] == "error"

    async def deadline(tasks, **kwargs):
        assert len(tasks) == 1
        return set(), set(tasks)

    first_pass = False
    calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(citation_support.asyncio, "wait", deadline)
        interrupted = await check(first)
    assert interrupted["findings"][:2] == first["findings"][:2]
    assert interrupted["findings"][2]["reason"] == "verification_deadline"
    final = await check(interrupted)
    assert len(calls) == 1 and "Last" in calls[0]
    assert final["findings"][:2] == first["findings"][:2]
    assert final["coverage"]["evaluated"] == 2
    assert final["verdict"] == "unverified"


@pytest.mark.asyncio
async def test_section_adapter_uses_owned_credential_and_strict_raw_completion():
    from tldw_Server_API.app.core.Research_Workspace.section_verification import verify_section_text

    credential = object()
    source = "Context. " * 100 + "The chapter proposes buying at least 64 interceptors."
    settings = request().settings.model_copy(update={"provider": "openai", "model": "test-model"})

    async def chat(**kwargs):
        assert kwargs["_provider_call_credentials"] is credential
        assert kwargs["model"] == "test-model"
        assert source in kwargs["messages_payload"][0]["content"]
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "label": "refuted", "confidence": 0.98, "rationale": "Buying at least 64 differs from maintaining 64.",
        })}}]}

    result = await verify_section_text("Maintain 64 interceptors [E1.1.1].", {"E1.1.1": {"text": source}},
                                       settings=settings, provider_credentials=credential, chat_fn=chat)
    assert result["findings"][0]["status"] == "contradicted"
    assert result["coverage"]["complete"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [0, 1])
async def test_contiguous_extraction_keeps_whole_citations_within_shared_budget(gap):
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import verify_cited_text
    from tldw_Server_API.app.core.Research_Workspace.section_verification import verify_section_batches
    from tldw_Server_API.tests.Claims.test_citation_support import response

    first, last = "a" * 9500, "b" * 9500
    source = first + " " * gap + last
    section = {"title": "References", "media_id": 1, "source_id": "s", "navigation_version": "v",
               "batches": [{"status": "completed", "evidence": [
                   {"id": "E1.1.1", "claim": "The notes list sources.", "start_char": 0,
                    "end_char": len(first), "quote": first},
                   {"id": "E1.1.2", "claim": "The notes list sources.", "start_char": len(first) + gap,
                    "end_char": len(source), "quote": last}]}]}
    seen = []

    async def verify(batch, field, text, evidence, title):
        def analyze(provider, claim, prompt, *args, **kwargs):
            seen.append(prompt)
            return response()
        batch[field] = await verify_cited_text(text, evidence, provider="openai", model="test", analyze_fn=analyze)

    await verify_section_batches(section, {"content": source}, verify)
    finding, = section["batches"][0]["claim_verification"]["findings"]
    assert finding["status"] == ("not_checked" if gap else "supported")
    if not gap:
        assert all(part in seen[0] for part in (first, last, "E1.1.1", "E1.1.2"))
    else:
        assert not seen


@pytest.mark.asyncio
async def test_precision_upgrade_rechecks_only_cited_changes(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Claims_Extraction import citation_support as support
    from tldw_Server_API.app.core.Research_Workspace import section_verification as checks

    calls = []

    async def verify(unit, *args, **kwargs):
        calls.append(unit["id"])
        return {**unit, "status": "supported", "reason": "checked"}

    monkeypatch.setattr(support, "_verify_unit", verify)
    text = ("Open libraries. [P1]\n\nHire staff. [P2][P3]\n\nReview spending. [P4]\n\n"
            "It argues for grants. [P1]\n\nFund exports. [P5]\n\nChapter 4 supports this. [P1]")
    origin = {"source_id": "s", "navigation_version": "v"}
    evidence = {
        "P1": {"text": "Libraries."},
        "P2": dict(origin, text="Hire ", start_char=0, end_char=5),
        "P3": dict(origin, text="staff.", start_char=5, end_char=11),
        "P4": {"text": "A $50 billionper-year agency."},
        "P5": {"text": "This argument is false: lenders do not add credit; instead, they replace it."},
    }
    identity = {"provider": "openai", "model": "test"}
    saved = await support.verify_cited_text(
        text, evidence, **identity, analyze_fn=verify, context={"support_protocol": "propositions-v26"},
    )
    saved["evidence_sha256"] = checks.evidence_digest(evidence)
    assert not checks.verification_is_current(saved, text, evidence, **identity)
    calls.clear()
    updated = await checks.verify_section_text(
        text, evidence, settings=SimpleNamespace(**identity), provider_credentials=None, chat_fn=None,
        previous_report=saved,
    )
    # Only the rebuttal gets a second independent assessment.
    assert sorted(calls) == [f"claim-{i}" for i in (2, 3, 4, 5, 5, 6)]
    updated["evidence_sha256"] = checks.evidence_digest(evidence)
    assert checks.verification_is_current(updated, text, evidence, **identity)
