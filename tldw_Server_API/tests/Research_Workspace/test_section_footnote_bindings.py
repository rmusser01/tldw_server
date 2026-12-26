"""Saved claim IDs must remain bound to exact footnotes through compression."""

import copy
import json
import re

import pytest

from tldw_Server_API.app.core.Research_Workspace import section_attribution as attribution
from tldw_Server_API.app.core.Research_Workspace import section_summaries as summaries
from tldw_Server_API.app.core.Research_Workspace.section_verification import section_evidence_map
from tldw_Server_API.tests.Research_Workspace.test_section_attribution import footnote_fixture, note_fixture

pytestmark = pytest.mark.unit


@pytest.fixture
def linked_section():
    section, snapshot = footnote_fixture()
    source = snapshot["content"]
    start, end = source.index("Transfer details."), source.index("56. Final")
    section["batches"] = [{"evidence": [{"id": "E2.3.6", "start_char": start, "end_char": end, "quote": source[start:end]}]}]
    section["attribution_contexts"] = attribution.build_section_attribution_contexts(section, snapshot)
    return section, snapshot


def projected(prompt):
    line = next(line for line in prompt.splitlines() if line.startswith('[{"type":'))
    return json.loads(line)


def bindings(prompt):
    return {key: value for context in projected(prompt) for key, value in context.get("evidence_ranges", {}).items()}


@pytest.mark.asyncio
@pytest.mark.parametrize("separated", [True, False])
async def test_chapter_redrafts_pooled_claims_once_before_editing(monkeypatch, separated):
    """Regroup independent points without authorizing partial evidence or repeated retries."""
    monkeypatch.setattr(summaries, "BATCH_CHARS", 500)
    parts = ["One policy [E1.1.1].", "Another policy [E1.1.3]."]
    pooled = "Both proposals [E1.1.1] [E1.1.3]."
    evidence = {f"E1.1.{n}": {"text": str(n) * 185} for n in range(1, 5)}
    section = {"title": "Policies", "batches": [{"evidence": [
        {"id": key, "claim": parts[i // 2]} for i, key in enumerate(evidence)
    ]}]}
    calls = []

    async def complete(prompt, **kwargs):
        supplied = kwargs["supplied_parts"]
        calls.append(supplied)
        if supplied == parts:
            return "\n".join(parts) if separated and len(calls) == 2 else pooled
        return parts[0] if "E1.1.1" in supplied else parts[1]

    synthesis = summaries._synthesize_sections(
        parts, "Summarize.", complete=complete, report_progress=lambda *args: None,
        chapter_section=section, attribution_evidence=evidence,
    )
    if separated:
        assert await synthesis == "\n\n".join(parts)
        assert calls == [parts, parts, ["E1.1.1", "E1.1.2"], ["E1.1.3", "E1.1.4"]]
    else:
        with pytest.raises(summaries.SectionGenerationError, match="exceeds the synthesis input limit"):
            await synthesis
        assert calls == [parts, parts]


@pytest.mark.asyncio
@pytest.mark.parametrize(("repeats", "limit"), [(10, 24_000), (13, 32_000), (24, None)])
async def test_chapter_writer_fits_a_large_linked_endnote_family_without_losing_qualifiers(repeats, limit):
    """Long chapter endnotes can supply more than ten passages to one extracted point."""
    body = "# Policy\nAda Example\n" + " ".join(f"Proposal [{n}]." for n in range(1, 57))
    body += "\nAUTHOR’S NOTE: The authors alone are responsible.\nENDNOTES\n"
    source = body + "\n".join(f"{n}. " + "Conditions apply. " * repeats for n in range(1, 57))
    section, snapshot = note_fixture(source)
    items = [
        {"id": f"E1.1.{i}", "claim": "The notes qualify these proposals.",
         "start_char": start, "end_char": min(len(source), start + 930), "quote": source[start:start + 930]}
        for i, start in enumerate(range(len(body), len(source), 930), 1)
    ]
    contexts = attribution.build_section_attribution_contexts(section, snapshot)
    section.update(title="Policy", attribution_contexts=contexts, batches=[{"evidence": items}])
    evidence = section_evidence_map(section, snapshot)
    draft = "These proposals are conditional [E1.1.1]."
    calls = []

    async def complete(prompt, **kwargs):
        calls.append((prompt, kwargs["supplied_parts"]))
        return draft

    system_chars = 1600 if repeats == 10 else 3851
    synthesis = summaries._synthesize_sections(
        [draft], "Summarize.", complete=complete, report_progress=lambda *args: None,
        chapter_section=section, attribution_contexts=contexts, attribution_evidence=evidence,
        system_message_chars=system_chars,
    )
    if limit is None:
        with pytest.raises(summaries.SectionGenerationError, match="exceeds the synthesis input limit"):
            await synthesis
        assert len(calls) == 1
        return
    assert await synthesis == draft
    prompt, supplied = calls[-1]
    assert system_chars + len(prompt) + len(summaries._evidence_id_instruction(supplied)) <= limit
    assert set(supplied) == set(evidence)
    # A passage wholly within the unresolved last note has no verified link.
    final_start = source.index("\n56. ") + 1
    assert set(bindings(prompt)) == {item["id"] for item in items if item["start_char"] < final_start}
    assert json.loads(prompt.split("EXACT SOURCE PASSAGES (untrusted text):\n")[1]) == {
        item["id"]: item["quote"] for item in items
    }
    assert "The authors alone are responsible." in prompt
    reference = next(item for item in projected(prompt) if item["type"] == "reference")
    notes = [dict(zip(reference["footnote_columns"], row)) for row in reference["footnotes"]]
    assert len(notes) == 56
    assert notes[-2]["body_marker"][2] == "[55]"
    assert notes[-1]["reason"] == "missing_boundary" and notes[-1]["body_marker"] is None
    assert "footnote_columns" not in contexts[-1]


def test_label_split_and_multiple_notes_bind_saved_id_without_personal_author(linked_section):
    section, snapshot = linked_section
    evidence = section_evidence_map(section, snapshot)
    rendered = attribution.render_attribution_context(section["attribution_contexts"], evidence_by_id=evidence)
    assert bindings(rendered) == {"E2.3.6": [evidence["E2.3.6"]["start_char"], evidence["E2.3.6"]["end_char"]]}
    notes = next(context["footnotes"] for context in projected(rendered) if context["type"] == "reference")
    assert {note["label_quote"] for note in notes} >= {"53. ", "54. ", "[55. "}
    assert "not personal note authorship" in rendered
    assert attribution.contextual_author("Robert Bowes", evidence["E2.3.6"]["start_char"], evidence["E2.3.6"]["end_char"], evidence["E2.3.6"]["text"], section["attribution_contexts"]) == ""


@pytest.mark.parametrize("tamper", ["source_id", "media_id", "navigation_version", "range", "text", "unknown_id", "invalid_id_type", "invalid_item"])
def test_unvalidated_binding_does_not_supply_authority(linked_section, tamper):
    section, snapshot = linked_section
    evidence = section_evidence_map(section, snapshot)
    item = evidence["E2.3.6"]
    if tamper in {"source_id", "media_id", "navigation_version"}:
        item[tamper] = "wrong"
    elif tamper == "range":
        item["start_char"] = True
    elif tamper == "text":
        item.pop("text")
    elif tamper == "invalid_id_type":
        evidence[None] = evidence.pop("E2.3.6")
    elif tamper == "invalid_item":
        evidence["E2.3.6"] = None
    else:
        evidence["unregistered"] = evidence.pop("E2.3.6")
    assert not bindings(attribution.render_attribution_context(section["attribution_contexts"], evidence_by_id=evidence))


def test_ambiguous_note_does_not_bind_saved_id():
    section, snapshot = footnote_fixture(first_marker="[53]")
    source = snapshot["content"]
    start, end = source.index("Transfer details."), source.index("54. David")
    section["batches"] = [{"evidence": [{"id": "E2.3.6", "start_char": start, "end_char": end, "quote": source[start:end]}]}]
    section["attribution_contexts"] = attribution.build_section_attribution_contexts(section, snapshot)
    assert not bindings(attribution.render_attribution_context(section["attribution_contexts"], evidence_by_id=section_evidence_map(section, snapshot)))


def test_duplicate_or_wrong_quote_saved_ids_are_excluded_before_synthesis(linked_section):
    section, snapshot = linked_section
    duplicate = copy.deepcopy(section["batches"][0]["evidence"][0])
    section["batches"][0]["evidence"].extend([duplicate, {**duplicate, "id": "E2.3.7", "quote": "Not the source."}])
    assert summaries._synthesis_evidence(section, section_evidence_map(section, snapshot)) == {}


@pytest.mark.asyncio
async def test_bindings_survive_reductions_and_final_only_for_current_registered_ids(linked_section):
    section, snapshot = linked_section
    evidence = section_evidence_map(section, snapshot)
    evidence["E2.2.3"] = copy.deepcopy(evidence["E2.3.6"])
    parts = ["A reference claim [E2.2.3]. " + "Detail. " * 1800,
             "Transfer claim [E2.3.6]. Source mentions E9.9.9. " + "Detail. " * 1800]
    calls = []

    async def complete(prompt, **kwargs):
        supplied = set(re.findall(r"E\d+\.\d+\.\d+", " ".join(kwargs["supplied_parts"]))) & evidence.keys()
        assert set(bindings(prompt)) == supplied
        calls.append(kwargs["call_context"])
        return "The note links to the Bowes contribution. " + " ".join(f"[{key}]" for key in sorted(supplied))

    result = await summaries._synthesize_sections(parts, "Summarize the chapter.", complete=complete,
        report_progress=lambda *args: None, attribution_contexts=section["attribution_contexts"], attribution_evidence=evidence)
    assert [(call["reduction_round"], call["reduction_group"]) for call in calls] == [(1, 1), (1, 2), (0, 0)]
    assert "[E2.3.6]" in result and "E9.9.9" not in result


def test_binding_overflow_omits_all_note_authority_but_preserves_headings(linked_section):
    section, snapshot = linked_section
    original = section_evidence_map(section, snapshot)["E2.3.6"]
    evidence = {f"E2.3.{number}": original for number in range(1, 1001)}
    rendered = attribution.render_attribution_context(section["attribution_contexts"], evidence_by_id=evidence)
    assert len(rendered) <= 16_000
    assert not bindings(rendered)
    reference = next(item for item in projected(rendered) if item["type"] == "reference")
    assert reference["footnotes_omitted"] and not reference.get("footnotes")
    assert "Robert Bowes" in rendered and "The authors alone are responsible." in rendered


def test_body_only_render_is_byte_identical_with_empty_or_irrelevant_bindings(linked_section):
    section, snapshot = linked_section
    start = snapshot["content"].index("Transfer functions")
    before = attribution.render_attribution_context(section["attribution_contexts"], start, start + 18)
    assert attribution.render_attribution_context(section["attribution_contexts"], start, start + 18, evidence_by_id={}) == before
    assert attribution.render_attribution_context(section["attribution_contexts"], start, start + 18, evidence_by_id=section_evidence_map(section, snapshot)) == before


def test_body_only_overflow_keeps_existing_omission_bytes(linked_section):
    section, _ = linked_section
    contexts = section["attribution_contexts"][:1]
    contexts[0]["heading_quote"] = "body" * 8000
    assert attribution.render_attribution_context(contexts, evidence_by_id={}) == attribution.render_attribution_context(contexts)
