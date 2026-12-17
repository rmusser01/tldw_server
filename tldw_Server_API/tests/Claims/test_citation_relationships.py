"""Source-bound relationship checks must survive an overconfident semantic verdict."""

import json

import pytest

from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding
from tldw_Server_API.app.core.Claims_Extraction.citation_support import verify_cited_text


async def check(claim, passages, status, cue=None, *, supported=True):
    calls = []

    def judge(provider, text, prompt, *args, **kwargs):
        calls.append(prompt)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "propositions": [{"claim": claim, "evidence": passages[0], "supported": supported}],
            "actors_match": True, "conditions_preserved": True, "scope_preserved": True,
            "label": "supported" if supported else "nei", "confidence": 0.98, "rationale": "Reviewed.",
        })}}]}

    evidence = {f"P{i}": {"text": p} for i, p in enumerate(passages, 1)}
    text = claim + " " + "".join(f"[{k}]" for k in evidence)
    result = await verify_cited_text(text, {**evidence, "P9": {"text": "Uncited. " + claim}},
                                     provider="openai", model="test", analyze_fn=judge)
    finding, = result["findings"]
    assert finding["status"] == status, finding
    assert calls and all("Uncited." not in p for p in calls)
    if cue:
        assert all(cue in p for p in calls)
        assert not compatible_finding("propositions-v31", text, evidence)
        assert compatible_finding("propositions-v33", text, evidence)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("extra,status", [
    ([], "unsupported"),
    (["Canada relies primarily on radar for surveillance."], "supported"),
])
async def test_provider_does_not_become_dependent(extra, status):
    await check("Canada relies primarily on radar for surveillance.",
                ["Allies maintain air patrols while relying on Canada primarily for radar coverage.", *extra],
                status, "who depends")


@pytest.mark.asyncio
@pytest.mark.parametrize("extra,status", [
    ([], "unsupported"),
    (["The board would limit ABC's role to reporting costs."], "supported"),
    (["ABC would be responsible only for reporting costs."], "supported"),
])
async def test_exhaustive_remit_requires_the_same_actor(extra, status):
    await check("The plan would limit ABC’s role to reporting costs.",
                ["A separate office should be responsible only for data. ABC should report costs, "
                 "but it has limited capacity to assess benefits.", *extra], status, "entire remit")


@pytest.mark.asyncio
@pytest.mark.parametrize("extra,status", [
    ([], "unsupported"),
    (["Rural lending is the field in question."], "supported"),
])
async def test_deictic_reference_needs_cited_antecedent(extra, status):
    await check("The bank should not abandon rural lending.",
                ["The bank should not abandon this field of play.\n\n**ENDNOTES**\n1. Rural lending.", *extra],
                status, "antecedent")


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix,status", [
    ("The board should consider the act as potential authority for rules requiring", "supported"),
    ("The board should consider potential authority for rules requiring", "supported"),
    ("The board has potential authority and now requires", "unsupported"),
    ("The board should consider costs and adopt rules requiring", "unsupported"),
    ("The board describes potential penalties for rules requiring", "unsupported"),
])
async def test_potential_authority_is_scoped_to_the_enclosed_proposal(prefix, status):
    await check(prefix + " platforms to specify service terms.",
                ["The board could require platforms to specify service terms."], status)


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,source,cue", [
    ("Transfer the functions to the board.", "**Transfer the Functions.** These could go to the board.",
     "operative heading"),
    ("Reject improper requests for audits.", "**Rejecting Improper Requests.** Reject threats of improper audits.",
     "operative heading"),
    ("The two offices should publish reports.", "Require the two offices to publish reports.", "proposed duty"),
    ("The chapter urges Congress to amend the law.", "The minister should urge Congress to amend the law.",
     "proposed duty"),
    ("Congress should change rates and raise the cap.", "Congress should change rates. Reforms should raise the cap.",
     "same proposal"),
])
@pytest.mark.parametrize("supported", [True, False])
async def test_context_guidance_never_supplies_a_verdict(claim, source, cue, supported):
    await check(claim, [source], "supported" if supported else "unsupported", cue, supported=supported)


def test_reuse_unrelated_decisions():
    assert compatible_finding("propositions-v31", "File annually. [P1]", {"P1": {"text": "File annually."}})


@pytest.mark.asyncio
async def test_whole_remit_can_be_stated_with_a_pronoun():
    await check("Congress should limit the Fed’s mandate to stable money.",
                ["The Fed lacks independence. Congress should limit its mandate to the sole objective of stable money."],
                "supported", "entire remit")


@pytest.mark.asyncio
@pytest.mark.parametrize("activity,status", [
    ("", "unsupported"),
    (" of advertising and contracting", "supported"),
    (" of ads and contracts", "supported"),
    (" of tracking and profiling", "unsupported"),
])
async def test_consent_preserves_activities_even_when_optional(activity, status):
    claim = f"For children online, it proposes scrutiny{activity} that could include written parental consent."
    source = "Examine websites’ advertising and contractmaking with children, perhaps requiring written parental consent."
    await check(claim, [source], status)
    assert not compatible_finding("propositions-v32", claim, {"P1": {"text": source}})


@pytest.mark.asyncio
async def test_consent_for_every_visit_can_be_broad():
    await check("The report calls for scrutiny that could include parental consent.",
                ["The review could require parental consent on every visit."], "supported")


@pytest.mark.asyncio
@pytest.mark.parametrize("claim,source,anchor", [
    ("The chapter urges the board to act.", "The ministry should urge the board to act.", "should urge"),
    ("The council should reduce fees and increase service.", "The council should reduce fees. Reforms should increase service.",
     "Reforms should"),
    ("The chapter favors rejecting demands for audits.", "**Rejecting Demands for Audits.** Decline requests to threaten audits.",
     "Rejecting Demands for Audits."),
])
async def test_nested_proposal_cues_are_selective_and_preserve_rejections(claim, source, anchor):
    prompts = await check(claim, [source], "unsupported", "Source wording", supported=False)
    assert all(anchor in prompt.split("Source wording")[-1] for prompt in prompts)
    assert not compatible_finding("propositions-v32", claim, {"P1": {"text": source}})
    assert compatible_finding("propositions-v32", claim, {"P1": {"text": "Ordinary annual review."}})


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [
    "Allies rely on Canada for radar coverage.",
    "Allies depend primarily on Canada for radar coverage.",
])
async def test_provider_in_a_finite_clause_is_not_the_dependent(source):
    await check("Canada relies on radar coverage.", [source], "unsupported", "who depends")
    assert not compatible_finding("propositions-v32", "Canada relies on radar coverage.", {"P1": {"text": source}})


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [
    "The only task of ABC is reporting costs.",
    "ABC has no duties other than reporting costs.",
])
async def test_equivalent_exclusive_role_descriptions(source):
    await check("The plan would limit ABC’s role to reporting costs.", [source], "supported", "entire remit")


@pytest.mark.asyncio
async def test_another_offices_mandate_cannot_supply_an_exclusive_role():
    await check("The plan would limit ABC’s mandate to reporting costs.",
                ["ABC should report costs.", "Consider XYZ. We should limit its mandate to reporting costs."],
                "unsupported")


@pytest.mark.asyncio
@pytest.mark.parametrize("action,extra,status", [
    ("conduct", "", "unsupported"),
    ("initiate", "", "supported"),
    ("conduct", " The Minister should also conduct a comprehensive impact analysis.", "supported"),
    ("conduct", " The Minister should conduct a separate salary analysis.", "unsupported"),
])
async def test_initiating_an_analysis_does_not_establish_execution(action, extra, status):
    claim = f"The cabinet should direct the Minister to {action} a comprehensive impact analysis."
    quote = "The cabinet should direct the Minister to initiate a comprehensive impact analysis." + extra
    await check(claim, [quote], status)
    if action == "conduct":
        assert not compatible_finding("propositions-v33", claim, {"P1": {"text": quote}})


@pytest.mark.asyncio
@pytest.mark.parametrize("qualifier,status", [
    ("", "unsupported"), (" in exchange for the investment", "supported"),
    (" in consideration of the investment", "supported"), (" for consulting services", "unsupported"),
])
async def test_qualifying_payment_requires_the_cited_exchange(qualifier, status):
    claim = f"The holder qualifies only if entitled to a defined payment flow{qualifier}."
    quote = "A holder qualifies only if entitled to a defined flow of payments in consideration of the investment."
    await check(claim, [quote], status)
    assert not compatible_finding("propositions-v33", claim, {"P1": {"text": quote}})
