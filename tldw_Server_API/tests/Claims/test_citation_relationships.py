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
        assert compatible_finding("propositions-v32", text, evidence)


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
