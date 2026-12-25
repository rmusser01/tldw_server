"""Claim-level evidence through native Research synthesis, packaging and provider completion."""

import json
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.jobs import handle_research_phase_job
from tldw_Server_API.app.core.Research.providers.synthesis import SynthesisProvider
from tldw_Server_API.app.core.Research.synthesizer import ResearchSynthesizer
from tldw_Server_API.tests.Research.test_research_synthesizer import _note, _plan, _source


def _paper(source_id, focus="transit"):
    return replace(_source(source_id, focus), source_type="academic_paper", provider="crossref", trust_tier="external")


def _claim(claim_id, text, source_ids, **fields):
    return {
        "claim_id": claim_id,
        "text": text,
        "focus_area": "transit",
        "source_ids": source_ids,
        "citations": [{"source_id": src} for src in source_ids],
        "confidence": 0.7,
        **fields,
    }


def _payload(claims, *, section_notes=()):
    return {
        "outline_sections": [
            {"title": "Transit", "focus_area": "transit", "source_ids": ["paper"], "note_ids": list(section_notes)}
        ],
        "claims": claims,
        "report_sections": [{"title": "Transit", "markdown": "\n".join(claim["text"] for claim in claims)}],
        "unresolved_questions": [],
        "summary": {},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["deterministic", "provider"])
async def test_research_jobs_package_only_the_notes_used_by_each_claim(tmp_path, mode):
    path = tmp_path / "sessions.sqlite"
    outputs = tmp_path / "outputs"
    db = ResearchSessionsDB(path)
    session = db.create_session(
        owner_user_id="1",
        query="Transit",
        source_policy="balanced",
        autonomy_mode="autonomous",
        limits_json={},
        phase="synthesizing",
        status="queued",
    )
    store = ResearchArtifactStore(base_dir=outputs, db=db)
    entry = {"owner_user_id": "1", "session_id": session.id, "phase": "collecting", "job_id": None}
    notes = [_note(f"n{i}", "paper", "transit", f"Observation {i}.") for i in range(4)]
    notes.append(_note("n4", "second", "transit", "Independent observation."))
    sources = [_paper("paper"), _paper("second"), _source("unread", "transit")]
    store.write_json(**entry, artifact_name="plan.json", payload=asdict(_plan(["transit"])))
    store.write_json(**entry, artifact_name="source_registry.json", payload={"sources": [asdict(s) for s in sources]})
    store.write_jsonl(**entry, artifact_name="evidence_notes.jsonl", records=[asdict(n) for n in notes])
    store.write_json(**entry, artifact_name="collection_summary.json", payload={})
    config = {"provider": "offline", "model": "fixture"} if mode == "provider" else {}
    store.write_json(**entry, artifact_name="provider_config.json", payload=config)
    claims = [
        _claim("direct", notes[0].text, ["paper", "unread"], supporting_note_ids=["n0"]),
        _claim(
            "independent",
            "Both sources support the observation.",
            ["paper", "second"],
            supporting_note_ids=["n2", "n4", "n2"],
        ),
        _claim("alone", "Two places in one paper.", ["paper"], supporting_note_ids=["n1", "n3"]),
        _claim("unverified", "An unsupported result.", ["unread"], supporting_note_ids=[]),
    ]
    calls = []

    async def chat(**request):
        calls.append(request)
        return {"choices": [{"message": {"content": json.dumps(_payload(claims))}}]}

    synth = ResearchSynthesizer(synthesis_provider=SynthesisProvider(chat_fn=chat))
    for job_id, phase, expected in [(33, "synthesizing", "packaging"), (34, "packaging", "completed")]:
        result = await handle_research_phase_job(
            {"id": job_id, "payload": {"session_id": session.id, "phase": phase}},
            research_db_path=path,
            outputs_dir=outputs,
            synthesizer=synth,
        )
        assert result["phase"] == expected  # nosec B101

    reopened = ResearchArtifactStore(base_dir=outputs, db=ResearchSessionsDB(path))

    def read(name):
        return reopened.read_json(session_id=session.id, artifact_name=name)

    bundle = read("bundle.json")
    saved = read("claims.json")["claims"]
    verification = read("verification_summary.json")
    assert bundle["claims"] == saved and bundle["verification_summary"] == verification  # nosec B101
    assert bundle["report_markdown"] == reopened.read_text(session_id=session.id, artifact_name="report_v1.md")  # nosec B101
    assert bundle["unsupported_claims"] == read("unsupported_claims.json")["claims"]  # nosec B101
    if mode == "deterministic":
        assert not calls  # nosec B101
        assert [(c["text"], c["supporting_note_ids"]) for c in saved] == [(n.text, [n.note_id]) for n in notes]  # nosec B101
        assert verification["support_level_counts"] == {"limited": len(notes)}  # nosec B101
        assert all(f"{n.text} [Sources: {n.source_id}]" in bundle["report_markdown"] for n in notes)  # nosec B101
    else:
        assert len(calls) == 1 and "supporting_note_ids" in calls[0]["messages"][0]["content"]  # nosec B101
        assert [c["supporting_note_ids"] for c in saved] == [["n0"], ["n2", "n4"], ["n1", "n3"], []]  # nosec B101
        assert [c["support_level"] for c in saved] == ["limited", "strong", "limited", "unsupported"]  # nosec B101
        assert saved[0]["trust_labels"] == ["secondary_source"] and saved[-1]["trust_labels"] == []  # nosec B101
        assert saved[0]["snapshot_policies"] == ["metadata_only"] and saved[-1]["snapshot_policies"] == []  # nosec B101
        assert verification["supported_claim_count"] == 3 and verification["unsupported_claim_count"] == 1  # nosec B101
        assert [c["claim_id"] for c in bundle["unsupported_claims"]] == ["unverified"]  # nosec B101
        assert all(c["text"] in bundle["report_markdown"] for c in saved)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "mode", "deterministic_calls", "chat_calls"),
    [
        ("success", "llm_backed", 0, 1),
        ("failure", "deterministic_fallback", 1, 1),
        ("invalid", "deterministic_fallback", 1, 1),
        ("disabled", "deterministic", 1, 0),
        ("locked", "deterministic_outline_locked", 1, 0),
    ],
)
async def test_builder_runs_only_for_the_selected_mode(scenario, mode, deterministic_calls, chat_calls):
    calls = []

    async def chat(**kwargs):
        calls.append(kwargs)
        if scenario == "failure":
            raise RuntimeError("temporary offline failure")
        value = (
            {} if scenario == "invalid" else _payload([_claim("c", "Observed.", ["paper"], supporting_note_ids=["n"])])
        )
        return {"choices": [{"message": {"content": json.dumps(value)}}]}

    synth = ResearchSynthesizer(synthesis_provider=SynthesisProvider(chat_fn=chat))
    args = {
        "plan": _plan(["transit"]),
        "source_registry": [_paper("paper")],
        "evidence_notes": [_note("n", "paper", "transit", "Observed.")],
    }
    config = {} if scenario == "disabled" else {"synthesis": {"provider": "offline", "model": "fixture"}}
    with patch.object(synth, "_synthesize_deterministic", wraps=synth._synthesize_deterministic) as builder:
        result = await synth.synthesize(
            **args,
            provider_config=config,
            approved_outline_locked=scenario == "locked",
            outline_seed=[{"title": "Approved", "focus_area": "transit"}],
        )
    assert (builder.call_count, len(calls)) == (deterministic_calls, chat_calls)  # nosec B101
    assert result.synthesis_summary["mode"] == mode  # nosec B101
    assert result.claims[0].supporting_note_ids == ["n"]  # nosec B101
    if scenario in {"failure", "invalid"}:
        expected = "temporary offline failure" if scenario == "failure" else "missing outline_sections"
        assert expected == result.synthesis_summary["fallback_reason"]  # nosec B101
    else:
        assert "fallback_reason" not in result.synthesis_summary  # nosec B101
    if scenario == "locked":
        assert result.outline_sections[0].title == "Approved"  # nosec B101


def test_legacy_unbound_claims_require_unambiguous_in_focus_evidence():
    synth = ResearchSynthesizer()
    records = [_paper("paper"), _paper("other")]
    evidence = [
        _note("n0", "paper", "transit", "The route opened."),
        _note("n1", "paper", "transit", "Other observation."),
        _note("other-area", "other", "budgets", "The route opened."),
    ]
    descriptions = [
        _claim("quoted", "The route opened.", ["paper"]),
        _claim("ambiguous", "Both routes opened.", ["paper"]),
        _claim("wrong-focus", "The route opened.", ["other"]),
        _claim("empty", "The route opened.", ["paper"], supporting_note_ids=[]),
    ]
    result = synth._build_provider_result(
        payload=_payload(descriptions, section_notes=["n0", "n1"]),
        plan=_plan(["transit"]),
        source_registry=records,
        evidence_notes=evidence,
    )
    assert [c.supporting_note_ids for c in result.claims] == [["n0"], [], [], []]  # nosec B101
    single = synth._build_provider_result(
        payload=_payload([descriptions[1]], section_notes=["n0"]),
        plan=_plan(["transit"]),
        source_registry=records,
        evidence_notes=evidence,
    )
    assert single.claims[0].supporting_note_ids == ["n0"]  # nosec B101


@pytest.mark.parametrize("kind", ["unbound_section", "uncited_source", "ambiguous_section", "distinct_text"])
def test_a_legacy_source_citation_alone_does_not_verify_an_unrelated_claim(kind):
    note = _note("n0", "paper", "transit", "The dose was 2 mL.")
    claim = _claim("old", "A new route opened.", ["paper"])
    section_notes = []
    if kind == "uncited_source":
        claim["citations"] = [{"source_id": "other"}]
        section_notes = ["n0"]
    if kind == "distinct_text":
        claim["text"] = "The dose was 2 ML."
    claims = [claim]
    if kind == "ambiguous_section":
        claims.append(_claim("other", "Another route closed.", ["paper"]))
        section_notes = ["n0"]
    result = ResearchSynthesizer()._build_provider_result(
        payload=_payload(claims, section_notes=section_notes),
        plan=_plan(["transit"]),
        source_registry=[_paper("paper"), _paper("other")],
        evidence_notes=[note],
    )
    assert all(not item.supporting_note_ids and not item.trust_labels for item in result.claims)  # nosec B101
    assert result.verification_summary["unsupported_claim_count"] == len(claims)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reference", "reason"),
    [
        (["absent"], "unknown note_id"),
        (["foreign"], "outside the claim's cited sources or focus area"),
        (["out-of-focus"], "outside the claim's cited sources or focus area"),
        (["tail-17"], "unknown note_id"),
        ("n", "supporting_note_ids must be an array"),
    ],
)
async def test_invalid_explicit_note_reference_uses_the_existing_provider_fallback(reference, reason):
    notes = [
        _note("n", "paper", "transit", "Observed."),
        _note("foreign", "other", "transit", "Other paper."),
        _note("out-of-focus", "paper", "budgets", "Other topic."),
    ]
    notes.extend(_note(f"tail-{i}", "paper", "transit", f"Observation {i}.") for i in range(18))
    calls = []

    async def chat(**request):
        calls.append(request["messages"][0]["content"])
        claim = _claim("c", "Result", ["paper"], supporting_note_ids=reference)
        return {"choices": [{"message": {"content": json.dumps(_payload([claim]))}}]}

    result = await ResearchSynthesizer(synthesis_provider=SynthesisProvider(chat_fn=chat)).synthesize(
        plan=_plan(["transit"]),
        source_registry=[_paper("paper"), _paper("other")],
        evidence_notes=notes,
        provider_config={"provider": "offline", "model": "fixture"},
    )
    assert len(calls) == 1 and "tail-16" in calls[0] and "tail-17" not in calls[0]  # nosec B101
    assert result.synthesis_summary["mode"] == "deterministic_fallback"  # nosec B101
    assert reason in result.synthesis_summary["fallback_reason"]  # nosec B101


@pytest.mark.asyncio
async def test_provider_cannot_use_a_citation_outside_the_displayed_source_catalog():
    sources = [_paper(f"source-{i}") for i in range(13)]
    notes = [_note("observation", "source-12", "transit", "Recorded.")]
    calls = []

    async def chat(**request):
        calls.append(request["messages"][0]["content"])
        claim = _claim("c", "Recorded.", ["source-12"], supporting_note_ids=["observation"])
        payload = {"outline_sections": [], "claims": [claim], "report_sections": []}
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    result = await ResearchSynthesizer(synthesis_provider=SynthesisProvider(chat_fn=chat)).synthesize(
        plan=_plan(["transit"]),
        source_registry=sources,
        evidence_notes=notes,
        provider_config={"provider": "offline", "model": "fixture"},
    )
    catalog, note_list = calls[0].split("Available evidence notes:")
    assert "source-11" in catalog and "source-12" not in catalog and "observation" in note_list  # nosec B101
    assert result.synthesis_summary["mode"] == "deterministic_fallback"  # nosec B101
    assert "unknown source_id(s): source-12" in result.synthesis_summary["fallback_reason"]  # nosec B101


@pytest.mark.asyncio
async def test_injected_provider_can_reference_evidence_it_received_beyond_the_default_prompt():
    notes = [_note(f"n{i}", "paper", "transit", f"Observation {i}.") for i in range(21)]

    class FullEvidenceProvider:
        async def summarize(self, *, evidence_notes, **kwargs):
            last = evidence_notes[-1]
            return _payload([_claim("full", last.text, [last.source_id], supporting_note_ids=[last.note_id])])

    result = await ResearchSynthesizer(synthesis_provider=FullEvidenceProvider()).synthesize(
        plan=_plan(["transit"]),
        source_registry=[_paper("paper")],
        evidence_notes=notes,
        provider_config={"provider": "custom", "model": "fixture"},
    )
    assert result.synthesis_summary["mode"] == "llm_backed"  # nosec B101
    assert result.claims[0].supporting_note_ids == ["n20"]  # nosec B101
