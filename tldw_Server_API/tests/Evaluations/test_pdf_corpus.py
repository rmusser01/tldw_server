"""No-network corpus tests, including incomplete ledgers and stale grades."""
import json
from pathlib import Path

import pymupdf
import pytest

from Helper_Scripts.Evals import pdf_corpus as corpus
from Helper_Scripts.Evals import pdf_corpus_review as review


@pytest.fixture
def bank(tmp_path):
    docs = []
    for label in ("north", "south"):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), f"Office {label} may open on Monday.")
            pdf.save(tmp_path / f"{label}.pdf")
        docs.append({"id": label, "cases": [{"id": "Q1", "question": "When can it open?", "pages": [1],
                                            "expected_source_facts": ["Monday is optional."]}]})
    return {"documents": docs}


def test_freeze_plan_and_reject_changed_pdf(tmp_path, bank):
    fixed = corpus.freeze(bank, tmp_path)
    assert len(fixed["documents"]) == 2
    assert fixed == corpus.freeze(bank, tmp_path)
    assert fixed["documents"][1]["cases"][0]["source_pages"][0]["pdf_page"] == 1
    settings = json.loads(Path(corpus.DEFAULT_SETTINGS).read_text())
    plans = corpus.plans(fixed, tmp_path, settings, {}, tmp_path / "config")
    assert len(plans) == 2 and plans["north"]["config"]["verification"]["required"]
    (tmp_path / "north.pdf").write_bytes((tmp_path / "south.pdf").read_bytes())
    with pytest.raises(ValueError, match="fingerprint"):
        corpus.plans(fixed, tmp_path, settings, {}, tmp_path / "changed")


@pytest.mark.parametrize("issue", ["duplicate", "unsafe", "outside", "empty", "repeated", "same_pdf"])
def test_bank_validation(tmp_path, bank, issue):
    doc = bank["documents"][0]
    if issue == "duplicate":
        bank["documents"].append(doc)
    elif issue == "unsafe":
        doc["id"] = "../outside"
    elif issue == "outside":
        doc["cases"][0]["pages"] = [2]
    elif issue == "empty":
        doc["cases"][0]["expected_source_facts"] = []
    elif issue == "same_pdf":
        (tmp_path / "north.pdf").write_bytes((tmp_path / "south.pdf").read_bytes())
    else:
        doc["cases"] *= 2
    with pytest.raises(ValueError):
        corpus.freeze(bank, tmp_path)


def test_only_reviewed_rows_contribute_to_answer_completeness():
    rows = {"north:M:Q": {"fingerprint": "abc", "model": "M", "answer": "Budget [P1]",
                          "page_hit": True, "placed": True, "supported": True}}
    assert review.summarize(rows, None)["M"]["answer_completeness"] is None
    grade = {"north:M:Q": {"fingerprint": "abc", "score": "10110"}}
    result = review.summarize(rows, grade)["M"]
    assert result["answer_completeness"] == 0 and result["all_supported"] == 1
    for bad in ({}, {"north:M:Q": {"fingerprint": "other", "score": "11111"}},
                {"north:M:Q": {"fingerprint": "abc", "score": "10111"}}):
        with pytest.raises(ValueError):
            review.summarize(rows, bad)


def test_missing_attempt_is_retained_in_total():
    totals = review.summarize({"north:M:Q": {"model": "M", "page_hit": False, "placed": False,
                                             "supported": None, "answer": ""}}, None)["M"]
    assert totals["questions"] == totals["unchecked"] == 1
    assert totals["all_supported"] == 0


def test_live_work_is_opt_in(tmp_path, bank):
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(corpus.freeze(bank, tmp_path)))
    assert corpus.main(["run", "--bank", str(path), "--pdf-dir", str(tmp_path), "--out", str(tmp_path / "r")]) == 2
    assert not (tmp_path / "r").exists()


def test_bad_second_binding_blocks_entire_panel_and_preserves_denominator(tmp_path, bank, monkeypatch):
    import httpx
    from tldw_Server_API.app.core import http_client

    requests = []

    def fetch(method, url, **kwargs):
        requests.append(method)
        if url.endswith("/file"):
            return httpx.Response(200, content=(tmp_path / "north.pdf").read_bytes())
        if url.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 1, "available": True, "navigation_version": "1"})
        if url.endswith("/status"):
            return httpx.Response(200, json={"workspace_id": "offline", "sources": [
                {"media_id": 1, "readiness": {"vector_ready": True}}]})
        return httpx.Response(400, json={})

    monkeypatch.setattr(http_client, "fetch", fetch)
    monkeypatch.setattr(corpus.pilot.Runner, "canonical_source", lambda self: {})
    monkeypatch.setenv("TLDW_API_KEY", "local-fixture")
    settings = json.loads(corpus.DEFAULT_SETTINGS.read_text())
    prepared = corpus.plans(corpus.freeze(bank, tmp_path), tmp_path, settings, {}, tmp_path / "config")
    corpus._write(tmp_path / "panel.json", {"documents": {k: p["config_sha256"] for k, p in prepared.items()}})
    assert corpus.run_all(prepared, tmp_path) == 1
    assert set(requests) == {"GET"}
    result = review.packet(tmp_path)
    assert result["summary"]["luna"]["unchecked"] == 2
    assert set(result["rows"]) == {"north:luna:Q1", "south:luna:Q1"}

    grades = result["grades"]
    for row in grades.values():
        row["score"] = "00000"
    assert review.packet(tmp_path, grades)["summary"]["luna"]["usable"] == 0
    grades["south:luna:Q1"]["score"] = "11111"
    with pytest.raises(ValueError, match="missing first answer"):
        review.packet(tmp_path, grades)


def test_freeze_verifies_anchors_and_exposes_optional_brief_spend(tmp_path, bank):
    case = bank["documents"][0]["cases"][0]
    case.update(question="Write a short summary.", evidence_anchors=["may open on Monday"])
    result = corpus.freeze(bank, tmp_path)
    assert result["documents"][0]["cases"][0]["evidence_anchors"] == case["evidence_anchors"]
    settings = json.loads(Path(corpus.DEFAULT_SETTINGS).read_text())
    settings["brief_pipeline"] = True
    plans = corpus.plans(result, tmp_path, settings, {}, tmp_path / "config")
    ops = plans[result["documents"][0]["id"]]["paid_operations"]
    assert ops["qa_plan"] == len(settings["models"])
    assert ops["qa_repair_max"] == ops["qa_repair_verification_max"] == ops["qa"]
    case["evidence_anchors"] = ["may open on Tuesday"]
    with pytest.raises(ValueError, match="anchor"):
        corpus.freeze(bank, tmp_path)


def test_anchor_audit_distinguishes_retrieval_from_selection_and_never_bridges_excerpts(tmp_path):
    first = {}
    for stage, texts in [("qa-plan", ["pay 80 percent", "upon approval"]), ("qa", ["pay 80 percent"])]:
        request = {"context_evidence": {"passages": [{"text": t} for t in texts]}}
        (tmp_path / stage).write_text(json.dumps(request))
        first[stage + ":m:Q1:retrieved"] = {"request_path": stage}
    case = {"id": "Q1", "question": "Summarize", "source_pages": [], "expected_source_facts": [],
            "evidence_anchors": ["80   percent", "upon approval", "percent upon"]}
    row = review._row(tmp_path, first, {"qa": {"retrieval_mode": "text"}},
                      {"key": "m", "model": "x", "provider": "p"}, case)
    assert row["anchor_hits"] == {"retrieved": [True, True, False], "writer": [True, False, False]}
    assert not row["answer"] and row["supported"] is None


def test_anchor_accounts_for_pdf_table_line_breaks_without_joining_cells():
    from Helper_Scripts.Evals.pdf_corpus import anchor_hits

    assert anchor_hits(["two days", "days later"], ["|two<br />days|later|"]) == [True, False]


def test_fixed_outline_panel_scopes_by_document_and_preserves_initial_anchors(tmp_path, bank):
    settings = json.loads(corpus.DEFAULT_SETTINGS.read_text())
    for doc in bank["documents"]:
        doc["cases"][0]["question"] = "Write a short summary."
    frozen = {key: {"Q1": {"input_sha256": "b" * 64, "writer_sha256": mark * 64, "claims": [
        {"role": "point", "source": "P1", "actor": "Office", "action": "may open", "condition": "on Monday"}]}}
        for key, mark in (("north", "a"), ("south", "c"))}
    settings.update(brief_pipeline=True, frozen_briefs=frozen)
    fixed = corpus.freeze(bank, tmp_path)
    plans = corpus.plans(fixed, tmp_path, settings, {}, tmp_path / "settings")
    assert all(p["config"]["qa"]["frozen_briefs"] == frozen[k] for k, p in plans.items())
    del frozen["south"]
    with pytest.raises(ValueError, match="Frozen"):
        corpus.plans(fixed, tmp_path, settings, {}, tmp_path / "missing")
    request = {"context_evidence": {"passages": [{"text": "beta"}], "initial_passages": [{"text": "alpha beta"}]}}
    (tmp_path / "writer").write_text(json.dumps(request))
    case = dict(fixed["documents"][0]["cases"][0], evidence_anchors=["alpha", "beta"])
    row = review._row(tmp_path, {"qa:m:Q1:retrieved": {"request_path": "writer"}},
                      {"qa": {"retrieval_mode": "text"}}, {"key": "m", "model": "x", "provider": "p"}, case)
    assert row["anchor_hits"] == {"retrieved": [True, True], "writer": [False, True]}


def test_outlines_require_explicit_execution_and_never_submit_writers(tmp_path, bank, monkeypatch):
    settings = json.loads(corpus.DEFAULT_SETTINGS.read_text())
    settings.update(brief_pipeline=True)
    settings["models"] = settings["models"][:1]
    for doc in bank["documents"]:
        doc["cases"][0]["question"] = "Write a short summary."
    args = ["outlines", "--pdf-dir", str(tmp_path)]
    for flag, value in [("settings", settings), ("bank", corpus.freeze(bank, tmp_path)),
                        ("bindings", {k: {"media_id": n, "workspace_id": k} for n, k in enumerate(("north", "south"), 1)})]:
        path = tmp_path / f"{flag}.json"
        path.write_text(json.dumps(value))
        args.extend(["--" + flag, str(path)])
    output = tmp_path / "out"
    args.extend(["--out", str(output)])
    monkeypatch.setattr(corpus.pilot.Runner, "freeze_briefs", lambda self: {"Q1": self.config["workspace_id"]})
    monkeypatch.setattr(corpus.pilot.Runner, "execute", lambda *a: pytest.fail("Writer dispatched"))
    monkeypatch.setenv(settings["api"]["api_key_env"], "offline-eval")
    assert corpus.main(args) == 2
    assert not output.exists()
    assert corpus.main([*args, "--execute"]) == 0
    assert json.loads((output / "frozen_briefs.json").read_text()) == {"north": {"Q1": "north"}, "south": {"Q1": "south"}}
    assert corpus.main([*args, "--execute"]) == 2
    single = tmp_path / "single"
    command = ["outlines", "--config", str(output / "_config/north.config.json"), "--out", str(single), "--execute"]
    assert corpus.main(command) == 0
    assert json.loads((single / "frozen_briefs.json").read_text()) == {"Q1": "north"}
