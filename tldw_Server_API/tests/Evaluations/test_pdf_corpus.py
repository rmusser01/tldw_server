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
