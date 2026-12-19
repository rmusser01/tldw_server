"""Distinguish observed summary variation from missing or changing judge decisions."""

import json

import pytest

from Helper_Scripts.Evals.political_pdf_eval_report import _qa_metrics
from Helper_Scripts.Evals.qa_stability import compare


def _metrics(summary, finish="stop"):
    """Use valid rows to isolate the inline citation order in the answer."""
    evidence = [{"claim": "The team packed tents.", "source_span_ids": ["P1"]}]
    message = {"content": json.dumps({"summary": summary, "evidence": evidence})}
    request = {"context_evidence": {"passages": [{"id": "P1"}, {"id": "P2"}]}}
    return _qa_metrics({"choices": [{"message": message, "finish_reason": finish}]}, request)[0]


def test_summary_fingerprint_preserves_repeated_references_separately_from_evidence():
    first = _metrics("The team packed tents [P1]. They brought food [P2][P1].")
    second = _metrics("They packed tents [P1]. They brought food [P2][P1].")
    assert first["summary_fingerprint"] != second["summary_fingerprint"]
    assert first["inline_citations"] == second["inline_citations"] == ["P1", "P2", "P1"]
    assert first["cited_span_ids"] == ["P1"]


def test_truncation_does_not_supply_a_comparable_generation():
    assert not _metrics("Partial [P1].", "length").get("summary_fingerprint")


@pytest.mark.parametrize("changed_input", [False, True])
def test_generation_changes_do_not_require_completed_verification(changed_input):
    before = {"one": ("first", "config", None, None, ("text", ("P1",)))}
    after = {"one": ("next", "other" if changed_input else "config", True, "draft", ("new", ("P2",)))}
    result = compare(before, after)
    assert result["same_input_summaries"] == int(not changed_input)
    assert result["changed_summaries"] == result["changed_inline_citations"] == ([] if changed_input else ["one"])
    assert result["incomplete"] == ["one"]
    assert result["same_input_decisions"] == 0


def test_judge_payload_change_does_not_imply_answer_changed():
    answer = ("same summary", ("P1",))
    first = {"one": ("first", "config", False, "old", answer)}
    repeat = {"one": ("next", "config", True, "new", answer)}
    report = compare(first, repeat)
    assert report["same_input_summaries"] == 1
    assert report["changed_drafts"] == ["one"]
    assert not report["changed_summaries"] and not report["changed_inline_citations"]


def _graded_trial(mark, bits):
    rows = []
    grades = {}
    for name, score in bits.items():
        fingerprint = mark + name
        rows.append(dict(id=name, fingerprint=fingerprint, answer="Test", notebooklm="11111", previous_luna="11111"))
        grades[name] = {"fingerprint": fingerprint, "score": score}
    return rows, grades


def test_repeat_review_counts_losses_even_when_the_total_does_not_change():
    from Helper_Scripts.Evals.qa_stability import compare_usability

    before = _graded_trial("first", dict(ink="11111", paper="11110", brush="11111", glue="01000"))
    after = _graded_trial("repeat", dict(glue="11100", paper="11111", ink="01000", brush="11111"))
    result = compare_usability(*before, *after)
    assert result == {"both": ["brush"], "lost": ["ink"], "gained": ["paper"], "neither": ["glue"]}


def test_repeat_review_rejects_stale_or_partial_grades():
    from Helper_Scripts.Evals.qa_stability import compare_usability

    before = _graded_trial("first", dict(ink="11111", paper="11110"))
    after = _graded_trial("repeat", dict(ink="11111", paper="11110"))
    with pytest.raises(ValueError, match="Mismatched"):
        compare_usability(*before, after[0], before[1])
    with pytest.raises(ValueError, match="same cases"):
        compare_usability(*before, *_graded_trial("repeat", dict(ink="11111")))


@pytest.mark.parametrize("changed", [False, True])
def test_review_comparison_cli_rejects_input_drift_and_detects_losses(monkeypatch, capsys, changed):
    import sys

    from Helper_Scripts.Evals import paired_pdf_review, qa_stability

    data = {"a": _graded_trial("a", {"ink": "11111"}), "b": _graded_trial("b", {"ink": "11110"})}
    monkeypatch.setattr(sys, "argv", ["qa_stability", "a", "b", "--grades", "a", "b"])
    monkeypatch.setattr(qa_stability, "observations", lambda p: {"ink": (p.name, p.name if changed else "same", True)})
    monkeypatch.setattr(paired_pdf_review, "review_rows", lambda p: data[p.name][0])
    monkeypatch.setattr(qa_stability, "_read_json", lambda p: data[p.name][1])
    if changed:
        with pytest.raises(SystemExit) as exc:
            qa_stability.main()
        assert exc.value.code == 2
        assert "different generation inputs" in capsys.readouterr().err
    else:
        assert qa_stability.main() == 1
        result = json.loads(capsys.readouterr().out)
        assert result["agreement"] == 1
        assert result["usability"]["lost"] == ["ink"]
