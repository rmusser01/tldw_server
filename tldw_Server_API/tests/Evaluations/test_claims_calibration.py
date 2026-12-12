"""Offline contracts for blinded Claims review and receipt scoring."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
from Helper_Scripts.Evals.claims_calibration import prepare, score
from Helper_Scripts.Evals.political_pdf_eval_report import _fingerprint

pytestmark = pytest.mark.unit


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _spec(root: Path, *, duplicate_source: bool = False) -> Path:
    documents = []
    for key, split in (("project", "tuning"), ("other", "held_out")):
        pdf = root / f"{key}.pdf"
        pdf.write_bytes(b"project" if duplicate_source else key.encode())
        fixture = _write_json(root / f"{key}.json", {
            "schema_version": 1,
            "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
            "cases": [
                {"id": f"claim-{i}", "text": f"The {key} proposal applies to topic {i} [P1].",
                 "evidence": [{"id": "P1", "quote": f"The proposal discusses topic {i}.", "page": i,
                               **({"attribution_context": "Author: Smith"} if i == 1 else {})}]}
                for i in range(1, 6)
            ],
        })
        documents.append({"id": key, "title": key.capitalize(), "split": split,
                          "source_pdf": pdf.name, "fixture": fixture.name})
    return _write_json(root / "corpus.json", {"schema_version": 1, "documents": documents})


def _load_labels(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _label(path: Path, labels: list[str]) -> None:
    rows = _load_labels(path)
    for row, label in zip(rows, labels, strict=True):
        row.update(label=label, reviewer="Reviewer A" if label else "")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(root: Path, review: Path, statuses: list[str], *, stale_context: bool = False) -> Path:
    root.mkdir()
    batch = json.loads((review / "batch.json").read_text())
    rows = []
    for case, status in zip((case for case in batch["cases"] if case["split"] == "tuning"), statuses, strict=True):
        evidence = case["evidence"][0]
        digest = hashlib.sha256(evidence["quote"].encode()).hexdigest()
        context = evidence.get("attribution_context", "") if not stale_context else ""
        saved = {"text_sha256": digest}
        if context:
            saved["attribution_context_sha256"] = hashlib.sha256(context.encode()).hexdigest()
        row = {
            "target": {"kind": "overview"},
            "text": case["text"].removesuffix("."),
            "evidence_ids": ["P1"],
            "sources": [{"id": "P1", "status": "resolved", "quote": evidence["quote"],
                         "receipt_evidence": saved}],
            "automated_finding": {"status": status},
            "receipt": {"integrity_valid": True, "provider": "openai", "model": "exact-model"},
            "run_identity": {"source_sha256": case["source_sha256"], "git_sha": "a" * 40},
            "attempt": 1,
        }
        row.update(row_sha256=_fingerprint(row), agent_review={"decision": "supported"}, human_review=None)
        rows.append(row)
    _write_json(root / "semantic-review.json", {
        "schema_version": 1, "source_sha256": rows[0]["run_identity"]["source_sha256"],
        "items": [{"overview_attempt_status": "available", "stage": "summary", "finding_reviews": rows}],
    })
    return root


def test_review_sheets_are_blinded_and_split_by_document(tmp_path):
    directory = tmp_path / "review"
    prepare(_spec(tmp_path), directory)

    text = (directory / "tuning" / "review.md").read_text()
    assert "The project proposal applies" in text and "Author: Smith" in text
    assert "The other proposal applies" not in text
    assert "automated_finding" not in text
    rows = _load_labels(directory / "tuning" / "labels.csv")
    assert len(rows) == 5 and all(not row["label"] and not row["reviewer"] for row in rows)
    with pytest.raises(FileExistsError):
        prepare(tmp_path / "corpus.json", directory)


def test_prepare_rejects_same_source_across_splits(tmp_path):
    with pytest.raises(ValueError, match="source fingerprint"):
        prepare(_spec(tmp_path, duplicate_source=True), tmp_path / "review")


def test_scoring_reports_false_accepts_false_rejects_and_abstentions(tmp_path):
    directory = tmp_path / "review"
    prepare(_spec(tmp_path), directory)
    labels = directory / "tuning" / "labels.csv"
    _label(labels, ["supported", "supported", "contradicted", "insufficient_evidence", "supported"])
    run = _run(tmp_path / "candidate", directory, ["supported", "unsupported", "supported", "unsupported", "error"])

    report = score(directory, "tuning", labels, [run])
    candidate, = report["candidates"]
    assert candidate["counts"] == {
        "true_support": 1, "false_support": 1, "true_rejection": 1, "false_rejection": 1, "unscored": 1,
    }
    assert candidate["true_positive_rate"]["rate"] == candidate["true_negative_rate"]["rate"] == 0.5
    assert candidate["true_negative_rate"]["denominator"] == 2
    assert candidate["cases"][-1]["status"] == "not_evaluated"
    assert not report["complete"]


def test_scoring_keeps_blank_human_labels_and_detects_context_drift(tmp_path):
    directory = tmp_path / "review"
    prepare(_spec(tmp_path), directory)
    labels = directory / "tuning" / "labels.csv"
    run = _run(tmp_path / "candidate", directory, ["supported"] * 5, stale_context=True)

    report = score(directory, "tuning", labels, [run])
    assert report["status"] == "awaiting_human_labels"
    assert report["candidates"][0]["true_positive_rate"]["rate"] is None
    _label(labels, ["supported", "", "", "", ""])
    report = score(directory, "tuning", labels, [run])
    assert report["candidates"][0]["cases"][0]["status"] == "evidence_changed"


def test_score_rejects_labels_for_another_frozen_sheet(tmp_path):
    directory = tmp_path / "review"
    prepare(_spec(tmp_path), directory)
    labels = directory / "tuning" / "labels.csv"
    rows = labels.read_text()
    first = _load_labels(labels)[0]
    labels.write_text(rows.replace(first["case_sha256"], "0" * 64), encoding="utf-8")
    with pytest.raises(ValueError, match="label fingerprint"):
        score(directory, "tuning", labels, [])


def test_repeated_receipts_expose_flips_without_overwriting_first_verdict(tmp_path: Path) -> None:
    """Ambiguous predictions remain unscored and exact duplicates do not count twice."""
    directory = tmp_path / "review"
    prepare(_spec(tmp_path), directory)
    labels = directory / "tuning" / "labels.csv"
    _label(labels, ["supported"] * 5)
    first = _run(tmp_path / "first", directory, ["supported"] * 5)
    repeat = _run(tmp_path / "repeat", directory, ["unsupported", "error", "supported", "supported", "supported"])
    candidate, = score(directory, "tuning", labels, [first, repeat, first])["candidates"]
    assert candidate["consistency"] == {"agreement": 0, "disagreement": 1, "incomplete": 1}
    assert candidate["cases"][0]["consistency"] == "disagreement"
    assert candidate["cases"][1]["consistency"] == "incomplete"
    assert candidate["counts"]["unscored"] == 2
