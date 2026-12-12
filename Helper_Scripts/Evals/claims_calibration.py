"""Prepare blinded Claims review sheets and score saved verifier receipts offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from Helper_Scripts.Evals.political_pdf_eval_report import _fingerprint

SPLITS = ("tuning", "held_out")
LABELS = ("supported", "contradicted", "insufficient_evidence")
VERDICTS = {"supported": "supported", "contradicted": "contradicted", "unsupported": "insufficient_evidence"}
CSV_FIELDS = ("case_id", "case_sha256", "label", "reviewer", "notes")
EMPTY_CONTEXT = hashlib.sha256(b"").hexdigest()


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError(f"Unsupported schema in {path.name}")
    return value


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _key(source: str, text: str, evidence: list[dict]) -> tuple:
    return source, text, tuple(sorted((item["id"], item["quote"]) for item in evidence))


def _literal(text: str) -> str:
    # Indent source text so its markup and links stay literal in Markdown viewers.
    return "\n".join("    " + line for line in text.split("\n"))


def _write_review(directory: Path, cases: list[dict]) -> None:
    directory.mkdir(mode=0o700)
    lines = [
        "# Review citation support", "",
        "Judge each claim using only the cited passages and any source context shown. Check who acts, "
        "whether an action is proposed or already in effect, and whether dates, quantities and conditions agree.",
        "",
        "- `supported`: The passages support the entire claim.",
        "- `contradicted`: The passages explicitly conflict with a material part of the claim.",
        "- `insufficient_evidence`: A material part lacks support or the passages are ambiguous.",
        "",
        "Enter one label and your reviewer name or alias in `labels.csv`. Notes are optional. "
        "Leave a label blank if you skip a case. Use the case ID to find its row.",
    ]
    for case in cases:
        lines.extend(["", f"## {case['case_id']}", "", "Document", "", _literal(case["title"]),
                      "", "Claim", "", _literal(case["text"])])
        for item in case["evidence"]:
            location = f" · PDF page {item['page']}" if "page" in item else ""
            lines.extend(["", f"Passage {item['id']}{location}", "", _literal(item["quote"])])
            if item.get("attribution_context"):
                lines.extend(["", "Source context attached to this passage", "",
                              _literal(item["attribution_context"])])
    (directory / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (directory / "labels.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({key: case[key] for key in CSV_FIELDS[:2]} for case in cases)


def prepare(spec: Path, directory: Path) -> dict:
    """Freeze reviewed inputs by document identity and create blank reviewer sheets."""
    from Helper_Scripts.Evals.run_political_pdf_eval import fields, load_verification_calibration

    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _units

    corpus = _json(spec)
    fields(corpus, "schema_version documents")
    if not isinstance(corpus.get("documents"), list) or not corpus["documents"]:
        raise ValueError("Corpus requires at least one document")
    cases = []
    ids, source_hashes, inputs = set(), set(), set()
    for document in corpus["documents"]:
        fields(document, "id title split source_pdf fixture")
        doc_id, title, split = (document.get(key) for key in ("id", "title", "split"))
        if not isinstance(doc_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", doc_id) or doc_id in ids:
            raise ValueError("Document IDs must be unique and path-safe")
        if split not in SPLITS or not isinstance(title, str) or not title.strip():
            raise ValueError("Document requires a title and a tuning or held_out split")
        ids.add(doc_id)
        with (spec.parent / document["source_pdf"]).open("rb") as source:
            source_hash = hashlib.file_digest(source, "sha256").hexdigest()
        if source_hash in source_hashes:
            raise ValueError("A source fingerprint can appear only once in the corpus")
        source_hashes.add(source_hash)
        fixture = spec.parent / document["fixture"]
        config = {"source": {"sha256": source_hash},
                  "verification_calibration": {"path": str(fixture), "sha256": hashlib.sha256(fixture.read_bytes()).hexdigest()}}
        samples, _ = load_verification_calibration(config)
        for sample in samples:
            finding_text = _units(sample["text"], 1)[0]["text"]
            key = _key(source_hash, finding_text, sample["evidence"])[1:]
            if key in inputs:
                raise ValueError("Repeated claim and cited passages in the corpus")
            inputs.add(key)
            case = {"case_id": f"{doc_id}/{sample['id']}", "title": title, "split": split,
                    "source_sha256": source_hash, "text": sample["text"], "finding_text": finding_text,
                    "evidence": sample["evidence"]}
            cases.append({**case, "case_sha256": _fingerprint(case)})
    batch = {"schema_version": 1, "cases": cases}
    batch["batch_sha256"] = _fingerprint(batch)
    directory.mkdir(mode=0o700, parents=True)
    (directory / "batch.json").write_text(json.dumps(batch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in SPLITS:
        selected = [case for case in cases if case["split"] == split]
        if selected:
            _write_review(directory / split, selected)
    return batch


def _read_labels(path: Path, cases: list[dict]) -> dict[str, str]:
    expected = {case["case_id"]: case["case_sha256"] for case in cases}
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError("Unexpected label sheet columns")
        for row in reader:
            case_id = row["case_id"]
            if (case_id not in expected or row["case_sha256"] != expected[case_id]
                    or case_id in labels or None in row or any(value is None for value in row.values())):
                raise ValueError("Missing, duplicate, or stale label fingerprint")
            label = row["label"].strip()
            if label and (label not in LABELS or not row["reviewer"].strip()):
                raise ValueError("A verdict requires a valid human label and reviewer")
            labels[case_id] = label
    if labels.keys() != expected.keys():
        raise ValueError("The label sheet must include each case in the selected split")
    return labels


def _prediction(row: dict, case: dict) -> tuple[str, str | None]:
    if row["receipt"].get("integrity_valid") is not True or row.get("row_sha256") != _fingerprint(
            {key: value for key, value in row.items() if key not in ("row_sha256", "agent_review", "human_review")}):
        return "invalid_receipt", None
    expected = {item["id"]: item for item in case["evidence"]}
    for source in row["sources"]:
        item = expected[source["id"]]
        saved = source.get("receipt_evidence") or {}
        if (source.get("status") != "resolved" or saved.get("text_sha256") != _sha(item["quote"])
                or (saved.get("attribution_context_sha256") or EMPTY_CONTEXT) != _sha(item.get("attribution_context", ""))
                or any(saved.get(key) != item[key] for key in ("start_char", "end_char") if key in item)):
            return "evidence_changed", None
    verdict = VERDICTS.get(row["automated_finding"]["status"])
    return ("evaluated", verdict) if verdict else ("not_evaluated", None)


def _predictions(runs: list[Path], cases: list[dict]) -> dict:
    lookup = {_key(case["source_sha256"], case["finding_text"], case["evidence"]): case for case in cases}
    by_candidate = defaultdict(lambda: defaultdict(dict))
    for run in runs:
        packet = _json(run / "semantic-review.json")
        source = packet.get("source_sha256")
        for item in packet["items"]:
            for row in item.get("finding_reviews", []):
                kind = row["target"]["kind"]
                if kind == "overview" and item.get("overview_attempt_status") != "available":
                    continue
                if kind not in {"overview", "chapters", "batches", "qa_verification", "verification_calibration"} or row["attempt"] != 1:
                    continue
                case = lookup.get(_key(source, row["text"], row["sources"]))
                if not case or row["run_identity"]["source_sha256"] != source:
                    continue
                receipt = row["receipt"]
                candidate = receipt["provider"], receipt["model"], row["run_identity"]["git_sha"]
                if any(not isinstance(value, str) or not value for value in candidate):
                    continue
                by_candidate[candidate][case["case_id"]][row["row_sha256"]] = _prediction(row, case)
    return by_candidate


def _rate(successes: int, total: int) -> dict:
    """Return the observed rate and Wilson 95% interval when computable."""
    result = {"numerator": successes, "denominator": total, "rate": None, "interval_95": None}
    if total:
        rate, z = successes / total, 1.96
        scale = 1 + z**2 / total
        center = (rate + z**2 / (2 * total)) / scale
        margin = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / scale
        result.update(rate=rate, interval_95=[max(0, center - margin), min(1, center + margin)])
    return result


def _candidate_report(identity: tuple, predictions: dict, labels: dict[str, str]) -> dict:
    counts = dict.fromkeys(("true_support", "false_support", "true_rejection", "false_rejection", "unscored"), 0)
    confusion = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    cases = []
    consistency = dict.fromkeys(("agreement", "disagreement", "incomplete"), 0)
    for case, label in labels.items():
        comparison = None
        matches = predictions.get(case, {})
        if not matches:
            status, verdict = "missing_receipt", None
        elif len(matches) == 1:
            status, verdict = next(iter(matches.values()))
        else:
            status, verdict = "ambiguous_receipts", None
            verdicts = {value for _, value in matches.values()}
            if None in verdicts:
                comparison = "incomplete"
            else:
                comparison = "agreement" if len(verdicts) == 1 else "disagreement"
            consistency[comparison] += 1
        if label:
            if verdict:
                confusion[label][verdict] += 1
                human_support = label == "supported"
                machine_support = verdict == "supported"
                category = ("true" if machine_support == human_support else "false")
                category += "_support" if machine_support else "_rejection"
                counts[category] += 1
            else:
                counts["unscored"] += 1
        cases.append({"case_id": case, "human_label": label or None, "verifier_label": verdict,
                      "status": status, "consistency": comparison, "receipt_rows": sorted(matches)})
    return {"provider": identity[0], "model": identity[1], "runner_git_sha": identity[2], "counts": counts,
            "true_positive_rate": _rate(counts["true_support"], counts["true_support"] + counts["false_rejection"]),
            "true_negative_rate": _rate(counts["true_rejection"], counts["true_rejection"] + counts["false_support"]),
            "confusion": confusion, "consistency": consistency, "cases": cases}


def score(directory: Path, split: str, label_path: Path, runs: list[Path]) -> dict:
    """Score one split against exact saved evidence and independently entered labels."""
    batch = _json(directory / "batch.json")
    if batch.pop("batch_sha256", None) != (batch_hash := _fingerprint(batch)):
        raise ValueError("Review batch fingerprint changed")
    cases = [case for case in batch["cases"] if case["split"] == split]
    if not cases:
        raise ValueError("No cases in the selected split")
    labels = _read_labels(label_path, cases)
    candidates = [_candidate_report(identity, predictions, labels)
                  for identity, predictions in sorted(_predictions(runs, cases).items())]
    labeled = sum(bool(label) for label in labels.values())
    complete = labeled == len(cases) and bool(candidates) and all(c["counts"]["unscored"] == 0 for c in candidates)
    status = "awaiting_human_labels" if not labeled else ("complete" if complete else "incomplete")
    return {"schema_version": 1, "batch_sha256": batch_hash, "split": split, "status": status, "complete": complete,
            "documents": len({case["source_sha256"] for case in cases}), "cases": len(cases),
            "labeled": labeled, "candidates": candidates}


def main(argv: list[str] | None = None) -> int:
    """Expose the offline prepare and score commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--spec", type=Path, required=True)
    create.add_argument("--out-dir", type=Path, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--review-dir", type=Path, required=True)
    evaluate.add_argument("--split", choices=SPLITS, required=True)
    evaluate.add_argument("--labels", type=Path)
    evaluate.add_argument("--run-dir", action="append", type=Path, default=[])
    evaluate.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            batch = prepare(args.spec, args.out_dir)
            print(json.dumps({"cases": len(batch["cases"]), "review_dir": str(args.out_dir)}))
            return 0
        labels = args.labels or args.review_dir / args.split / "labels.csv"
        report = score(args.review_dir, args.split, labels, args.run_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return int(args.require_complete and not report["complete"])
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Claims calibration stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
