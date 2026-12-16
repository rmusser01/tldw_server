"""Compare first decisions from two fresh fixed-claim runs, without calling a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from Helper_Scripts.Evals.political_pdf_eval_report import (
    _fingerprint,
    _load,
    _path,
    _read_json,
    regression_metrics,
)

Decisions = dict[str, tuple[str, str]]
_JUDGED = {"supported", "unsupported", "contradicted"}


def compare(first: Decisions, second: Decisions) -> dict:
    """Measure approval agreement separately from availability and rejection type."""
    if not first or first.keys() != second.keys():
        raise ValueError("Require the same nonempty case inventory in both runs")
    approved, rejected, relabeled, incomplete = [], [], [], []
    for key, (identity, before) in sorted(first.items()):
        other, after = second[key]
        if identity != other:
            raise ValueError(f"Changed request or fixture for {key}")
        if before not in _JUDGED or after not in _JUDGED:
            incomplete.append(key)
        elif before == after:
            continue
        elif after == "supported":
            approved.append(key)
        elif before == "supported":
            rejected.append(key)
        else:
            relabeled.append(key)
    evaluated = len(first) - len(incomplete)
    flips = len(approved) + len(rejected)
    return {
        "total": len(first), "evaluated_pairs": evaluated, "approval_flips": flips,
        "approval_agreement": (evaluated - flips) / evaluated if evaluated else None,
        "became_approved": approved, "became_rejected": rejected,
        "changed_rejection_label": relabeled, "incomplete": incomplete,
    }


def _first_decisions(root: Path) -> Decisions:
    manifest, _, _, records = _load(root)
    cases = {row["id"]: row for row in manifest["verification_regressions"]}
    expected = {
        f"verification-regression:{model['key']}:{case_id}"
        for model in manifest["config"]["models"] for case_id in cases
    }
    decisions = {}
    for record in records:
        if record["stage"] != "verification_regression" or record["attempt"] != 1:
            continue
        key = record["operation_id"]
        case = cases[record["context"]]
        request = _read_json(_path(root, record["request_path"]))
        body = request["body"]
        identity = _fingerprint([manifest["source_sha256"], manifest["verification_regressions_sha256"],
                                 case, request])
        status = "missing"
        if record.get("http_status") == 200 and record.get("response_path"):
            report = _read_json(_path(root, record["response_path"]))["body"]
            metrics = regression_metrics(report, body, case["expected_statuses"])["strict_verification"]
            if metrics["integrity_valid"] and len(report["findings"]) == 1:
                status = report["findings"][0]["status"]
        decisions[key] = identity, status
    if decisions.keys() != expected:
        raise ValueError("Missing or unexpected first attempts in regression ledger")
    return decisions


def compare_runs(first: Path, second: Path) -> dict:
    """Reject resume, copied ledgers and unmatched inputs before computing agreement."""
    first, second = first.resolve(), second.resolve()
    if _path(first, "attempts.jsonl").read_bytes() == _path(second, "attempts.jsonl").read_bytes():
        raise ValueError("Provide independent runs, not a duplicate ledger")
    return compare(_first_decisions(first), _first_decisions(second))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    result = compare_runs(args.first, args.second)
    print(json.dumps(result, indent=2))
    return int(bool(result["approval_flips"] or result["incomplete"]))


if __name__ == "__main__":
    raise SystemExit(main())
