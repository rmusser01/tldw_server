"""Compare independently generated QA decisions without hiding input drift or missing checks."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from Helper_Scripts.Evals.political_pdf_eval_report import _attempt, _fingerprint, _load, _path, _read_json

Observation = tuple[str, str, bool | None]
Summary = tuple[str, tuple[str, ...]]
Observations = dict[str, Observation | tuple[str, str, bool | None, str | None]
                    | tuple[str, str, bool | None, str | None, Summary | None]]


def compare(first: Observations, repeat: Observations) -> dict:
    """Use only same-input, completed pairs for agreement. Keep every planned repeat visible."""
    if not repeat or not repeat.keys() <= first.keys():
        raise ValueError("Require a nonempty subset of the first run")
    changed, incomplete, flips = [], [], []
    changed_drafts, same_draft_flips = [], []
    changed_summaries, changed_citations = [], []
    summaries = 0
    pairs = 0
    for key, observation in sorted(repeat.items()):
        prior = first[key]
        stamp, identity, current = observation[:3]
        previous_stamp, original, before = prior[:3]
        if previous_stamp == stamp:
            raise ValueError("Use independent first attempts, not a copied or resumed ledger")
        if original != identity:
            changed.append(key)
        elif len(observation) == 5 and len(prior) == 5 and observation[4] and prior[4]:
            # A verifier outage cannot erase a completed generation pair.
            summaries += 1
            if observation[4][0] != prior[4][0]:
                changed_summaries.append(key)
            if observation[4][1] != prior[4][1]:
                changed_citations.append(key)
        if before is None or current is None:
            incomplete.append(key)
        elif original == identity:
            pairs += 1
            draft = observation[3] if len(observation) > 3 else None
            previous = prior[3] if len(prior) > 3 else None
            comparable = bool(draft and previous)
            if comparable and draft != previous:
                changed_drafts.append(key)
            if current != before:
                flips.append(key)
                if comparable and draft == previous:
                    same_draft_flips.append(key)
    return {
        "planned": len(repeat), "same_input_decisions": pairs, "different_input": changed,
        "same_input_summaries": summaries, "changed_summaries": changed_summaries,
        "changed_inline_citations": changed_citations,
        "incomplete": incomplete, "approval_changes": flips,
        "changed_drafts": changed_drafts, "same_draft_approval_changes": same_draft_flips,
        "agreement": (pairs - len(flips)) / pairs if pairs else None,
    }


def draft_identity(submitted: dict) -> str:
    """Compare text and literal spans within a matched single-PDF pair, across uploads."""
    evidence = [
        {key: value for key, value in row.items() if key not in {"source_id", "navigation_version"}}
        for row in submitted["evidence"]
    ]
    return _fingerprint([submitted["text"], evidence])


def compare_usability(
    first_rows: list[dict], first_grades: dict, repeat_rows: list[dict], repeat_grades: dict,
) -> dict[str, list[str]]:
    """Count paired review transitions without substituting a repeat for a first answer."""
    from Helper_Scripts.Evals.paired_pdf_review import compare_grades

    compare_grades(first_rows, first_grades)
    compare_grades(repeat_rows, repeat_grades)
    if first_grades.keys() != repeat_grades.keys():
        raise ValueError("Both reviews must cover the same cases")
    labels = {"11": "both", "10": "lost", "01": "gained", "00": "neither"}
    result: dict[str, list[str]] = {label: [] for label in labels.values()}
    for case in sorted(first_grades):
        pair = first_grades[case]["score"][-1] + repeat_grades[case]["score"][-1]
        result[labels[pair]].append(case)
    return result


def observations(root: Path) -> Observations:
    """Read verified model receipts and hash the full prompt including canonical passage order."""
    manifest, cases, _, records = _load(root)
    config = manifest["config"]
    if not config.get("verification", {}).get("required"):
        raise ValueError("Strict verification must be enabled")
    attempts = {row["operation_id"]: row for row in records if row["attempt"] == 1}
    results: Observations = {}
    for model in config["models"]:
        for case_id, case in cases.items():
            for context in config["qa"]["contexts"]:
                key = f"{model['key']}:{case_id}:{context}"
                qa = attempts.get("qa:" + key)
                if not qa or qa["stage"] != "qa":
                    raise ValueError(f"Missing original generation for {key}")
                request = _read_json(_path(root, qa["request_path"]))
                answer = _attempt(root, qa, case, config)
                # The request contains the complete question and ordered evidence.
                # Editorial checklists and historical grades are never sent to the model.
                identity = _fingerprint([manifest["source_sha256"], request["body"],
                                         answer.get("returned_model"), config["verification"]])
                check = attempts.get("qa-verification:" + key)
                summary = None
                if qa.get("http_status") == 200 and answer["metrics"].get("summary_fingerprint"):
                    summary = (answer["metrics"]["summary_fingerprint"], tuple(answer["metrics"]["inline_citations"]))
                decision = None
                draft = None
                if (check and check["stage"] == "qa_verification" and check.get("http_status") == 200
                        and qa.get("http_status") == 200 and answer["metrics"].get("citation_ids_valid")
                        and answer["metrics"].get("completion_not_truncated")):
                    metrics = _attempt(root, check, case, config)["metrics"]["strict_verification"]
                    if metrics.get("integrity_valid") and metrics.get("all_claims_evaluated"):
                        decision = metrics["all_claims_supported"]
                        # Compare what Claims actually received, including cited evidence rows.
                        submitted = _read_json(_path(root, check["request_path"]))["body"]
                        draft = draft_identity(submitted)
                results[key] = (datetime.fromisoformat(qa["utc_time"]).isoformat(), identity, decision, draft, summary)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--grades", type=Path, nargs=2, metavar=("FIRST", "REPEAT"),
                        help="Compare two complete paired_pdf_review grade files on matched inputs")
    args = parser.parse_args()
    result = compare(observations(args.first.resolve()), observations(args.repeat.resolve()))
    if args.grades:
        from Helper_Scripts.Evals.paired_pdf_review import review_rows

        if result["different_input"]:
            parser.error("Cannot compare usability on different generation inputs")
        result["usability"] = compare_usability(
            review_rows(args.first.resolve()), _read_json(args.grades[0]),
            review_rows(args.repeat.resolve()), _read_json(args.grades[1]),
        )
    print(json.dumps(result, indent=2))
    return int(result["agreement"] != 1 or bool(result["different_input"] or result["incomplete"])
               or bool(result.get("usability", {}).get("lost")))


if __name__ == "__main__":
    raise SystemExit(main())
