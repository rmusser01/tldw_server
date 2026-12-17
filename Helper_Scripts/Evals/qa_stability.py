"""Compare independently generated QA decisions without hiding input drift or missing checks."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from Helper_Scripts.Evals.political_pdf_eval_report import _attempt, _fingerprint, _load, _path, _read_json

Observations = dict[str, tuple[str, str, bool | None]]


def compare(first: Observations, repeat: Observations) -> dict:
    """Use only same-input, completed pairs for agreement. Keep every planned repeat visible."""
    if not repeat or not repeat.keys() <= first.keys():
        raise ValueError("Require a nonempty subset of the first run")
    changed, incomplete, flips = [], [], []
    pairs = 0
    for key, (stamp, identity, current) in sorted(repeat.items()):
        previous_stamp, original, before = first[key]
        if previous_stamp == stamp:
            raise ValueError("Use independent first attempts, not a copied or resumed ledger")
        if original != identity:
            changed.append(key)
        if before is None or current is None:
            incomplete.append(key)
        elif original == identity:
            pairs += 1
            if current != before:
                flips.append(key)
    return {
        "planned": len(repeat), "same_input_decisions": pairs, "different_input": changed,
        "incomplete": incomplete, "approval_changes": flips,
        "agreement": (pairs - len(flips)) / pairs if pairs else None,
    }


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
                identity = _fingerprint([manifest["source_sha256"], case, request["body"],
                                         answer.get("returned_model"), config["verification"]])
                check = attempts.get("qa-verification:" + key)
                decision = None
                if (check and check["stage"] == "qa_verification" and check.get("http_status") == 200
                        and qa.get("http_status") == 200 and answer["metrics"].get("citation_ids_valid")
                        and answer["metrics"].get("completion_not_truncated")):
                    metrics = _attempt(root, check, case, config)["metrics"]["strict_verification"]
                    if metrics.get("integrity_valid") and metrics.get("all_claims_evaluated"):
                        decision = metrics["all_claims_supported"]
                results[key] = (datetime.fromisoformat(qa["utc_time"]).isoformat(), identity, decision)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    result = compare(observations(args.first.resolve()), observations(args.repeat.resolve()))
    print(json.dumps(result, indent=2))
    return int(result["agreement"] != 1 or bool(result["different_input"] or result["incomplete"]))


if __name__ == "__main__":
    raise SystemExit(main())
