"""Protocol, provenance and result checks shared by Prompt Studio reads and writes."""

PROTOCOL = "studio_ablation_v1"
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024


def has_training_provenance(example: dict) -> bool:
    """A manual API example has a null source ID. Even a partial digest requires verification."""
    return (
        example.get("source_case_id") is not None or "source_task_digest" in example or "source_task_digests" in example
    )


def held_out_report(snapshot: dict, sides: dict, candidate_id: int | None = None,
                    reason: str | None = None) -> dict:
    """Summarize complete pairs and recommend only from full, strictly improving evidence."""
    preview = snapshot["preview"]
    baseline_id = snapshot["prompt"]["id"]
    report = {key: preview[key] for key in ("protocol", "eligible_count", "target_metric", "model_config")}
    report.update(held_out_count=len(preview["held_out_ids"]), pairs=[], graded_pair_count=0, gained=0,
                  regressed=0, unchanged=0, incomplete=0, failed_side_count=0, not_run_side_count=0,
                  baseline_mean=None, candidate_mean=None, candidate_prompt_id=candidate_id,
                  recommended_prompt_id=baseline_id)
    baseline_scores, candidate_scores = [], []
    missing = {"outcome": "not_run", "score": None, "run_id": None, "reason": reason or "pending"}
    for case_id in preview["held_out_ids"]:
        key = str(case_id)
        pair = {"case_id": case_id, "grader": snapshot["graders"][key]}
        for name in ("baseline", "candidate"):
            side = sides.get(key, {}).get(name, missing)
            if side["outcome"] == "not_run" and reason:
                side = {**side, "reason": reason}
            pair[name] = side
            if side["outcome"] in ("failed", "not_run"):
                report[f"{side['outcome']}_side_count"] += 1
        report["pairs"].append(pair)
        if all(pair[name]["outcome"] == "graded" for name in ("baseline", "candidate")):
            left, right = pair["baseline"]["score"], pair["candidate"]["score"]
            baseline_scores.append(left)
            candidate_scores.append(right)
            report["graded_pair_count"] += 1
            report["gained" if right > left else "regressed" if right < left else "unchanged"] += 1
        else:
            report["incomplete"] += 1

    if not preview["ready"]:
        decision = "insufficient_groups"
    elif report["incomplete"] or not candidate_id:
        decision = reason or ("incomplete_evidence" if candidate_id else "no_usable_examples")
    else:
        report["baseline_mean"] = sum(baseline_scores) / len(baseline_scores)
        report["candidate_mean"] = sum(candidate_scores) / len(candidate_scores)
        # Fully scored checkpoints can still be cancelled or lose authorization.
        if reason is not None:
            decision = reason
        elif report["candidate_mean"] > report["baseline_mean"]:
            decision = "candidate_improved"
            report["recommended_prompt_id"] = candidate_id
        else:
            decision = "tie" if report["candidate_mean"] == report["baseline_mean"] else "candidate_regressed"
    report["decision_reason"] = decision
    return report
