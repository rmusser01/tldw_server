"""Verify four-way checkpoints against the accepted revision and persisted test runs."""

from typing import Any

from .ablation_scores import VARIANTS, _cell, ablation_report
from .evaluation_evidence import PROTOCOL


def binding(state: dict, case_id: int, role: str) -> dict:
    """Build a server-owned identity without accepting metadata from provider results."""
    return {
        "optimization_uuid": state["optimization_uuid"],
        "protocol": PROTOCOL,
        "variant": role,
        "case_id": case_id,
        "prompt_id": state["variant_ids"][role],
        "preview_digest": state["preview_digest"],
    }


def verify_cell(
    db: Any, state: dict, case_id: int, role: str, cell: dict, seen: set[int], *, run: dict | None = None
) -> None:
    """Require one persisted, matching grade or a bounded non-grade failure."""
    if role not in VARIANTS or not state["variant_ids"].get(role) or cell.get("outcome") not in ("graded", "failed"):
        raise ValueError("Invalid ablation cell")
    checked = _cell(cell, seen, None)
    run_id = checked["run_id"]
    if run_id is None:
        return
    if state.get("provider_succeeded") is not True:
        raise ValueError("Missing provider success")
    if run is None:
        run = db.bootstrap.run_evidence(state["project_id"], {run_id}, lock=True)[run_id]
    if (
        not run
        or run["id"] != run_id
        or run.get("project_id") != state["project_id"]
        or run.get("prompt_id") != state["variant_ids"][role]
        or run.get("test_case_id") != case_id
        or (run.get("scores") or {}).get("protocol") != PROTOCOL
        or (run.get("model_params") or {}).get("ablation") != binding(state, case_id, role)
    ):
        raise ValueError("Invalid ablation run identity")
    if any(type(run["model_params"]["ablation"][key]) is not int for key in ("case_id", "prompt_id")):
        raise ValueError("Invalid ablation run identity")
    score = (run.get("scores") or {}).get("aggregate_score")
    if isinstance(score, bool) or score != checked["score"]:
        raise ValueError("Invalid ablation run score")


def verified_report(db: Any, state: dict, *, terminal: bool, reason: str | None = None, lock: bool = False) -> dict:
    """Rebuild a decision from the complete matrix, including no-inference recovery."""
    snapshot = state["snapshot"]
    preview = snapshot["preview"]
    sides = state["sides"]
    if (
        snapshot.get("protocol") != PROTOCOL
        or state.get("version") != 1
        or snapshot["sources"]["original"]["project_id"] != state["project_id"]
        or state["preview_digest"] != preview["digest"]
        or set(sides) != set(map(str, preview["held_out_ids"]))
        or any(set(row) != set(VARIANTS) for row in sides.values())
    ):
        raise ValueError("Invalid ablation checkpoint")
    report = ablation_report(snapshot, sides, state["variant_ids"], reason=reason)
    ids = {cell["run_id"] for row in sides.values() for cell in row.values() if cell.get("run_id") is not None}
    records = db.bootstrap.run_evidence(state["project_id"], ids, lock=lock)
    seen: set[int] = set()
    for key, row in sides.items():
        for role, cell in row.items():
            if not terminal and cell["outcome"] == "not_run":
                continue
            verify_cell(db, state, int(key), role, cell, seen, run=records.get(cell.get("run_id")))
    if terminal and state.get("provider_succeeded") is not True:
        raise ValueError("No successful inference for ablation")
    return report
