"""Run two saved controls and their example-enhanced children on one frozen split."""

from collections.abc import Callable
from typing import Any

from ..structured_prompts.assembler import StructuredPromptAssemblyError
from .ablation import RENDERER_VERSION, verify_request
from .ablation_evidence import binding, verified_report
from .ablation_scores import VARIANTS, ablation_report
from .comparison_scores import side_outcome
from .held_out_worker import _prepare_execution


def _examples(state: dict, role: str) -> list[dict]:
    """Keep both source digests and the matching parent's training identity."""
    index = 0 if role == "original_examples" else 1
    return [
        {
            **demo,
            "source_task_digest": demo["source_task_digests"][index],
            "optimization_uuid": state["optimization_uuid"],
            "variant": role,
        }
        for demo in state["snapshot"]["demonstrations"]
    ]


def _prompt(state: dict, role: str) -> dict:
    """Use the frozen controls and signatures even if a live source was later edited."""
    source: dict = state["snapshot"]["sources"][role.removesuffix("_examples")]
    if role in ("original", "rewrite"):
        return source
    return {**source, "id": state["variant_ids"][role], "few_shot_examples": _examples(state, role)}


def _signature(snapshot: dict, prompt: dict) -> dict | None:
    signatures: dict[str, dict] = snapshot["signatures"]
    return signatures.get(str(prompt.get("signature_id")))


def availability(db: Any, state: dict, role: str) -> str | None:
    """Check saved content against the measured version without changing history."""
    prompt = _prompt(state, role)
    if not prompt.get("id"):
        return "not_created"
    live = db.get_prompt(prompt["id"])
    if not live or live.get("deleted") or live["project_id"] != state["project_id"]:
        return "unavailable"
    child = role.endswith("_examples")
    if child and live.get("parent_version_id") != state["variant_ids"][role.removesuffix("_examples")]:
        return "source_changed"
    ignored = {"uuid", "name", "version_number", "signature_id"} if child else set()
    if any(live.get(k) != v for k, v in prompt.items() if k not in ignored):
        return "source_changed"
    expected = _signature(state["snapshot"], prompt)
    if bool(expected) != bool(live.get("signature_id")):
        return "source_changed"
    if expected:
        signature = db.get_signature(live["signature_id"])
        if not signature or signature.get("deleted") or signature.get("project_id") != state["project_id"]:
            return "unavailable"
        if any(signature.get(k) != v for k, v in expected.items() if not child or k not in ("id", "uuid", "name")):
            return "source_changed"
    return None


def detail(db: Any, state: dict, stored: dict) -> dict:
    """Compute live availability and partial evidence only for authorized detail."""
    report = stored
    if state["status"] in ("running", "pending"):
        report = ablation_report(state["snapshot"], state["sides"], state["variant_ids"], reason=state["status"])
    variants = {}
    for role, entry in report["variants"].items():
        reason = availability(db, state, role)
        variants[role] = {**entry, "available": reason is None, "unavailable_reason": reason}
    return {**report, "variants": variants}


def decision(db: Any, state: dict, *, lock: bool = False) -> dict:
    """Return the durable decision, retaining the original when a version changed."""
    reason = "source_changed" if any(availability(db, state, role) for role in VARIANTS) else None
    report = verified_report(db, state, terminal=True, reason=reason, lock=lock)
    winner = report["recommended_prompt_id"]
    initial = report["variants"]["original"]["mean"]
    final = next(v["mean"] for v in report["variants"].values() if v["prompt_id"] == winner)
    if report["complete_count"] != report["held_out_count"]:
        initial = final = None
    return {
        "optimized_prompt_id": winner,
        "initial_score": initial,
        "final_score": final,
        "improvement": (final - initial) / initial if initial else None,
        "iterations": 1,
        "final_metrics": {"held_out": report},
    }


def require_live(db: Any, state: dict) -> None:
    """Guard the selected cases, both sources and each copied signature."""
    project = state["project_id"]
    snapshot = state["snapshot"]
    if not db.get_project(project) or not db.bootstrap.owns_cases(project, [int(k) for k in snapshot["cases"]]):
        raise ValueError("A selected case or project is unavailable")
    for pid in state["variant_ids"].values():
        if pid is None:
            continue
        row = db.get_prompt(pid)
        if not row or row["project_id"] != project:
            raise ValueError("A selected prompt is unavailable")
        if row.get("signature_id"):
            signature = db.get_signature(row["signature_id"])
            if not signature or signature["project_id"] != project:
                raise ValueError("A selected signature is unavailable")


def publish(db: Any, state: dict, attempt: tuple[int, str], validate: Callable[[], bool]) -> dict:
    """Re-read all references and scores under the outer Jobs and Studio transaction."""
    if (state["attempt"], state["lease"]) != attempt or not validate():
        raise RuntimeError("Ablation publication lease lost")
    ids = state["variant_ids"]
    with db.bootstrap.selection(
        state["project_id"],
        ids["original"],
        list(map(int, state["snapshot"]["cases"])),
        rewrite_prompt_id=ids["rewrite"],
        child_ids=(ids["original_examples"], ids["rewrite_examples"]),
    ):
        require_live(db, state)
        results = decision(db, state, lock=True)
        if not validate():
            raise RuntimeError("Ablation publication lease lost")
        return results


async def run_ablation(db: Any, optimization_id: int, **options: Any) -> dict:
    """Recover saved versions and rotate the first role across held-out cases."""
    state, data, validate, check_authority, execute = await _prepare_execution(
        db, optimization_id, renderer_version=RENDERER_VERSION, **options
    )
    snapshot = state["snapshot"]
    model = options["model_config"]
    if any(model.get(k) != v for k, v in snapshot["config"]["model_config"].items()):
        raise ValueError("Ablation model configuration changed")
    verified_report(db, state, terminal=False, reason="running")
    ownership = {k: options[k] for k in ("attempt", "lease", "validate_lease")}

    def create(role: str) -> dict:
        validate()
        source = snapshot["sources"][role.removesuffix("_examples")]
        child: dict = db.create_prompt_version(
            source["id"],
            name=f"Experiment {state['optimization_uuid']} {role}",
            change_description="Experimental version with approved examples",
            allow_historical_parent=True,
            frozen_signature=_signature(snapshot, source),
            prompt_format=source.get("prompt_format") or "legacy",
            prompt_schema_version=source.get("prompt_schema_version"),
            prompt_definition=source.get("prompt_definition"),
            system_prompt=source.get("system_prompt"),
            user_prompt=source.get("user_prompt"),
            modules_config=source.get("modules_config"),
            few_shot_examples=_examples(state, role),
        )
        return child

    await check_authority()
    require_live(db, state)
    ids = state["variant_ids"] = db.bootstrap.ablation_children(optimization_id, create=create, **ownership)
    for role in VARIANTS:
        data.prompts[ids[role]] = _prompt(state, role)
    for index, case_id in enumerate(snapshot["preview"]["held_out_ids"]):
        offset = index % len(VARIANTS)
        row = state["sides"][str(case_id)]
        for role in VARIANTS[offset:] + VARIANTS[:offset]:
            if row[role]["outcome"] != "not_run":
                continue
            prompt = data.prompts[ids[role]]
            require_live(db, state)
            try:
                verify_request(snapshot, case_id, role, prompt, _signature(snapshot, prompt))
            except (StructuredPromptAssemblyError, ValueError) as exc:
                await check_authority()
                code = (
                    "prompt_length_limit" if getattr(exc, "code", None) == "prompt_length_limit" else "renderer_changed"
                )
                outcome = {"outcome": "failed", "reason": code, "score": None, "run_id": None}
            else:
                raw = await execute(ids[role], case_id, binding=binding(state, case_id, role))
                outcome = side_outcome(raw)
                if raw.get("grading_failed"):
                    outcome["reason"] = "grading_failed"
                if raw.get("usage"):
                    outcome["usage"] = raw["usage"]
            if not db.checkpoint_bootstrap_side(
                optimization_id, case_id=case_id, side=role, outcome=outcome, **ownership
            ):
                raise RuntimeError("Ablation checkpoint lost its lease")
            row[role] = outcome
    await check_authority()
    return decision(db, state)
