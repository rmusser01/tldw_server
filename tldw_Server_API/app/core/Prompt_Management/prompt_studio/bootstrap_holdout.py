"""Freeze provider-visible Studio tasks and partition distinct grading representatives."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from typing import Any

from tldw_Server_API.app.core.LLM_Calls.adapter_utils import split_system_message
from tldw_Server_API.app.core.Prompt_Management.structured_prompts import StructuredPromptAssemblyError

from .program_evaluator import ProgramEvaluator
from .prompt_executor import PromptExecutor

PROTOCOL = "bootstrap_holdout_v1"
RENDERER_VERSION = "studio_request_v1"
_PROMPT_FIELDS = (
    "id",
    "uuid",
    "project_id",
    "family_uuid",
    "signature_id",
    "name",
    "version_number",
    "system_prompt",
    "user_prompt",
    "prompt_format",
    "prompt_schema_version",
    "prompt_definition",
    "few_shot_examples",
    "modules_config",
)
_SIGNATURE_FIELDS = (
    "id",
    "uuid",
    "project_id",
    "name",
    "input_schema",
    "output_schema",
    "instruction",
    "constraints",
    "validation_rules",
)
_CASE_FIELDS = ("id", "uuid", "project_id", "name", "description", "inputs", "expected_outputs", "grading_mode")


def _normalized(value: Any) -> Any:
    """Normalize numeric spellings and recursively order JSON object properties."""
    if isinstance(value, dict):
        return {k: _normalized(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def canonical_bytes(value: Any) -> bytes:
    """Encode finite JSON with stable key order and no insignificant whitespace."""
    return json.dumps(
        _normalized(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def fingerprint(value: Any) -> str:
    """Produce a stable digest of JSON request or snapshot data."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _grading_contract(case: dict, program_enabled: bool) -> tuple[str | None, str | None]:
    expected = case.get("expected_outputs") or {}
    inputs = case.get("inputs") or {}
    if not isinstance(inputs, dict) or not isinstance(expected, dict):
        return None, "invalid_grading_contract"
    mode = case.get("grading_mode")
    if mode == "human_review":
        return None, "human_review"
    runner = expected.get("runner") or expected.get("_runner") or inputs.get("runner") or inputs.get("_runner")
    if runner and not mode:
        if str(runner).lower() != "python":
            return None, "unsupported_grader"
        return ("python", None) if program_enabled else (None, "program_evaluation_disabled")
    if mode not in (None, "exact_response"):
        return None, "unsupported_grader"
    if not isinstance(expected.get("response"), str) or not expected["response"].strip():
        return None, "missing_expectation"
    return mode or "response_overlap", None


def has_training_provenance(example: dict) -> bool:
    """A manual API example has a null source ID. Even a partial digest requires verification."""
    return (
        example.get("source_case_id") is not None or "source_task_digest" in example or "source_task_digests" in example
    )


class IncompleteTrainingProvenance(ValueError):
    """A measured example lacks enough evidence for a safe new partition."""


def prior_training(examples: list[dict]) -> tuple[set[int], set[str]]:
    """Collect case identity and both generations of recorded task fingerprints."""
    ids: set[int] = set()
    tasks: set[str] = set()
    for example in examples:
        if (
            not isinstance(example, dict)
            or type(example.get("source_case_id")) is not int
            or example["source_case_id"] <= 0
        ):
            raise IncompleteTrainingProvenance("Incomplete training provenance")
        ids.add(example["source_case_id"])
        pair = example.get("source_task_digests", [])
        if not isinstance(pair, list) or ("source_task_digests" in example and len(pair) != 2):
            raise IncompleteTrainingProvenance("Incomplete training provenance")
        digests = [*pair]
        if "source_task_digest" in example:
            digests.append(example["source_task_digest"])
        if not digests or not all(isinstance(d, str) and re.fullmatch("[a-f0-9]{64}", d) for d in digests):
            raise IncompleteTrainingProvenance("Incomplete training provenance")
        tasks.update(digests)
    return ids, tasks


def build_bootstrap_preview(
    snapshot: dict, exclusions: list[dict], prior_examples: list[dict], *, native_tasks: dict[int, str] | None = None
) -> dict:
    """Group equal provider requests, exclude disagreement, and split one vote per group."""
    groups: dict[bytes, list[int]] = defaultdict(list)
    for key in snapshot["graders"]:
        system, messages = split_system_message(snapshot["messages"][key])
        groups[canonical_bytes({"system_message": system, "messages": messages})].append(int(key))

    aliases = {}
    ranked = []
    project_id = snapshot["prompt"]["project_id"]
    prior_ids, prior_tasks = prior_training(prior_examples)
    prior_ids.update(i for i, task in (native_tasks or {}).items() if task in prior_tasks)
    for request, ids in groups.items():
        ids.sort()
        if prior_ids.intersection(ids) or any(snapshot["task_digests"][str(i)] in prior_tasks for i in ids):
            exclusions.extend({"case_id": i, "reason": "prior_demonstration"} for i in ids)
            continue
        contracts = {
            canonical_bytes([snapshot["graders"][str(i)], snapshot["cases"][str(i)]["expected_outputs"]]) for i in ids
        }
        if len(contracts) > 1:
            exclusions.extend({"case_id": i, "reason": "conflicting_contracts"} for i in ids)
            continue
        if len(ids) > 1:
            aliases[str(ids[0])] = ids[1:]
        rank = fingerprint([PROTOCOL, project_id, json.loads(request)])
        ranked.append((rank, request, ids[0]))
    representatives = [i for _, _, i in sorted(ranked)]
    held_out_size = min(len(representatives), max(2, math.ceil(len(representatives) / 5)))
    preview = {
        "protocol": PROTOCOL,
        "ready": len(ranked) >= 3,
        "raw_count": len(snapshot["cases"]),
        "eligible_count": len(ranked),
        "held_out_count": held_out_size,
        "training_count": len(representatives) - held_out_size,
        "held_out_ids": representatives[:held_out_size],
        "training_ids": representatives[held_out_size:],
        "aliases": aliases,
        "exclusions": sorted(exclusions, key=lambda item: item["case_id"]),
        "target_metric": snapshot["config"].get("target_metric") or "aggregate_score",
        "model_config": snapshot["config"].get("model_config") or {},
    }
    preview["digest"] = fingerprint([snapshot, preview])
    return preview


def freeze_bootstrap(
    *, prompt: dict, signature: dict | None, cases: list[dict], actor: str, config: dict, program_enabled: bool
) -> dict:
    """Freeze effective source data, rendered messages, grading contracts and membership."""

    def select(record: dict, fields: tuple[str, ...]) -> dict:
        selected: dict = _normalized({field: record[field] for field in fields if field in record})
        return selected

    snapshot: dict = {
        "renderer_version": RENDERER_VERSION,
        "protocol": PROTOCOL,
        "actor": actor,
        "config": config,
        "prompt": select(prompt, _PROMPT_FIELDS),
        "signature": select(signature, _SIGNATURE_FIELDS) if signature else None,
        "cases": {},
        "graders": {},
        "task_digests": {},
        "messages": {},
    }
    examples = snapshot["prompt"].get("few_shot_examples") or []
    prior_examples = [e for e in examples if isinstance(e, dict) and has_training_provenance(e)]
    prior_examples.extend(prompt.get("inherited_examples") or [])
    task_prompt = snapshot["prompt"]
    if prior_examples:
        # Strip measured demonstrations only for recognizing previously seen tasks across rounds.
        task_prompt = {**task_prompt, "few_shot_examples": [e for e in examples if e not in prior_examples]}
    native_tasks = {}
    exclusions = []
    for row in sorted(cases, key=lambda item: item["id"]):
        key = str(row["id"])
        case = snapshot["cases"][key] = select(row, _CASE_FIELDS)
        mode, reason = _grading_contract(case, program_enabled)
        metric = config.get("target_metric") or "aggregate_score"
        if mode and metric not in ("aggregate_score", "accuracy") and not (mode == "python" and metric == "reward"):
            mode, reason = None, "unsupported_metric"
        if mode:
            try:
                request = PromptExecutor._build_prompt_request(
                    snapshot["prompt"], snapshot["signature"], case["inputs"]
                )
                task = (
                    PromptExecutor._build_prompt_request(task_prompt, snapshot["signature"], case["inputs"])
                    if prior_examples
                    else request
                )
                # Four-way examples preserve native numbers and object order. Also check that
                # rendering without changing paired execution or its persisted fingerprints.
                if prior_examples:
                    native = PromptExecutor._build_prompt_request(
                        {**prompt, "few_shot_examples": task_prompt["few_shot_examples"]}, signature, row["inputs"]
                    )
                    native_tasks[row["id"]] = fingerprint(split_system_message(native["assembled_messages"]))
                snapshot["task_digests"][key] = fingerprint(split_system_message(task["assembled_messages"]))
                snapshot["messages"][key] = request["assembled_messages"]
                snapshot["graders"][key] = mode
            except (StructuredPromptAssemblyError, ValueError, TypeError, KeyError):
                reason = "render_failed"
        if reason:
            exclusions.append({"case_id": row["id"], "reason": reason})
    if "python" in snapshot["graders"].values():
        snapshot["program_settings"] = ProgramEvaluator().execution_settings()
    snapshot["preview"] = build_bootstrap_preview(snapshot, exclusions, prior_examples, native_tasks=native_tasks)
    return snapshot
