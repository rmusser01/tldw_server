"""Freeze a shared split, reviewed examples and verifiable requests for four Studio variants."""

import hashlib
import json
from collections import defaultdict
from copy import deepcopy

from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import (
    MAX_SNAPSHOT_BYTES as MAX_SNAPSHOT_BYTES,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import (
    PROTOCOL as PROTOCOL,
)

from ...LLM_Calls.adapter_utils import split_system_message
from ..structured_prompts.assembler import (
    StructuredPromptAssemblyError,
    _render_module_messages,
    render_example_messages,
)
from .ablation_config import effective_model_config
from .bootstrap_holdout import (
    _CASE_FIELDS,
    _PROMPT_FIELDS,
    _SIGNATURE_FIELDS,
    _grading_contract,
    _normalized,
    fingerprint,
    prior_training,
)
from .program_evaluator import ProgramEvaluator
from .prompt_executor import PromptExecutor, PromptValidator

RENDERER_VERSION = "studio_ablation_request_v1"
_ROLES = ("original", "rewrite")


def _select(row: dict, fields: tuple[str, ...]) -> dict:
    """Preserve native values and nested insertion order used by the actual renderer."""
    return deepcopy({field: row[field] for field in fields if field in row})


def _revision_bytes(value: object) -> bytes:
    """Encode finite revisions without conflating integer and floating point values."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8")


def _revision_digest(value: object) -> str:
    """Bind the full typed revision independently of paired task fingerprint normalization."""
    return hashlib.sha256(_revision_bytes(value)).hexdigest()


def _charge(remaining: int, value: dict) -> int:
    """Bound incremental preparation and recheck exact serialized bytes at completion."""
    remaining -= len(_revision_bytes(value))
    if remaining < 0:
        raise ValueError("experiment_too_large")
    return remaining


def _sources(original: dict, rewrite: dict, signatures: dict[int, dict]) -> tuple[dict, dict, list[dict]]:
    """Validate live controls and freeze signatures independently of row identity."""
    if original["id"] == rewrite["id"] or not str(original.get("family_uuid") or "").strip():
        raise ValueError("Choose two distinct saved versions in the same family")
    sources = {}
    frozen = {}
    contracts = []
    inherited: list[dict] = []
    for role, prompt in zip(_ROLES, (original, rewrite), strict=True):
        if (
            prompt.get("deleted")
            or prompt["project_id"] != original["project_id"]
            or prompt.get("family_uuid") != original["family_uuid"]
        ):
            raise ValueError("Choose two live versions from one project and family")
        if prompt.get("few_shot_examples") not in (None, [], {}):
            raise ValueError("Choose two example-free saved versions")
        if (prompt.get("prompt_format") or "legacy") not in ("legacy", "structured"):
            raise ValueError("Unsupported prompt renderer")
        sources[role] = _select(prompt, _PROMPT_FIELDS)
        try:
            fields = PromptExecutor.consumed_fields(prompt)
        except ValueError as error:
            raise ValueError("Choose prompts that support example insertion") from error
        signature = {}
        sid = prompt.get("signature_id")
        if sid is not None:
            row = signatures.get(sid)
            if (
                not row
                or row.get("deleted")
                or row["id"] != sid
                or row.get("project_id", prompt["project_id"]) != prompt["project_id"]
            ):
                raise ValueError("A selected signature is unavailable")
            signature = frozen[str(sid)] = _select(row, _SIGNATURE_FIELDS)
        semantics = {
            k: signature.get(k)
            for k in ("input_schema", "output_schema", "instruction", "constraints", "validation_rules")
        }
        modules = prompt.get("modules_config") or []
        rendered_modules = _render_module_messages(modules) if prompt.get("prompt_format") == "structured" else []
        contracts.append((fields, _revision_bytes([semantics, modules, rendered_modules])))
        inherited.extend(prompt.get("inherited_examples") or [])
    if contracts[0] != contracts[1]:
        raise ValueError("Choose versions with compatible inputs, signatures and modules")
    return sources, frozen, inherited


def _request_digest(request: dict) -> str:
    """Match the paired protocol's fingerprint of the provider-visible message split."""
    return fingerprint(split_system_message(request["assembled_messages"]))


def verify_request(snapshot: dict, case_id: int, variant: str, prompt: dict, signature: dict | None) -> dict:
    """Re-render one frozen cell and fail closed on clipping or request divergence."""
    key = str(case_id)
    request = PromptExecutor._build_prompt_request(prompt, signature, snapshot["cases"][key]["inputs"], strict=True)
    if _request_digest(request) != snapshot["request_digests"][key].get(variant):
        raise ValueError("request_changed")
    return request


def _components(pairs: dict[int, tuple[str, str]]) -> list[list[int]]:
    """Union cases on either shared request, including transitive cross-role collisions."""
    parent = {i: i for i in pairs}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[str, int] = {}
    for i, pair in pairs.items():
        for digest in pair:
            parent[root(i)] = root(first.setdefault(digest, i))
    groups = defaultdict(list)
    for i in sorted(pairs):
        groups[root(i)].append(i)
    return list(groups.values())


def _partition(snapshot: dict, problems: dict[int, str], exclusions: list[dict]) -> tuple[list[int], dict]:
    """Choose one representative only when every member agrees on task and eligibility."""
    pairs = {int(k): (v["original"], v["rewrite"]) for k, v in snapshot["request_digests"].items()}
    project_id = snapshot["sources"]["original"]["project_id"]
    aliases = {}
    ranked = []
    for ids in _components(pairs):
        rep = ids[0]
        contracts = {
            _revision_bytes(
                [problems.get(i), snapshot["graders"].get(str(i)), snapshot["cases"][str(i)].get("expected_outputs")]
            )
            for i in ids
        }
        reason = problems.get(rep)
        if any(problems.get(i) == "prior_demonstration" for i in ids):
            reason = "prior_demonstration"
        elif len(contracts) > 1:
            reason = "conflicting_contracts"
        elif len({pairs[i] for i in ids}) > 1:
            reason = "ambiguous_render_collision"
        if reason:
            exclusions.extend({"case_id": i, "reason": reason} for i in ids)
            continue
        if len(ids) > 1:
            aliases[str(rep)] = ids[1:]
        keys = sorted(pairs[rep])
        ranked.append((fingerprint([PROTOCOL, project_id, keys]), keys, rep))
    return [i for _, _, i in sorted(ranked)], aliases


def _prepare(
    snapshot: dict, cases: list[dict], program_enabled: bool, exclusions: list[dict], inherited: list[dict]
) -> dict[int, str]:
    """Keep both request keys even for ungraded cases so collisions remain visible."""
    source = snapshot["sources"]["original"]
    remaining = _charge(MAX_SNAPSHOT_BYTES, snapshot)
    problems = {}
    prior_ids, prior_keys = prior_training(inherited)
    paired_sources = _normalized(snapshot["sources"]) if prior_keys else {}
    paired_signatures = _normalized(snapshot["signatures"]) if prior_keys else {}
    for row in sorted(cases, key=lambda item: item["id"]):
        i = row["id"]
        key = str(i)
        if row.get("deleted") or row["project_id"] != source["project_id"] or key in snapshot["cases"]:
            raise ValueError("Choose distinct live project cases")
        case = snapshot["cases"][key] = _select(row, (*_CASE_FIELDS, "family_uuid"))
        remaining = _charge(remaining, case)
        if not isinstance(case.get("inputs"), dict):
            exclusions.append({"case_id": i, "reason": "invalid_inputs"})
            continue
        mode, reason = _grading_contract(case, program_enabled)
        if case.get("family_uuid") and case["family_uuid"] != source["family_uuid"]:
            reason = "different_family"
        digests = {}
        issue = None
        prior = i in prior_ids
        resolved = None
        for role, prompt in snapshot["sources"].items():
            signature = snapshot["signatures"].get(str(prompt.get("signature_id")))
            if signature and not PromptValidator.validate_test_inputs(case["inputs"], signature)[0]:
                reason = "invalid_inputs"
            try:
                request = PromptExecutor._build_prompt_request(prompt, signature, case["inputs"], strict=True)
                if prior_keys and not prior:
                    # Historic paired tasks used sorted objects and integer-valued floats as ints.
                    paired = PromptExecutor._build_prompt_request(
                        paired_sources[role],
                        paired_signatures.get(str(prompt.get("signature_id"))),
                        _normalized(case["inputs"]),
                        strict=True,
                    )
                    prior = _request_digest(paired) in prior_keys
            except (TypeError, ValueError, KeyError) as error:
                issue = issue or {"case_id": i, "reason": "render_failed"}
                if isinstance(error, StructuredPromptAssemblyError) and error.code == "prompt_length_limit":
                    issue.update(reason=error.code, variant=role)
                continue
            digests[role] = _request_digest(request)
            if role == "original":
                resolved = request["consumed_inputs"]
            elif not issue and resolved != request["consumed_inputs"]:
                reason = "different_effective_inputs"
        if issue:
            exclusions.append(issue)
            continue
        remaining = _charge(remaining, digests)
        snapshot["request_digests"][key] = digests
        if prior or prior_keys.intersection(digests.values()):
            problems[i] = "prior_demonstration"
        elif reason:
            problems[i] = reason
        else:
            snapshot["graders"][key] = mode
    if "python" in snapshot["graders"].values():
        snapshot["program_settings"] = ProgramEvaluator().execution_settings()
    return problems


def _examples(snapshot: dict, training: list[int]) -> list[dict]:
    """Propose only same-family reviewed references, with no hidden grading fields."""
    skipped = []
    selected = snapshot["demonstrations"]
    source = snapshot["sources"]["original"]
    signature = snapshot["signatures"].get(str(source.get("signature_id")))
    for i in training:
        case = snapshot["cases"][str(i)]
        if case.get("grading_mode") != "exact_response" or case.get("family_uuid") != source["family_uuid"]:
            skipped.append({"case_id": i, "reason": "not_reviewed_exact_response"})
        elif len(selected) >= snapshot["config"]["max_examples"]:
            skipped.append({"case_id": i, "reason": "example_limit"})
        else:
            selected.append(
                {
                    "source_case_id": i,
                    "source_task_digests": [snapshot["request_digests"][str(i)][role] for role in _ROLES],
                    "inputs": verify_request(snapshot, i, "original", source, signature)["consumed_inputs"],
                    "outputs": {"response": case["expected_outputs"]["response"]},
                }
            )
    return skipped


def _check_insert(snapshot: dict, held: list[int], exclusions: list[dict]) -> str | None:
    """Require the actual child request to be exactly its control plus the common messages."""
    demos = snapshot["demonstrations"]
    block = render_example_messages(demos)
    for i in held:
        for role, source in snapshot["sources"].items():
            variant = f"{role}_examples"
            signature = snapshot["signatures"].get(str(source.get("signature_id")))
            base = verify_request(snapshot, i, role, source, signature)["assembled_messages"]
            index = next((j for j, msg in enumerate(base) if msg["role"] == "user"), len(base))
            try:
                child = PromptExecutor._build_prompt_request(
                    {**source, "few_shot_examples": demos}, signature, snapshot["cases"][str(i)]["inputs"], strict=True
                )
                if child["assembled_messages"] != [*base[:index], *block, *base[index:]]:
                    raise StructuredPromptAssemblyError("example_insertion_failed", "Example block changed the task")
            except StructuredPromptAssemblyError as error:
                exclusions.append({"case_id": i, "reason": error.code, "variant": variant})
                return error.code
            snapshot["request_digests"][str(i)][variant] = _request_digest(child)
    return None


def freeze_ablation(
    *,
    original: dict,
    rewrite: dict,
    signatures: dict[int, dict],
    cases: list[dict],
    actor: str,
    config: dict,
    program_enabled: bool,
) -> dict:
    """Prepare one reproducible split and approval subject without persistence or provider calls."""
    if not 1 <= len(cases) <= 1000 or config.get("target_metric", "aggregate_score") != "aggregate_score":
        raise ValueError("Choose 1–1000 cases and aggregate_score")
    limit = config.get("max_examples", 3)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Choose an example limit from 1 to 20")
    model = effective_model_config(config.get("model_config"))
    sources, frozen, inherited = _sources(original, rewrite, signatures)
    snapshot: dict = {
        "protocol": PROTOCOL,
        "renderer_version": RENDERER_VERSION,
        "actor": actor,
        "config": {"model_config": model, "target_metric": "aggregate_score", "max_examples": limit},
        "sources": sources,
        "signatures": frozen,
        "cases": {},
        "graders": {},
        "request_digests": {},
        "demonstrations": [],
    }
    exclusions: list[dict] = []
    problems = _prepare(snapshot, cases, program_enabled, exclusions, inherited)
    ranked, aliases = _partition(snapshot, problems, exclusions)
    size = max(2, (len(ranked) + 4) // 5) if len(ranked) >= 3 else 0
    held, training = ranked[:size], ranked[size:] if size else []
    skipped = _examples(snapshot, training)
    demos = snapshot["demonstrations"]
    ids = [demo["source_case_id"] for demo in demos]
    reason = None
    if any(item["reason"] == "prompt_length_limit" for item in exclusions):
        reason = "prompt_length_limit"
    elif not size:
        reason = "insufficient_groups"
    elif not demos:
        reason = "no_eligible_examples"
    else:
        reason = _check_insert(snapshot, held, exclusions)
    revisions = [snapshot["cases"][str(i)] for i in ids]
    preview = {
        **snapshot["config"],
        "protocol": PROTOCOL,
        "initial_prompt_id": original["id"],
        "rewrite_prompt_id": rewrite["id"],
        "ready": reason is None,
        "reason": reason,
        "raw_count": len(cases),
        "eligible_count": len(ranked),
        "held_out_ids": held,
        "held_out_count": size,
        "training_ids": training,
        "training_count": len(training),
        "aliases": aliases,
        "exclusions": sorted(exclusions, key=lambda item: item["case_id"]),
        "example_ids": ids,
        "examples": demos,
        "examples_digest": _revision_digest([demos, revisions]) if not reason else None,
        "skipped_training": skipped,
        "evaluation_count": 4 * size if not reason else 0,
    }
    preview["digest"] = _revision_digest([snapshot, preview])
    snapshot["preview"] = preview
    _charge(MAX_SNAPSHOT_BYTES, snapshot)
    return snapshot
