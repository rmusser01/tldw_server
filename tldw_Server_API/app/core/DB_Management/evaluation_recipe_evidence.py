"""Share recipe evidence on disk while retaining the exact public metadata shape."""

from math import copysign
from typing import Any

# Only entries actually omitted by this writer are restored by the reader.
_SHARED_LISTS = "_recipe_shared_lists_v1"
_REPORT_INPUTS = "recipe_report_inputs"
_CANDIDATE = ("candidate_results", "candidate_results")
_PERSONA = (("target_results", "robustness_results"), ("trace_artifacts", "trace_artifacts"))
_SECTIONS = {
    _REPORT_INPUTS: (_CANDIDATE, *_PERSONA),
    "recipe_report": (("target_results", "robustness_results"),),
}
_CANDIDATE_RECIPES = {
    "embeddings_model_selection",
    "summarization_quality",
    "rag_retrieval_tuning",
    "rag_answer_quality",
}


def _same_json_value(left: Any, right: Any) -> bool:
    """Compare serialized JSON values without allocating a second encoded copy."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json_value(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict):
        return len(left) == len(right) and all(
            isinstance(key, str) and key in right and _same_json_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, float) and left == right == 0.0:
        return copysign(1.0, left) == copysign(1.0, right)
    return bool(left == right)


def compact_recipe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Record exact aliases for duplicate lists; never discard differing or unpaired fields."""
    if _SHARED_LISTS in metadata:
        return metadata
    compact = dict(metadata)
    refs = {}
    for section, fields in _SECTIONS.items():
        original = metadata.get(section)
        if not isinstance(original, dict):
            continue
        shared = []
        for argument, key in fields:
            nested = original.get(argument)
            canonical = metadata.get(key)
            if isinstance(nested, list) and isinstance(canonical, list) and _same_json_value(nested, canonical):
                shared.append(argument)
        if shared:
            compact[section] = {key: value for key, value in original.items() if key not in shared}
            refs[section] = shared
    if refs:
        compact[_SHARED_LISTS] = refs
    return compact


def expand_recipe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Resolve only the aliases the writer recorded, including for direct repository readers."""
    references = metadata.get(_SHARED_LISTS)
    if not isinstance(references, dict):
        return metadata
    public = dict(metadata)
    resolved = False
    for section, fields in _SECTIONS.items():
        names = references.get(section)
        source = public.get(section)
        if not isinstance(names, list) or not isinstance(source, dict):
            continue
        restored = dict(source)
        for argument, key in fields:
            if argument in names and argument not in source and isinstance(public.get(key), list):
                restored[argument] = public[key]
                resolved = True
        public[section] = restored
    if resolved:
        public.pop(_SHARED_LISTS)
    return public


def recover_recipe_evidence(recipe_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Recover interrupted built-in runs that saved evidence in only one location."""
    inputs = metadata.get(_REPORT_INPUTS)
    if not isinstance(inputs, dict):
        return metadata
    if recipe_id == "persona_dialogue_tree_robustness":
        fields: tuple[tuple[str, str], ...] = _PERSONA
    elif recipe_id in _CANDIDATE_RECIPES:
        fields = (_CANDIDATE,)
    else:
        return metadata
    recovered = dict(metadata)
    arguments = dict(inputs)
    for argument, key in fields:
        if isinstance(inputs.get(argument), list):
            recovered.setdefault(key, inputs[argument])
        if isinstance(metadata.get(key), list):
            arguments.setdefault(argument, metadata[key])
    recovered[_REPORT_INPUTS] = arguments
    return recovered
