"""Structural sharing between persisted recipe evidence and public report arguments."""

from typing import Any

# The cached persona report exposes its target list under a different name.
_TARGETS_REFERENCE = {"$ref": "#/robustness_results"}

# Report argument names and their canonical locations in recipe-run metadata.
_EVIDENCE_KEYS = (
    ("candidate_results", "candidate_results"),
    ("target_results", "robustness_results"),
    ("trace_artifacts", "trace_artifacts"),
)


def compact_recipe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep shared evidence once on disk, preserving differing historical values."""
    compact = dict(metadata)
    inputs = compact.get("recipe_report_inputs")
    if isinstance(inputs, dict):
        arguments = dict(inputs)
        for argument, key in _EVIDENCE_KEYS:
            if argument not in arguments:
                continue
            evidence = arguments[argument]
            canonical = compact.setdefault(key, evidence)
            if canonical is evidence or canonical == evidence:
                del arguments[argument]
        compact["recipe_report_inputs"] = arguments

    # Persona reports also expose the original per-target case evidence.
    report = compact.get("recipe_report")
    if isinstance(report, dict) and "target_results" in report and "robustness_results" in compact:
        if report["target_results"] == compact["robustness_results"]:
            compact["recipe_report"] = {**report, "target_results": _TARGETS_REFERENCE}
    return compact


def expand_recipe_metadata(recipe_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Expose the public layout using references to already-deserialized lists."""
    public = dict(metadata)
    inputs = public.get("recipe_report_inputs")
    if isinstance(inputs, dict):
        arguments = dict(inputs)
        fields = _EVIDENCE_KEYS[1:] if recipe_id == "persona_dialogue_tree_robustness" else _EVIDENCE_KEYS[:1]
        for argument, key in fields:
            if key in public:
                arguments.setdefault(argument, public[key])
        public["recipe_report_inputs"] = arguments

    report = public.get("recipe_report")
    if (
        isinstance(report, dict)
        and report.get("target_results") == _TARGETS_REFERENCE
        and "robustness_results" in public
    ):
        public["recipe_report"] = {**report, "target_results": public["robustness_results"]}
    return public
