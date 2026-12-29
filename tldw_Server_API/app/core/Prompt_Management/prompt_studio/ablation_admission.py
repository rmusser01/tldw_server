"""Bind an authorized four-way launch to the exact reviewed split and examples."""

from .ablation import PROTOCOL
from .bootstrap_holdout import fingerprint


class ApprovalError(ValueError):
    """The reviewed request cannot be admitted against the current project data."""


def launch_identity(request: dict) -> str:
    """Scope a receipt to normalized settings, fixed source roles and both confirmations."""
    return fingerprint([PROTOCOL, {**request, "test_case_ids": sorted(request["test_case_ids"])}])


def validate_approval(preview: dict, *, preview_digest: str, approved_examples_digest: str) -> None:
    """Check a freshly locked preview only after ruling out an authorized receipt replay."""
    if preview["ready"] is not True:
        raise ApprovalError("preview_not_ready")
    if preview["digest"] != preview_digest or preview["examples_digest"] != approved_examples_digest:
        raise ApprovalError("preview_changed")
