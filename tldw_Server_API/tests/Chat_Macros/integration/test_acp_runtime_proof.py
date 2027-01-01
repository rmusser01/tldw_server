"""Fail-closed contracts for the Chat Macros ACP runtime proof gate."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
    is_macro_runtime_eligible,
)

_SYNTHETIC_IDENTITY = {
    "profile_key": "opencode",
    "agent_version": "1.15.7",
    "runner_version": "0.1.0",
    "backend": "acp_downstream",
}
_SYNTHETIC_CONFIG = {**_SYNTHETIC_IDENTITY, "config_fingerprint": "config-v1"}


def _synthetic_profile(**changes: object) -> MacroRuntimeProfile:
    values: dict[str, object] = {
        **_SYNTHETIC_IDENTITY,
        "launch_fingerprint": build_launch_fingerprint(**_SYNTHETIC_CONFIG),
        "proof_ref": "reviewed-evidence-1",
        "verified_checks": REQUIRED_CHECKS,
    }
    values.update(changes)
    return MacroRuntimeProfile(**values)


def test_eligibility_rejects_snapshot_hint() -> None:
    assert is_macro_runtime_eligible(None, build_launch_fingerprint(**_SYNTHETIC_CONFIG)) is False


@pytest.mark.parametrize(
    "missing_check",
    sorted(
        {
            "cross_process_control",
            "prompt_only",
            "process_io_isolation",
            "egress_isolation",
            "turn_barrier",
            "history_bootstrap",
            "scoped_teardown",
            "owner_loss",
            "parent_isolation",
        }
    ),
)
def test_eligibility_rejects_each_missing_proof_check(missing_check: str) -> None:
    profile = _synthetic_profile(verified_checks=REQUIRED_CHECKS - {missing_check})
    assert is_macro_runtime_eligible(profile, build_launch_fingerprint(**_SYNTHETIC_CONFIG)) is False


def test_eligibility_rejects_changed_launch_fingerprint() -> None:
    assert is_macro_runtime_eligible(_synthetic_profile(), "0" * 64) is False


@pytest.mark.parametrize(
    "invalid_fingerprint",
    ["launch-v1", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n"],
    ids=["placeholder", "short", "long", "uppercase", "non-hex", "trailing-newline"],
)
def test_eligibility_rejects_matching_non_digest(invalid_fingerprint: str) -> None:
    profile = _synthetic_profile(launch_fingerprint=invalid_fingerprint)
    assert is_macro_runtime_eligible(profile, invalid_fingerprint) is False


@pytest.mark.parametrize(
    ("changed_field", "changed_value"),
    [
        ("profile_key", "goose"),
        ("agent_version", "1.15.8"),
        ("runner_version", "0.1.1"),
        ("backend", "sandbox"),
        ("config_fingerprint", "config-v2"),
    ],
)
def test_eligibility_rejects_changed_version_or_config_fingerprint(changed_field: str, changed_value: str) -> None:
    changed = {**_SYNTHETIC_CONFIG, changed_field: changed_value}
    assert is_macro_runtime_eligible(_synthetic_profile(), build_launch_fingerprint(**changed)) is False


@pytest.mark.parametrize(
    "missing_field",
    ["profile_key", "agent_version", "runner_version", "backend", "config_fingerprint"],
)
def test_eligibility_fingerprint_rejects_unknown_launch_input(missing_field: str) -> None:
    with pytest.raises(ValueError):
        build_launch_fingerprint(**{**_SYNTHETIC_CONFIG, missing_field: "unknown"})


def test_eligibility_rejects_missing_actual_fingerprint() -> None:
    assert is_macro_runtime_eligible(_synthetic_profile(), "") is False


def test_eligibility_accepts_complete_synthetic_profile() -> None:
    assert is_macro_runtime_eligible(_synthetic_profile(), build_launch_fingerprint(**_SYNTHETIC_CONFIG)) is True


@pytest.mark.parametrize(
    "field",
    [
        "profile_key",
        "agent_version",
        "runner_version",
        "backend",
        "launch_fingerprint",
        "proof_ref",
    ],
)
def test_eligibility_profile_rejects_blank_identity(field: str) -> None:
    with pytest.raises(ValidationError):
        _synthetic_profile(**{field: "   "})


def test_eligibility_profile_rejects_unknown_version() -> None:
    with pytest.raises(ValidationError):
        _synthetic_profile(agent_version="unknown")


def test_eligibility_profile_rejects_mutable_checks() -> None:
    with pytest.raises(ValidationError):
        _synthetic_profile(verified_checks=["prompt_only"])


def test_linked_error_exposes_only_stable_code() -> None:
    error = LinkedACPError("runtime_unavailable")
    assert error.code == "runtime_unavailable"
    assert str(error) == "runtime_unavailable"


@pytest.mark.parametrize("code", ["", "runtime unavailable", "error:secret", "../escape"])
def test_linked_error_rejects_untrusted_message(code: str) -> None:
    with pytest.raises(ValueError):
        LinkedACPError(code)


def test_linked_error_redacts_unknown_code() -> None:
    code = "sk_fake_private_token_12345"  # Synthetic token that matches the old code regex.
    with pytest.raises(ValueError, match="^invalid linked ACP error code$") as exc_info:
        LinkedACPError(code)
    assert code not in str(exc_info.value)
