"""Reviewed runtime eligibility gate for ACP-backed Chat Macros.

Profiles are server-owned review records, never browser or macro YAML input.
This module does not enable any profile by itself.
"""

from __future__ import annotations

import hashlib
import json
import re

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

REQUIRED_CHECKS = frozenset(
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
)


def _require_known(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value.strip().lower()
        in {
            "unknown",
            "unverified",
        }
    ):
        raise ValueError("reviewed runtime identity must be known and nonempty")
    return value


class MacroRuntimeProfile(BaseModel):
    """Versioned, reviewed proof for one exact ACP launch configuration."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    profile_key: StrictStr
    agent_version: StrictStr
    runner_version: StrictStr
    backend: StrictStr
    launch_fingerprint: StrictStr
    proof_ref: StrictStr
    verified_checks: frozenset[StrictStr]

    @field_validator(
        "profile_key",
        "agent_version",
        "runner_version",
        "backend",
        "launch_fingerprint",
        "proof_ref",
    )
    @classmethod
    def _require_known_identity(cls, value: str) -> str:
        return _require_known(value)


def build_launch_fingerprint(
    *,
    profile_key: str,
    agent_version: str,
    runner_version: str,
    backend: str,
    config_fingerprint: str,
) -> str:
    """Bind measured versions to a trusted fingerprint of complete launch config."""
    identity = {
        "profile_key": _require_known(profile_key),
        "agent_version": _require_known(agent_version),
        "runner_version": _require_known(runner_version),
        "backend": _require_known(backend),
        "config_fingerprint": _require_known(config_fingerprint),
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_macro_runtime_eligible(
    profile: MacroRuntimeProfile | None,
    actual_launch_fingerprint: str,
) -> bool:
    """Require an exact launch match and all reviewed runtime checks."""
    return bool(
        isinstance(profile, MacroRuntimeProfile)
        and isinstance(actual_launch_fingerprint, str)
        and re.fullmatch(r"[0-9a-f]{64}", actual_launch_fingerprint)
        and profile.launch_fingerprint == actual_launch_fingerprint
        and profile.verified_checks >= REQUIRED_CHECKS
    )
