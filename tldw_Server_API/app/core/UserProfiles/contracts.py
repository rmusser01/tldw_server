"""Read/query contracts; single-update contracts live in pipeline.contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ProfileContractMode(str, Enum):
    LEGACY_V1 = "legacy_v1"
    CLEAN_V2 = "clean_v2"


@dataclass(frozen=True)
class ProfileReadRequest:
    actor_user_id: int | None
    target_user_id: int
    sections: frozenset[str] | None = None
    include_sources: bool = False
    include_raw: bool = False
    mask_secrets: bool = True
    contract_mode: ProfileContractMode = ProfileContractMode.LEGACY_V1
