"""Private MediaDB observations from an accepted OpenWebUI hydration run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    encode_native_admission,
)

OPENWEBUI_MEDIA_INVENTORY_KEY = "openwebui_media_inventory_v1"
MAX_OBSERVED_MEDIA = 64


@dataclass
class HydratedMediaCreation:
    """Producer-issued identities observed in the configured MediaDB."""

    media_uuid: str
    initial_version_uuid: str
    original_file_uuid: str | None = None


@dataclass
class OpenWebUIHydrationMediaInventory:
    """Track fresh creations and any unqualified external work during traversal."""

    created: list[HydratedMediaCreation] = field(default_factory=list)
    unqualified: bool = False
    finished: bool = False

    def to_metadata(self, *, job_id: str, admission: NativeAdmission, lease_id: str) -> dict[str, Any]:
        """Bind the completed observation to the original acceptance and worker claim."""
        return {
            "job_id": job_id,
            "admission": encode_native_admission(admission),
            "claim_lease_id": lease_id,
            "created": [asdict(target) for target in self.created],
            "unqualified": self.unqualified,
        }


def proves_local_hydration(
    metadata: dict[str, Any], *, job_id: str, admission: NativeAdmission,
) -> bool:
    """Recognize only the exact empty inventory for this worker claim and owner."""
    lease_id = metadata.get("claim_lease_id")
    inventory = metadata.get(OPENWEBUI_MEDIA_INVENTORY_KEY)
    if not isinstance(lease_id, str) or not 1 <= len(lease_id) <= 128 or not isinstance(inventory, dict):
        return False
    return inventory.get("unqualified") is False and inventory == {
        "job_id": job_id,
        "admission": encode_native_admission(admission),
        "claim_lease_id": lease_id,
        "created": [],
        "unqualified": False,
    }
