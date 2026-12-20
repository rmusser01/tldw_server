"""Wire feature and immutable device proof for Notes purge registration."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .errors import SyncStoreError

FEATURE = "notes.purge.v1"
_DIGEST = re.compile(r"[a-f0-9]{64}")


class PurgeError(SyncStoreError):
    """A stable, content-free refusal code and its public HTTP classification."""

    def __init__(self, code: str, http: int = 409) -> None:
        self.code = code
        self.http = http
        super().__init__(code)


def _device_feature(capabilities: Mapping[str, Any]) -> object:
    features = capabilities.get("features")
    return features.get(FEATURE) if isinstance(features, dict) else None


def _proof_commitment(feature: object) -> str | None:
    """Read only authenticated-version fields understood by this release."""
    if not isinstance(feature, dict) or set(feature) != {"available", "version", "proof_sha256"}:
        return None
    pin = feature["proof_sha256"]
    if (
        feature["available"] is not True
        or type(feature["version"]) is not int
        or feature["version"] != 1
        or not isinstance(pin, str)
        or not _DIGEST.fullmatch(pin)
    ):
        return None
    return pin
