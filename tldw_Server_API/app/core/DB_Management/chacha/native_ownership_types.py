"""Immutable, server-owned original chat admission."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ConversationWriteTarget:
    """The owned chat observed at acceptance, including an absent chat."""

    conversation_id: str
    source_incarnation_id: str | None


@dataclass(frozen=True)
class NativeAdmission:
    """Original authenticated owner epoch captured before native work begins."""

    client_id: str
    epoch: int
    owner_namespace_id: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.client_id, str)
            or not self.client_id.strip()
            or type(self.epoch) is not int
            or self.epoch < 0
            or self.epoch > 2**63 - 1
            or type(self.owner_namespace_id) is not str
            or re.fullmatch(r"[0-9a-f]{32}", self.owner_namespace_id) is None
        ):
            raise ValueError("invalid_native_admission")


def encode_native_admission(admission: NativeAdmission) -> str:
    """Encode only the complete original trusted v1 admission."""
    if not isinstance(admission, NativeAdmission):
        raise ValueError("invalid_native_admission")
    return json.dumps(
        {
            "version": 1,
            "client_id": admission.client_id,
            "epoch": admission.epoch,
            "owner_namespace_id": admission.owner_namespace_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def decode_native_admission(value: str, *, expected_client_id: str) -> NativeAdmission:
    """Refuse legacy, duplicate, foreign or coercible serialized authority."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, member in pairs:
            if key in result:
                raise ValueError("invalid_native_admission")
            result[key] = member
        return result

    try:
        if type(value) is not str or len(value) > 8192:
            raise ValueError
        fields = json.loads(value, object_pairs_hook=unique)
        if (
            not isinstance(fields, dict)
            or set(fields) != {"version", "client_id", "epoch", "owner_namespace_id"}
            or type(fields["version"]) is not int
            or fields["version"] != 1
            or fields["client_id"] != expected_client_id
        ):
            raise ValueError
        return NativeAdmission(fields["client_id"], fields["epoch"], fields["owner_namespace_id"])
    except (TypeError, ValueError, KeyError):
        raise ValueError("invalid_native_admission") from None
