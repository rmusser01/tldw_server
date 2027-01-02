"""Policy conditions for RBAC enrichment.

Conditions are pre-resolved into the policy snapshot at build time.
GovernanceFilter evaluates them synchronously (no DB lookups at call time).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network
from typing import Any

from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc


@dataclass
class DelegationCondition:
    """Identifies the delegating principal whose ancestry must be present."""

    principal_type: str  # "user" | "agent"
    principal_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "principal_type": self.principal_type,
            "principal_id": self.principal_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DelegationCondition | None:
        if not data or not isinstance(data, dict):
            return None
        principal_type = str(data.get("principal_type") or "").strip()
        principal_id = str(data.get("principal_id") or "").strip()
        if not principal_type or not principal_id:
            return None
        return cls(principal_type=principal_type, principal_id=principal_id)


def _format_datetime(dt: datetime | None) -> str | None:
    """Format a datetime as ISO string, or None."""
    if dt is None:
        return None
    return dt.isoformat()


def _normalize_source_ips(value: Any) -> list[str] | None:
    """Normalize source IP conditions to a list of non-empty IP/CIDR strings."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else None
    if not isinstance(value, (list, tuple, set)):
        return None
    out = [str(entry).strip() for entry in value if str(entry).strip()]
    return out or None


def _normalize_required_labels(value: Any) -> dict[str, str] | None:
    """Normalize required_labels to a mapping, or None when the payload is invalid."""
    return dict(value) if isinstance(value, dict) else None


@dataclass
class PolicyConditions:
    """Conditions attached to a policy that must be satisfied for it to apply.

    All fields are optional.  An empty ``PolicyConditions`` (all None) means
    the policy applies unconditionally.
    """

    valid_from: datetime | None = None
    valid_until: datetime | None = None
    source_ips: list[str] | None = None
    required_labels: dict[str, str] | None = None
    delegation: DelegationCondition | None = None

    def is_empty(self) -> bool:
        """Return True when no conditions are set (unconditional policy)."""
        return (
            self.valid_from is None
            and self.valid_until is None
            and self.source_ips is None
            and self.required_labels is None
            and self.delegation is None
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        if self.valid_from is not None:
            d["valid_from"] = _format_datetime(self.valid_from)
        if self.valid_until is not None:
            d["valid_until"] = _format_datetime(self.valid_until)
        if self.source_ips is not None:
            d["source_ips"] = list(self.source_ips)
        if self.required_labels is not None:
            d["required_labels"] = dict(self.required_labels)
        if self.delegation is not None:
            d["delegation"] = self.delegation.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PolicyConditions:
        """Deserialize from a plain dict.  ``None`` / empty dict yields empty conditions."""
        if not data or not isinstance(data, dict):
            return cls()
        return cls(
            valid_from=parse_iso_utc(data.get("valid_from")),
            valid_until=parse_iso_utc(data.get("valid_until")),
            source_ips=_normalize_source_ips(data.get("source_ips")),
            required_labels=_normalize_required_labels(data.get("required_labels")),
            delegation=DelegationCondition.from_dict(data.get("delegation")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str | None) -> PolicyConditions:
        if not raw:
            return cls()
        try:
            return cls.from_dict(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            return cls()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def evaluate_conditions(
    conditions: PolicyConditions,
    *,
    resource_labels: dict[str, str] | None = None,
    ancestry_chain: list[str] | None = None,
    source_ip: str | None = None,
    now: datetime | None = None,
) -> bool:
    """Evaluate policy conditions synchronously.

    Returns ``True`` if all conditions are satisfied (or no conditions are set).

    Notes:
        - ``source_ips`` supports both individual IP addresses and CIDR ranges.
        - Missing or invalid request IP context causes IP-scoped policies to fail closed.
        - Empty conditions always pass.
    """
    if conditions.is_empty():
        return True

    if now is None:
        now = _utcnow()

    # --- Time window ---
    if conditions.valid_from is not None and now < conditions.valid_from:
        return False
    if conditions.valid_until is not None and now > conditions.valid_until:
        return False

    # --- Source IP allowlist ---
    if conditions.source_ips is not None:
        if not source_ip:
            return False
        try:
            client_ip = ip_address(str(source_ip).strip())
        except ValueError:
            return False

        ip_match = False
        for allowed_entry in conditions.source_ips:
            try:
                if client_ip in ip_network(str(allowed_entry).strip(), strict=False):
                    ip_match = True
                    break
            except ValueError:
                continue
        if not ip_match:
            return False

    # --- Required labels (AND semantics) ---
    if conditions.required_labels is not None:
        labels = resource_labels or {}
        for key, expected_value in conditions.required_labels.items():
            if labels.get(key) != expected_value:
                return False

    # --- Delegation ancestry ---
    if conditions.delegation is not None:
        chain = ancestry_chain or []
        if conditions.delegation.principal_id not in chain:
            return False

    return True


def snapshot_conditions_match(
    raw: Any,
    context: dict[str, Any],
    *,
    now: datetime | None = None,
) -> bool:
    """Reject malformed stored restrictions before using the permissive legacy parser."""
    if raw is None:
        return True
    if not isinstance(raw, dict):
        return False
    if raw.keys() - {"valid_from", "valid_until", "required_labels", "source_ips", "delegation"}:
        return False
    raw = {k: v for k, v in raw.items() if v is not None}
    if not raw:
        return True
    for key in ("valid_from", "valid_until"):
        if key in raw and parse_iso_utc(raw[key]) is None:
            return False
    if "required_labels" in raw:
        required = raw["required_labels"]
        if not isinstance(required, dict) or not all(
            isinstance(k, str) and k.strip() and isinstance(v, str) for k, v in required.items()
        ):
            return False
    if "source_ips" in raw:
        values = raw["source_ips"]
        entries = [values] if isinstance(values, str) else values
        if not isinstance(entries, list) or not entries:
            return False
        for entry in entries:
            if not isinstance(entry, str):
                return False
            try:
                ip_network(entry.strip(), strict=False)
            except ValueError:
                return False

    # Legacy ID-only chains cannot establish which kind of principal delegated.
    matching_ids: list[str] = []
    if "delegation" in raw:
        principal = raw["delegation"]
        if (
            not isinstance(principal, dict)
            or principal.keys() != {"principal_type", "principal_id"}
            or principal["principal_type"] not in ("user", "agent")
            or not isinstance(principal["principal_id"], str)
            or not principal["principal_id"].strip()
        ):
            return False
        chain = context.get("ancestry_chain")
        if not isinstance(chain, list):
            return False
        kind = principal["principal_type"]
        for item in chain:
            if isinstance(item, dict) and item.get("principal_type") == kind:
                principal_id = item.get("principal_id")
                if isinstance(principal_id, str):
                    matching_ids.append(principal_id)
            elif isinstance(item, str) and item.startswith(f"{kind}:"):
                matching_ids.append(item.partition(":")[2])

    labels = context.get("labels")
    return evaluate_conditions(
        PolicyConditions.from_dict(raw),
        resource_labels=labels if isinstance(labels, dict) else None,
        ancestry_chain=matching_ids,
        source_ip=context.get("client_ip"),
        now=now,
    )
