from __future__ import annotations

"""Process-local guard callbacks for one canonical Notes product mutation."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..models import SyncDomain, SyncEnvelope

GuardBefore = Callable[[Any], None]
GuardAfter = Callable[[Any, str], None]
GUARD_REQUIRED_ROUTING_KEY = "_sync_guard_required_v1"


RESEARCH_PLACEMENT_ROUTING_KEY = "_research_note_placement_v1"
RESEARCH_MEMBERSHIP_CHANGED = "research_note_membership_changed"


def unpublished_research_step(envelope: SyncEnvelope) -> bool:
    """A native placement must pass its product fence before publishing any step."""
    return (
        envelope.apply_status not in {"applied", "superseded"}
        and envelope.device_id == "server-origin"
        and envelope.mutation_group_id is not None
        and envelope.routing_metadata.get(RESEARCH_PLACEMENT_ROUTING_KEY) is True
        and envelope.routing_metadata.get("source") in {"notes-api", "research-workspace-note-edit"}
    )


def has_guard_required_routing_key(
    routing_metadata: Mapping[str, object],
) -> bool:
    """Return whether routing contains the reserved process-local guard marker."""

    return GUARD_REQUIRED_ROUTING_KEY in routing_metadata


class ResearchNoteMembershipConflict(ValueError):
    """The membership observed by a guarded workspace Note save is stale."""


class GuardedProductMutationIdentityError(ValueError):
    """A process-local guard does not identify exactly one materialized object."""


@dataclass(frozen=True, slots=True)
class GuardedProductMutation:
    """Trusted callbacks bound to one Sync domain/object product transaction."""

    expected_domain: SyncDomain
    expected_object_id: str
    before: GuardBefore
    after: GuardAfter | None
    committed_receipt: Callable[[Any], bool] | None = None

    def __post_init__(self) -> None:
        if not self.supports_domain(self.expected_domain):
            raise GuardedProductMutationIdentityError("Guarded product mutation domain is unsupported")
        if not self.expected_object_id.strip():
            raise GuardedProductMutationIdentityError("Guarded product mutation object identity is empty")
        if not callable(self.before):
            raise TypeError("Guarded product mutation callbacks must be callable")
        if self.committed_receipt is not None and self.expected_domain != "notes.note":
            raise TypeError("A Research receipt can only checkpoint a Note")
        if self.expected_domain == "notes.keyword":
            if self.after is not None:
                raise TypeError("Guarded keyword mutation must be before-only")
        elif not callable(self.after):
            raise TypeError("Guarded product mutation finalizer must be callable")

    @staticmethod
    def supports_domain(domain: SyncDomain) -> bool:
        """Return whether a product domain supports guarded materialization."""

        return domain in {"notes.note", "notes.link", "notes.keyword", "notes.keyword_link"}

    @classmethod
    def supports_step(cls, domain: SyncDomain, operation: str, routing: Mapping[str, object]) -> bool:
        """Core Note guards require a trusted authoring path with a native sidecar."""
        return cls.supports_domain(domain) and (
            domain != "notes.note" or (
                operation == "upsert" and routing.get("source") in {
                    "web-clipper-enrichment", "research-workspace-note-edit", "notes-api",
                }
            )
        )

    def matches(self, domain: SyncDomain, object_id: str) -> bool:
        """Return whether the guard is bound to this exact Sync identity."""

        return domain == self.expected_domain and object_id == self.expected_object_id

    def require_identity(self, domain: SyncDomain, object_id: str) -> None:
        """Reject any attempt to apply this guard to another product object."""

        if not self.matches(domain, object_id):
            raise GuardedProductMutationIdentityError(
                "Guarded product mutation identity does not match the Sync envelope"
            )


__all__ = [
    "GUARD_REQUIRED_ROUTING_KEY",
    "GuardAfter",
    "GuardBefore",
    "GuardedProductMutation",
    "GuardedProductMutationIdentityError",
    "has_guard_required_routing_key",
]
