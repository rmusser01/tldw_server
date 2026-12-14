from __future__ import annotations

"""Contracts for Sync v2 materialized projection writers."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..errors import SyncMaterializationContractError
from ..models import SyncDomain, SyncEnvelope
from ..store import SyncV2Store
from .guarded_product_mutation import GuardedProductMutation

MaterializationStatus = Literal["applied", "conflict", "failed", "skipped"]


def require_outside_product_publication(note_db: object) -> None:
    """A Sync checkpoint cannot depend on an unsettled product owner."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    if (
        isinstance(note_db, CharactersRAGDB)
        and getattr(note_db._connection_state(), "publication_admission", None) is not None
    ):
        raise SyncMaterializationContractError()


@dataclass(frozen=True, slots=True)
class MaterializationResult:
    """Result returned after attempting to project one accepted envelope."""

    status: MaterializationStatus
    conflict_type: str | None = None
    error_code: str | None = None
    message: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class SyncMaterializer(Protocol):
    """Protocol implemented by domain-specific projection writers."""

    domain: SyncDomain

    def apply(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
    ) -> MaterializationResult:
        """Apply one accepted envelope to the live server projection."""


__all__ = ["MaterializationResult", "MaterializationStatus", "SyncMaterializer"]
