from __future__ import annotations

"""Contracts for Sync v2 materialized projection writers."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..errors import SyncMaterializationContractError
from ..models import SyncDomain, SyncEnvelope, SyncObjectState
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
    # A resolver can release its first reservation on a proved pre-write refusal or product rollback.
    product_unchanged: bool = False


def finish_metadata_replay(
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
    *,
    store: SyncV2Store,
    same_cursor_matches: bool = True,
) -> MaterializationResult | None:
    """Acknowledge covered history before comparing it to a newer projection.

    The service holds the dataset guard through status and object-state writes.
    A missing projection still needs rebuilding, even for an applied envelope.
    Strict product adapters can require an exact match at the same cursor.
    """
    cursor = envelope.server_cursor
    if (
        cursor is None
        or current_state is None
        or current_state.latest_server_cursor < cursor
        or (current_state.latest_server_cursor == cursor and not same_cursor_matches)
        or envelope.operation not in {"upsert", "tombstone"}
    ):
        return None
    if envelope.apply_status != "applied":
        store.mark_envelope_apply_status(cursor, apply_status="applied")
    return MaterializationResult(status="applied")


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


__all__ = ["MaterializationResult", "MaterializationStatus", "SyncMaterializer", "finish_metadata_replay"]
