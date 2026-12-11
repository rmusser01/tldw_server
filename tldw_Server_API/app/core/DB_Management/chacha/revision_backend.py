"""Backend selection for committed-revision reads, outside the CharactersRAGDB class."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_holds_connection

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def backend_for_revision_read(db: CharactersRAGDB, *, for_worker: bool = False) -> DatabaseBackend | None:
    """Use an initialized backend without refreshing or bootstrapping a target."""
    if for_worker and db._uses_shared_content_backend and not current_operation_holds_connection(db):
        # A legacy thread-local pin is not observable in the revision worker.
        return None
    pinned = db._get_pinned_backend()
    if pinned is not None or db._uses_shared_content_backend:
        return pinned
    return db._backend
