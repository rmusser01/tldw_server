"""The journal operations available to native Workspace Note editors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from .errors import SyncStoreError


class ResearchNoteMembershipConflict(ValueError):
    """The membership observed by a guarded workspace Note save is stale."""


class ProjectionFailure(SyncStoreError):
    """An accepted journal mutation failed to apply to its product."""

    retryable: bool


class NativeNoteProduct(Protocol):
    @property
    def owner_user_id(self) -> str: ...


class NativeNoteJournal(Protocol):
    def prepare_note_edit(
        self, user_id: str, note_db: NativeNoteProduct, current: Mapping[str, object],
    ) -> bool: ...

    def resume_note_edit(
        self, user_id: str, note_id: str, operation: str, require_receipt: Callable[[Any], None],
    ) -> bool: ...

    def project_note_edit(
        self, *, user_id: str, note_id: str, operation: str, fields: Mapping[str, object],
        revision: int, before: Callable[[Any], None], after: Callable[[Any, str], None],
    ) -> bool: ...
