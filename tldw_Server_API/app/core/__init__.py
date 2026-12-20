"""Lazy providers supplied by the application composition root."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..services.storage_quota_service import StorageQuotaService
    from .Sync_Contracts.native_note_edits import NativeNoteJournal
    from .Utils.sync_wire.research_studio_files import StudioSources

get_storage_service: Callable[[], Awaitable[StorageQuotaService]]
new_storage_quota_service: Callable[[], StorageQuotaService]
active_note_journal: Callable[[str], NativeNoteJournal | None]
native_sources: Callable[[], StudioSources]
