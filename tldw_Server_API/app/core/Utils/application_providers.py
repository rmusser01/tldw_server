"""Lazy provider bindings supplied by app, independent of core package reloads."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ...services.storage_quota_service import StorageQuotaService
    from ..Sync_Contracts.native_note_edits import NativeNoteJournal
    from .sync_wire.research_studio_files import StudioSources


def _unbound(*_args: str) -> NoReturn:
    raise RuntimeError("Application providers are not bound")


storage_service: Callable[[], Awaitable[StorageQuotaService]] = _unbound
storage_quota_factory: Callable[[], StorageQuotaService] = _unbound
note_journal: Callable[[str], NativeNoteJournal | None] = _unbound
studio_sources: Callable[[], StudioSources] = _unbound


async def get_storage_service() -> StorageQuotaService:
    """Return the existing shared quota service."""
    return await storage_service()


def new_storage_quota_service() -> StorageQuotaService:
    """Create an independent checker for Sync admission."""
    return storage_quota_factory()


def active_note_journal(owner_id: str) -> NativeNoteJournal | None:
    """Consult the application journal for this owner only."""
    return note_journal(owner_id)


def native_sources() -> StudioSources:
    """Resolve Studio adapters only when requested."""
    return studio_sources()
