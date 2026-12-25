"""
App package initializer.

Installs Starlette status-code compatibility aliases and binds native product
providers for both direct database callers and HTTP requests. The test-time
parallelism defaults (joblib/loky/BLAS threads) live in the root conftest.py.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .core.Utils import application_providers

if TYPE_CHECKING:
    from .core.Sync_Contracts.native_note_edits import NativeNoteJournal
    from .core.Sync_Contracts.research_studio_files import StudioSources
    from .services.storage_quota_service import StorageQuotaService

# ONNX Runtime reads this before initializing its native telemetry uploader.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

try:
    from starlette import status as _starlette_status
except Exception:  # pragma: no cover - fallback for minimal tooling environments
    _starlette_status = None

# Compatibility aliases across Starlette versions.
if _starlette_status is not None and not hasattr(_starlette_status, "HTTP_413_CONTENT_TOO_LARGE"):
    setattr(
        _starlette_status,
        "HTTP_413_CONTENT_TOO_LARGE",
        getattr(_starlette_status, "HTTP_413_REQUEST_ENTITY_TOO_LARGE", 413),
    )

if _starlette_status is not None and not hasattr(_starlette_status, "HTTP_422_UNPROCESSABLE_CONTENT"):
    setattr(
        _starlette_status,
        "HTTP_422_UNPROCESSABLE_CONTENT",
        getattr(_starlette_status, "HTTP_422_UNPROCESSABLE_ENTITY", 422),
    )


def _active_note_journal(owner_id: str) -> NativeNoteJournal | None:
    """Use the same Notes admission check for direct database clients and HTTP requests."""
    from .core.Sync.v2.server_origin import get_active_server_origin_sync_service_for_user

    return get_active_server_origin_sync_service_for_user(owner_id)


def _studio_sources() -> StudioSources:
    """Resolve the source adapters only when a Studio original is requested."""
    from .services import research_studio_sources

    return research_studio_sources


async def _storage_service() -> StorageQuotaService:
    """Resolve the existing shared initialized instance on first use."""
    from .services.storage_quota_service import get_storage_service

    return await get_storage_service()


def _new_storage_quota_service() -> StorageQuotaService:
    """Sync admission uses a fresh checker, independent of the shared service."""
    from .services.storage_quota_service import StorageQuotaService

    return StorageQuotaService()


application_providers.storage_service = _storage_service
application_providers.storage_quota_factory = _new_storage_quota_service
application_providers.note_journal = _active_note_journal
application_providers.studio_sources = _studio_sources
