from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import (
    AuthnzDataSubjectRequestsRepo,
    DataSubjectRequestConflict,
    ErasureConflict,
)
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.chacha.study_dsr import (
    count_study_data,
    count_study_data_sqlite,
    erase_study_data,
    erase_study_data_sqlite,
    export_study_data,
    export_study_data_sqlite,
    json_safe_value,
)
from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_privacy import (
    AmbiguousChatOwnership,
    count_workspace_chat_startup_messages,
    erase_workspace_chat_startup_chats,
    export_workspace_chat_startup_chats,
    has_workspace_chat_startup_receipts,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.DB_Management.subject_content import subject_records
from tldw_Server_API.app.services import admin_scope_service

_CATEGORY_DEFS: tuple[dict[str, str], ...] = (
    {"key": "media_records", "label": "Media records"},
    {"key": "chat_messages", "label": "Chat sessions/messages"},
    {"key": "notes", "label": "Notes"},
    {"key": "study_data", "label": "Study & flashcards"},
    {"key": "audit_events", "label": "Audit log events"},
    {"key": "embeddings", "label": "Vector embeddings"},
)
_SUPPORTED_CATEGORY_KEYS = {entry["key"] for entry in _CATEGORY_DEFS}
_UNSUPPORTED_CATEGORY_KEYS: set[str] = set()


class DataSubjectRequestCoverageUnavailableError(RuntimeError):
    """Raised when a DSR preview cannot query an authoritative subject store."""


def _normalize_identifier(value: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="requester_identifier_required",
        )
    return normalized


def _normalize_requested_categories(
    *,
    request_type: str | None,
    categories: list[str] | None,
) -> list[str]:
    if categories is None:
        if request_type == "erasure":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="categories_required",
            )
        return [entry["key"] for entry in _CATEGORY_DEFS]

    normalized: list[str] = []
    seen: set[str] = set()
    for raw_value in categories:
        value = str(raw_value or "").strip().lower()
        if not value or value in seen:
            continue
        seen.add(value)
        normalized.append(value)

    if request_type == "erasure" and not normalized:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="categories_required",
        )

    unsupported = [
        value
        for value in normalized
        if value not in _SUPPORTED_CATEGORY_KEYS
    ]
    if unsupported:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="unsupported_category",
        )

    return normalized


async def _resolve_requester_user(
    requester_identifier: str,
    *,
    users_repo: AuthnzUsersRepo,
) -> dict[str, Any]:
    normalized = _normalize_identifier(requester_identifier)

    row: dict[str, Any] | None = None
    if normalized.isdigit():
        row = await users_repo.get_user_by_id(int(normalized))
    if row is None and "@" in normalized:
        row = await users_repo.get_user_by_email(normalized)
    if row is None:
        row = await users_repo.get_user_by_username(normalized)
    if row is None and "-" in normalized:
        row = await users_repo.get_user_by_uuid(normalized)

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="requester_not_found",
        )

    try:
        row["id"] = int(row["id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="requester_resolution_failed",
        ) from exc

    return row


async def _enforce_requester_visibility(
    *,
    principal: AuthPrincipal | None,
    target_user_id: int,
) -> None:
    if principal is None or admin_scope_service.is_platform_admin(principal):
        return
    try:
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            target_user_id,
            require_hierarchy=False,
        )
    except HTTPException as exc:
        if exc.status_code == status.HTTP_403_FORBIDDEN:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="requester_not_found",
            ) from exc
        raise


def _sqlite_count_sync(path: Path, query: str, params: tuple[Any, ...] = ()) -> int:
    if not path.exists():
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR subject store missing for {path}"
        )
    try:
        with sqlite3.connect(path) as conn:
            row = conn.execute(query, params).fetchone()
    except sqlite3.Error as exc:
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR count query failed for {path}: {exc}"
        ) from exc
    return int(row[0] if row else 0)


async def _sqlite_count(path: Path, query: str, params: tuple[Any, ...] = ()) -> int:
    return await asyncio.to_thread(_sqlite_count_sync, path, query, params)


async def _subject_count(user_id: int, category: str) -> int:
    try:
        return await asyncio.to_thread(subject_records, user_id, category)
    except Exception as exc:
        raise DataSubjectRequestCoverageUnavailableError("DSR subject storage unavailable") from exc


async def _count_media_records(user_id: int) -> int:
    return await _subject_count(user_id, "media_records")


async def _count_notes(user_id: int) -> int:
    if await asyncio.to_thread(_notes_content_backend_is_postgres):
        return await _subject_count(user_id, "notes")
    return await _sqlite_count(
        DatabasePaths.get_chacha_db_path(user_id),
        "SELECT COUNT(*) FROM notes WHERE deleted = 0",
    )


def _get_study_postgres_backend():
    """Return the configured PostgreSQL content backend, failing closed if unavailable."""
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend

    pg_backend = get_content_backend(load_comprehensive_config())
    if pg_backend is None or pg_backend.backend_type != BackendType.POSTGRESQL:
        raise DataSubjectRequestCoverageUnavailableError("PostgreSQL content backend is unavailable for study DSR")
    return pg_backend


def _open_study_chacha_db(user_id: int, *, backend: Any | None = None):
    """Open an owner-bound ChaCha DB for study DSR operations without creating missing SQLite files."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    if backend is not None:
        return CharactersRAGDB(db_path=":memory:", client_id=str(user_id), backend=backend)

    if _notes_content_backend_is_postgres():
        pg_backend = _get_study_postgres_backend()
        return CharactersRAGDB(db_path=":memory:", client_id=str(user_id), backend=pg_backend)

    path = DatabasePaths.get_chacha_db_path(user_id)
    if not path.exists():
        return None
    return CharactersRAGDB(
        db_path=str(path),
        client_id=str(user_id),
        require_existing_sqlite=True,
    )


def _close_study_chacha_db(db: Any, *, shared_backend: bool = False) -> None:
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    if shared_backend or db.backend_type == BackendType.POSTGRESQL:
        db.close_connection()
    else:
        db.close_all_connections()


def _count_study_data_sync(user_id: int, *, backend: Any | None = None) -> int:
    try:
        is_postgres = backend is not None or _notes_content_backend_is_postgres()
    except (OSError, ValueError, RuntimeError) as exc:
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR study backend configuration unavailable for user {user_id}: {exc}"
        ) from exc
    if not is_postgres:
        try:
            path = DatabasePaths.get_chacha_db_path(user_id)
            if not path.exists():
                raise DataSubjectRequestCoverageUnavailableError(
                    f"DSR subject store missing for {path}"
                )
            return count_study_data_sqlite(path)
        except DataSubjectRequestCoverageUnavailableError:
            raise
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise DataSubjectRequestCoverageUnavailableError(
                f"DSR study count failed for user {user_id}: {exc}"
            ) from exc
    try:
        db = _open_study_chacha_db(user_id, backend=backend)
    except Exception as exc:  # noqa: BLE001 -- translate store errors into sanitized DSR coverage failure
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR study store unavailable for user {user_id}: {exc}"
        ) from exc
    if db is None:
        return 0
    try:
        return count_study_data(db)
    except Exception as exc:  # noqa: BLE001 -- translate query errors into sanitized DSR coverage failure
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR study count failed for user {user_id}: {exc}"
        ) from exc
    finally:
        _close_study_chacha_db(db, shared_backend=backend is not None)


async def _count_study_data(user_id: int, *, backend: Any | None = None) -> int:
    return await asyncio.to_thread(_count_study_data_sync, user_id, backend=backend)


def _has_workspace_chat_startup_receipts(path: Path) -> bool:
    """Keep chat erasure compatible with ChaCha databases predating receipts."""
    try:
        return has_workspace_chat_startup_receipts(path)
    except sqlite3.Error as exc:
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR count query failed for {path}: {exc}"
        ) from exc


async def _count_chat_messages(user_id: int) -> int:
    if await asyncio.to_thread(_notes_content_backend_is_postgres):
        return await _subject_count(user_id, "chat_messages")
    path = DatabasePaths.get_chacha_db_path(user_id)
    if await asyncio.to_thread(_has_workspace_chat_startup_receipts, path):
        try:
            return await asyncio.to_thread(count_workspace_chat_startup_messages, path, str(user_id))
        except FileNotFoundError as exc:
            raise DataSubjectRequestCoverageUnavailableError(f"DSR subject store missing for {path}") from exc
        except (sqlite3.Error, AmbiguousChatOwnership) as exc:
            raise DataSubjectRequestCoverageUnavailableError(f"DSR count query failed for {path}: {exc}") from exc
    return await _sqlite_count(
        path,
        """
        SELECT COUNT(1)
        FROM messages m
        JOIN conversations c ON m.conversation_id = c.id
        WHERE c.client_id = ? AND c.deleted = 0 AND m.deleted = 0
        """,
        (str(user_id),),
    )


def _get_chroma_manager_for_user(user_id: int):
    """Create a ChromaDBManager for the given user using lazy import."""
    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    embedding_config: dict = {}
    user_db_base = app_settings.get("USER_DB_BASE_DIR")
    if user_db_base:
        embedding_config["USER_DB_BASE_DIR"] = str(user_db_base)
    else:
        project_root = Path(__file__).resolve().parents[3]
        embedding_config["USER_DB_BASE_DIR"] = str(
            project_root / "Databases" / "user_databases"
        )
    return ChromaDBManager(str(user_id), embedding_config)


async def _count_embeddings(user_id: int) -> int:
    """Count every collection, rejecting unavailable or partial coverage."""

    def _count_sync() -> int:
        try:
            manager = _get_chroma_manager_for_user(user_id)
        except Exception as exc:
            logger.debug("ChromaDB not available for user {}: {}", user_id, type(exc).__name__)
            # Match the manager's configured base and path policy without creating
            # storage. Only confirmed absence makes an unavailable optional store empty.
            try:
                from tldw_Server_API.app.core.config import settings as app_settings

                user_db_base = app_settings.get("USER_DB_BASE_DIR") or (
                    Path(__file__).resolve().parents[3] / "Databases" / "user_databases"
                )
                chroma_dir = (
                    DatabasePaths.resolve_user_base_directory(user_id, base_dir_override=user_db_base)
                    / "chroma_storage"
                )
                try:
                    chroma_dir.stat()
                except FileNotFoundError:
                    return 0
            except Exception as storage_exc:
                raise DataSubjectRequestCoverageUnavailableError(
                    "DSR embedding storage availability could not be determined"
                ) from storage_exc
            raise DataSubjectRequestCoverageUnavailableError("DSR embedding store could not be opened") from exc
        try:
            collections = manager.list_collections()
            total = 0
            for col in collections:
                total += col.count()
            return total
        except Exception as exc:
            logger.debug("Failed to count embeddings for user {}: {}", user_id, type(exc).__name__)
            raise DataSubjectRequestCoverageUnavailableError("DSR embedding count unavailable") from exc

    return await asyncio.to_thread(_count_sync)


async def _count_audit_events(user_id: int) -> int:
    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import _resolve_audit_storage_mode

    shared_mode = _resolve_audit_storage_mode() == "shared"
    path = (
        DatabasePaths.get_shared_audit_db_path()
        if shared_mode
        else DatabasePaths.get_audit_db_path(user_id)
    )
    if shared_mode:
        return await _sqlite_count(
            path,
            "SELECT COUNT(*) FROM audit_events WHERE tenant_user_id = ?",
            (str(user_id),),
        )
    return await _sqlite_count(path, "SELECT COUNT(*) FROM audit_events")


async def _build_summary_for_user(
    *,
    user_id: int,
    selected_categories: list[str],
) -> list[dict[str, Any]]:
    counters = {
        "media_records": _count_media_records,
        "chat_messages": _count_chat_messages,
        "notes": _count_notes,
        "study_data": _count_study_data,
        "audit_events": _count_audit_events,
        "embeddings": _count_embeddings,
    }
    selected_entries = [entry for entry in _CATEGORY_DEFS if entry["key"] in selected_categories]
    counts = await asyncio.gather(*(counters[entry["key"]](user_id) for entry in selected_entries))
    return [
        {
            "key": entry["key"],
            "label": entry["label"],
            "count": int(count),
        }
        for entry, count in zip(selected_entries, counts)
    ]


def _coverage_metadata(*, selected_categories: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "supported_categories": [entry["key"] for entry in _CATEGORY_DEFS],
        "selected_categories": selected_categories,
        "unsupported_categories": sorted(_UNSUPPORTED_CATEGORY_KEYS),
    }
    if _UNSUPPORTED_CATEGORY_KEYS:
        result["unsupported_details"] = {
            key: f"Category '{key}' is not yet supported."
            for key in sorted(_UNSUPPORTED_CATEGORY_KEYS)
        }
    else:
        result["unsupported_details"] = {}
    return result


async def preview_data_subject_request(
    *,
    requester_identifier: str,
    request_type: str | None = None,
    categories: list[str] | None = None,
    principal: AuthPrincipal | None = None,
    users_repo: AuthnzUsersRepo,
) -> dict[str, Any]:
    """Return an authoritative DSR preview for a requester within admin scope.

    The requester is resolved through the AuthNZ user repo, then scoped visibility is
    enforced before any per-user store is queried. Unsupported or unavailable coverage
    fails closed so the caller never receives synthetic zero-count summaries.
    """
    user = await _resolve_requester_user(
        requester_identifier,
        users_repo=users_repo,
    )
    await _enforce_requester_visibility(
        principal=principal,
        target_user_id=int(user["id"]),
    )
    selected_categories = _normalize_requested_categories(
        request_type=request_type,
        categories=categories,
    )
    try:
        summary = await _build_summary_for_user(
            user_id=int(user["id"]),
            selected_categories=selected_categories,
        )
    except DataSubjectRequestCoverageUnavailableError as exc:
        logger.warning("DSR preview unavailable for user {}: {}", user["id"], type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="requester_data_unavailable",
        ) from exc
    return {
        "requester_identifier": user.get("email") or user.get("username") or requester_identifier,
        "resolved_user_id": int(user["id"]),
        "request_type": request_type,
        "selected_categories": selected_categories,
        "summary": summary,
        "counts": {entry["key"]: entry["count"] for entry in summary},
        "coverage_metadata": _coverage_metadata(selected_categories=selected_categories),
    }


async def _normalize_requested_by_user_id(
    principal: AuthPrincipal,
    *,
    users_repo: AuthnzUsersRepo,
) -> int | None:
    if getattr(principal, "user_id", None) is None:
        return None
    try:
        candidate = int(principal.user_id)
    except (TypeError, ValueError):
        return None

    row = await users_repo.get_user_by_id(candidate)
    if row is None:
        return None
    return candidate


async def record_data_subject_request(
    *,
    principal: AuthPrincipal,
    client_request_id: str,
    requester_identifier: str,
    request_type: str,
    categories: list[str] | None,
    users_repo: AuthnzUsersRepo,
    requests_repo: AuthnzDataSubjectRequestsRepo,
    preview: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Persist an idempotent DSR intake record after authoritative preview validation.

    Callers may supply a previously computed preview to avoid duplicate work, but the
    preview must still come from the authoritative preview path. Records are stored in
    the AuthNZ control-plane DB with newest request history and review status metadata.
    """
    if preview is None:
        preview = await preview_data_subject_request(
            requester_identifier=requester_identifier,
            request_type=request_type,
            categories=categories,
            principal=principal,
            users_repo=users_repo,
        )

    await requests_repo.ensure_schema()

    # A user can act through multiple credentials or organization scopes. Keep
    # only a digest of the binding in storage, independent of preview counts.
    org_ids = await admin_scope_service.get_admin_org_ids(principal)
    scope = (
        principal.principal_id,
        principal.api_key_id,
        sorted(set(org_ids)) if org_ids is not None else None,
        sorted(set(principal.org_ids)),
        sorted(set(principal.team_ids)),
        principal.active_org_id,
        principal.active_team_id,
        bool(principal.impersonation),
        principal.impersonated_by,
    )
    intake_scope = hashlib.sha256(json.dumps(scope).encode("utf-8")).hexdigest()
    try:
        return await requests_repo.create_or_get_request(
            client_request_id=str(client_request_id).strip(),
            requester_identifier=str(preview["requester_identifier"]),
            resolved_user_id=int(preview["resolved_user_id"]),
            request_type=request_type,
            status="recorded",
            selected_categories=list(preview["selected_categories"]),
            preview_summary=list(preview["summary"]),
            coverage_metadata=dict(preview["coverage_metadata"]),
            requested_by_user_id=await _normalize_requested_by_user_id(
                principal,
                users_repo=users_repo,
            ),
            notes=notes,
            intake_scope=intake_scope,
        )
    except DataSubjectRequestConflict:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="client_request_id_conflict") from None


async def list_data_subject_requests(
    principal: AuthPrincipal,
    *,
    limit: int,
    offset: int,
    requests_repo: AuthnzDataSubjectRequestsRepo,
) -> tuple[list[dict[str, Any]], int]:
    """Return paged DSR history limited to the admin's permitted scope.

    Platform admins receive the full request log. Org-scoped admins are limited by the
    same org scope used elsewhere in admin data-ops, and that filtering is delegated to
    the repository query so pagination stays authoritative.
    """
    await requests_repo.ensure_schema()
    org_ids = await admin_scope_service.get_admin_org_ids(principal)
    return await requests_repo.list_requests(
        limit=limit,
        offset=offset,
        org_ids=org_ids,
    )


# ---------------------------------------------------------------------------
# DSR erasure execution helpers
# ---------------------------------------------------------------------------

def _sqlite_hard_delete_sync(path: Path, statements: list[tuple[str, tuple]]) -> int:
    """Execute DELETE statements and return total rows affected."""
    if not path.exists():
        return 0
    total = 0
    with sqlite3.connect(path) as conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None)
        for sql, params in statements:
            cursor = conn.execute(sql, params)
            total += cursor.rowcount
    return total


async def _erase_media_records(user_id: int) -> int:
    """Hard-delete all media records for a user."""
    return await asyncio.to_thread(subject_records, user_id, "media_records", erase=True)


async def _erase_chat_messages(user_id: int, *, require_existing: bool = False) -> int:
    """Hard-delete all chat conversations and messages for a user."""
    if await asyncio.to_thread(_notes_content_backend_is_postgres):
        return await asyncio.to_thread(subject_records, user_id, "chat_messages", erase=True)
    path = DatabasePaths.get_chacha_db_path(user_id)
    try:
        return await asyncio.to_thread(
            erase_workspace_chat_startup_chats, path, str(user_id), require_existing=require_existing,
        )
    except sqlite3.IntegrityError:
        raise
    except sqlite3.Error as exc:
        raise DataSubjectRequestCoverageUnavailableError("DSR chat storage unavailable") from exc


def _build_notes_semantic_erasure_coordinator(user_id: int):
    """Open the owner-bound Notes store used by semantic erasure."""

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Notes_Graph.semantic_api import (
        load_semantic_settings,
    )
    from tldw_Server_API.app.core.Notes_Graph.semantic_erasure import (
        SemanticErasureCoordinator,
    )
    from tldw_Server_API.app.services.notes_semantic_audit import emit_semantic_audit_event

    path = DatabasePaths.get_chacha_db_path(user_id)
    db = CharactersRAGDB(
        db_path=str(path),
        client_id=str(user_id),
        require_existing_sqlite=True,
    )
    try:
        return SemanticErasureCoordinator(
            db=db,
            audit_emitter=emit_semantic_audit_event,
            settings=load_semantic_settings(),
            close_database_on_exit=True,
        )
    finally:
        db.close_connection()


def _notes_content_backend_is_postgres() -> bool:
    """Return whether the canonical content store is configured for PostgreSQL."""

    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.content_backend import (
        load_content_db_settings,
    )

    settings = load_content_db_settings(load_comprehensive_config())
    return settings.backend_type == BackendType.POSTGRESQL


async def _erase_notes(user_id: int, *, require_existing: bool = False) -> int:
    """Atomically finalize semantic state and canonical owner Notes."""

    from tldw_Server_API.app.core.Notes_Graph.semantic_erasure import (
        SemanticErasureError,
    )

    try:
        is_postgres = await asyncio.to_thread(_notes_content_backend_is_postgres)
        if not is_postgres:
            try:
                DatabasePaths.get_chacha_db_path(user_id).stat()
            except FileNotFoundError:
                if require_existing:
                    raise
                return 0
        coordinator = await asyncio.to_thread(
            _build_notes_semantic_erasure_coordinator,
            user_id,
        )
    except SemanticErasureError:
        raise
    except Exception:  # noqa: BLE001 - DSR receives a content-free code
        raise SemanticErasureError(
            "notes_semantic_erasure_backend_unavailable"
        ) from None
    result = await coordinator.erase()
    return int(result.deleted_notes)


async def _erase_embeddings(user_id: int) -> int:
    """Delete all ChromaDB collections for a user, returning total embedding count erased.

    Raises ``RuntimeError`` when ChromaDB is unavailable but data might exist,
    so the category is marked as ``error`` and the overall DSR as ``failed``.
    Returns 0 only when there is genuinely nothing to delete.
    """

    def _erase_sync() -> int:
        try:
            manager = _get_chroma_manager_for_user(user_id)
        except Exception as exc:
            # Match the manager's normalization without creating storage. As in
            # preview, only confirmed absence makes an unavailable store empty.
            try:
                from tldw_Server_API.app.core.config import settings as app_settings

                user_db_base = app_settings.get("USER_DB_BASE_DIR") or (
                    Path(__file__).resolve().parents[3] / "Databases" / "user_databases"
                )
                chroma_dir = (
                    DatabasePaths.resolve_user_base_directory(user_id, base_dir_override=user_db_base)
                    / "chroma_storage"
                )
                try:
                    chroma_dir.stat()
                except FileNotFoundError:
                    return 0
            except Exception as storage_exc:
                raise RuntimeError("DSR embedding storage availability could not be determined") from storage_exc
            raise RuntimeError("DSR embedding store unavailable; cannot confirm erasure") from exc

        try:
            collections = manager.list_collections()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to list ChromaDB collections for user {user_id}: {exc}"
            ) from exc

        total_embeddings = 0
        for col in collections:
            try:
                total_embeddings += col.count()
            except Exception as exc:
                logger.debug(
                    "Failed to count ChromaDB collection before deletion for user {}: {}",
                    user_id,
                    type(exc).__name__,
                )
            try:
                manager.delete_collection(col.name)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to delete collection '{col.name}' for user {user_id}: {exc}"
                ) from exc
        return total_embeddings

    return await asyncio.to_thread(_erase_sync)


async def _erase_audit_events(user_id: int) -> int:
    """Hard-delete audit events for a user."""
    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import _resolve_audit_storage_mode

    shared_mode = _resolve_audit_storage_mode() == "shared"
    path = (
        DatabasePaths.get_shared_audit_db_path()
        if shared_mode
        else DatabasePaths.get_audit_db_path(user_id)
    )
    if shared_mode:
        return await asyncio.to_thread(
            _sqlite_hard_delete_sync,
            path,
            [("DELETE FROM audit_events WHERE tenant_user_id = ?", (str(user_id),))],
        )
    return await asyncio.to_thread(
        _sqlite_hard_delete_sync,
        path,
        [("DELETE FROM audit_events", ())],
    )


def _erase_study_data_sync(
    user_id: int, *, backend: Any | None = None, require_existing: bool = False,
) -> int:
    if backend is None and not _notes_content_backend_is_postgres():
        path = DatabasePaths.get_chacha_db_path(user_id)
        if require_existing and not path.exists():
            raise DataSubjectRequestCoverageUnavailableError(f"DSR study store missing for {path}")
        counts = erase_study_data_sqlite(path)
        return sum(counts.values())
    db = _open_study_chacha_db(user_id, backend=backend)
    if db is None:
        if require_existing:
            raise DataSubjectRequestCoverageUnavailableError("DSR study store unavailable")
        return 0
    try:
        counts = erase_study_data(db)
        return sum(counts.values())
    finally:
        _close_study_chacha_db(db, shared_backend=backend is not None)


async def _erase_study_data(
    user_id: int, *, backend: Any | None = None, require_existing: bool = False,
) -> int:
    """Hard-delete all ChaCha study table rows owned by a user on SQLite or PostgreSQL."""
    return await asyncio.to_thread(
        _erase_study_data_sync, user_id, backend=backend, require_existing=require_existing,
    )


def _export_study_data_sync(
    user_id: int, *, backend: Any | None = None, require_existing: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if backend is None and not _notes_content_backend_is_postgres():
        path = DatabasePaths.get_chacha_db_path(user_id)
        if require_existing and not path.exists():
            raise DataSubjectRequestCoverageUnavailableError(f"DSR study store missing for {path}")
        return export_study_data_sqlite(path)
    db = _open_study_chacha_db(user_id, backend=backend)
    if db is None:
        if require_existing:
            raise DataSubjectRequestCoverageUnavailableError("DSR study store unavailable")
        return {}
    try:
        return export_study_data(db)
    finally:
        _close_study_chacha_db(db, shared_backend=backend is not None)


async def _export_study_data(
    user_id: int, *, backend: Any | None = None, require_existing: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Export every ChaCha study table row owned by a user on SQLite or PostgreSQL."""
    return await asyncio.to_thread(
        _export_study_data_sync, user_id, backend=backend, require_existing=require_existing,
    )


def _sqlite_select_all_sync(path: Path, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    if not path.exists():
        raise DataSubjectRequestCoverageUnavailableError(
            f"DSR subject store missing for {path}"
        )
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
        return [{k: json_safe_value(v) for k, v in dict(row).items()} for row in rows]


async def _export_media_records(user_id: int) -> list[dict[str, Any]]:
    if _notes_content_backend_is_postgres():
        raise DataSubjectRequestCoverageUnavailableError(
            "PostgreSQL DSR export is not implemented for media_records"
        )
    return await asyncio.to_thread(
        _sqlite_select_all_sync,
        DatabasePaths.get_media_db_path(user_id),
        "SELECT * FROM Media WHERE deleted = 0 AND is_trash = 0",
    )


async def _export_chat_messages(user_id: int) -> dict[str, list[dict[str, Any]]]:
    if _notes_content_backend_is_postgres():
        raise DataSubjectRequestCoverageUnavailableError(
            "PostgreSQL DSR export is not implemented for chat_messages"
        )
    path = DatabasePaths.get_chacha_db_path(user_id)
    if await asyncio.to_thread(_has_workspace_chat_startup_receipts, path):
        return await asyncio.to_thread(export_workspace_chat_startup_chats, path, str(user_id))
    conversations = await asyncio.to_thread(
        _sqlite_select_all_sync,
        path,
        "SELECT * FROM conversations WHERE client_id = ? AND deleted = 0",
        (str(user_id),),
    )
    messages = await asyncio.to_thread(
        _sqlite_select_all_sync,
        path,
        "SELECT m.* FROM messages m JOIN conversations c ON m.conversation_id = c.id "
        "WHERE c.client_id = ? AND c.deleted = 0 AND m.deleted = 0",
        (str(user_id),),
    )
    return {"conversations": conversations, "messages": messages}


async def _export_notes(user_id: int) -> list[dict[str, Any]]:
    if _notes_content_backend_is_postgres():
        raise DataSubjectRequestCoverageUnavailableError(
            "PostgreSQL DSR export is not implemented for notes"
        )
    return await asyncio.to_thread(
        _sqlite_select_all_sync,
        DatabasePaths.get_chacha_db_path(user_id),
        "SELECT * FROM notes WHERE deleted = 0",
    )


async def _export_audit_events(user_id: int) -> list[dict[str, Any]]:
    from tldw_Server_API.app.core.Audit.storage_mode import resolve_audit_storage_mode
    from tldw_Server_API.app.core.config import settings

    shared_mode = resolve_audit_storage_mode(settings) == "shared"
    path = (
        DatabasePaths.get_shared_audit_db_path()
        if shared_mode
        else DatabasePaths.get_audit_db_path(user_id)
    )
    if shared_mode:
        return await asyncio.to_thread(
            _sqlite_select_all_sync,
            path,
            "SELECT * FROM audit_events WHERE tenant_user_id = ?",
            (str(user_id),),
        )
    return await asyncio.to_thread(_sqlite_select_all_sync, path, "SELECT * FROM audit_events")


async def _export_embeddings(user_id: int) -> list[dict[str, Any]]:
    count = await _count_embeddings(user_id)
    return [{"collection_embedding_count": count}] if count else []


_EXPORT_HANDLERS: dict[str, Any] = {
    "media_records": _export_media_records,
    "chat_messages": _export_chat_messages,
    "notes": _export_notes,
    "study_data": partial(_export_study_data, require_existing=True),
    "embeddings": _export_embeddings,
    "audit_events": _export_audit_events,
}


_ERASURE_HANDLERS: dict[str, Any] = {
    "media_records": _erase_media_records,
    # Recorded stores were readable during preview. Their disappearance is
    # distinct from the older standalone helpers' absent-file no-op.
    "chat_messages": partial(_erase_chat_messages, require_existing=True),
    "notes": partial(_erase_notes, require_existing=True),
    "study_data": partial(_erase_study_data, require_existing=True),
    "embeddings": _erase_embeddings,
    "audit_events": _erase_audit_events,
}


async def execute_dsr_export(
    *,
    request_id: int,
    user_id: int,
    selected_categories: list[str],
    dsr_repo: AuthnzDataSubjectRequestsRepo,
    principal: AuthPrincipal | None = None,
) -> dict[str, Any]:
    """Orchestrate DSR data export across all selected categories under the execution guard."""
    categories = list(selected_categories)
    try:
        async with dsr_repo.erasure_guard(request_id) as connection:
            async def checkpoint(
                status: str, completed: dict[str, int] | None = None, errors: dict[str, str] | None = None,
            ) -> dict[str, int]:
                return await dsr_repo.update_request_status(
                    request_id,
                    status,
                    connection=connection,
                    user_id=user_id,
                    categories=categories,
                    completed=completed,
                    errors=errors,
                    expected_request_type="export",
                )

            await checkpoint("executing")
            executed_by = (
                getattr(principal, "principal_id", None) or getattr(principal, "user_id", None)
                if principal is not None
                else None
            )
            logger.info(
                "DSR export started: request_id={} user_id={} executed_by={} categories={}",
                request_id, user_id, executed_by, categories,
            )

            data: dict[str, Any] = {}
            completed: dict[str, int] = {}
            errors: dict[str, str] = {}

            for category in categories:
                handler = _EXPORT_HANDLERS.get(category)
                if handler is None:
                    errors[category] = f"No export handler for category '{category}'"
                    continue
                try:
                    exported = await handler(user_id)
                except Exception:
                    logger.error("DSR export failed for category '{}' user {}", category, user_id)
                    errors[category] = "Export handler failed"
                else:
                    data[category] = exported
                    if isinstance(exported, dict):
                        completed[category] = sum(len(v) if isinstance(v, list) else 1 for v in exported.values())
                    elif isinstance(exported, list):
                        completed[category] = len(exported)
                    else:
                        completed[category] = 0

            final_status = "completed" if not errors else "failed"
            await checkpoint(final_status, completed, errors)
    except ErasureConflict as exc:
        raise HTTPException(status_code=409, detail="export_request_conflict") from exc

    return {
        "request_id": request_id,
        "user_id": user_id,
        "status": final_status,
        "categories": data,
        "errors": errors,
    }


async def execute_dsr_erasure(
    *,
    request_id: int,
    user_id: int,
    selected_categories: list[str],
    dsr_repo: AuthnzDataSubjectRequestsRepo,
    principal: AuthPrincipal | None = None,
) -> dict[str, Any]:
    """Resume a recorded erasure under its database-owned execution guard."""
    categories = list(selected_categories)
    try:
        async with dsr_repo.erasure_guard(request_id) as connection:
            async def checkpoint(
                status: str, completed: dict[str, int] | None = None, errors: dict[str, str] | None = None,
            ) -> dict[str, int]:
                return await dsr_repo.update_request_status(
                    request_id, status, connection=connection, user_id=user_id,
                    categories=categories, completed=completed, errors=errors,
                )

            completed = await checkpoint("executing")
            logger.info(
                "DSR erasure started: request_id={} user_id={} executed_by={}",
                request_id, user_id, getattr(principal, "user_id", None),
            )
            results: dict[str, Any] = {}
            errors: dict[str, str] = {}

            async def run_category(category: str) -> None:
                try:
                    count = await _ERASURE_HANDLERS[category](user_id)
                except Exception:
                    logger.error("DSR erasure failed for category '{}' user {}", category, user_id)
                    errors[category] = "Erasure handler failed"
                    results[category] = {"deleted_count": 0, "status": "error", "error": errors[category]}
                else:
                    completed[category] = count
                    results[category] = {"deleted_count": count, "status": "ok"}
                    await checkpoint("executing", completed)

            for category in categories:
                if category in completed:
                    results[category] = {"deleted_count": completed[category], "status": "ok"}
                else:
                    # A synchronous delete can outlive the HTTP caller. Hold the
                    # guard through its checkpoint even on repeated cancellation.
                    await await_cancellation_safe_cleanup(run_category(category))

            final_status = "failed" if errors else "completed"
            await checkpoint(final_status, completed, errors)
    except ErasureConflict as exc:
        raise HTTPException(status_code=409, detail="erasure_request_conflict") from exc

    return {
        "request_id": request_id,
        "user_id": user_id,
        "status": final_status,
        "categories": results,
        "errors": errors,
    }
