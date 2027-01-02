"""Public API for the incremental Media DB package."""

import contextlib
import json
from collections.abc import Iterator, Sequence
from itertools import batched
from typing import TYPE_CHECKING, Any, Protocol, cast

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db import (
    legacy_content_queries,
    legacy_maintenance,
    legacy_reads,
    legacy_state,
    legacy_wrappers,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.repositories import (
    MAX_OPERATION_OWNED_CLONE_MEDIA,
    CloneSnapshotRepository,
    DocumentVersionsRepository,
    KeywordsRepository,
    MediaRepository,
    OperationOwnedMediaPublicationState,
    OperationOwnedMediaReadiness,
    OperationOwnedMediaReference,
    OperationOwnedMediaResult,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories import (
    hash_media_clone_snapshot as _hash_media_clone_snapshot,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_lookup_repository import (
    MediaLookupRepository,
    bounded_media_page_size,
    visible_trash_filter,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import (
    MediaSearchRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.defaults import (
    build_media_runtime_config,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import (
    MediaDbRuntimeConfig,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import (
    create_media_database as runtime_create_media_database,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.postgres_literal_substring import postgres_lowered_position
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import (
    MediaDbFactory,
    MediaDbSession,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import (
    MediaDbLike,
    MediaDbReadLike,
    is_media_database_like,
    media_read_transaction,
    unwrap_media_database_like,
)
from tldw_Server_API.app.core.DB_Management.media_db.services import (
    media_details_service,
)
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.Sharing.clone_models import MediaCloneSnapshot


class MediaWriterLike(Protocol):
    """Structural contract for repository-like media writers."""

    def add_media_with_keywords(self, **kwargs: Any) -> tuple[Any, Any, Any]:
        """Persist media content and return the legacy result tuple."""


def _require_read_method(
    db: Any,
    method_name: str,
    *,
    error_message: str,
) -> Any:
    db_instance = unwrap_media_database_like(db)
    if not callable(getattr(db_instance, method_name, None)):
        raise TypeError(error_message)  # noqa: TRY003
    return db_instance


def _deleted_false_value(db_instance: Any) -> bool | int:
    backend_name = getattr(getattr(db_instance, "backend_type", None), "name", None)
    return False if backend_name == "POSTGRESQL" else 0


def _raise_read_error(operation: str, exc: Exception) -> None:
    raise DatabaseError(f"{operation} failed") from exc  # noqa: TRY003


def _supports_keyword_delete_repository(db_instance: Any) -> bool:
    """Return whether a DB-like object can drive KeywordsRepository.soft_delete()."""
    required_attrs = (
        "client_id",
        "transaction",
        "_fetchall_with_connection",
        "_execute_with_connection",
        "_get_current_utc_timestamp_str",
        "_log_sync_event",
        "_delete_fts_keyword",
    )
    return all(hasattr(db_instance, attr) for attr in required_attrs)


def create_media_database(
    client_id: str,
    *,
    db_path: str | None = None,
    backend: Any = None,
    config: Any = None,
    existing_only: bool = False,
) -> "MediaDatabase":
    """Create a MediaDatabase, optionally opening only existing, unmodified schema."""
    db = runtime_create_media_database(
        client_id,
        db_path=db_path,
        backend=backend,
        config=config,
        runtime=build_media_runtime_config(),
        **({"existing_only": True} if existing_only else {}),
    )
    return cast("MediaDatabase", db)


@contextlib.contextmanager
def managed_media_database(
    client_id: str,
    *,
    db_path: str | None = None,
    backend=None,
    config=None,
    initialize: bool = True,
    existing_only: bool = False,
    suppress_init_exceptions: tuple[type[BaseException], ...] = (),
    suppress_close_exceptions: tuple[type[BaseException], ...] = (),
) -> Iterator["MediaDatabase"]:
    """Manage a MediaDatabase; existing-only sessions never bootstrap its schema."""
    db = create_media_database(
        client_id,
        db_path=db_path,
        backend=backend,
        config=config,
        **({"existing_only": True} if existing_only else {}),
    )
    try:
        if initialize and not existing_only:
            if suppress_init_exceptions:
                with contextlib.suppress(*suppress_init_exceptions):
                    db.initialize_db()
            else:
                db.initialize_db()
        yield db
    finally:
        if suppress_close_exceptions:
            with contextlib.suppress(*suppress_close_exceptions):
                db.close_connection()
        else:
            db.close_connection()


def get_media_repository(db: MediaDbLike | MediaWriterLike) -> MediaRepository | MediaWriterLike:
    """Return a repository-backed media ingest interface for DB sessions or writer doubles."""
    add_media = getattr(db, "add_media_with_keywords", None)
    transaction = getattr(db, "transaction", None)
    if callable(add_media) and not callable(transaction):
        return db
    return MediaRepository.from_legacy_db(db)


def get_media_by_id(
    db: MediaDbLike | MediaDbReadLike | MediaDbSession,
    media_id: int,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return a media record by ID through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).by_id(
            media_id,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_by_id",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_media_by_id(
        media_id,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


def read_media_clone_snapshots(
    db: MediaDbLike,
    media_ids: Sequence[int],
) -> dict[int, "MediaCloneSnapshot"]:
    """Read cloneable Media rows through one repository-owned source snapshot."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return CloneSnapshotRepository.from_legacy_db(db_instance).read(media_ids)
    reader = _require_read_method(
        db,
        "read_media_clone_snapshots",
        error_message="db must expose the Media DB clone snapshot read contract.",
    )
    return reader.read_media_clone_snapshots(media_ids)


def read_operation_owned_clone_media_readiness(
    db: MediaDbLike,
    *,
    operation_id: str,
    items: Sequence[tuple[str, str]],
) -> dict[str, OperationOwnedMediaReadiness]:
    """Read canonical readiness for exact pending clone Media identities."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).read_operation_owned_clone_media_readiness(
        operation_id=operation_id,
        items=items,
    )


def read_operation_owned_clone_media_publication_state(
    db: MediaDbLike,
    *,
    operation_id: str,
    limit: int = 100,
) -> OperationOwnedMediaPublicationState:
    """Read durable pending/promoted clone Media publication proof."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).read_operation_owned_clone_media_publication_state(
        operation_id=operation_id,
        limit=limit,
    )


def hash_media_clone_snapshot(snapshot: "MediaCloneSnapshot") -> str:
    """Return the repository-owned canonical content identity for a snapshot."""
    return _hash_media_clone_snapshot(snapshot)


def insert_operation_owned_clone_media(
    db: MediaDbLike,
    *,
    snapshot: "MediaCloneSnapshot",
    operation_id: str,
    source_identity: str,
    expected_content_hash: str,
) -> OperationOwnedMediaResult:
    """Insert or replay an isolated operation-owned Media clone snapshot."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).insert_operation_owned_clone_media(
        snapshot=snapshot,
        operation_id=operation_id,
        source_identity=source_identity,
        expected_content_hash=expected_content_hash,
    )


def delete_operation_owned_clone_media(
    db: MediaDbLike,
    *,
    operation_id: str,
    source_identity: str,
    expected_content_hash: str,
) -> int:
    """Hard-delete the exact operation-owned Media clone graph."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).delete_operation_owned_clone_media(
        operation_id=operation_id,
        source_identity=source_identity,
        expected_content_hash=expected_content_hash,
    )


def list_operation_owned_clone_media(
    db: MediaDbLike,
    *,
    operation_id: str,
    limit: int = 100,
) -> list[OperationOwnedMediaReference]:
    """Return bounded pending clone Media identities for one operation."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).list_operation_owned_clone_media(operation_id=operation_id, limit=limit)


def confirm_operation_owned_clone_media(
    db: MediaDbLike,
    *,
    operation_id: str,
    source_identity: str,
    expected_content_hash: str,
) -> int:
    """Activate and clear markers from one exact pending clone Media row."""
    db_instance = unwrap_media_database_like(db)
    return CloneSnapshotRepository.from_legacy_db(
        db_instance
    ).confirm_operation_owned_clone_media(
        operation_id=operation_id,
        source_identity=source_identity,
        expected_content_hash=expected_content_hash,
    )


def get_media_status_by_id(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return lightweight media readiness fields without loading document content."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).status_by_id(
            media_id,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_status_by_id",
        error_message="db must expose the lightweight Media DB status read contract.",
    )
    return reader.get_media_status_by_id(
        media_id,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


# Both backends support LTRIM(text, characters). Match str.strip() for blank
# documents without stripping leading whitespace from the returned prefix.
_PREVIEW_WHITESPACE = (
    "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004"
    "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)


def get_media_preview_excerpt(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    max_chars: int,
    version_number: int | None = None,
) -> tuple[str, int] | None:
    """Read only the visible prefix and full character count of the head or an exact active version."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    db_instance = unwrap_media_database_like(db)
    if not is_media_database_like(db_instance):
        # Compatibility for lightweight readers without a SQL session.
        read_excerpt = getattr(db_instance, "get_media_preview_excerpt", None)
        if callable(read_excerpt):
            excerpt = read_excerpt(media_id, max_chars=max_chars, version_number=version_number)
            if excerpt is None:
                return None
            prefix, total_chars = excerpt
            clipped = str(prefix)[:max_chars]
            total = int(total_chars)
            if not clipped or (total <= len(clipped) and not clipped.strip()):
                return None
            return clipped, total
        record = get_media_by_id(db_instance, media_id)
        if record is not None and version_number is not None:
            record = get_document_version(db_instance, media_id, version_number=version_number)
        text = str((record or {}).get("content") or "")
        return (text[:max_chars], len(text)) if text.strip() else None

    params: tuple[Any, ...] = (max_chars, media_id)
    if version_number is None:
        query = """
            SELECT SUBSTR(m.content, 1, ?) AS content, LENGTH(m.content) AS total_chars
            FROM Media m
            WHERE m.id = ? AND m.deleted = 0 AND m.is_trash = 0
              AND m.system_operation_id IS NULL AND LTRIM(m.content, ?) <> ''
            LIMIT 1
        """
    else:
        query = """
            SELECT SUBSTR(dv.content, 1, ?) AS content, LENGTH(dv.content) AS total_chars
            FROM DocumentVersions dv JOIN Media m ON m.id = dv.media_id
            WHERE m.id = ? AND m.deleted = 0 AND m.is_trash = 0 AND m.system_operation_id IS NULL
              AND dv.version_number = ? AND dv.deleted = 0 AND LTRIM(dv.content, ?) <> ''
            LIMIT 1
        """
        params += (version_number,)
    try:
        row = db_instance.execute_query(query, (*params, _PREVIEW_WHITESPACE)).fetchone()
    except Exception as exc:
        raise DatabaseError("get_media_preview_excerpt failed") from exc
    return (row["content"], row["total_chars"]) if row else None


def get_media_source_projection(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    max_chars: int,
    owner_user_id: str | None = None,
    current_content_only: bool = False,
    for_update: bool = False,
) -> dict[str, Any] | None:
    """Return a bounded active text projection and Media revision for generation from stored media."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).source_projection_by_id(
            media_id,
            max_chars=max_chars,
            owner_user_id=owner_user_id,
            current_content_only=current_content_only,
            for_update=for_update,
        )
    reader = _require_read_method(
        db,
        "get_media_source_projection",
        error_message="db must expose the bounded Media DB source read contract.",
    )
    if current_content_only:
        return reader.get_media_source_projection(
            media_id, max_chars=max_chars, owner_user_id=owner_user_id,
            current_content_only=True, for_update=for_update,
        )
    if owner_user_id is None:
        return reader.get_media_source_projection(media_id, max_chars=max_chars)
    return reader.get_media_source_projection(
        media_id,
        max_chars=max_chars,
        owner_user_id=owner_user_id,
    )


def has_unvectorized_chunks(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
) -> bool:
    """Return whether active unvectorized chunks exist for a media item."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            cursor = db_instance.execute_query(
                "SELECT 1 FROM UnvectorizedMediaChunks c WHERE media_id = ? AND deleted = 0 "
                "AND EXISTS (SELECT 1 FROM Media m WHERE m.id = c.media_id "
                "AND m.system_operation_id IS NULL) LIMIT 1",
                (media_id,),
            )
            return cursor.fetchone() is not None
        except Exception as exc:
            _raise_read_error("has_unvectorized_chunks", exc)

    reader = _require_read_method(
        db,
        "has_unvectorized_chunks",
        error_message="db must expose the Media DB read contract.",
    )
    return bool(reader.has_unvectorized_chunks(media_id))


def get_media_by_uuid(
    db: MediaDbLike | MediaDbReadLike,
    media_uuid: str,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return a media record by UUID through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).by_uuid(
            media_uuid,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_by_uuid",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_media_by_uuid(
        media_uuid,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


def get_media_by_url(
    db: MediaDbLike | MediaDbReadLike,
    url: str,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return a media record by URL through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).by_url(
            url,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_by_url",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_media_by_url(
        url,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


def get_media_by_hash(
    db: MediaDbLike | MediaDbReadLike,
    content_hash: str,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return a media record by hash through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).by_hash(
            content_hash,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_by_hash",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_media_by_hash(
        content_hash,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


def get_media_by_title(
    db: MediaDbLike | MediaDbReadLike,
    title: str,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return a media record by title through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).by_title(
            title,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
    reader = _require_read_method(
        db,
        "get_media_by_title",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_media_by_title(
        title,
        include_deleted=include_deleted,
        include_trash=include_trash,
    )


def search_media(
    db: MediaDbLike | MediaDbReadLike,
    search_query: str | None,
    *,
    picker_only: bool = False,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Search media through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaSearchRepository.from_legacy_db(db_instance).search(
            search_query=search_query,
            picker_only=picker_only,
            **kwargs,
        )

    reader = _require_read_method(
        db,
        "search_media_db",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.search_media_db(search_query=search_query, **kwargs)


def list_document_versions(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    include_content: bool = False,
    include_deleted: bool = False,
    limit: int | None = None,
    offset: int | None = 0,
) -> list[dict[str, Any]]:
    """List document versions through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return DocumentVersionsRepository.from_legacy_db(db_instance).list(
            media_id=media_id,
            include_content=include_content,
            include_deleted=include_deleted,
            limit=limit,
            offset=offset,
        )
    reader = _require_read_method(
        db,
        "get_all_document_versions",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_all_document_versions(
        media_id=media_id,
        include_content=include_content,
        include_deleted=include_deleted,
        limit=limit,
        offset=offset,
    )


def get_all_document_versions(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    include_content: bool = False,
    include_deleted: bool = False,
    limit: int | None = None,
    offset: int | None = 0,
) -> list[dict[str, Any]]:
    """Backward-compatible alias for listing document versions."""
    return list_document_versions(
        db,
        media_id,
        include_content=include_content,
        include_deleted=include_deleted,
        limit=limit,
        offset=offset,
    )


def create_document_version(
    db: MediaDbLike,
    media_id: int,
    content: str,
    *,
    prompt: str | None = None,
    analysis_content: str | None = None,
    safe_metadata: str | None = None,
    version_uuid: str | None = None,
) -> dict[str, Any]:
    """Create a document version through the package-level write helper."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return DocumentVersionsRepository.from_legacy_db(db_instance).create(
            media_id=media_id,
            content=content,
            prompt=prompt,
            analysis_content=analysis_content,
            safe_metadata=safe_metadata,
            **({"version_uuid": version_uuid} if version_uuid is not None else {}),
        )

    create_version = getattr(db_instance, "create_document_version", None)
    if not callable(create_version):
        raise TypeError("db must expose the Media DB document-version contract.")  # noqa: TRY003
    return create_version(
        media_id=media_id,
        content=content,
        prompt=prompt,
        analysis_content=analysis_content,
        safe_metadata=safe_metadata,
        **({"version_uuid": version_uuid} if version_uuid is not None else {}),
    )


def patch_keywords_for_media(
    db: MediaDbLike,
    media_id: int,
    keywords: list[str],
    *,
    mode: str,
) -> list[str]:
    """Atomically add, remove, or replace links and return the resulting keywords."""
    repo = KeywordsRepository.from_legacy_db(unwrap_media_database_like(db))
    return repo.patch_keywords(media_id, keywords, mode=mode)


def update_keywords_for_media(
    db: MediaDbLike,
    media_id: int,
    keywords: list[str],
    *,
    conn: Any | None = None,
):
    """Replace media keywords through the package-level write helper."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return KeywordsRepository.from_legacy_db(db_instance).replace_keywords(
            media_id=media_id,
            keywords=keywords,
            conn=conn,
        )

    update_keywords = getattr(db_instance, "update_keywords_for_media", None)
    if not callable(update_keywords):
        raise TypeError("db must expose the Media DB keyword-update contract.")  # noqa: TRY003
    return update_keywords(media_id=media_id, keywords=keywords, conn=conn)


def soft_delete_keyword(
    db: MediaDbLike,
    keyword: str,
) -> bool:
    """Soft-delete a keyword through the package-level write helper."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance) or _supports_keyword_delete_repository(db_instance):
        return KeywordsRepository.from_legacy_db(db_instance).soft_delete(keyword)

    soft_delete = getattr(db_instance, "soft_delete_keyword", None)
    if not callable(soft_delete):
        raise TypeError("db must expose the Media DB keyword-delete contract.")  # noqa: TRY003
    return bool(soft_delete(keyword))


def soft_delete_document_version(
    db: MediaDbLike,
    version_uuid: str,
) -> bool:
    """Soft-delete a document version through the package-level write helper."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return DocumentVersionsRepository.from_legacy_db(db_instance).soft_delete(version_uuid)

    soft_delete = getattr(db_instance, "soft_delete_document_version", None)
    if not callable(soft_delete):
        raise TypeError("db must expose the Media DB document-version delete contract.")  # noqa: TRY003
    return bool(soft_delete(version_uuid))


def get_paginated_files(
    db: MediaDbLike,
    *,
    page: int = 1,
    results_per_page: int = 50,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Return paginated active media rows using the database's native list method."""
    results_per_page = bounded_media_page_size(results_per_page)
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).paginated_files(
            page=page,
            results_per_page=results_per_page,
        )
    paginated = getattr(db_instance, "get_paginated_files", None)
    if callable(paginated):
        return paginated(page=page, results_per_page=results_per_page)

    paginated = getattr(db_instance, "get_paginated_media_list", None)
    if callable(paginated):
        return paginated(page=page, results_per_page=results_per_page)

    reader = _require_read_method(
        db,
        "get_paginated_files",
        error_message="db must expose the Media DB list contract.",
    )
    return reader.get_paginated_files(page=page, results_per_page=results_per_page)


def list_media_vector_tombstones(
    db: "MediaDatabase", *, owner_id: int, after_id: int, limit: int
) -> list[int]:
    """Page ordinary tombstones for the owner-specific vector maintenance job."""
    if owner_id <= 0 or limit <= 0:
        raise ValueError("Expected a positive owner and page size")
    if db.backend_type == BackendType.POSTGRESQL:
        # Ordinary RLS hides tombstones. Limit the privileged scope to this
        # explicit owner predicate. client_id changes on deletion and cannot
        # establish ownership of historical rows in a shared database.
        from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

        with scoped_context(user_id=owner_id, is_admin=True):
            rows = db.execute_query(
                "SELECT id FROM Media WHERE deleted IS TRUE AND owner_user_id = ? "
                "AND system_operation_id IS NULL AND id > ? ORDER BY id LIMIT ?",
                (owner_id, after_id, limit),
            ).fetchall()
    else:
        # The caller has confined SQLite to this owner's directory.
        rows = db.execute_query(
            "SELECT id FROM Media WHERE deleted = 1 AND (owner_user_id = ? OR owner_user_id IS NULL) "
            "AND system_operation_id IS NULL AND id > ? ORDER BY id LIMIT ?",
            (owner_id, after_id, limit),
        ).fetchall()
    return [int(row["id"]) for row in rows]


def list_trashed_media_ids(db: MediaDbLike) -> list[int]:
    """Ids of every user-visible trashed media item (system-operation rows excluded)."""
    where, params = visible_trash_filter(db)
    rows = db.execute_query(f"SELECT id FROM Media WHERE {where}", params).fetchall()  # nosec B608 -- Fixed predicates.
    return [int(row["id"]) for row in rows or []]


def count_trashed_media(db: MediaDbLike) -> int:
    where, params = visible_trash_filter(db)
    row = db.execute_query(
        f"SELECT COUNT(*) AS total_items FROM Media WHERE {where}", params,  # nosec B608 -- Fixed predicates.
    ).fetchone()
    return int(row["total_items"]) if row else 0


def _false_literal(db: MediaDbLike) -> Any:
    return False if "postgres" in str(getattr(db, "backend_type", "")).lower() else 0


def get_navigation_source_revision(db: MediaDbLike, media_id: int) -> list[list[Any]]:
    """Read the generations of the five child collections without selecting their bodies.

    Media rows are versioned on update. Structure and chunk rebuilds allocate new
    row IDs, including when the replacement contains the same number of headings.
    Include tombstones so a soft deletion also advances the generation.
    """
    rows = db.execute_query(
        """
        SELECT 1 AS source, COUNT(*) AS n, MAX(id) AS newest, SUM(version) AS revisions,
               MAX(CAST(last_modified AS TEXT)) AS modified FROM Transcripts WHERE media_id = ?
        UNION ALL
        SELECT 2, COUNT(*), MAX(id), SUM(version), MAX(CAST(last_modified AS TEXT)) FROM DocumentVersions WHERE media_id = ?
        UNION ALL
        SELECT 3, COUNT(*), MAX(id), SUM(version), MAX(CAST(last_modified AS TEXT)) FROM DocumentStructureIndex WHERE media_id = ?
        UNION ALL
        SELECT 4, COUNT(*), MAX(id), SUM(version), MAX(CAST(last_modified AS TEXT)) FROM UnvectorizedMediaChunks WHERE media_id = ?
        UNION ALL
        SELECT 5, COUNT(*), MAX(id), SUM(version), MAX(CAST(last_modified AS TEXT)) FROM MediaFiles WHERE media_id = ?
        ORDER BY source
        """,
        (media_id,) * 5,
    ).fetchall()
    return [[row[key] for key in ("source", "n", "newest", "revisions", "modified")] for row in rows]


def list_document_structure_headings(db: MediaDbLike, media_id: int) -> list[Any]:
    """Live section/header rows of a document's structure index, in reading order."""
    return db.execute_query(
        """
        SELECT id, parent_id, level, title, start_char, end_char, order_index, path
        FROM DocumentStructureIndex
        WHERE media_id = ? AND deleted = ? AND kind IN ('section', 'header')
        ORDER BY COALESCE(level, 0) ASC, COALESCE(order_index, 2147483647) ASC, start_char ASC, id ASC
        """,
        (media_id, _false_literal(db)),
    ).fetchall() or []


def list_chunk_metadata(db: MediaDbLike, media_id: int) -> list[Any]:
    """Live unvectorized chunks that carry metadata, in chunk order."""
    return db.execute_query(
        """
        SELECT chunk_index, start_char, end_char, metadata
        FROM UnvectorizedMediaChunks
        WHERE media_id = ? AND deleted = ? AND metadata IS NOT NULL
        ORDER BY chunk_index ASC, id ASC
        """,
        (media_id, _false_literal(db)),
    ).fetchall() or []


def get_active_document_version_uuid(db: MediaDbLike, media_id: int, version_number: int) -> str | None:
    """The uuid of a live version of a live, untrashed media item, or None."""
    row = db.execute_query(
        """
        SELECT dv.uuid
        FROM DocumentVersions dv
        JOIN Media m ON dv.media_id = m.id
        WHERE dv.media_id = ?
          AND dv.version_number = ?
          AND dv.deleted = 0
          AND m.deleted = 0
          AND m.is_trash = 0
        """,
        (media_id, version_number),
    ).fetchone()
    return None if not row else (row["uuid"] if hasattr(row, "keys") else row[0])


def describe_media_schema(db: MediaDbLike) -> dict[str, Any]:
    """SQLite schema diagnostics: table names, Media/MediaModifications columns, user media count."""
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        def _columns(name: str) -> list[str]:
            try:
                cursor.execute(f"PRAGMA table_info({name})")  # nosec B608 - fixed table names below
                return [col[1] for col in cursor.fetchall()]
            except Exception as exc:  # noqa: BLE001 - diagnostics degrade per table
                logger.warning("Failed to introspect columns for table {}: {}", name, type(exc).__name__)
                return []

        media_columns = _columns("Media")
        media_mods_columns = _columns("MediaModifications")
        cursor.execute("SELECT COUNT(*) FROM Media WHERE system_operation_id IS NULL")
        row = cursor.fetchone()
    return {
        "tables": tables,
        "media_columns": media_columns,
        "media_mods_columns": media_mods_columns,
        "media_count": int(row[0]) if row else 0,
    }


def get_paginated_trash_files(
    db: MediaDbLike,
    *,
    page: int = 1,
    results_per_page: int = 50,
    search: str | None = None,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Return paginated trashed media rows using the database's native list method."""
    results_per_page = bounded_media_page_size(results_per_page)
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return MediaLookupRepository.from_legacy_db(db_instance).paginated_trash(
            page=page,
            results_per_page=results_per_page,
            search=search,
        )
    term = (search or "").strip()
    search_arg = {"search": term} if term else {}
    paginated = getattr(db_instance, "get_paginated_trash_files", None)
    if callable(paginated):
        return paginated(page=page, results_per_page=results_per_page, **search_arg)

    paginated = getattr(db_instance, "get_paginated_trash_list", None)
    if callable(paginated):
        return paginated(page=page, results_per_page=results_per_page, **search_arg)

    reader = _require_read_method(
        db,
        "get_paginated_trash_files",
        error_message="db must expose the Media DB list contract.",
    )
    return reader.get_paginated_trash_files(page=page, results_per_page=results_per_page, **search_arg)


def get_distinct_media_types(
    db: MediaDbLike | MediaDbReadLike,
    *,
    include_deleted: bool = False,
    include_trash: bool = False,
    limit: int | None = None,
) -> list[str]:
    """Return distinct media types through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        read_types = MediaLookupRepository.from_legacy_db(db_instance).distinct_media_types
    else:
        read_types = _require_read_method(
            db, "get_distinct_media_types", error_message="db must expose the Media DB read contract."
        ).get_distinct_media_types
    # Existing read adapters may implement only the original unbounded signature.
    limit_options = {"limit": limit} if limit is not None else {}
    return read_types(include_deleted=include_deleted, include_trash=include_trash, **limit_options)


def get_unvectorized_chunk_count(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
) -> int | None:
    """Return the active unvectorized chunk count for a media item."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            media_id_int = int(media_id)
        except (TypeError, ValueError):
            return None

        try:
            cursor = db_instance.execute_query(
                "SELECT COUNT(*) AS chunk_count FROM UnvectorizedMediaChunks "
                "WHERE media_id = ? AND deleted = 0 AND EXISTS "
                "(SELECT 1 FROM Media m WHERE m.id = UnvectorizedMediaChunks.media_id "
                "AND m.system_operation_id IS NULL)",
                (media_id_int,),
            )
            row = cursor.fetchone()
            if not row:
                return 0
            if isinstance(row, dict):
                return int(row.get("chunk_count", 0) or 0)
            with contextlib.suppress(Exception):
                return int(row["chunk_count"] or 0)
            with contextlib.suppress(Exception):
                return int(row[0] or 0)
            return 0
        except Exception as exc:
            _raise_read_error("get_unvectorized_chunk_count", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_chunk_count",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_chunk_count(media_id)


def get_unvectorized_max_chunk_index(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
) -> int | None:
    """Return the highest active unvectorized chunk index for a media item."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            media_id_int = int(media_id)
        except (TypeError, ValueError):
            return None

        try:
            cursor = db_instance.execute_query(
                "SELECT MAX(chunk_index) AS max_chunk_index FROM UnvectorizedMediaChunks "
                "WHERE media_id = ? AND deleted = 0 AND EXISTS "
                "(SELECT 1 FROM Media m WHERE m.id = UnvectorizedMediaChunks.media_id "
                "AND m.system_operation_id IS NULL)",
                (media_id_int,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            value = row.get("max_chunk_index") if isinstance(row, dict) else row[0]
            return int(value) if value is not None else None
        except Exception as exc:
            _raise_read_error("get_unvectorized_max_chunk_index", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_max_chunk_index",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_max_chunk_index(media_id)


def get_unvectorized_anchor_indices_for_offsets(
    db: MediaDbLike | MediaDbReadLike,
    offsets: Sequence[tuple[int, int]],
) -> dict[tuple[int, int], int]:
    """Resolve (media ID, character offset) pairs to the first active covering chunk."""
    db_instance = unwrap_media_database_like(db)
    anchors: dict[tuple[int, int], int] = {}
    pairs = list(dict.fromkeys(offsets))
    if not pairs:
        return anchors
    if not is_media_database_like(db_instance):
        read_batch = getattr(db_instance, "get_unvectorized_anchor_indices_for_offsets", None)
        if callable(read_batch):
            anchors = read_batch(pairs)
            return anchors
        # Older read adapters only expose the single-offset operation.
        read_one = getattr(db_instance, "get_unvectorized_anchor_index_for_offset", None)
        if callable(read_one):
            for pair in pairs:
                try:
                    index = read_one(*pair)
                except (DatabaseError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Chunk anchor lookup failed for media {}: {}", pair[0], exc)
                    continue
                if index is not None:
                    anchors[pair] = index
        return anchors

    try:
        # One page per statement, with a fixed number of bound values per hit.
        for batch in batched(pairs, 100):
            values = ", ".join(["(CAST(? AS BIGINT), CAST(? AS BIGINT))"] * len(batch))
            params = tuple(value for pair in batch for value in pair)
            # SQLite's execute_query collects rows only for statements starting with SELECT.
            query_template = """
                SELECT r.media_id, r.approx_offset, MIN(c.chunk_index) AS chunk_index
                FROM (
                    WITH requested(media_id, approx_offset) AS (VALUES {values})
                    SELECT * FROM requested
                ) r
                JOIN Media m ON m.id = r.media_id AND m.system_operation_id IS NULL
                JOIN UnvectorizedMediaChunks c ON c.media_id = r.media_id
                WHERE c.deleted = ? AND c.start_char <= r.approx_offset AND c.end_char > r.approx_offset
                GROUP BY r.media_id, r.approx_offset
            """
            cursor = db_instance.execute_query(
                query_template.format(values=values), (*params, _deleted_false_value(db_instance)),
            )
            for row in cursor.fetchall():
                anchors[(int(row["media_id"]), int(row["approx_offset"]))] = int(row["chunk_index"])
    except Exception as exc:
        _raise_read_error("get_unvectorized_anchor_indices_for_offsets", exc)
    return anchors


def get_unvectorized_anchor_index_for_offset(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    approx_offset: int,
) -> int | None:
    """Map an approximate character offset to an unvectorized chunk index."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            cursor = db_instance.execute_query(
                """
                SELECT chunk_index
                FROM UnvectorizedMediaChunks
                WHERE media_id = ? AND deleted = 0 AND start_char IS NOT NULL AND end_char IS NOT NULL
                  AND start_char <= ? AND end_char > ?
                  AND EXISTS (SELECT 1 FROM Media m
                              WHERE m.id = UnvectorizedMediaChunks.media_id
                                AND m.system_operation_id IS NULL)
                ORDER BY chunk_index ASC
                LIMIT 1
                """,
                (media_id, approx_offset, approx_offset),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return int(row["chunk_index"]) if isinstance(row, dict) else int(row[0])
        except Exception as exc:
            _raise_read_error("get_unvectorized_anchor_index_for_offset", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_anchor_index_for_offset",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_anchor_index_for_offset(media_id, approx_offset)


def get_unvectorized_chunk_index_by_uuid(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    chunk_uuid: str,
) -> int | None:
    """Return the chunk index for a given unvectorized chunk UUID."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            cursor = db_instance.execute_query(
                "SELECT chunk_index FROM UnvectorizedMediaChunks "
                "WHERE media_id = ? AND uuid = ? AND deleted = 0 AND EXISTS "
                "(SELECT 1 FROM Media m WHERE m.id = UnvectorizedMediaChunks.media_id "
                "AND m.system_operation_id IS NULL)",
                (media_id, chunk_uuid),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return int(row["chunk_index"]) if isinstance(row, dict) else int(row[0])
        except Exception as exc:
            _raise_read_error("get_unvectorized_chunk_index_by_uuid", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_chunk_index_by_uuid",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_chunk_index_by_uuid(media_id, chunk_uuid)


def get_unvectorized_chunk_by_index(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    chunk_index: int,
) -> dict[str, Any] | None:
    """Return one unvectorized chunk row by media id and chunk index."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        try:
            cursor = db_instance.execute_query(
                """
                SELECT chunk_index, chunk_text, start_char, end_char, chunk_type
                FROM UnvectorizedMediaChunks
                WHERE media_id = ? AND chunk_index = ? AND deleted = 0
                  AND EXISTS (SELECT 1 FROM Media m
                              WHERE m.id = UnvectorizedMediaChunks.media_id
                                AND m.system_operation_id IS NULL)
                ORDER BY id DESC
                LIMIT 1
                """,
                (int(media_id), int(chunk_index)),
            )
            row = cursor.fetchone()
            return dict(row) if row else None
        except Exception as exc:
            _raise_read_error("get_unvectorized_chunk_by_index", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_chunk_by_index",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_chunk_by_index(media_id, chunk_index)


def get_unvectorized_chunks_in_range(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    start_index: int,
    end_index: int,
) -> list[dict[str, Any]]:
    """Return unvectorized chunk rows in an inclusive chunk-index range."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        if end_index < start_index:
            start_index, end_index = end_index, start_index
        try:
            cursor = db_instance.execute_query(
                """
                SELECT chunk_index, uuid, chunk_text, start_char, end_char, chunk_type
                FROM UnvectorizedMediaChunks
                WHERE media_id = ? AND deleted = 0 AND chunk_index BETWEEN ? AND ?
                  AND EXISTS (SELECT 1 FROM Media m
                              WHERE m.id = UnvectorizedMediaChunks.media_id
                                AND m.system_operation_id IS NULL)
                ORDER BY chunk_index ASC
                """,
                (media_id, start_index, end_index),
            )
            return [dict(row) for row in cursor.fetchall()]
        except Exception as exc:
            _raise_read_error("get_unvectorized_chunks_in_range", exc)

    reader = _require_read_method(
        db,
        "get_unvectorized_chunks_in_range",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.get_unvectorized_chunks_in_range(media_id, start_index, end_index)


def get_unvectorized_chunk_excerpts(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    start_index: int,
    end_index: int,
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Read active evidence in an inclusive index window with a per-row character cap."""
    if max_chars < 1 or end_index < start_index:
        raise ValueError("Invalid chunk excerpt bounds")
    db_instance = unwrap_media_database_like(db)
    if not is_media_database_like(db_instance):
        reader = getattr(db_instance, "get_unvectorized_chunk_excerpts", None)
        if callable(reader):
            rows = reader(media_id, start_index, end_index, max_chars=max_chars)
        else:
            rows = get_unvectorized_chunks_in_range(db_instance, media_id, start_index, end_index)
        excerpts = []
        limit = end_index - start_index + 1
        for row in rows:
            text = str(row.get("chunk_text") or "")
            raw_total = row.get("total_chars")
            total = int(raw_total) if raw_total is not None else len(text)
            clipped = text[:max_chars]
            if not clipped or (total <= len(clipped) and not clipped.strip()):
                continue
            if raw_total is None and not text.strip():
                continue
            excerpts.append({**row, "chunk_text": clipped, "total_chars": total})
            if len(excerpts) >= limit:
                break
        return excerpts

    try:
        cursor = db_instance.execute_query(
            """
            SELECT c.chunk_index, c.uuid, SUBSTR(c.chunk_text, 1, ?) AS chunk_text,
                   LENGTH(c.chunk_text) AS total_chars, c.start_char, c.end_char, c.chunk_type
            FROM UnvectorizedMediaChunks c JOIN Media m ON m.id = c.media_id
            WHERE c.media_id = ? AND c.deleted = 0 AND c.chunk_index BETWEEN ? AND ?
              AND m.deleted = 0 AND m.is_trash = 0 AND m.system_operation_id IS NULL
              AND LTRIM(c.chunk_text, ?) <> ''
            ORDER BY c.chunk_index ASC LIMIT ?
            """,
            (max_chars, media_id, start_index, end_index, _PREVIEW_WHITESPACE, end_index - start_index + 1),
        )
        return [dict(row) for row in cursor.fetchall()]
    except Exception as exc:
        raise DatabaseError("get_unvectorized_chunk_excerpts failed") from exc


def list_chunking_templates(
    db: MediaDbLike,
    *,
    include_builtin: bool = True,
    include_custom: bool = True,
    tags: list[str] | None = None,
    user_id: str | None = None,
    include_deleted: bool = False,
) -> list[dict[str, Any]]:
    """Return chunking templates with the same filtering shape as the legacy DB API."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        if not include_builtin and not include_custom:
            return []

        conditions: list[str] = []
        params: list[Any] = []

        if not include_deleted:
            conditions.append("deleted = ?")
            params.append(False)

        if include_builtin != include_custom:
            conditions.append("is_builtin = ?")
            params.append(include_builtin)

        if user_id:
            # Built-in templates are a shared catalog with no owner, so an owner
            # filter must not hide them. Keyed on is_builtin rather than on a
            # NULL owner: "owner IS NULL" would also match unowned *custom* rows,
            # which is the widening that makes such predicates fail open.
            conditions.append("(user_id = ? OR is_builtin = ?)")
            params.extend([user_id, True])

        query = "SELECT * FROM ChunkingTemplates"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY is_builtin DESC, name ASC"

        cursor = db_instance.execute_query(query, tuple(params))
        templates: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            template = {
                "id": row["id"],
                "uuid": row["uuid"],
                "name": row["name"],
                "description": row["description"],
                "template_json": row["template_json"],
                "is_builtin": bool(row["is_builtin"]),
                "tags": json.loads(row["tags"]) if row["tags"] else [],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "version": row["version"],
                "user_id": row["user_id"],
            }
            if tags and not any(tag in template["tags"] for tag in tags):
                continue
            templates.append(template)

        return templates

    reader = _require_read_method(
        db,
        "list_chunking_templates",
        error_message="db must expose the Media DB chunking-template contract.",
    )
    return reader.list_chunking_templates(
        include_builtin=include_builtin,
        include_custom=include_custom,
        tags=tags,
        user_id=user_id,
        include_deleted=include_deleted,
    )


def seed_builtin_templates(
    db: MediaDbLike,
    templates: list[dict[str, Any]],
) -> int:
    """Seed built-in chunking templates while preserving legacy restore semantics."""
    db_instance = unwrap_media_database_like(db)
    if not is_media_database_like(db_instance):
        writer = _require_read_method(
            db,
            "seed_builtin_templates",
            error_message="db must expose the Media DB chunking-template contract.",
        )
        return writer.seed_builtin_templates(templates)

    count = 0
    for template in templates:
        existing = db_instance.get_chunking_template(
            name=template["name"],
            include_deleted=True,
        )

        if not existing:
            try:
                db_instance.create_chunking_template(
                    name=template["name"],
                    template_json=json.dumps(template.get("template", template)),
                    description=template.get("description", ""),
                    is_builtin=True,
                    tags=template.get("tags", []),
                )
                count += 1
                logger.info(f"Seeded built-in template: {template['name']}")
            except Exception:
                logger.exception(f"Failed to seed template {template['name']}")
            continue

        if not existing["deleted"]:
            continue

        current_time = db_instance._get_current_utc_timestamp_str()
        with db_instance.transaction() as conn:
            db_instance._execute_with_connection(
                conn,
                """
                UPDATE ChunkingTemplates
                SET deleted = ?,
                    template_json = ?,
                    description = ?,
                    tags = ?,
                    updated_at = ?,
                    last_modified = ?,
                    version = version + 1,
                    client_id = ?
                WHERE id = ?
                """,
                (
                    False,
                    json.dumps(template.get("template", template)),
                    template.get("description", ""),
                    json.dumps(template.get("tags", [])),
                    current_time,
                    current_time,
                    db_instance.client_id,
                    existing["id"],
                ),
            )
        count += 1
        logger.info(f"Restored built-in template: {template['name']}")

    return count


def lookup_section_for_offset(
    db: MediaDbLike,
    media_id: int,
    char_offset: int,
) -> dict[str, Any] | None:
    """Return the most specific document section covering the supplied character offset."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        if media_id is None or char_offset is None:
            return None
        try:
            with db_instance.transaction() as conn:
                cur = db_instance._execute_with_connection(
                    conn,
                    "SELECT id, title, level, start_char, end_char FROM DocumentStructureIndex "
                    "WHERE media_id = ? AND deleted = ? AND kind IN ('section','header') "
                    "AND start_char <= ? AND end_char > ? "
                    "ORDER BY COALESCE(level, 0) DESC, start_char DESC, id ASC LIMIT 1",
                    (media_id, _deleted_false_value(db_instance), char_offset, char_offset),
                )
                row = cur.fetchone()
        except Exception as exc:
            _raise_read_error("lookup_section_for_offset", exc)

        if not row:
            return None
        if isinstance(row, dict):
            return row
        return {
            "id": row["id"],
            "title": row["title"],
            "level": row["level"],
            "start_char": row["start_char"],
            "end_char": row["end_char"],
        }

    reader = _require_read_method(
        db,
        "lookup_section_for_offset",
        error_message="db must expose the Media DB section lookup contract.",
    )
    return reader.lookup_section_for_offset(media_id, char_offset)


def lookup_section_by_heading(
    db: MediaDbLike,
    media_id: int,
    heading: str,
) -> tuple[int, int, str] | None:
    """Best-effort lookup of a section by a case-insensitive heading match."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        if not media_id or not heading:
            return None
        try:
            with db_instance.transaction() as conn:
                cur = db_instance._execute_with_connection(
                    conn,
                    "SELECT start_char, end_char, title FROM DocumentStructureIndex "
                    "WHERE media_id = ? AND deleted = ? AND kind IN ('section','header') "
                    "AND LOWER(title) LIKE LOWER(?) "
                    "ORDER BY COALESCE(level,0) DESC, (end_char - start_char) DESC LIMIT 1",
                    (media_id, _deleted_false_value(db_instance), f"%{heading.strip()}%"),
                )
                row = cur.fetchone()
        except Exception as exc:
            _raise_read_error("lookup_section_by_heading", exc)

        if not row:
            return None
        return (int(row["start_char"]), int(row["end_char"]), str(row["title"]))

    reader = _require_read_method(
        db,
        "lookup_section_by_heading",
        error_message="db must expose the Media DB section lookup contract.",
    )
    return reader.lookup_section_by_heading(media_id, heading)


def fetch_keywords_for_media(db: MediaDbLike, media_id: int) -> list[str]:
    """Return keywords for a single media row through the package-level helper."""
    return legacy_content_queries.fetch_keywords_for_media(media_id=media_id, db_instance=db)


def fetch_keywords_for_media_batch(
    db: MediaDbLike,
    media_ids: list[int],
) -> dict[int, list[str]]:
    """Return keywords for a batch of media rows through the package-level helper."""
    return legacy_content_queries.fetch_keywords_for_media_batch(
        media_ids=media_ids,
        db_instance=db,
    )


def get_full_media_details(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    include_content: bool = True,
) -> dict[str, Any] | None:
    """Return full media details through the package-level read contract."""
    return media_details_service.get_full_media_details(
        db_instance=db,
        media_id=media_id,
        include_content=include_content,
    )


def get_full_media_details_rich(
    db: MediaDbLike | MediaDbReadLike,
    media_id: int,
    *,
    include_content: bool = True,
    include_versions: bool = True,
    include_version_content: bool = False,
) -> dict[str, Any] | None:
    """Return rich media details through the package-level read contract."""
    return media_details_service.get_full_media_details_rich(
        db_instance=db,
        media_id=media_id,
        include_content=include_content,
        include_versions=include_versions,
        include_version_content=include_version_content,
    )


def get_document_version(
    db: MediaDbLike | MediaDbReadLike | MediaDbSession,
    media_id: int,
    version_number: int | None = None,
    include_content: bool = True,
) -> dict[str, Any] | None:
    """Return one document version through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        return legacy_wrappers.get_document_version(
            db_instance=db_instance,
            media_id=media_id,
            version_number=version_number,
            include_content=include_content,
        )

    get_version = getattr(db_instance, "get_document_version", None)
    if not callable(get_version):
        raise TypeError("db must expose the Media DB read contract.")
    return get_version(
        media_id=media_id,
        version_number=version_number,
        include_content=include_content,
    )


def check_media_exists(
    db: MediaDbLike,
    media_id: int | None = None,
    url: str | None = None,
    content_hash: str | None = None,
) -> int | None:
    """Return the active media id for the given lookup fields."""
    return legacy_state.check_media_exists(
        db_instance=db,
        media_id=media_id,
        url=url,
        content_hash=content_hash,
    )


def permanently_delete_item(db: MediaDbLike, media_id: int) -> bool:
    """Permanently delete a media item through the maintenance helper facade."""
    return legacy_maintenance.permanently_delete_item(
        db_instance=db,
        media_id=media_id,
    )


def permanently_delete_items(
    db: MediaDbLike,
    media_ids: list[int],
    *,
    chunk_size: int = 500,
    deleted_ids_out: list[int] | None = None,
    trash_only: bool = False,
) -> int:
    """Permanently delete many media items in chunked batch transactions; returns how many were deleted."""
    kwargs: dict[str, Any] = {"chunk_size": chunk_size}
    if deleted_ids_out is not None:
        kwargs["deleted_ids_out"] = deleted_ids_out
    if trash_only:
        kwargs["trash_only"] = True
    return legacy_maintenance.permanently_delete_items(
        db_instance=db,
        media_ids=media_ids,
        **kwargs,
    )


def get_latest_transcript_row(db: MediaDbLike | MediaDbReadLike, media_id: int) -> dict[str, Any] | None:
    """Return only the selected raw transcription, retaining structured segment fields."""
    return legacy_reads.get_latest_transcript_row(unwrap_media_database_like(db), media_id)


def get_latest_transcription(db: MediaDbLike, media_id: int) -> str | None:
    """Return the most recent transcript text for a media item."""
    return legacy_reads.get_latest_transcription(db_instance=db, media_id=media_id)


def fetch_all_keywords(db: MediaDbLike | MediaDbReadLike) -> list[str]:
    """Return all active keyword strings through the package-level read contract."""
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        order_expr = db_instance._keyword_order_expression("keyword")
        query = f"SELECT keyword FROM Keywords WHERE deleted = ? ORDER BY {order_expr}"  # nosec B608
        cursor = db_instance.execute_query(query, (False,))
        return [row["keyword"] for row in cursor.fetchall()]

    reader = _require_read_method(
        db,
        "fetch_all_keywords",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.fetch_all_keywords()


def search_keywords(db: MediaDbLike | MediaDbReadLike, query: str, limit: int = 100) -> list[str]:
    """Return up to ``limit`` active keywords matching ``query`` (TASK-13516).

    An empty query returns the first page in the backend's keyword order.
    Native suggestions use Python Unicode lowercasing for literal substring matches
    on both databases. Prefixes come first, with the backend's keyword order inside
    each group. The two queries transfer at most ``limit`` rows in total.
    """
    if limit is None or limit <= 0:
        return []
    normalized_query = str(query or "").strip()
    db_instance = unwrap_media_database_like(db)
    if is_media_database_like(db_instance):
        order_expr = db_instance._keyword_order_expression("keyword")
        order_limit = f"ORDER BY {order_expr} LIMIT ?"
        postgres = getattr(db_instance, "backend_type", None) == BackendType.POSTGRESQL
        if postgres and "\x00" in normalized_query:
            return []  # PostgreSQL text cannot contain NUL.
        with media_read_transaction(db_instance) if postgres else contextlib.nullcontext() as conn:
            binary_display = postgres and conn is not None and conn.info.encoding != "utf-8"
            # A bytea projection carries every display spelling through a limited client
            # codec. The ORDER BY still names the original text column and collation.
            select = (
                "SELECT convert_to(keyword, 'UTF8') AS keyword_utf8 FROM Keywords WHERE deleted = ?"
                if binary_display else "SELECT keyword FROM Keywords WHERE deleted = ?"
            )
            predicates: tuple[str, ...] = ("",)
            search_params: tuple[str, ...] = ()
            if normalized_query:
                if postgres and conn is not None:
                    unicode_text = conn.info.parameter_status("server_encoding") == "UTF8" and not binary_display
                    position, search_params = postgres_lowered_position(normalized_query, unicode_text=unicode_text)
                else:
                    position = "instr(media_unicode_lower(keyword), media_unicode_lower(?))"
                    search_params = (normalized_query,)
                # Position 1 is a prefix; any later position is an infix-only match.
                predicates = (f" AND {position} = 1", f" AND {position} > 1")

            results: list[str] = []
            for predicate in predicates:
                sql = f"{select}{predicate} {order_limit}"
                cursor = db_instance.execute_query(sql, (False, *search_params, limit - len(results)))
                results.extend(
                    bytes(row["keyword_utf8"]).decode("utf-8") if binary_display else row["keyword"]
                    for row in cursor.fetchall()
                )
                if len(results) == limit:
                    break
            return results

    # A reader that has not adopted ``search_keywords`` but still lists its
    # keywords: filter that list here, ranking prefix matches before infix ones.
    fetch_all_keywords = getattr(db_instance, "fetch_all_keywords", None)
    if callable(fetch_all_keywords) and not callable(getattr(db_instance, "search_keywords", None)):
        if not normalized_query:
            keywords: list[str] = fetch_all_keywords()
            return keywords[:limit]
        needle = normalize_keyword_identity(normalized_query)
        matches = [
            (keyword, normalize_keyword_identity(str(keyword)))
            for keyword in fetch_all_keywords()
            if needle in normalize_keyword_identity(str(keyword))
        ]
        matches.sort(key=lambda pair: (not pair[1].startswith(needle),))
        return [keyword for keyword, _norm in matches[:limit]]

    reader = _require_read_method(
        db,
        "search_keywords",
        error_message="db must expose the Media DB read contract.",
    )
    return reader.search_keywords(query=normalized_query, limit=limit)


def get_media_prompts(db: MediaDbLike, media_id: int) -> list[dict[str, Any]]:
    """Return prompt rows for a media item."""
    return legacy_reads.get_media_prompts(db_instance=db, media_id=media_id)


def get_media_transcripts(db: MediaDbLike | MediaDbReadLike, media_id: int) -> list[dict[str, Any]]:
    """Return transcript rows for a media item."""
    db_instance = unwrap_media_database_like(db)
    return legacy_reads.get_media_transcripts(db_instance=db_instance, media_id=media_id)


__all__ = [
    "MediaDbFactory",
    "MediaDbRuntimeConfig",
    "MediaDbSession",
    "MediaDbReadLike",
    "MediaWriterLike",
    "MAX_OPERATION_OWNED_CLONE_MEDIA",
    "MediaRepository",
    "OperationOwnedMediaReadiness",
    "OperationOwnedMediaPublicationState",
    "OperationOwnedMediaReference",
    "OperationOwnedMediaResult",
    "confirm_operation_owned_clone_media",
    "create_media_database",
    "create_document_version",
    "delete_operation_owned_clone_media",
    "get_document_version",
    "get_all_document_versions",
    "get_full_media_details",
    "get_full_media_details_rich",
    "get_latest_transcript_row",
    "get_latest_transcription",
    "get_distinct_media_types",
    "get_media_by_hash",
    "get_media_prompts",
    "get_navigation_source_revision",
    "get_media_by_title",
    "get_media_transcripts",
    "get_media_by_url",
    "has_unvectorized_chunks",
    "get_unvectorized_anchor_index_for_offset",
    "get_unvectorized_anchor_indices_for_offsets",
    "get_unvectorized_chunk_by_index",
    "get_unvectorized_chunk_excerpts",
    "get_unvectorized_chunk_count",
    "get_unvectorized_chunk_index_by_uuid",
    "get_unvectorized_chunks_in_range",
    "get_unvectorized_max_chunk_index",
    "get_paginated_files",
    "get_paginated_trash_files",
    "list_chunking_templates",
    "list_media_vector_tombstones",
    "seed_builtin_templates",
    "lookup_section_for_offset",
    "lookup_section_by_heading",
    "fetch_keywords_for_media",
    "fetch_keywords_for_media_batch",
    "fetch_all_keywords",
    "search_keywords",
    "check_media_exists",
    "permanently_delete_item",
    "permanently_delete_items",
    "read_media_clone_snapshots",
    "read_operation_owned_clone_media_readiness",
    "read_operation_owned_clone_media_publication_state",
    "get_media_by_id",
    "get_media_preview_excerpt",
    "get_media_source_projection",
    "get_media_status_by_id",
    "get_media_by_uuid",
    "managed_media_database",
    "get_media_repository",
    "hash_media_clone_snapshot",
    "insert_operation_owned_clone_media",
    "list_operation_owned_clone_media",
    "list_document_versions",
    "search_media",
    "soft_delete_document_version",
    "soft_delete_keyword",
    "patch_keywords_for_media",
    "update_keywords_for_media",
]
