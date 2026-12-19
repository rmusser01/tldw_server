from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDBError,
    ConflictError,
    FTSQueryTranslator,
    InputError,
    MergedKeywordIdentityConflict,
    OwnerScope,
    logger,
)
from tldw_Server_API.app.core.Sync_Contracts.notes_organization import (
    NotesOrganizationValidationError,
    new_organization_sync_id,
    validate_resource_sync_id,
)
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity, rank_identity_matches

from .keyword_publication import keyword_publication, require_keyword_publication

_ORDER_BY_EXPR_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?"
    r"(?:\s+COLLATE\s+NOCASE)?"
    r"(?:\s+(?:ASC|DESC))?$",
    re.IGNORECASE,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext


class KeywordStore:
    """Focused persistence seam for keyword and keyword-collection CRUD."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    def _deleted_literal(self, deleted: bool) -> str:
        """Return a backend-safe SQL literal for soft-delete predicates."""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            return "TRUE" if deleted else "FALSE"
        return "1" if deleted else "0"

    # ------------------------------------------------------------------
    # Keyword CRUD
    # ------------------------------------------------------------------

    def add_keyword(self, keyword_text: str) -> int | None:
        """
        Adds a new keyword or undeletes an existing soft-deleted one.

        Keyword text is stripped of leading/trailing whitespace and stored with its display casing.
        Uniqueness follows ``normalize_keyword_identity`` (NFC plus casefold) on every backend.
        FTS and sync_log entries are handled by SQL triggers.

        Args:
            keyword_text: The text of the keyword. Cannot be empty or whitespace only.

        Returns:
            The integer ID of the keyword.

        Raises:
            InputError: If `keyword_text` is empty or effectively empty after stripping.
            ConflictError: If an active keyword with the same text already exists, or if undelete fails.
            CharactersRAGDBError: For other database errors.
        """
        if not keyword_text or not keyword_text.strip():
            raise InputError("Keyword text cannot be empty.")  # noqa: TRY003
        text = keyword_text.strip()
        try:
            with keyword_publication(self._ctx.db) as conn:
                current = self._find_keyword_by_text(text, conn=conn, include_deleted=True)
                if current and not current["deleted"]:
                    raise ConflictError(  # noqa: TRY003
                        f"keywords '{text}' already exists and is active.", entity="keywords", entity_id=text,
                    )
                return int(self._create_or_restore_keyword(conn, text, current)["id"])
        except (sqlite3.Error, BackendDatabaseError) as exc:
            if self._ctx.is_unique_violation(exc):
                raise ConflictError("Keyword already exists", entity="keywords") from None  # noqa: TRY003
            raise CharactersRAGDBError("Failed to add keyword") from None  # noqa: TRY003

    def _create_or_restore_keyword(
        self, conn: Any, text: str, current: dict[str, Any] | None, *, replacing_flashcard_id: int | None = None,
    ) -> dict[str, Any]:
        require_keyword_publication(self._ctx.db, conn)
        table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now = self._ctx.utc_now_iso()
        active = self._deleted_literal(False)
        if current is not None:
            if current["merged_into_sync_id"] is not None:
                raise MergedKeywordIdentityConflict("Keyword identity was merged")  # noqa: TRY003
            keyword_id = current["id"]
            self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id, include_deleted=True)
            flashcards = self._ctx.db.flashcard_store
            prior = flashcards.snapshot_flashcard_keyword_order(conn, (keyword_id,), replacing_flashcard_id=replacing_flashcard_id)
            restored = conn.execute(
                f"UPDATE {table} SET keyword = ?, deleted = {active}, last_modified = ?, "  # nosec B608
                f"version = version + 1, client_id = ? WHERE id = ? AND version = ? "
                f"AND deleted = {self._deleted_literal(True)} AND merged_into_sync_id IS NULL{owner_clause}",
                (text, now, self._ctx.client_id, keyword_id, current["version"]) + owner_params,
            )
            if restored.rowcount != 1:
                raise ConflictError("Keyword changed during restore", entity="keywords", entity_id=keyword_id)  # noqa: TRY003
            flashcards.refresh_flashcard_keyword_mirrors(conn, prior)
        else:
            returning = " RETURNING id" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
            cursor = conn.execute(
                f"INSERT INTO {table} (keyword, sync_id, created_at, last_modified, client_id, version, deleted) "  # nosec B608
                f"VALUES (?, ?, ?, ?, ?, 1, {active}){returning}",
                (text, new_organization_sync_id(), now, now, self._ctx.client_id),
            )
            if cursor.rowcount != 1:
                raise CharactersRAGDBError("Keyword insert affected no row")  # noqa: TRY003
            inserted = cursor.fetchone() if returning else None
            keyword_id = inserted["id"] if inserted is not None else cursor.lastrowid
        row = self._keyword_row(conn, keyword_id)
        if row is None or row["deleted"]:
            raise CharactersRAGDBError("Keyword write did not produce an active identity")  # noqa: TRY003
        return row

    def _keyword_row(self, conn: Any, keyword_id: int) -> dict[str, Any] | None:
        table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?{owner_clause}", (keyword_id,) + owner_params).fetchone()  # nosec B608
        return dict(row) if row is not None else None

    def _resolve_merged_keyword(self, conn: Any, current: dict[str, Any]) -> dict[str, Any]:
        survivor = self.resolve_merge_survivor(current["sync_id"], conn=conn, for_update=True)
        if survivor is None or survivor["id"] == current["id"]:
            raise MergedKeywordIdentityConflict("Keyword identity was merged")  # noqa: TRY003
        return survivor

    def local_keyword_link_target(self, conn: Any, keyword_id: int) -> int | None:
        """Look up a local link target without restoring ordinary tombstones."""
        require_keyword_publication(self._ctx.db, conn)
        row = self._keyword_row(conn, keyword_id)
        if row is None or (row["deleted"] and row["merged_into_sync_id"] is None):
            return None
        if row["deleted"]:
            return int(self._resolve_merged_keyword(conn, row)["id"])
        return int(row["id"])


    def resolve_keyword_link_id(self, conn: Any, keyword_id: int, *, operation: str) -> int:
        """Resolve a local relationship command, never an accepted Sync reference."""
        require_keyword_publication(self._ctx.db, conn)
        row = self._keyword_row(conn, keyword_id)
        if row is not None and row["deleted"] and row["merged_into_sync_id"] is not None:
            return int(self._resolve_merged_keyword(conn, row)["id"])
        if operation == "unlink" and self._ctx.backend_type == BackendType.SQLITE:
            return keyword_id
        self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id)
        if row is None or row["deleted"]:
            raise ConflictError("Referenced keyword not found", entity="keywords", entity_id=keyword_id)  # noqa: TRY003
        return keyword_id

    def resolve_removal_keyword_ids(self, conn: Any, tags: Iterable[str]) -> set[int]:
        """Resolve existing local tags and merged aliases without creating or restoring keywords."""
        require_keyword_publication(self._ctx.db, conn)
        matches = self._find_keyword_text_matches(tags, conn=conn, include_deleted=True)
        rows = {row["id"]: row for row in matches.values() if row is not None}
        ids = set()
        for keyword_id, row in sorted(rows.items()):
            if row["merged_into_sync_id"] is not None:
                ids.add(self._resolve_merged_keyword(conn, row)["id"])
            elif not row["deleted"]:
                ids.add(keyword_id)
        return ids

    def resolve_desired_keywords(
        self, conn: Any, tags: Iterable[str], *, replacing_flashcard_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve the whole local tag intent before computing relationship differences."""
        return self.resolve_desired_keyword_sets(conn, (tags,), replacing_flashcard_id=replacing_flashcard_id)[0]

    def resolve_desired_keyword_sets(
        self, conn: Any, tag_sets: Iterable[Iterable[str]], *, replacing_flashcard_id: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Resolve a batch of local tag sets, retaining the request order within each set."""
        require_keyword_publication(self._ctx.db, conn)
        text_sets = [[text for tag in tags if (text := tag.strip())] for tags in tag_sets]
        texts = dict.fromkeys(text for tags in text_sets for text in tags)
        matches = self._find_keyword_text_matches(texts, conn=conn, include_deleted=True)
        matched_by_id = {row["id"]: row for row in matches.values() if row is not None}
        resolved_by_id: dict[int, dict[str, Any]] = {}
        # Validate aliases before restoring any ordinary tombstones in this request.
        for keyword_id, row in sorted(matched_by_id.items()):
            if row["merged_into_sync_id"] is not None:
                resolved_by_id[keyword_id] = self._resolve_merged_keyword(conn, row)
            elif not row["deleted"]:
                self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id)
                resolved_by_id[keyword_id] = row

        created_by_identity: dict[str, dict[str, Any]] = {}
        resolved_by_text: dict[str, dict[str, Any]] = {}
        for text, match in matches.items():
            if match is None:
                identity = normalize_keyword_identity(text)
                if identity not in created_by_identity:
                    created_by_identity[identity] = self._create_or_restore_keyword(conn, text, None)
                resolved_by_text[text] = created_by_identity[identity]
            else:
                keyword_id = match["id"]
                if keyword_id not in resolved_by_id:
                    resolved_by_id[keyword_id] = self._create_or_restore_keyword(
                        conn, text, match, replacing_flashcard_id=replacing_flashcard_id,
                    )
                resolved_by_text[text] = resolved_by_id[keyword_id]

        result = []
        for tags in text_sets:
            desired: dict[int, dict[str, Any]] = {}
            for text in tags:
                row = resolved_by_text[text]
                desired.setdefault(row["id"], row)
            result.append(list(desired.values()))
        return result

    def resolve_merge_survivor(
        self, sync_id: str, *, conn: Any | None = None, for_update: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve current local identity; locked resolution belongs to the caller transaction.

        PostgreSQL applies the selected owner at every hop. SQLite retains its
        per-file/device-label contract. Invalid, deleted and cyclic chains have
        no survivor. A changed chain after lock acquisition is retryable.
        """
        if for_update and conn is None:
            raise InputError("Locked keyword resolution requires a caller transaction")  # noqa: TRY003
        table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current = sync_id
        while len(chain) < 100:
            try:
                validate_resource_sync_id(current)
            except NotesOrganizationValidationError:
                return None
            if current in seen:
                return None
            seen.add(current)
            query = f"SELECT * FROM {table} WHERE sync_id = ?{owner_clause}"  # nosec B608
            params = (current,) + owner_params
            cursor = conn.execute(query, params) if conn is not None else self._ctx.execute_query(query, params, read_only=True)
            row = cursor.fetchone()
            if row is None:
                return None
            item = dict(row)
            chain.append(item)
            if not item["deleted"]:
                break
            current = item["merged_into_sync_id"]
        else:
            return None

        if for_update:
            ids = sorted(item["id"] for item in chain)
            placeholders = ", ".join("?" for _ in ids)
            lock = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
            locked = conn.execute(
                f"SELECT * FROM {table} WHERE id IN ({placeholders}){owner_clause} ORDER BY id{lock}",  # nosec B608
                tuple(ids) + owner_params,
            ).fetchall()
            if [dict(row) for row in locked] != sorted(chain, key=lambda item: item["id"]):
                raise ConflictError("Keyword merge chain changed during resolution", entity="keywords", entity_id=sync_id)  # noqa: TRY003
        return chain[-1]

    def get_keyword_by_id(self, keyword_id: int) -> dict[str, Any] | None:
        """
        Retrieves a keyword by its integer ID. Returns active (non-deleted) keywords only.

        Args:
            keyword_id: The ID of the keyword.

        Returns:
            Keyword data as a dictionary, or None if not found/deleted.
        """
        return self._get_generic_item_by_id("keywords", keyword_id, owner_client_id=self._ctx.client_id)

    def get_keyword_by_text(self, keyword_text: str) -> dict[str, Any] | None:
        """
        Retrieves an active keyword whose ``normalize_keyword_identity`` matches ``keyword_text``.

        Args:
            keyword_text: The text of the keyword (stripped before query).

        Returns:
            Keyword data as a dictionary, or None if not found/deleted.
        """
        return self._find_keyword_by_text(keyword_text.strip())

    def _find_keyword_by_text(
        self, text: str, *, conn: Any | None = None, include_deleted: bool = False, exclude_id: int | None = None,
    ) -> dict[str, Any] | None:
        return self._find_keyword_text_matches((text,), conn=conn, include_deleted=include_deleted, exclude_id=exclude_id)[text]

    def _find_keyword_text_matches(
        self, texts: Iterable[str], *, conn: Any | None = None, include_deleted: bool = False, exclude_id: int | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Match each spelling by index, then scan the owner once for unresolved identities."""
        table = self._ctx.map_table("keywords")
        owner_params: tuple[str | int, ...]
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        where = "1 = 1" if include_deleted else f"deleted = {self._deleted_literal(False)}"
        if exclude_id is not None:
            owner_clause += " AND id <> ?"
            owner_params += (exclude_id,)

        def execute(query: str, params: tuple) -> Any:
            return conn.execute(query, params) if conn is not None else self._ctx.execute_query(query, params, read_only=True)

        exact_match = self._ctx.unique_text_match_sql("keywords", "keyword")
        matches: dict[str, dict[str, Any] | None] = {}
        misses: dict[str, str] = {}
        for text in texts:
            row = execute(
                f"SELECT * FROM {table} WHERE {where} AND {exact_match}{owner_clause} ORDER BY id LIMIT 1",  # nosec B608
                (text,) + owner_params,
            ).fetchone()
            identity = normalize_keyword_identity(text)
            # Ordinary tombstones must pass the canonical collision check before restoration.
            if (
                row is not None
                and (not row["deleted"] or row["merged_into_sync_id"] is not None)
                and normalize_keyword_identity(row["keyword"]) == identity
            ):
                matches[text] = dict(row)
            else:
                matches[text] = None
                misses[text] = identity

        if misses:
            # NOCASE and LOWER() do not cover all NFC and casefold equivalents.
            # shortcut: one O(keywords) scan per batch with misses; add a stored identity column if needed.
            cursor = execute(f"SELECT * FROM {table} WHERE {where}{owner_clause}", owner_params)  # nosec B608
            groups = rank_identity_matches(set(misses.values()), cursor.fetchall())
            for text, identity in misses.items():
                candidates = groups.get(identity)
                if candidates:
                    if include_deleted and len(candidates) > 1:
                        raise ConflictError("Keyword identity is ambiguous", entity="keywords")  # noqa: TRY003
                    matches[text] = candidates[0]
        return matches

    def list_keywords(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """
        Lists active keywords, ordered by text (case-insensitively).

        Args:
            limit: Max number of keywords.
            offset: Number to skip.

        Returns:
            A list of keyword dictionaries.
        """
        return self._list_generic_items("keywords", "keyword COLLATE NOCASE", limit, offset, owner_client_id=self._ctx.client_id)

    def count_keywords(self) -> int:
        """Return count of active (non-deleted) keywords."""
        keyword_table = self._ctx.map_table("keywords")
        query = (
            f"SELECT COUNT(*) AS cnt FROM {keyword_table} "  # nosec B608
            f"WHERE deleted = {self._deleted_literal(False)}"
        )
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        query += owner_clause
        try:
            cursor = self._ctx.execute_query(query, owner_params, read_only=True)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Error counting keywords: {exc}")
            raise

    def soft_delete_keyword(self, keyword_id: int, expected_version: int) -> bool:
        """
        Soft-deletes a keyword using optimistic locking.

        Sets `deleted = 1`, updates metadata. Succeeds if `expected_version` matches
        and record is active. Idempotent if already deleted.
        FTS and sync_log handled by triggers.

        Args:
            keyword_id: The ID of the keyword to soft-delete.
            expected_version: The version number the client expects the record to have.

        Returns:
            True if successful or already deleted.

        Raises:
            ConflictError: If not found (not deleted), or active with version mismatch.
            CharactersRAGDBError: For other database errors.
        """
        try:
            with keyword_publication(self._ctx.db) as conn:
                self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id, include_deleted=True)
                row = self._keyword_row(conn, keyword_id)
                if row is not None and row["deleted"]:
                    return True
                flashcards = self._ctx.db.flashcard_store
                prior = flashcards.snapshot_flashcard_keyword_order(conn, (keyword_id,))
                if not self._ctx.db.soft_delete_generic_item(
                    table_name="keywords", item_id=keyword_id, expected_version=expected_version,
                    owner_client_id=self._ctx.client_id,
                ):
                    raise CharactersRAGDBError("Keyword delete failed")  # noqa: TRY003
                flashcards.refresh_flashcard_keyword_mirrors(conn, prior)
                return True
        except (sqlite3.Error, BackendDatabaseError):
            raise CharactersRAGDBError("Failed to delete keyword") from None  # noqa: TRY003

    def rename_keyword(self, keyword_id: int, new_keyword_text: str, expected_version: int) -> dict[str, Any]:
        """
        Rename an active keyword using optimistic locking.

        Raises:
            InputError: If new keyword text is empty.
            ConflictError: If versions conflict or the destination text already exists.
            CharactersRAGDBError: On storage failures.
        """
        normalized_text = str(new_keyword_text or "").strip()
        if not normalized_text:
            raise InputError("Keyword text cannot be empty.")  # noqa: TRY003

        keyword_table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now_iso = self._ctx.utc_now_iso()
        next_version = expected_version + 1

        try:
            with keyword_publication(self._ctx.db) as conn:
                self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id, include_deleted=True)
                row = self._keyword_row(conn, keyword_id)
                if row is not None and row["merged_into_sync_id"] is not None:
                    raise MergedKeywordIdentityConflict("Keyword identity was merged")  # noqa: TRY003
                current_version = self._ctx.current_db_version(
                    conn, keyword_table, "id", keyword_id, owner_client_id=self._ctx.client_id,
                )
                if current_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Keyword {keyword_id} version mismatch (db={current_version}, expected={expected_version}).",
                        entity="keywords",
                        entity_id=keyword_id,
                    )

                duplicate = self._find_keyword_by_text(normalized_text, conn=conn, include_deleted=True, exclude_id=keyword_id)
                if duplicate:
                    raise ConflictError(  # noqa: TRY003
                        f"Keyword '{normalized_text}' already exists.",
                        entity="keywords",
                        entity_id=normalized_text,
                    )

                flashcards = self._ctx.db.flashcard_store
                prior = flashcards.snapshot_flashcard_keyword_order(conn, (keyword_id,))
                cursor = conn.execute(
                    (
                        f"UPDATE {keyword_table} "  # nosec B608
                        f"SET keyword = ?, last_modified = ?, version = ?, client_id = ? "
                        f"WHERE id = ? AND version = ? AND deleted = {self._deleted_literal(False)}{owner_clause}"
                    ),
                    (
                        normalized_text,
                        now_iso,
                        next_version,
                        self._ctx.client_id,
                        keyword_id,
                        expected_version,
                    ) + owner_params,
                )
                if cursor.rowcount != 1:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Keyword {keyword_id} update affected 0 rows.",
                        entity="keywords",
                        entity_id=keyword_id,
                    )

                refreshed = conn.execute(
                    f"SELECT * FROM {keyword_table} WHERE id = ? AND deleted = {self._deleted_literal(False)}{owner_clause}",  # nosec B608
                    (keyword_id,) + owner_params,
                ).fetchone()
                if not refreshed:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Keyword {keyword_id} not found after rename.",
                        entity="keywords",
                        entity_id=keyword_id,
                    )
                flashcards.refresh_flashcard_keyword_mirrors(conn, prior)
                return dict(refreshed)
        except sqlite3.IntegrityError as exc:
            if "unique constraint failed" in str(exc).lower():
                raise ConflictError(  # noqa: TRY003
                    f"Keyword '{normalized_text}' already exists.",
                    entity="keywords",
                    entity_id=normalized_text,
                ) from exc
            raise CharactersRAGDBError(f"Failed to rename keyword {keyword_id}: {exc}") from exc  # noqa: TRY003
        except sqlite3.Error:
            raise CharactersRAGDBError("Failed to rename keyword") from None  # noqa: TRY003
        except BackendDatabaseError as exc:
            if self._ctx.is_unique_violation(exc):
                raise ConflictError(  # noqa: TRY003
                    f"Keyword '{normalized_text}' already exists.",
                    entity="keywords",
                    entity_id=normalized_text,
                ) from exc
            raise CharactersRAGDBError(f"Failed to rename keyword {keyword_id}: {exc}") from exc  # noqa: TRY003

    def _merge_keyword_links_for_table(
        self,
        conn: Any,
        *,
        link_table: str,
        entity_column: str,
        source_keyword_id: int,
        target_keyword_id: int,
        now_iso: str,
    ) -> int:
        """Move link-table references from source keyword to target keyword."""
        require_keyword_publication(self._ctx.db, conn)
        owner_clause, owner_params = self._ctx.keyword_link_filter(link_table, "src", owner_client_id=self._ctx.client_id)
        expected = conn.execute(
            f"SELECT COUNT(*) AS source_count, COUNT(CASE WHEN NOT EXISTS ("  # nosec B608
            f"SELECT 1 FROM {link_table} dst WHERE dst.{entity_column} = src.{entity_column} AND dst.keyword_id = ?"
            f") THEN 1 END) AS insert_count FROM {link_table} src WHERE src.keyword_id = ?{owner_clause}",
            (target_keyword_id, source_keyword_id) + owner_params,
        ).fetchone()
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            insert_sql = (
                f"INSERT INTO {link_table} ({entity_column}, keyword_id, created_at) "  # nosec B608
                f"SELECT src.{entity_column}, ?, ? "
                f"FROM {link_table} src "
                f"WHERE src.keyword_id = ?{owner_clause} "
                f"ON CONFLICT ({entity_column}, keyword_id) DO NOTHING"
            )
        else:
            insert_sql = (
                f"INSERT OR IGNORE INTO {link_table} ({entity_column}, keyword_id, created_at) "  # nosec B608
                f"SELECT src.{entity_column}, ?, ? "
                f"FROM {link_table} src "
                f"WHERE src.keyword_id = ?"
            )

        insert_cursor = conn.execute(
            insert_sql,
            (target_keyword_id, now_iso, source_keyword_id) + owner_params,
        )
        if insert_cursor.rowcount != expected["insert_count"]:
            raise CharactersRAGDBError("Keyword merge relationship insert was incomplete")  # noqa: TRY003

        if owner_params:
            deleted = conn.execute(
                f"DELETE FROM {link_table} src WHERE keyword_id = ?{owner_clause}",  # nosec B608
                (source_keyword_id,) + owner_params,
            )
        else:
            deleted = conn.execute(
                f"DELETE FROM {link_table} WHERE keyword_id = ?",  # nosec B608
                (source_keyword_id,),
            )
        if deleted.rowcount != expected["source_count"]:
            raise CharactersRAGDBError("Keyword merge relationship deletion was incomplete")  # noqa: TRY003
        return int(insert_cursor.rowcount)

    def synchronized_merge_snapshot(
        self,
        *,
        source_keyword_id: int,
        target_keyword_id: int,
        expected_source_version: int,
        expected_target_version: int | None = None,
    ) -> dict[str, Any]:
        """Read one stable merge plan without changing keyword projection state."""

        if source_keyword_id == target_keyword_id:
            raise InputError("Source and target keyword IDs must differ.")
        keyword_table = self._ctx.map_table("keywords")
        collection_table = self._ctx.map_table("keyword_collections")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        active = self._deleted_literal(False)
        with self._ctx.transaction() as conn:
            source = conn.execute(
                f"SELECT * FROM {keyword_table} WHERE id = ? AND deleted = {active}{owner_clause}",  # nosec B608
                (source_keyword_id,) + owner_params,
            ).fetchone()
            target = conn.execute(
                f"SELECT * FROM {keyword_table} WHERE id = ? AND deleted = {active}{owner_clause}",  # nosec B608
                (target_keyword_id,) + owner_params,
            ).fetchone()
            if not source or int(source["version"]) != expected_source_version:
                raise ConflictError(
                    "Source keyword version changed before merge",
                    entity="keywords",
                    entity_id=source_keyword_id,
                )
            if not target or (
                expected_target_version is not None
                and int(target["version"]) != expected_target_version
            ):
                raise ConflictError(
                    "Target keyword version changed before merge",
                    entity="keywords",
                    entity_id=target_keyword_id,
                )

            note_scope, note_params = self._ctx.keyword_link_filter("note_keywords", "links", owner_client_id=self._ctx.client_id)
            conversation_scope, conversation_params = self._ctx.keyword_link_filter("conversation_keywords", "links", owner_client_id=self._ctx.client_id)
            collection_scope, collection_params = self._ctx.keyword_link_filter("collection_keywords", "links", owner_client_id=self._ctx.client_id)
            flashcard_scope, flashcard_params = self._ctx.keyword_link_filter("flashcard_keywords", "links", owner_client_id=self._ctx.client_id)
            target_notes = {
                str(row["note_id"])
                for row in conn.execute(
                    f"SELECT note_id FROM note_keywords links WHERE keyword_id = ?{note_scope}",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    (target_keyword_id,) + note_params,
                ).fetchall()
            }
            target_conversations = {
                str(row["conversation_id"])
                for row in conn.execute(
                    "SELECT conversation_id FROM conversation_keywords links "
                    f"WHERE keyword_id = ?{conversation_scope}",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    (target_keyword_id,) + conversation_params,
                ).fetchall()
            }
            target_collections = {
                str(row["sync_id"])
                for row in conn.execute(
                    f"SELECT c.sync_id FROM collection_keywords links "  # nosec B608
                    f"JOIN {collection_table} c ON c.id = links.collection_id "
                    f"WHERE links.keyword_id = ?{collection_scope}",
                    (target_keyword_id,) + collection_params,
                ).fetchall()
            }
            relationships: list[dict[str, object]] = []
            for row in conn.execute(
                f"SELECT note_id FROM note_keywords links WHERE keyword_id = ?{note_scope} ORDER BY note_id",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                (source_keyword_id,) + note_params,
            ).fetchall():
                note_id = str(row["note_id"])
                relationships.append(
                    {
                        "domain": "notes.keyword_link",
                        "members": {
                            "subject_type": "note",
                            "subject_id": note_id,
                        },
                        "target_present": note_id in target_notes,
                    }
                )
            for row in conn.execute(
                "SELECT conversation_id FROM conversation_keywords links "
                f"WHERE keyword_id = ?{conversation_scope} ORDER BY conversation_id",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                (source_keyword_id,) + conversation_params,
            ).fetchall():
                conversation_id = str(row["conversation_id"])
                relationships.append(
                    {
                        "domain": "notes.keyword_link",
                        "members": {
                            "subject_type": "conversation",
                            "subject_id": conversation_id,
                        },
                        "target_present": conversation_id in target_conversations,
                    }
                )
            for row in conn.execute(
                f"SELECT c.sync_id FROM collection_keywords links "  # nosec B608
                f"JOIN {collection_table} c ON c.id = links.collection_id "
                f"WHERE links.keyword_id = ?{collection_scope} ORDER BY c.sync_id",
                (source_keyword_id,) + collection_params,
            ).fetchall():
                collection_sync_id = str(row["sync_id"])
                relationships.append(
                    {
                        "domain": "notes.keyword_collection_link",
                        "members": {"collection_sync_id": collection_sync_id},
                        "target_present": collection_sync_id in target_collections,
                    }
                )
            flashcard_dependency = conn.execute(
                f"SELECT 1 FROM flashcard_keywords links WHERE keyword_id = ?{flashcard_scope} LIMIT 1",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                (source_keyword_id,) + flashcard_params,
            ).fetchone()
            return {
                "source": dict(source),
                "target": dict(target),
                "relationships": tuple(relationships),
                "has_unsynchronized_dependency": bool(flashcard_dependency),
            }

    @staticmethod
    def _relationship_set_hash(relationships: list[tuple[str, str]]) -> str:
        encoded = json.dumps(
            sorted(relationships),
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def empty_synchronized_relationship_set_hash(cls) -> str:
        """Return the opaque token for a keyword with no dependent relationships."""

        return cls._relationship_set_hash([])

    def synchronized_relationship_set_hash(
        self,
        keyword_id: int,
        *,
        conn: Any | None = None,
    ) -> str:
        """Hash all synchronized and unsynchronized keyword relationships."""

        def _locked(connection: Any) -> str:
            relationships: list[tuple[str, str]] = []
            for tag, table, column in (
                ("note", "note_keywords", "note_id"),
                ("conversation", "conversation_keywords", "conversation_id"),
                ("collection", "collection_keywords", "collection_id"),
                ("flashcard", "flashcard_keywords", "card_id"),
            ):
                rows = connection.execute(
                    f"SELECT {column} FROM {table} WHERE keyword_id = ?",  # nosec B608
                    (keyword_id,),
                ).fetchall()
                relationships.extend((tag, str(row[column])) for row in rows)
            return self._relationship_set_hash(relationships)

        if conn is not None:
            return _locked(conn)
        with self._ctx.transaction() as transaction:
            return _locked(transaction)

    def merge_keywords(
        self,
        *,
        source_keyword_id: int,
        target_keyword_id: int,
        expected_source_version: int,
        expected_target_version: int | None = None,
    ) -> dict[str, Any]:
        """
        Merge one keyword into another and soft-delete the source keyword atomically.

        Link tables migrated:
        - note_keywords
        - conversation_keywords
        - collection_keywords
        - flashcard_keywords
        """
        if source_keyword_id == target_keyword_id:
            raise InputError("Source and target keyword IDs must differ.")  # noqa: TRY003

        keyword_table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now_iso = self._ctx.utc_now_iso()
        source_next_version = expected_source_version + 1

        try:
            with keyword_publication(self._ctx.db) as conn:
                for keyword_id in sorted((source_keyword_id, target_keyword_id)):
                    self._ctx.require_owner_row(conn, "keywords", keyword_id, self._ctx.client_id)
                source_version = self._ctx.current_db_version(
                    conn, keyword_table, "id", source_keyword_id, owner_client_id=self._ctx.client_id,
                )
                if source_version != expected_source_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        (
                            f"Source keyword {source_keyword_id} version mismatch "
                            f"(db={source_version}, expected={expected_source_version})."
                        ),
                        entity="keywords",
                        entity_id=source_keyword_id,
                    )

                target_version = self._ctx.current_db_version(
                    conn, keyword_table, "id", target_keyword_id, owner_client_id=self._ctx.client_id,
                )
                if (
                    expected_target_version is not None
                    and target_version != expected_target_version
                ):
                    raise ConflictError(  # noqa: TRY003, TRY301
                        (
                            f"Target keyword {target_keyword_id} version mismatch "
                            f"(db={target_version}, expected={expected_target_version})."
                        ),
                        entity="keywords",
                        entity_id=target_keyword_id,
                    )

                flashcards = self._ctx.db.flashcard_store
                prior = flashcards.snapshot_flashcard_keyword_order(conn, (source_keyword_id, target_keyword_id))
                merged_note_links = self._merge_keyword_links_for_table(
                    conn,
                    link_table="note_keywords",
                    entity_column="note_id",
                    source_keyword_id=source_keyword_id,
                    target_keyword_id=target_keyword_id,
                    now_iso=now_iso,
                )
                merged_conversation_links = self._merge_keyword_links_for_table(
                    conn,
                    link_table="conversation_keywords",
                    entity_column="conversation_id",
                    source_keyword_id=source_keyword_id,
                    target_keyword_id=target_keyword_id,
                    now_iso=now_iso,
                )
                merged_collection_links = self._merge_keyword_links_for_table(
                    conn,
                    link_table="collection_keywords",
                    entity_column="collection_id",
                    source_keyword_id=source_keyword_id,
                    target_keyword_id=target_keyword_id,
                    now_iso=now_iso,
                )
                merged_flashcard_links = self._merge_keyword_links_for_table(
                    conn,
                    link_table="flashcard_keywords",
                    entity_column="card_id",
                    source_keyword_id=source_keyword_id,
                    target_keyword_id=target_keyword_id,
                    now_iso=now_iso,
                )

                target_row = conn.execute(
                    f"SELECT sync_id FROM {keyword_table} WHERE id = ?{owner_clause}",  # nosec B608
                    (target_keyword_id,) + owner_params,
                ).fetchone()
                target_sync_id = validate_resource_sync_id(target_row["sync_id"])
                soft_delete_cursor = conn.execute(
                    (
                        f"UPDATE {keyword_table} "  # nosec B608
                        f"SET merged_into_sync_id = ?, deleted = {self._deleted_literal(True)}, last_modified = ?, version = ?, client_id = ? "
                        f"WHERE id = ? AND version = ? AND deleted = {self._deleted_literal(False)}{owner_clause}"
                    ),
                    (
                        target_sync_id,
                        now_iso,
                        source_next_version,
                        self._ctx.client_id,
                        source_keyword_id,
                        expected_source_version,
                    ) + owner_params,
                )
                if soft_delete_cursor.rowcount != 1:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        (
                            f"Source keyword {source_keyword_id} changed during merge "
                            f"(expected version {expected_source_version})."
                        ),
                        entity="keywords",
                        entity_id=source_keyword_id,
                    )

                flashcards.refresh_flashcard_keyword_mirrors(conn, prior, merged_ids=(source_keyword_id, target_keyword_id))
                return {
                    "source_keyword_id": source_keyword_id,
                    "target_keyword_id": target_keyword_id,
                    "source_deleted_version": source_next_version,
                    "target_version": target_version,
                    "merged_note_links": merged_note_links,
                    "merged_conversation_links": merged_conversation_links,
                    "merged_collection_links": merged_collection_links,
                    "merged_flashcard_links": merged_flashcard_links,
                }
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(
                f"Failed to merge keyword {source_keyword_id} into {target_keyword_id}: {exc}"
            ) from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(
                f"Failed to merge keyword {source_keyword_id} into {target_keyword_id}: {exc}"
            ) from exc  # noqa: TRY003

    def search_keywords(self, search_term: str, limit: int = 10) -> list[dict[str, Any]]:
        """
        Searches keywords by text using FTS.

        Matches against the 'keyword' field in `keywords_fts`.
        Returns active keywords, ordered by relevance.

        Args:
            search_term: FTS query string for keyword text.
            limit: Max number of results.

        Returns:
            A list of matching keyword dictionaries.
        """
        if search_term is None:
            raise InputError("Search term cannot be empty.")  # noqa: TRY003
        search_term = search_term.strip()
        if not search_term:
            raise InputError("Search term cannot be empty.")  # noqa: TRY003
        if '"' in search_term or "'" in search_term:
            raise InputError("Search term contains unsupported characters.")  # noqa: TRY003
        # SQLite FTS prefix queries treat punctuation such as "-" as operators.
        # Keep raw FTS only for plain word tokens and fall back to LIKE/ILIKE
        # for literal punctuation searches like "C++" or "foo-bar".
        is_simple_token = re.fullmatch(r"\w+", search_term) is not None
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "k")
            if is_simple_token:
                tsquery = FTSQueryTranslator.normalize_query(search_term, 'postgresql')
                if tsquery:
                    source_table = self._ctx.map_table("keywords")
                    fts_column = "keywords_fts_tsv"
                    query = """
                        SELECT k.*, ts_rank(k.{fts_column}, to_tsquery('english', ?)) AS rank
                        FROM {source_table} k
                        WHERE k.deleted = FALSE{owner_clause}
                          AND k.{fts_column} @@ to_tsquery('english', ?)
                        ORDER BY rank DESC, k.last_modified DESC
                        LIMIT ?
                    """.format_map(locals())  # nosec B608
                    try:
                        cursor = self._ctx.execute_query(query, (tsquery,) + owner_params + (tsquery, limit), read_only=True)
                        return [dict(row) for row in cursor.fetchall()]
                    except CharactersRAGDBError as exc:
                        logger.error("PostgreSQL FTS search failed for keywords term '{}': {}", search_term, exc)
                        raise
                logger.debug("Keyword search term normalized to empty tsquery for input '{}'", search_term)
                return []

            # Non-simple tokens (e.g., "C++") skip FTS and fall back to ILIKE.
            source_table = self._ctx.map_table("keywords")
            escaped = search_term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            query = """
                SELECT k.*
                FROM {source_table} k
                WHERE k.deleted = FALSE{owner_clause}
                  AND k.keyword ILIKE (?) ESCAPE '\\'
                ORDER BY k.last_modified DESC
                LIMIT ?
            """.format_map(locals())  # nosec B608
            cursor = self._ctx.execute_query(query, owner_params + (f"%{escaped}%", limit), read_only=True)
            return [dict(row) for row in cursor.fetchall()]

        # SQLite: use FTS prefix for simple tokens.
        if is_simple_token:
            # Support prefix/substring search expectations in tests by using prefix match
            # e.g., 'fru' should match 'fruit'. FTS5 uses '*' for prefix queries.
            fts_query = f"{search_term}*"
            try:
                return self._search_generic_items_fts(
                    "keywords_fts", "keywords", "keyword", fts_query, limit,
                    owner_client_id=self._ctx.client_id,
                )
            except CharactersRAGDBError as exc:
                msg = str(exc).lower()
                if "fts" in msg or "match" in msg or "syntax" in msg:
                    raise InputError("Search term contains unsupported characters.") from exc  # noqa: TRY003
                raise

        keyword_table = self._ctx.map_table("keywords")
        escaped = search_term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        deleted_false = self._deleted_literal(False)
        query = """
            SELECT k.*
            FROM {keyword_table} k
            WHERE k.deleted = {deleted_false}
              AND k.keyword LIKE ? ESCAPE '\\'
            ORDER BY k.last_modified DESC
            LIMIT ?
        """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (f"%{escaped}%", limit))
        return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Keyword Collection CRUD
    # ------------------------------------------------------------------

    def _require_active_collection_parent(self, conn: Any, parent_id: int | None) -> None:
        if parent_id is None:
            return
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            self._ctx.require_owner_row(conn, "keyword_collections", parent_id, self._ctx.client_id)
        elif conn.execute(
            "SELECT 1 FROM keyword_collections WHERE id = ? AND deleted = 0", (parent_id,)
        ).fetchone() is None:
            raise ConflictError(
                "Referenced collection not found", entity="keyword_collections", entity_id=parent_id
            )

    def add_keyword_collection(self, name: str, parent_id: int | None = None) -> int | None:
        """
        Adds a new keyword collection or undeletes an existing one.

        Collection name is stripped. Uniqueness is case-insensitive (`COLLATE NOCASE` in schema).
        FTS and sync_log handled by triggers.

        Args:
            name: The name of the collection. Cannot be empty or whitespace only.
            parent_id: Optional integer ID of a parent collection for hierarchy.

        Returns:
            The integer ID of the collection.

        Raises:
            InputError: If `name` is empty.
            ConflictError: If an active collection with the same name exists, or undelete fails.
            CharactersRAGDBError: For other DB errors.
        """
        if not name or not name.strip():
            raise InputError("Collection name cannot be empty.")  # noqa: TRY003
        with keyword_publication(self._ctx.db) as conn:
            if self.get_keyword_collection_by_name(name) is not None:
                raise ConflictError(  # noqa: TRY003
                    f"keyword_collections '{name.strip()}' already exists and is active.",
                    entity="keyword_collections",
                    entity_id=name.strip(),
                )
            self._require_active_collection_parent(conn, parent_id)
            return self._ctx.db.add_generic_item(
                "keyword_collections",
                "name",
                {"parent_id": parent_id, "sync_id": new_organization_sync_id()},
                name.strip(),
                {"parent_id": "parent_id", "sync_id": "sync_id"},
                owner_client_id=self._ctx.client_id,
            )

    def get_keyword_collection_by_id(self, collection_id: int) -> dict[str, Any] | None:
        """
        Retrieves a keyword collection by ID. Active collections only.

        Args:
            collection_id: ID of the collection.

        Returns:
            Collection data as dictionary, or None.
        """
        return self._get_generic_item_by_id("keyword_collections", collection_id, owner_client_id=self._ctx.client_id)

    def get_keyword_collection_by_name(self, name: str) -> dict[str, Any] | None:
        """
        Retrieves a keyword collection by name (case-insensitive). Active collections only.

        Args:
            name: Name of the collection (stripped).

        Returns:
            Collection data as dictionary, or None.
        """
        return self._ctx.db.get_generic_item_by_unique_text("keyword_collections", "name", name.strip(), owner_client_id=self._ctx.client_id)

    def list_keyword_collections(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """
        Lists active keyword collections, ordered by name (case-insensitively).

        Args:
            limit: Max number of collections.
            offset: Number to skip.

        Returns:
            A list of collection dictionaries.
        """
        return self._list_generic_items("keyword_collections", "name COLLATE NOCASE", limit, offset, owner_client_id=self._ctx.client_id)

    def count_keyword_collections(self) -> int:
        """Return count of active (non-deleted) keyword collections."""
        collections_table = self._ctx.map_table("keyword_collections")
        query = (
            f"SELECT COUNT(*) AS cnt FROM {collections_table} "  # nosec B608
            f"WHERE deleted = {self._deleted_literal(False)}"
        )
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        query += owner_clause
        try:
            cursor = self._ctx.execute_query(query, owner_params, read_only=True)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Error counting keyword collections: {exc}")
            raise

    def update_keyword_collection(self, collection_id: int, update_data: dict[str, Any], expected_version: int) -> bool:
        """
        Updates a keyword collection with optimistic locking.

        Args:
            collection_id: The ID of the keyword collection to update.
            update_data: A dictionary containing the fields to update (e.g., 'name', 'parent_id').
            expected_version: The version number the client expects the record to have.

        Returns:
            True if the update was successful.

        Raises:
            InputError: If no update data is provided.
            ConflictError: If the record is not found, already soft-deleted,
                           or if the expected_version does not match the current database version.
            CharactersRAGDBError: For other database-related errors.
        """
        # pk_col_name for 'keyword_collections' is 'id' (default in update_generic_item)
        # item_id is int.
        with keyword_publication(self._ctx.db) as conn:
            self._require_active_collection_parent(conn, update_data.get("parent_id"))
            return self._ctx.db.update_generic_item(
                table_name="keyword_collections",
                item_id=collection_id,
                update_data=update_data,
                expected_version=expected_version,
                allowed_fields=['name', 'parent_id'],
                pk_col_name="id",  # Explicitly pass, though "id" is default
                unique_col_name_in_data='name',  # For handling unique constraint on name if it's updated
                owner_client_id=self._ctx.client_id,
            )

    def soft_delete_keyword_collection(self, collection_id: int, expected_version: int) -> bool:
        """
        Soft-deletes a keyword collection with optimistic locking.

        Args:
            collection_id: The ID of the keyword collection to soft-delete.
            expected_version: The version number the client expects the record to have.

        Returns:
            True if the soft-delete was successful or if the collection was already soft-deleted.

        Raises:
            ConflictError: If the record is not found, or if (it's active and)
                           the expected_version does not match the current database version.
            CharactersRAGDBError: For other database-related errors.
        """
        with keyword_publication(self._ctx.db):
            return self._ctx.db.soft_delete_generic_item(
                table_name="keyword_collections",
                item_id=collection_id,
                expected_version=expected_version,
                owner_client_id=self._ctx.client_id,
            )

    def search_keyword_collections(self, search_term: str, limit: int = 10) -> list[dict[str, Any]]:
        safe_literal = search_term.replace('"', '""')
        safe_search_term = f'"{safe_literal}"'
        return self._search_generic_items_fts("keyword_collections_fts", "keyword_collections", "name",
                                                  safe_search_term, limit, owner_client_id=self._ctx.client_id)

    # ------------------------------------------------------------------
    # Conversation <-> Keyword links
    # ------------------------------------------------------------------

    def link_conversation_to_keyword(self, conversation_id: str, keyword_id: int) -> bool:
        return self._ctx.db.manage_link("conversation_keywords", "conversation_id", conversation_id, "keyword_id",
                                     keyword_id, "link", owner_client_id=self._ctx.client_id)

    def unlink_conversation_from_keyword(self, conversation_id: str, keyword_id: int) -> bool:
        return self._ctx.db.manage_link("conversation_keywords", "conversation_id", conversation_id, "keyword_id",
                                     keyword_id, "unlink", owner_client_id=self._ctx.client_id)

    def get_keywords_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        deleted_false = self._deleted_literal(False)
        query = """
                SELECT k.* \
                FROM {keyword_table} k \
                         JOIN conversation_keywords ck ON k.id = ck.keyword_id
                WHERE ck.conversation_id = ? \
                  AND k.deleted = {deleted_false}{owner_clause} \
                {order_clause}
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (conversation_id,) + owner_params, read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def count_conversation_keyword_links(self) -> int:
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        cursor = self._ctx.execute_query(f"SELECT COUNT(*) AS total FROM conversation_keywords ck WHERE 1 = 1{owner_clause}", owner_params)  # nosec B608
        row = cursor.fetchone()
        if row is None:
            return 0
        return int(row["total"] if isinstance(row, dict) else row[0])

    def list_conversation_keyword_links(self, limit: int, offset: int) -> list[dict[str, Any]]:
        """Conversation-keyword links, owner-scoped exactly as count_conversation_keyword_links."""
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        cursor = self._ctx.execute_query(
            "SELECT ck.conversation_id, ck.keyword_id FROM conversation_keywords ck"  # nosec B608 - fixed fragments
            f" WHERE 1 = 1{owner_clause} ORDER BY ck.conversation_id ASC, ck.keyword_id ASC LIMIT ? OFFSET ?",
            (*owner_params, limit, offset),
        )
        return [dict(row) for row in cursor.fetchall()]

    def count_conversation_keyword_links_for_ids(self, conversation_ids: list[str]) -> int:
        """Count conversation-keyword links restricted to the given conversations."""
        unique_ids = list(dict.fromkeys(conversation_ids))
        if not unique_ids:
            return 0
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        deleted_false = self._deleted_literal(False)
        total = 0
        for chunk_start in range(0, len(unique_ids), 500):
            chunk = unique_ids[chunk_start:chunk_start + 500]
            placeholders = ",".join("?" * len(chunk))
            cursor = self._ctx.execute_query(
                "SELECT COUNT(1) AS total FROM conversation_keywords ck"  # nosec B608 - fixed fragments
                f" JOIN {keyword_table} k ON k.id = ck.keyword_id AND k.deleted = {deleted_false}"
                f" WHERE ck.conversation_id IN ({placeholders}){owner_clause}",
                (*chunk, *owner_params),
            )
            row = cursor.fetchone()
            if row is not None:
                total += int(row["total"] if isinstance(row, dict) else row[0])
        return total

    def list_conversation_keyword_links_for_ids(self, conversation_ids: list[str], limit: int, offset: int) -> list[dict[str, Any]]:
        """Conversation-keyword links for the given conversations, owner-scoped, SQL-paginated."""
        unique_ids = list(dict.fromkeys(conversation_ids))
        if not unique_ids or limit <= 0:
            return []
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        deleted_false = self._deleted_literal(False)
        if len(unique_ids) <= 500:
            placeholders = ",".join("?" * len(unique_ids))
            cursor = self._ctx.execute_query(
                "SELECT ck.conversation_id, ck.keyword_id FROM conversation_keywords ck"  # nosec B608 - fixed fragments
                f" JOIN {keyword_table} k ON k.id = ck.keyword_id AND k.deleted = {deleted_false}"
                f" WHERE ck.conversation_id IN ({placeholders}){owner_clause}"
                " ORDER BY ck.conversation_id ASC, ck.keyword_id ASC LIMIT ? OFFSET ?",
                (*unique_ids, *owner_params, limit, offset),
            )
            return [dict(row) for row in cursor.fetchall()]

        window = offset + limit
        merged: list[dict[str, Any]] = []
        for chunk_start in range(0, len(unique_ids), 500):
            chunk = unique_ids[chunk_start:chunk_start + 500]
            placeholders = ",".join("?" * len(chunk))
            cursor = self._ctx.execute_query(
                "SELECT ck.conversation_id, ck.keyword_id FROM conversation_keywords ck"  # nosec B608 - fixed fragments
                f" JOIN {keyword_table} k ON k.id = ck.keyword_id AND k.deleted = {deleted_false}"
                f" WHERE ck.conversation_id IN ({placeholders}){owner_clause}"
                " ORDER BY ck.conversation_id ASC, ck.keyword_id ASC LIMIT ?",
                (*chunk, *owner_params, window),
            )
            merged.extend(dict(row) for row in cursor.fetchall())
        merged.sort(key=lambda row: (str(row["conversation_id"]), int(row["keyword_id"])))
        return merged[offset:window]

    def get_keywords_for_conversations(self, conversation_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Fetch keywords for multiple conversations in a single query."""
        if not conversation_ids:
            return {}
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        placeholders = ",".join(["?"] * len(conversation_ids))
        order_expr = self._ctx.case_insensitive_order_expression("k.keyword")
        deleted_false = self._deleted_literal(False)
        query = """
                SELECT ck.conversation_id as conversation_id, k.* \
                FROM {keyword_table} k \
                         JOIN conversation_keywords ck ON k.id = ck.keyword_id
                WHERE ck.conversation_id IN ({placeholders}) \
                  AND k.deleted = {deleted_false}{owner_clause} \
                ORDER BY ck.conversation_id, {order_expr}
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, tuple(conversation_ids) + owner_params)
        rows = cursor.fetchall()
        columns = [col[0] for col in cursor.description] if cursor.description else []
        result: dict[str, list[dict[str, Any]]] = {cid: [] for cid in conversation_ids}
        for row in rows:
            record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
            conv_id = record.pop("conversation_id", None)
            if conv_id is None:
                continue
            result.setdefault(str(conv_id), []).append(record)
        return result

    def get_conversations_for_keyword(self, keyword_id: int, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        deleted_false = self._deleted_literal(False)
        owner_clause, owner_params = self._ctx.keyword_link_filter("conversation_keywords", "ck", owner_client_id=self._ctx.client_id)
        query = """
                SELECT c.* \
                FROM conversations c \
                         JOIN conversation_keywords ck ON c.id = ck.conversation_id
                WHERE ck.keyword_id = ? \
                  AND c.deleted = {deleted_false}{owner_clause}
                ORDER BY c.last_modified DESC LIMIT ? \
                OFFSET ? \
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (keyword_id,) + owner_params + (limit, offset))
        return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Collection <-> Keyword links
    # ------------------------------------------------------------------

    def link_collection_to_keyword(self, collection_id: int, keyword_id: int) -> bool:
        return self._ctx.db.manage_link("collection_keywords", "collection_id", collection_id, "keyword_id", keyword_id,
                                     "link", owner_client_id=self._ctx.client_id)

    def unlink_collection_from_keyword(self, collection_id: int, keyword_id: int) -> bool:
        return self._ctx.db.manage_link("collection_keywords", "collection_id", collection_id, "keyword_id", keyword_id,
                                     "unlink", owner_client_id=self._ctx.client_id)

    def unlink_collection_to_keyword(
        self,
        collection_id: int,
        keyword_id: int,
    ) -> bool:  # pragma: no cover - compat alias
        """Backward-compatible alias for the extracted facade delegation typo."""
        return self.unlink_collection_from_keyword(collection_id, keyword_id)

    def get_keywords_for_collection(self, collection_id: int) -> list[dict[str, Any]]:
        owner_clause, owner_params = self._ctx.keyword_link_filter("collection_keywords", "ck", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        deleted_false = self._deleted_literal(False)
        query = """
                SELECT k.* \
                FROM {keyword_table} k \
                         JOIN collection_keywords ck ON k.id = ck.keyword_id
                WHERE ck.collection_id = ? \
                  AND k.deleted = {deleted_false}{owner_clause} \
                {order_clause}
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (collection_id,) + owner_params, read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def count_collection_keyword_links(self) -> int:
        owner_clause, owner_params = self._ctx.keyword_link_filter("collection_keywords", "ck", owner_client_id=self._ctx.client_id)
        cursor = self._ctx.execute_query(f"SELECT COUNT(*) AS total FROM collection_keywords ck WHERE 1 = 1{owner_clause}", owner_params)  # nosec B608
        row = cursor.fetchone()
        if row is None:
            return 0
        return int(row["total"] if isinstance(row, dict) else row[0])

    def list_collection_keyword_links(self, limit: int, offset: int) -> list[dict[str, Any]]:
        """Collection-keyword links, owner-scoped exactly as count_collection_keyword_links."""
        owner_clause, owner_params = self._ctx.keyword_link_filter("collection_keywords", "ck", owner_client_id=self._ctx.client_id)
        cursor = self._ctx.execute_query(
            "SELECT ck.collection_id, ck.keyword_id FROM collection_keywords ck"  # nosec B608 - fixed fragments
            f" WHERE 1 = 1{owner_clause} ORDER BY ck.collection_id ASC, ck.keyword_id ASC LIMIT ? OFFSET ?",
            (*owner_params, limit, offset),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_collections_for_keyword(self, keyword_id: int, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        order_clause = self._ctx.case_insensitive_order_clause("kc.name")
        deleted_false = self._deleted_literal(False)
        owner_clause, owner_params = self._ctx.keyword_link_filter("collection_keywords", "ck", owner_client_id=self._ctx.client_id)
        query = """
                SELECT kc.* \
                FROM keyword_collections kc \
                         JOIN collection_keywords ck ON kc.id = ck.collection_id
                WHERE ck.keyword_id = ? \
                  AND kc.deleted = {deleted_false}{owner_clause}
                {order_clause} LIMIT ? \
                OFFSET ? \
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (keyword_id,) + owner_params + (limit, offset))
        return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Note <-> Keyword links
    # ------------------------------------------------------------------

    def link_note_to_keyword(self, note_id: str, keyword_id: int) -> bool:  # note_id is str
        return self._ctx.db.manage_link("note_keywords", "note_id", note_id, "keyword_id", keyword_id, "link", owner_client_id=self._ctx.client_id)

    def unlink_note_from_keyword(self, note_id: str, keyword_id: int) -> bool:  # note_id is str
        return self._ctx.db.manage_link("note_keywords", "note_id", note_id, "keyword_id", keyword_id, "unlink", owner_client_id=self._ctx.client_id)

    def get_keywords_for_note(self, note_id: str) -> list[dict[str, Any]]:  # note_id is str
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        deleted_false = self._deleted_literal(False)
        query = """
                SELECT k.* \
                FROM {keyword_table} k \
                         JOIN note_keywords nk ON k.id = nk.keyword_id
                WHERE nk.note_id = ? \
                  AND k.deleted = {deleted_false}{owner_clause} \
                {order_clause}
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (note_id,) + owner_params, read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def get_keywords_for_notes(self, note_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Return keywords for multiple notes as a map of note_id -> keywords list."""
        if not note_ids:
            return {}
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        deleted_false = self._deleted_literal(False)
        out: dict[str, list[dict[str, Any]]] = {nid: [] for nid in note_ids}
        # SQLite has a default variable cap of 999; keep a buffer to be safe.
        max_vars = 900
        for start in range(0, len(note_ids), max_vars):
            batch = note_ids[start:start + max_vars]
            placeholders = ",".join(["?"] * len(batch))
            query = """
                    SELECT nk.note_id AS note_id, k.* \
                    FROM {keyword_table} k \
                             JOIN note_keywords nk ON k.id = nk.keyword_id
                    WHERE nk.note_id IN ({placeholders}) \
                      AND k.deleted = {deleted_false}{owner_clause} \
                    {order_clause}
                    """.format_map(locals())  # nosec B608
            cursor = self._ctx.execute_query(query, tuple(batch) + owner_params)
            rows = cursor.fetchall()
            for row in rows:
                record = dict(row)
                note_id_val = record.pop("note_id", None)
                if not note_id_val:
                    continue
                out.setdefault(note_id_val, []).append(record)
        return out

    def get_notes_for_keyword(self, keyword_id: int, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        deleted_false = self._deleted_literal(False)
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        query = """
                SELECT n.* \
                FROM notes n \
                         JOIN note_keywords nk ON n.id = nk.note_id
                WHERE nk.keyword_id = ? \
                  AND n.deleted = {deleted_false}{owner_clause}
                ORDER BY n.last_modified DESC LIMIT ? \
                OFFSET ? \
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (keyword_id,) + owner_params + (limit, offset))
        return [dict(row) for row in cursor.fetchall()]

    def _get_generic_item_by_id(self, table_name: str, item_id: int, *, owner_client_id: str | OwnerScope | None = None) -> dict[str, Any] | None:
        """
        Internal helper: Retrieves a non-deleted item by its auto-increment integer ID.

        Args:
            table_name: The database table name.
            item_id: The integer ID of the item.

        Returns:
            A dictionary of the item's data if found and active, else None.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        table_name = self._ctx.map_table(table_name)
        owner_clause, owner_params = self._ctx.owner_filter(owner_client_id, table=table_name)
        query = f"SELECT * FROM {table_name} WHERE id = ? AND deleted = 0{owner_clause}"  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, (item_id,) + owner_params, read_only=True)
            row = cursor.fetchone()
            return dict(row) if row else None
        except CharactersRAGDBError as e:
            logger.error(f"Database error fetching {table_name} ID {item_id}: {e}")
            raise

    def _list_generic_items(self, table_name: str, order_by_col: str, limit: int = 100, offset: int = 0, *, owner_client_id: str | OwnerScope | None = None) -> list[dict[str, Any]]:
        """
        Internal helper: Lists non-deleted items from a table, with specified ordering.

        Args:
            table_name: The database table name.
            order_by_col: The column (and direction) to order by (e.g., "name ASC", "keyword COLLATE NOCASE DESC").
            limit: Maximum number of items.
            offset: Number of items to skip.

        Returns:
            A list of item dictionaries.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        order_by_clean = (order_by_col or "").strip()
        if not _ORDER_BY_EXPR_RE.match(order_by_clean):
            raise InputError(f"Invalid order-by expression: {order_by_col!r}")  # noqa: TRY003
        order_expression = order_by_clean
        collate_match = re.search(r"\s+COLLATE\s+NOCASE", order_by_clean, flags=re.IGNORECASE)
        if collate_match:
            base = order_by_clean[:collate_match.start()]
            direction = order_by_clean[collate_match.end():]
            order_expression = self._ctx.case_insensitive_order_expression(base.strip(), direction.strip() or None)

        table_name = self._ctx.map_table(table_name)
        owner_clause, owner_params = self._ctx.owner_filter(owner_client_id, table=table_name)
        query = f"SELECT * FROM {table_name} WHERE deleted = 0{owner_clause} ORDER BY {order_expression} LIMIT ? OFFSET ?"  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, owner_params + (limit, offset), read_only=True)
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as e:
            logger.error(f"Database error listing {table_name}: {e}")
            raise

    def _search_generic_items_fts(self, fts_table_name: str, main_table_name: str, fts_match_cols_or_table: str,
                                  search_term: str, limit: int = 10, *, owner_client_id: str | OwnerScope | None = None) -> list[dict[str, Any]]:
        """
        Internal helper: Performs FTS search on tables like keywords, notes, collections.

        Assumes the main table's PK is `id` (for keywords, collections) or `rowid` maps
        correctly (for notes via `content_rowid='rowid'`).
        The join condition is `fts.rowid = main.id` or `fts.rowid = main.rowid` depending on FTS setup.
        Schema shows `content_rowid='id'` for keywords/collections and `content_rowid='rowid'` for notes.
        This helper uses `fts.rowid = main.id` which is fine for keywords/collections.
        For notes, `search_notes` uses `fts.rowid = main.rowid` which is correct.
        This helper is mainly for tables where PK `id` is the FTS `rowid`.

        Args:
            fts_table_name: Name of the FTS virtual table.
            main_table_name: Name of the main content table.
            fts_match_cols_or_table: The column(s) in FTS table to match against (e.g., "keyword"),
                                     or the FTS table name if using table-name matching
                                     (e.g., "notes_fts MATCH ?").
            search_term: The FTS search query string.
            limit: Max number of results.

        Returns:
            List of matching item dictionaries from the main table. Can be empty.

        Raises:
            CharactersRAGDBError: For database search errors.
        """
        # The join condition ON fts.rowid = main.id is generally for tables where 'id' is an alias for rowid
        # or FTS is configured with content_rowid='id'.
        # For tables like 'notes' where 'id' is TEXT UUID and FTS uses 'rowid', the join is different.
        # This helper as written is best for keywords and keyword_collections.
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = FTSQueryTranslator.normalize_query(search_term, 'postgresql')
            if not tsquery:
                logger.debug(
                    "Generic FTS query normalized to empty tsquery for table '{}' with input '{}'",
                    main_table_name,
                    search_term,
                )
                return []

            owner_clause, owner_params = self._ctx.owner_filter(owner_client_id, "main", table=main_table_name)
            fts_column = f"{fts_table_name}_tsv"
            query = """
                SELECT main.*, ts_rank(main.{fts_column}, to_tsquery('english', ?)) AS rank
                FROM {main_table_name} main
                WHERE main.deleted = FALSE{owner_clause}
                  AND main.{fts_column} @@ to_tsquery('english', ?)
                ORDER BY rank DESC, main.last_modified DESC
                LIMIT ?
            """.format_map(locals())  # nosec B608
            try:
                cursor = self._ctx.execute_query(query, (tsquery,) + owner_params + (tsquery, limit))
                return [dict(row) for row in cursor.fetchall()]
            except CharactersRAGDBError as exc:
                logger.error("PostgreSQL FTS search failed for table '{}': {}", main_table_name, exc)
                raise

        # Use explicit table-name for MATCH and bm25() for SQLite FTS5 compatibility
        query = """
            SELECT main.*
            FROM {fts_table_name}, {main_table_name} main
            WHERE {fts_table_name}.rowid = main.id
              AND {fts_table_name} MATCH ? AND main.deleted = 0
            ORDER BY bm25({fts_table_name})
            LIMIT ?
        """.format_map(locals())  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, (search_term, limit))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as e:
            logger.error(f"Error searching {main_table_name} for '{search_term}': {e}")
            raise
