"""Bounded media selection for vector-store imports."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.repositories.keywords_repository import KeywordsRepository
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import (
    append_sqlite_media_visibility,
)
from tldw_Server_API.app.core.Utils.keyword_identity import dedupe_keywords, normalize_keyword_identity

MEDIA_IMPORT_PAGE_SIZE = 64


class MediaImportSelection:
    """Page active bodies or existing vector IDs without retaining previous pages."""

    def __init__(
        self,
        db: Any,
        *,
        media_ids: Sequence[int] | None,
        keywords: Sequence[str] | None,
        keyword_match: str,
        existing_vectors: bool,
    ) -> None:
        self.db = db
        self.ids = list(dict.fromkeys(media_ids)) if media_ids else None
        self.existing_vectors = existing_vectors
        filters = ["m.system_operation_id IS NULL", "NOT m.deleted", "NOT m.is_trash"]
        self.params: list[Any] = []
        if self.ids is None:
            if db.backend_type == BackendType.SQLITE:
                append_sqlite_media_visibility(filters, self.params)
            clauses, terms = self._keyword_filters(db, keywords or (), keyword_match)
            filters.extend(clauses)
            self.params.extend(terms)
        self.where = " FROM Media m WHERE " + " AND ".join(filters)

    @staticmethod
    def _keyword_filters(db: Any, keywords: Sequence[str], mode: str) -> tuple[list[str], list[Any]]:
        """Resolve canonical keyword identities once, including multiple active spellings."""
        terms = dedupe_keywords(keywords)
        groups = []
        repository = KeywordsRepository(db)
        for offset in range(0, len(terms), 256):
            subset = terms[offset : offset + 256]
            found = repository.match_identities(None, subset, include_deleted=False, all_matches=True)
            for term in subset:
                ids = [row["id"] for row in found.get(normalize_keyword_identity(term), [])]
                if not ids and mode == "all":
                    return ["1 = 0"], []
                if ids:
                    groups.append(ids)
        if mode == "any":
            groups = [[key for group in groups for key in group]] if groups else []
        if not groups:
            return ["1 = 0"], []

        # Small selections can probe the (media_id, keyword_id) index directly.
        # With many terms, bind one array to avoid SQL expression/parameter limits.
        if sum(map(len, groups)) <= 256:
            filters, params = [], []
            for group in groups:
                placeholders = ", ".join("?" for _ in group)
                filters.append(
                    "EXISTS (SELECT 1 FROM MediaKeywords mk WHERE mk.media_id = m.id "  # nosec B608 - bound values
                    f"AND mk.keyword_id IN ({placeholders}))"
                )
                params.extend(group)
            return filters, params
        if db.backend_type == BackendType.POSTGRESQL:
            groups_sql = "jsonb_array_elements(CAST(? AS JSONB)) AS wanted(value)"
            ids_sql = "SELECT CAST(value AS BIGINT) FROM jsonb_array_elements_text(wanted.value)"
        else:
            groups_sql = "json_each(?) AS wanted"
            ids_sql = "SELECT value FROM json_each(wanted.value)"
        # Every requested group must have a matching link. Union uses one combined group.
        return [
            f"NOT EXISTS (SELECT 1 FROM {groups_sql} WHERE NOT EXISTS ("  # nosec B608
            f"SELECT 1 FROM MediaKeywords mk WHERE mk.media_id = m.id AND mk.keyword_id IN ({ids_sql})))"
        ], [json.dumps(groups)]

    @staticmethod
    def _id_batches(ids: list[int]) -> Iterator[list[int]]:
        for start in range(0, len(ids), MEDIA_IMPORT_PAGE_SIZE):
            yield ids[start : start + MEDIA_IMPORT_PAGE_SIZE]

    def _query_ids(self, columns: str, ids: list[int]) -> list[Any]:
        condition = " AND m.id IN (" + ", ".join("?" for _ in ids) + ")"
        rows: list[Any] = self.db.execute_query(
            "SELECT " + columns + self.where + condition, (*self.params, *ids)
        ).fetchall()
        return rows

    @cached_property
    def _keyword_extent(self) -> tuple[int, int | None]:
        # Fence the scan at admission so new ingest traffic cannot extend an import forever.
        row = self.db.execute_query("SELECT COUNT(*) AS n, MAX(m.id) AS last_id" + self.where, self.params).fetchone()
        return int(row["n"]), row["last_id"]

    def count(self) -> int:
        """Count visible selected items for the batch ledger, without loading their bodies."""
        if self.ids is not None:
            if self.existing_vectors:
                # Worker vectors may survive deletion of their original media record.
                return len(self.ids)
            return sum(int(self._query_ids("COUNT(*) AS n", ids)[0]["n"]) for ids in self._id_batches(self.ids))
        return self._keyword_extent[0]

    def pages(self) -> Iterator[list[dict[str, Any]]]:
        """Preserve the first occurrence of explicit IDs and keyset-page keyword matches."""
        columns = "m.id" if self.existing_vectors else "m.id, m.title, m.content"
        if self.ids is not None:
            for requested in self._id_batches(self.ids):
                if self.existing_vectors:
                    yield [{"id": mid} for mid in requested]
                    continue
                rows = {row["id"]: dict(row) for row in self._query_ids(columns, requested)}
                if rows:
                    yield [rows[mid] for mid in requested if mid in rows]
            return

        _, last_id = self._keyword_extent
        if last_id is None:
            return
        after = None
        while True:
            cursor = "" if after is None else " AND m.id > ?"
            params = [*self.params, last_id]
            if after is not None:
                params.append(after)
            rows = self.db.execute_query(
                "SELECT " + columns + self.where + " AND m.id <= ?" + cursor + " ORDER BY m.id LIMIT ?",
                (*params, MEDIA_IMPORT_PAGE_SIZE),
            ).fetchall()
            if not rows:
                return
            after = rows[-1]["id"]
            yield [dict(row) for row in rows]
            if len(rows) < MEDIA_IMPORT_PAGE_SIZE:
                return
