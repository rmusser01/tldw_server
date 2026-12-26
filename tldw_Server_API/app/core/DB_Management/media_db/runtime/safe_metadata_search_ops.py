"""Package-owned helper for safe-metadata search queries."""

from __future__ import annotations

from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.keywords_repository import KeywordsRepository
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS


# Resolve literal keys, including punctuation, in the document or the discovery
# handoff's reserved provider_ids object. A top-level value takes precedence.
_SQLITE_METADATA_FIELD = r"""(
    SELECT CASE item.type
        WHEN 'true' THEN 'true' WHEN 'false' THEN 'false'
        WHEN 'text' THEN item.atom WHEN 'integer' THEN CAST(item.atom AS TEXT)
        WHEN 'real' THEN CAST(item.atom AS TEXT) END
    FROM (SELECT '$' AS path, 0 AS priority UNION ALL SELECT '$.provider_ids', 1) scope
    CROSS JOIN json_each(CASE
        WHEN NOT json_valid(dv.safe_metadata) THEN NULL
        WHEN dv.safe_metadata GLOB '*\u[dD]*' THEN media_unicode_json(dv.safe_metadata)
        ELSE dv.safe_metadata END, scope.path) item
    WHERE item.key = ?
    ORDER BY scope.priority, item.id DESC LIMIT 1
)"""


def _named_filter(is_postgres: bool, field: str, op: str, value: str) -> tuple[str, list[str]]:
    """Compare a bound scalar field using literal substring and boundary operators."""
    column = "public.tldw_safe_metadata_field(dv.safe_metadata, ?)" if is_postgres else _SQLITE_METADATA_FIELD
    if op == "eq":
        return f"{column} = ?", [field, value]
    if not value:
        return f"{column} IS NOT NULL", [field]
    if op == "endswith":
        suffix = f"right({column}, length(?))" if is_postgres else f"substr({column}, -length(?))"
        return f"{suffix} = ?", [field, value, value]
    position = "strpos" if is_postgres else "instr"
    if op in {"contains", "startswith"}:
        comparison = "= 1" if op == "startswith" else "> 0"
        return f"{position}({column}, ?) {comparison}", [field, value]
    return f"{position}(lower({column}), lower(?)) > 0", [field, value]


def search_by_safe_metadata(
    self: Any,
    filters: list[dict[str, Any]] | None = None,
    match_all: bool = True,
    page: int = 1,
    per_page: int = 20,
    group_by_media: bool = True,
    text_query: str | None = None,
    media_types: list[str] | None = None,
    must_have_keywords: list[str] | None = None,
    must_not_have_keywords: list[str] | None = None,
    date_start: str | None = None,
    date_end: str | None = None,
    sort_by: str | None = None,
    media_ids_filter: list[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Search by fields inside safe metadata and identifier projections."""
    try:
        offset = (max(1, page) - 1) * per_page
        clauses: list[str] = [
            "dv.deleted = 0",
            "m.deleted = 0",
            "m.is_trash = 0",
            "m.system_operation_id IS NULL",
        ]
        params: list[Any] = []
        join_ident = False
        is_postgres = self.backend_type == BackendType.POSTGRESQL

        if media_ids_filter is not None:
            clean_media_ids = sorted(
                {int(mid) for mid in media_ids_filter if isinstance(mid, int) and mid > 0}
            )
            if not clean_media_ids:
                return [], 0
            media_id_placeholders = ",".join("?" * len(clean_media_ids))
            clauses.append(f"m.id IN ({media_id_placeholders})")
            params.extend(clean_media_ids)

        id_fields = {"doi", "pmid", "pmcid", "arxiv_id", "s2_paper_id"}
        ops_sql = {
            "eq": lambda col: (f"{col} = ?", lambda v: v),
            # Internal identifier lookups need literal, case-insensitive equality for DOIs.
            "ieq": lambda col: (f"LOWER({col}) = LOWER(?)", lambda v: v),
            "contains": lambda col: (f"{col} LIKE ?", lambda v: f"%{v}%"),
            "icontains": lambda col: (
                f"LOWER({col}) LIKE ?",
                lambda v: f"%{str(v).lower()}%",
            ),
            "startswith": lambda col: (f"{col} LIKE ?", lambda v: f"{v}%"),
            "endswith": lambda col: (f"{col} LIKE ?", lambda v: f"%{v}"),
        }

        filter_exprs: list[str] = []
        if filters:
            for flt in filters:
                field = (flt.get("field") or "").strip()
                op = (flt.get("op") or "icontains").lower()
                val = flt.get("value")
                if not field or val is None:
                    continue
                if field in id_fields:
                    join_ident = True
                    col = f"dvi.{field}"
                    sql_tpl, xform = ops_sql.get(op, ops_sql["icontains"])(col)
                    filter_exprs.append(sql_tpl)
                    params.append(xform(val))
                else:
                    expression, values = _named_filter(is_postgres, field, op, str(val))
                    filter_exprs.append(expression)
                    params.extend(values)

        if filter_exprs:
            join_op = " AND " if match_all else " OR "
            clauses.append("(" + join_op.join(filter_exprs) + ")")

        normalized_text_query = (text_query or "").strip()
        if normalized_text_query:
            clauses.append(
                "(LOWER(COALESCE(m.title, '')) LIKE ? OR LOWER(COALESCE(dv.safe_metadata, '')) LIKE ?)"
            )
            text_query_like = f"%{normalized_text_query.lower()}%"
            params.extend([text_query_like, text_query_like])

        normalized_media_types = [
            str(media_type).strip().lower()
            for media_type in (media_types or [])
            if str(media_type).strip()
        ]
        if normalized_media_types:
            media_type_placeholders = ",".join("?" * len(normalized_media_types))
            clauses.append(f"LOWER(m.type) IN ({media_type_placeholders})")
            params.extend(normalized_media_types)

        if must_have_keywords or must_not_have_keywords:
            keyword_clauses, keyword_params = KeywordsRepository(self).filter_clauses(
                must_have_keywords, must_not_have_keywords
            )
            clauses.extend(keyword_clauses)
            params.extend(keyword_params)

        normalized_date_start = (date_start or "").strip()
        if normalized_date_start:
            clauses.append("dv.created_at >= ?")
            params.append(normalized_date_start)

        normalized_date_end = (date_end or "").strip()
        if normalized_date_end:
            clauses.append("dv.created_at <= ?")
            params.append(normalized_date_end)

        base_from = "FROM DocumentVersions dv JOIN Media m ON dv.media_id = m.id"
        if join_ident:
            base_from += " LEFT JOIN DocumentVersionIdentifiers dvi ON dvi.dv_id = dv.id"

        if group_by_media:
            count_sql = (
                f"SELECT COUNT(DISTINCT m.id) AS total_count {base_from} "
                f"WHERE {' AND '.join(clauses)}"
            )
        else:
            count_sql = (
                f"SELECT COUNT(*) AS total_count {base_from} "
                f"WHERE {' AND '.join(clauses)}"
            )
        count_cursor = self.execute_query(count_sql, tuple(params))
        count_row = count_cursor.fetchone()
        total = count_row["total_count"] if count_row else 0

        if total == 0:
            return [], 0

        select_cols = (
            "m.id AS media_id, m.title, m.type, dv.version_number, dv.created_at, dv.safe_metadata"
        )
        normalized_sort_by = (sort_by or "").strip().lower()
        prefix = "grouped_media" if group_by_media else "m"
        media_id = "grouped_media.media_id" if group_by_media else "m.id"
        if normalized_sort_by in {"date_asc", "date_desc"}:
            direction = "ASC" if normalized_sort_by == "date_asc" else "DESC"
            created = "grouped_media.created_at" if group_by_media else "dv.created_at"
            order_clause = f"ORDER BY {created} {direction}, {media_id} {direction}"
        elif normalized_sort_by in {"title_asc", "title_desc"}:
            direction = "ASC" if normalized_sort_by == "title_asc" else "DESC"
            title = f"{prefix}.title"
            title_order = f"LOWER({title}) {direction}, {title}" if is_postgres else f"{title} COLLATE NOCASE"
            order_clause = f"ORDER BY {title_order} {direction}, {media_id} {direction}"
        else:
            order_clause = f"ORDER BY {prefix}.last_modified DESC, {media_id} DESC"

        matching_rows = f"{base_from} WHERE {' AND '.join(clauses)}"
        if group_by_media:
            version_order = "dv.version_number DESC, dv.id DESC"
            if is_postgres:
                grouped = (
                    f"SELECT DISTINCT ON (m.id) {select_cols}, m.last_modified "
                    f"{matching_rows} ORDER BY m.id, {version_order}"
                )
                rank_filter = ""
            else:
                grouped = (
                    f"SELECT {select_cols}, m.last_modified, "
                    f"ROW_NUMBER() OVER (PARTITION BY m.id ORDER BY {version_order}) AS version_rank "
                    f"{matching_rows}"
                )
                rank_filter = "WHERE grouped_media.version_rank = 1"
            results_sql = (
                # All query fragments are internal; keys and search terms are bound.
                "SELECT media_id, title, type, version_number, created_at, safe_metadata "  # nosec B608
                f"FROM ({grouped}) grouped_media {rank_filter} {order_clause} LIMIT ? OFFSET ?"
            )
        else:
            results_sql = f"SELECT {select_cols} {matching_rows} {order_clause} LIMIT ? OFFSET ?"
        res_params = tuple(params + [per_page, offset])

        cur = self.execute_query(results_sql, res_params)
        rows = [dict(r) for r in cur.fetchall()]
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Metadata search failed: {exc}", exc_info=True)
        raise DatabaseError(f"Failed metadata search: {exc}") from exc  # noqa: TRY003
    else:
        return rows, total


__all__ = ["search_by_safe_metadata"]
