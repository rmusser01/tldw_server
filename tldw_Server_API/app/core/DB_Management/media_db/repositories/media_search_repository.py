from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from math import isfinite
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
    FTSQueryTranslator,
    sqlite_match_expression,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    LATEST_SOURCE_JOIN_POSTGRES,
    LATEST_SOURCE_JOIN_SQLITE,
    LATEST_SOURCE_METADATA,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.keywords_repository import KeywordsRepository
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import (
    MediaDbLike,
    require_media_database_like,
)
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log


def append_sqlite_media_visibility(conditions: list[str], params: list[Any]) -> None:
    """Apply the current personal/shared scope to a query using Media alias m.

    Args:
        conditions: Mutable SQL predicates; append the current visibility filter.
        params: Mutable bound values; append owner/team/org IDs in predicate order.

    Returns:
        None. An absent scope or admin scope leaves both inputs unchanged. A
        non-admin scope without any identity adds a deny-all condition.

    Raises:
        No expected application exceptions; callers must supply mutable lists.
    """
    scope = get_scope()
    if scope is None or scope.is_admin:
        return
    visibility_parts: list[str] = []
    user_id_str = str(scope.user_id) if scope.user_id is not None else ""
    if user_id_str:
        visibility_parts.append(
            "(COALESCE(m.visibility, 'personal') = 'personal' "
            "AND (COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?))"
        )
        params.append(user_id_str)
    if scope.team_ids:
        team_placeholders = ",".join("?" * len(scope.team_ids))
        visibility_parts.append(
            f"(m.visibility = 'team' AND m.team_id IN ({team_placeholders}))"
        )
        params.extend(scope.team_ids)
    if scope.org_ids:
        org_placeholders = ",".join("?" * len(scope.org_ids))
        visibility_parts.append(
            f"(m.visibility = 'org' AND m.org_id IN ({org_placeholders}))"
        )
        params.extend(scope.org_ids)

    if visibility_parts:
        conditions.append(f"({' OR '.join(visibility_parts)})")
    else:
        conditions.append("(0 = 1)")


def _parse_safe_metadata(raw_value: Any) -> dict[str, Any] | None:
    """Normalize latest-version safe_metadata JSON for media search results."""
    if isinstance(raw_value, dict):
        return raw_value
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    try:
        parsed = json.loads(raw_value)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _postgres_rank(
    vector: str, indexed_fields: list[str], boosts: tuple[float, float] | None,
) -> str:
    """Rank the selected columns, retaining requested weight ratios within PostgreSQL's [0, 1] limit."""
    rank_args = vector
    if boosts is not None:
        title_boost, content_boost = boosts
        scale = max(1.0, title_boost, content_boost)
        weights = (
            f"{1.0 / scale:.6f},{content_boost / scale:.6f},"
            f"{1.0 / scale:.6f},{title_boost / scale:.6f}"
        )
        weighted_vector = " || ".join(
            f"setweight(to_tsvector('english', COALESCE(m.{field}, '')), '{weight}')"
            for field, weight in (("title", "A"), ("content", "C"))
            if field in indexed_fields
        )
        rank_args = f"ARRAY[{weights}]::float4[], {weighted_vector}"
    return f"ts_rank({rank_args}, to_tsquery('english', ?))"


def _media_search_columns(*, picker_only: bool) -> list[str]:
    """Limit picker rows to their lightweight projection."""
    if picker_only:
        return ["m.id", "m.title", "m.type", "m.ingestion_date", "m.last_modified", "m.chunking_status"]
    return [
        "m.id",
        "m.uuid",
        "m.url",
        "m.title",
        "m.content",
        "m.type",
        "m.author",
        "m.ingestion_date",
        "m.transcription_model",
        "m.is_trash",
        "m.trash_date",
        "m.chunking_status",
        "m.vector_processing",
        "m.content_hash",
        "m.last_modified",
        "m.version",
        "m.client_id",
        "m.deleted",
    ]


def _is_sqlite_fts_query_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        "unable to use function match" in msg
        or "no such column" in msg
        or "no such table: media_fts" in msg
        or "fts5: syntax error" in msg
        or "unterminated string" in msg
        or ("malformed" in msg and "match" in msg)
    )


_PG_URL_HOSTNAME_PATTERN = r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//(?:[^/?#]*@)?(\[[^][]+\]|[^@:/?#\[\]]+)(?:[:/?#]|$)"


def _append_domain_filter(
    backend_type: BackendType,
    domain: str | None,
    conditions: list[str],
    params: list[Any],
) -> None:
    """Append a case-insensitive hostname equality filter for SQLite or PostgreSQL."""
    if not isinstance(domain, str) or not domain:
        return
    raw = domain.strip()
    if raw.startswith("[") and raw.endswith("]"):
        normalized = raw[1:-1].strip().lower()
    else:
        normalized = raw.lower()
    if not normalized:
        conditions.append("1 = 0")
        return
    if backend_type == BackendType.SQLITE:
        conditions.append("media_hostname(m.url) = ?")
    else:
        # Match just the hostname within the authority, dropping
        # userinfo, IPv6 brackets and port, as urlparse().hostname does.
        conditions.append("lower(btrim(substring(m.url FROM ?), '[]')) = ?")
        params.append(_PG_URL_HOSTNAME_PATTERN)
    params.append(normalized)


def _resolve_sort_order(backend_type: BackendType, sort_by: str | None, default_order: str) -> str:
    """Return the SQL ORDER BY clause for a supported media search sort key."""
    if sort_by in ("title_asc", "title_desc"):
        direction = "ASC" if sort_by == "title_asc" else "DESC"
        if backend_type == BackendType.POSTGRESQL:
            return f"LOWER(m.title) {direction}, m.title {direction}, m.id {direction}"
        return f"m.title COLLATE NOCASE {direction}, m.id {direction}"
    return {
        "date_desc": "m.ingestion_date DESC, m.last_modified DESC, m.id DESC",
        "date_asc": "m.ingestion_date ASC, m.last_modified ASC, m.id ASC",
        "last_modified_asc": "m.last_modified ASC, m.id ASC",
    }.get(sort_by or "", default_order)


def _select_version_projection(backend_type: BackendType, include_analysis: bool) -> tuple[str, str]:
    """Return the latest-version SELECT list and JOIN clause for page reads."""
    if not include_analysis:
        return LATEST_SOURCE_METADATA, ""
    join = LATEST_SOURCE_JOIN_POSTGRES if backend_type == BackendType.POSTGRESQL else LATEST_SOURCE_JOIN_SQLITE
    return "latest.safe_metadata, latest.analysis_content", join


class MediaSearchRepository:
    """Repository for canonical media search reads."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> MediaSearchRepository:
        return cls(
            session=require_media_database_like(
                db,
                error_message="db_instance must expose the Media DB core contract.",
            )
        )

    def search(
        self,
        search_query: str | None,
        search_fields: list[str] | None = None,
        media_types: list[str] | None = None,
        date_range: dict[str, datetime] | None = None,
        must_have_keywords: list[str] | None = None,
        must_not_have_keywords: list[str] | None = None,
        sort_by: str | None = "last_modified_desc",
        boost_fields: dict[str, float] | None = None,
        media_ids_filter: list[int | str] | None = None,
        page: int = 1,
        results_per_page: int = 20,
        include_trash: bool = False,
        include_deleted: bool = False,
        *,
        picker_only: bool = False,
        domain: str | None = None,
        include_analysis: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        db = self.session
        backend_type = getattr(db, "backend_type", None)
        if backend_type not in (BackendType.SQLITE, BackendType.POSTGRESQL):
            raise TypeError("db must expose a supported backend_type for search operations.")  # noqa: TRY003

        if page < 1:
            raise ValueError("Page number must be 1 or greater")  # noqa: TRY003
        if results_per_page < 1:
            raise ValueError("Results per page must be 1 or greater")  # noqa: TRY003

        if search_query and not search_fields:
            search_fields = ["title", "content"]
        elif not search_fields:
            search_fields = []

        text_fields = [field for field in ("title", "content", "author", "type") if field in search_fields]
        indexed_fields: list[str] = [field for field in text_fields if field in ("title", "content")]
        supplied_boost_fields = boost_fields if isinstance(boost_fields, dict) else None
        boost_fields_supplied = bool(supplied_boost_fields)

        def _sanitize_field_boost(field_name: str, default_value: float = 1.0) -> float:
            if not supplied_boost_fields:
                return default_value
            raw_value = supplied_boost_fields.get(field_name, default_value)
            try:
                parsed_value = float(raw_value)
            except (TypeError, ValueError):
                logger.debug("Invalid media search boost for {}. Using default.", field_name)
                return default_value
            if not isfinite(parsed_value):
                logger.debug("Non-finite media search boost for {}. Using default.", field_name)
                return default_value
            return max(0.05, min(50.0, parsed_value))

        title_boost = _sanitize_field_boost("title")
        content_boost = _sanitize_field_boost("content")

        if isinstance(search_query, str):
            try:
                max_chars = int((os.getenv("FTS_QUERY_MAX_CHARS") or "1000").strip() or 1000)
            except (TypeError, ValueError):
                max_chars = 1000
            if len(search_query) > max_chars:
                logger.warning(
                    "Clamping search_query from {} to {} chars for FTS hardening",
                    len(search_query),
                    max_chars,
                )
                search_query = search_query[:max_chars]

        offset = (page - 1) * results_per_page
        base_select_parts = _media_search_columns(picker_only=picker_only)
        conditions: list[str] = ["m.system_operation_id IS NULL"]
        params: list[Any] = []

        if not include_deleted:
            conditions.append("m.deleted = 0")
        if not include_trash:
            conditions.append("m.is_trash = 0")

        if backend_type == BackendType.SQLITE:
            append_sqlite_media_visibility(conditions, params)

        _append_domain_filter(backend_type, domain, conditions, params)

        if media_ids_filter:
            if not all(isinstance(media_id, (int, str)) for media_id in media_ids_filter):
                raise ValueError("media_ids_filter must be a list of ints or strings.")  # noqa: TRY003
            int_ids = [media_id for media_id in media_ids_filter if isinstance(media_id, int)]
            uuid_ids = [media_id for media_id in media_ids_filter if isinstance(media_id, str) and media_id]
            id_alternatives = []
            if int_ids:
                id_placeholders = ",".join("?" * len(int_ids))
                id_alternatives.append(f"m.id IN ({id_placeholders})")
                params.extend(int_ids)
            if uuid_ids:
                uuid_placeholders = ",".join("?" * len(uuid_ids))
                id_alternatives.append(f"m.uuid IN ({uuid_placeholders})")
                params.extend(uuid_ids)
            conditions.append(f"({' OR '.join(id_alternatives)})" if id_alternatives else "1 = 0")

        if media_types:
            if not all(isinstance(media_type, str) for media_type in media_types):
                raise ValueError("media_types must be a list of strings.")  # noqa: TRY003
            type_placeholders = ",".join("?" * len(media_types))
            conditions.append(f"m.type IN ({type_placeholders})")
            params.extend(media_types)

        if date_range:
            start_date = date_range.get("start_date")
            end_date = date_range.get("end_date")
            if start_date:
                if not isinstance(start_date, datetime):
                    raise ValueError("date_range['start_date'] must be a datetime object.")  # noqa: TRY003
                conditions.append("m.ingestion_date >= ?")
                params.append(start_date.isoformat())
            if end_date:
                if not isinstance(end_date, datetime):
                    raise ValueError("date_range['end_date'] must be a datetime object.")  # noqa: TRY003
                conditions.append("m.ingestion_date <= ?")
                params.append(end_date.isoformat())

        if must_have_keywords or must_not_have_keywords:
            keyword_clauses, keyword_params = KeywordsRepository(db).filter_clauses(
                must_have_keywords, must_not_have_keywords
            )
            conditions.extend(keyword_clauses)
            params.extend(keyword_params)
        quoted = bool(search_query and len(search_query) >= 2 and search_query[0] == '"' and search_query[-1] == '"')
        literal = search_query[1:-1] if quoted else (search_query or "")
        if quoted and not literal:
            return [], 0
        like_pattern = "%" + literal.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        fts_query = None
        if search_query and indexed_fields:
            # Both indexes fold case. Expanding the query with a lower-case
            # alternative also lowercases operators and can change their meaning.
            prefix_query = len(search_query) <= 2 and not quoted and not search_query.endswith("*")
            term = f"{search_query}*" if prefix_query else search_query
            if backend_type == BackendType.POSTGRESQL:
                fts_query = FTSQueryTranslator.normalize_query(term, "postgresql")
            else:
                fts_query = sqlite_match_expression(term)

        default_order = "m.last_modified DESC, m.id DESC"
        order = _resolve_sort_order(backend_type, sort_by, default_order)

        def _read_page(query: str | None) -> tuple[list[dict[str, Any]], int]:
            """Count and page the same field alternatives inside the independent filters."""
            source = "FROM Media m"
            source_params: list[Any] = []
            where_conditions = list(conditions)
            where_params = list(params)
            select_parts = list(base_select_parts)
            select_params: list[Any] = []
            page_order = order
            alternatives = []
            like_fields = text_fields
            rank = sort_by == "relevance" or not sort_by
            if query:
                like_fields = [field for field in text_fields if field not in indexed_fields]
                if backend_type == BackendType.SQLITE:
                    match = f"fts.{indexed_fields[0]} MATCH ?" if len(indexed_fields) == 1 else "media_fts MATCH ?"
                    match_params = [query]
                    score = "fts.rank"
                    if rank:
                        # FTS5 binds the ranking function and its weights through its hidden rank column.
                        match += " AND fts.rank MATCH ?"
                        bm25 = f"bm25({title_boost:.6f}, {content_boost:.6f})" if boost_fields_supplied else "bm25()"
                        match_params.append(bm25)
                    if like_fields:
                        # Materialize the matching index rows once so LIKE-only rows
                        # (including rows without an FTS entry) can also qualify.
                        hits = (
                            "SELECT DISTINCT rowid, rank AS score FROM media_fts fts"
                            if rank else "SELECT DISTINCT rowid FROM media_fts fts"
                        )
                        source += f" LEFT JOIN ({hits} WHERE {match}) hits ON hits.rowid = m.id"
                        source_params.extend(match_params)
                        alternatives.append("hits.rowid IS NOT NULL")
                        score = "COALESCE(hits.score, 0.0)"
                    else:
                        # Drive indexed-only counts from one MATCH scan.
                        source = "FROM media_fts fts CROSS JOIN Media m ON fts.rowid = m.id"
                        alternatives.append(match)
                        where_params.extend(match_params)
                    if rank:
                        select_parts.append(f"{score} AS relevance_score")
                        page_order = f"relevance_score ASC, {default_order}"
                else:
                    # The stored vector combines both fields without field weights.
                    vector = "m.media_fts_tsv"
                    if len(indexed_fields) == 1:
                        vector = f"to_tsvector('english', COALESCE(m.{indexed_fields[0]}, ''))"
                    vector_match = f"{vector} @@ to_tsquery('english', ?)"
                    match = vector_match
                    if len(indexed_fields) == 1 and "!" not in query and "<" not in query:
                        # Only positive, position-independent queries can use the combined GIN prefilter.
                        # An unselected field can negate a hit or exhaust a lexeme's position list.
                        match = f"(m.media_fts_tsv @@ to_tsquery('english', ?) AND {match})"
                        where_params.append(query)
                    alternatives.append(match)
                    where_params.append(query)
                    if rank:
                        boosts = (title_boost, content_boost) if boost_fields_supplied else None
                        score = _postgres_rank(vector, indexed_fields, boosts)
                        if like_fields:
                            # ts_rank can score individual phrase terms even when their positions do not match.
                            score = f"CASE WHEN {vector_match} THEN {score} ELSE 0.0 END"
                            select_params.append(query)
                        select_parts.append(f"{score} AS relevance_score")
                        select_params.append(query)
                        page_order = f"relevance_score DESC, {default_order}"

            if search_query:
                like = (
                    "ILIKE ? ESCAPE '!'" if backend_type == BackendType.POSTGRESQL else "LIKE ? ESCAPE '!' COLLATE NOCASE"
                )
                literal_boosts = {}
                if not query and rank and boost_fields_supplied:
                    literal_boosts = {"title": title_boost, "content": content_boost}
                boost_terms = []
                for field in like_fields:
                    predicate = f"m.{field} {like}"
                    alternatives.append(predicate)
                    where_params.append(like_pattern)
                    if field in literal_boosts:
                        boost_terms.append(f"CASE WHEN {predicate} THEN ? ELSE 0.0 END")
                        select_params.extend((like_pattern, literal_boosts[field]))
                where_conditions.append(f"({' OR '.join(alternatives)})" if alternatives else "1 = 0")
                if boost_terms:
                    select_parts.append(f"({' + '.join(boost_terms)}) AS _field_boost_sort")
                    page_order = f"_field_boost_sort DESC, {default_order}"

            where = "WHERE " + " AND ".join(where_conditions)
            bindings = (*source_params, *where_params)
            count_sql = f"SELECT COUNT(DISTINCT m.id) AS total {source} {where}"
            logger.debug("Media search started (backend={}, full_text={})", backend_type.value, bool(query))
            row = db.execute_query(count_sql, bindings).fetchone()
            if isinstance(row, dict):
                total = int(next(iter(row.values()), 0) or 0)
            else:
                total = int(row[0]) if row else 0
            logger.info("Media search count completed (match_count={})", total)
            if offset >= total:
                return [], total

            # Every search source yields one row per Media id. Select the
            # page before reading version metadata so off-page history stays
            # out of the query.
            version_fields, version_join = _select_version_projection(backend_type, include_analysis)
            page_sql = (
                f"SELECT m.*, {version_fields} FROM ("  # nosec B608
                f"SELECT {', '.join(select_parts)} {source} {where} ORDER BY {page_order} LIMIT ? OFFSET ?"
                f") m {version_join} ORDER BY {page_order}"
            )
            cursor = db.execute_query(page_sql, (*select_params, *bindings, results_per_page, offset))
            results = []
            for db_row in cursor.fetchall():
                item = dict(db_row)
                item.pop("_field_boost_sort", None)
                item["safe_metadata"] = _parse_safe_metadata(item.get("safe_metadata"))
                results.append(item)
            logger.info("Media search page completed (page={}, result_count={})", page, len(results))
            return results, total

        try:
            try:
                return _read_page(fts_query)
            except (sqlite3.OperationalError, DatabaseError) as exc:
                if backend_type != BackendType.SQLITE or not fts_query or not _is_sqlite_fts_query_error(exc):
                    raise
                logger.warning("Media search FTS fallback (error_type={})", exception_type_for_log(exc))
                # A page-only failure can change the match set. Recount before paging.
                return _read_page(None)
        except sqlite3.Error as exc:
            if "no such table: media_fts" in str(exc).lower():
                logger.error("Media search FTS table missing (error_type={})", exception_type_for_log(exc))  # noqa: TRY400 - private query data must not enter a traceback
                raise DatabaseError("Media search FTS table not found.") from exc  # noqa: TRY003
            logger.error(
                "Media search database failure (error_type={})", exception_type_for_log(exc),
            )  # noqa: TRY400 - private query data must not enter a traceback
            raise DatabaseError("Failed to search media.") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Media search unexpected failure (error_type={})", exception_type_for_log(exc),
            )  # noqa: TRY400 - private query data must not enter a traceback
            raise DatabaseError("An unexpected error occurred during media search.") from exc  # noqa: TRY003


__all__ = ["MediaSearchRepository"]
