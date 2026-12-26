
"""
Analytics database schema and management for server-side QA metrics.

This module handles the creation and management of the Analytics database
for storing anonymized metrics and quality assurance data across both
SQLite and PostgreSQL backends. The search dashboard counts each structured
search or monitored SEARCH event once. The separate performance event remains
available to its existing consumers. Event retention uses the same UTC cutoff
as the older analytics tables and keeps records exactly on that boundary.
"""

from __future__ import annotations

import hashlib
import json
import threading
from configparser import ConfigParser
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseBackend,
    DatabaseConfig,
    QueryResult,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.query_utils import (
    prepare_backend_statement,
)
from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend

DEFAULT_ANALYTICS_DB_PATH = "Databases/Analytics.db"


class BackendCursorAdapter:
    """Adapter exposing QueryResult via a cursor-like interface."""

    def __init__(self, result: QueryResult):
        self._result = result
        self._index = 0
        self.rowcount = result.rowcount
        self.lastrowid = result.lastrowid
        self.description = result.description

    def fetchall(self):
        return list(self._result.rows)

    def fetchone(self):
        if self._index >= len(self._result.rows):
            return None
        row = self._result.rows[self._index]
        self._index += 1
        return row

    def fetchmany(self, size: int | None = None):
        if size is None or size <= 0:
            size = len(self._result.rows) - self._index
        end = min(self._index + size, len(self._result.rows))
        rows = self._result.rows[self._index:end]
        self._index = end
        return list(rows)

    def __iter__(self):
        return iter(self._result.rows)

    def close(self):
        self._result = QueryResult(rows=[], rowcount=0)
        self.rowcount = 0
        self.lastrowid = None
        self.description = None


class AnalyticsDatabase:
    """
    Manages analytics storage for server-side QA metrics across supported backends.

    The database records anonymized metrics that help evaluate retrieval and
    generation quality without storing any PII. When PostgreSQL is configured
    as the content backend, analytics automatically use the same backend to
    ensure all large-scale deployments avoid SQLite.
    """

    # Compare historic SQLite ISO and SQL timestamps as Unix seconds plus the
    # original fraction. Passing only whole seconds to SQLite's clock functions
    # avoids their millisecond rounding at the retention boundary.
    _SQLITE_TIMESTAMP_US = (
        "(CASE WHEN timestamp GLOB '[0-9][0-9][0-9][0-9]-*' THEN "
        "CAST(strftime('%s', substr(timestamp, 1, 19) || "
        "ltrim(substr(timestamp, 20), '.0123456789')) AS INTEGER) * 1000000 + "
        "CAST(round(CAST('0' || substr(timestamp, 20) AS REAL) * 1000000) AS INTEGER) END)"
    )

    _bootstrapped_backend_targets: set[str] = set()
    _REQUIRED_BOOTSTRAP_TABLES: tuple[str, ...] = (
        "search_analytics",
        "document_performance",
        "feedback_analytics",
        "analytics_events",
    )

    # Leave room for the shared metric parameters under SQLite's 999-variable limit.
    _DOCUMENT_BATCH_SIZE = 250
    _DOCUMENT_UPSERT = """
        WITH hashes(document_hash) AS (VALUES {hash_rows})
        INSERT INTO document_performance (
            document_hash, document_type, chunk_size, retrieval_count, citation_count,
            feedback_positive, feedback_negative, avg_relevance_score,
            relevance_score_sum, relevance_score_count, last_accessed
        )
        SELECT document_hash, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP
          FROM hashes
         WHERE TRUE
         ORDER BY document_hash
        ON CONFLICT(document_hash) DO UPDATE SET
            retrieval_count = COALESCE(document_performance.retrieval_count, 0) + excluded.retrieval_count,
            citation_count = COALESCE(document_performance.citation_count, 0) + excluded.citation_count,
            feedback_positive = COALESCE(document_performance.feedback_positive, 0) + excluded.feedback_positive,
            feedback_negative = COALESCE(document_performance.feedback_negative, 0) + excluded.feedback_negative,
            relevance_score_sum = document_performance.relevance_score_sum + excluded.relevance_score_sum,
            relevance_score_count = document_performance.relevance_score_count + excluded.relevance_score_count,
            avg_relevance_score = (document_performance.relevance_score_sum + excluded.relevance_score_sum)
                / NULLIF(document_performance.relevance_score_count + excluded.relevance_score_count, 0),
            last_accessed = CURRENT_TIMESTAMP
    """

    _SCHEMA_SQLITE = """
    CREATE TABLE IF NOT EXISTS search_analytics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        query_hash TEXT NOT NULL,
        query_length INTEGER,
        query_complexity TEXT,
        search_type TEXT,
        results_count INTEGER,
        max_score REAL,
        avg_score REAL,
        response_time_ms INTEGER,
        cache_hit BOOLEAN,
        reranking_used BOOLEAN,
        expansion_used BOOLEAN,
        filters_used TEXT,
        error_occurred BOOLEAN DEFAULT FALSE,
        error_type TEXT
    );

    CREATE TABLE IF NOT EXISTS document_performance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        document_hash TEXT NOT NULL,
        document_type TEXT,
        chunk_size INTEGER,
        retrieval_count INTEGER DEFAULT 0,
        avg_relevance_score REAL,
        relevance_score_sum REAL NOT NULL DEFAULT 0,
        relevance_score_count INTEGER NOT NULL DEFAULT 0,
        citation_count INTEGER DEFAULT 0,
        feedback_positive INTEGER DEFAULT 0,
        feedback_negative INTEGER DEFAULT 0,
        last_accessed TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS feedback_analytics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        session_hash TEXT NOT NULL,
        query_hash TEXT NOT NULL,
        feedback_type TEXT,
        rating INTEGER,
        response_quality TEXT,
        retrieval_accuracy TEXT,
        response_time_acceptable BOOLEAN,
        categories TEXT,
        improvement_areas TEXT
    );

    CREATE TABLE IF NOT EXISTS citation_analytics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        citation_style TEXT,
        document_count INTEGER,
        chunk_count INTEGER,
        verification_requested BOOLEAN,
        format_errors INTEGER DEFAULT 0,
        generation_time_ms INTEGER
    );

    CREATE TABLE IF NOT EXISTS error_tracking (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        error_type TEXT NOT NULL,
        error_category TEXT,
        error_hash TEXT,
        component TEXT,
        severity TEXT,
        frequency INTEGER DEFAULT 1,
        resolved BOOLEAN DEFAULT FALSE,
        resolution_time TIMESTAMP,
        stack_trace_hash TEXT
    );

    CREATE TABLE IF NOT EXISTS system_performance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        metric_type TEXT NOT NULL,
        metric_value REAL,
        component TEXT,
        operation TEXT,
        duration_ms INTEGER,
        memory_mb REAL,
        cpu_percent REAL
    );

    CREATE TABLE IF NOT EXISTS feature_usage (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        feature_name TEXT NOT NULL,
        usage_count INTEGER DEFAULT 1,
        success_count INTEGER DEFAULT 0,
        failure_count INTEGER DEFAULT 0,
        avg_execution_time_ms INTEGER,
        last_used TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS query_patterns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pattern_hash TEXT UNIQUE NOT NULL,
        pattern_type TEXT,
        frequency INTEGER DEFAULT 1,
        avg_results_quality REAL,
        avg_response_time_ms INTEGER,
        first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS ab_testing (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        test_name TEXT NOT NULL,
        variant TEXT NOT NULL,
        session_hash TEXT,
        metric_name TEXT,
        metric_value REAL,
        conversion BOOLEAN
    );

    CREATE TABLE IF NOT EXISTS analytics_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        event_type TEXT NOT NULL,
        query_hash TEXT,
        metrics TEXT
    );
    """ + f"CREATE INDEX IF NOT EXISTS idx_events_time ON analytics_events({_SQLITE_TIMESTAMP_US});"

    _SCHEMA_POSTGRES = """
    CREATE TABLE IF NOT EXISTS search_analytics (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        query_hash TEXT NOT NULL,
        query_length INTEGER,
        query_complexity TEXT,
        search_type TEXT,
        results_count INTEGER,
        max_score DOUBLE PRECISION,
        avg_score DOUBLE PRECISION,
        response_time_ms INTEGER,
        cache_hit BOOLEAN,
        reranking_used BOOLEAN,
        expansion_used BOOLEAN,
        filters_used TEXT,
        error_occurred BOOLEAN DEFAULT FALSE,
        error_type TEXT
    );

    CREATE TABLE IF NOT EXISTS document_performance (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        document_hash TEXT NOT NULL,
        document_type TEXT,
        chunk_size INTEGER,
        retrieval_count INTEGER DEFAULT 0,
        avg_relevance_score DOUBLE PRECISION,
        relevance_score_sum DOUBLE PRECISION NOT NULL DEFAULT 0,
        relevance_score_count BIGINT NOT NULL DEFAULT 0,
        citation_count INTEGER DEFAULT 0,
        feedback_positive INTEGER DEFAULT 0,
        feedback_negative INTEGER DEFAULT 0,
        last_accessed TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS feedback_analytics (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        session_hash TEXT NOT NULL,
        query_hash TEXT NOT NULL,
        feedback_type TEXT,
        rating INTEGER,
        response_quality TEXT,
        retrieval_accuracy TEXT,
        response_time_acceptable BOOLEAN,
        categories TEXT,
        improvement_areas TEXT
    );

    CREATE TABLE IF NOT EXISTS citation_analytics (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        citation_style TEXT,
        document_count INTEGER,
        chunk_count INTEGER,
        verification_requested BOOLEAN,
        format_errors INTEGER DEFAULT 0,
        generation_time_ms INTEGER
    );

    CREATE TABLE IF NOT EXISTS error_tracking (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        error_type TEXT NOT NULL,
        error_category TEXT,
        error_hash TEXT,
        component TEXT,
        severity TEXT,
        frequency INTEGER DEFAULT 1,
        resolved BOOLEAN DEFAULT FALSE,
        resolution_time TIMESTAMP,
        stack_trace_hash TEXT
    );

    CREATE TABLE IF NOT EXISTS system_performance (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        metric_type TEXT NOT NULL,
        metric_value DOUBLE PRECISION,
        component TEXT,
        operation TEXT,
        duration_ms INTEGER,
        memory_mb DOUBLE PRECISION,
        cpu_percent DOUBLE PRECISION
    );

    CREATE TABLE IF NOT EXISTS feature_usage (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        feature_name TEXT NOT NULL,
        usage_count INTEGER DEFAULT 1,
        success_count INTEGER DEFAULT 0,
        failure_count INTEGER DEFAULT 0,
        avg_execution_time_ms INTEGER,
        last_used TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS query_patterns (
        id BIGSERIAL PRIMARY KEY,
        pattern_hash TEXT UNIQUE NOT NULL,
        pattern_type TEXT,
        frequency INTEGER DEFAULT 1,
        avg_results_quality DOUBLE PRECISION,
        avg_response_time_ms INTEGER,
        first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS ab_testing (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        test_name TEXT NOT NULL,
        variant TEXT NOT NULL,
        session_hash TEXT,
        metric_name TEXT,
        metric_value DOUBLE PRECISION,
        conversion BOOLEAN
    );

    CREATE TABLE IF NOT EXISTS analytics_events (
        id BIGSERIAL PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        event_type TEXT NOT NULL,
        query_hash TEXT,
        metrics TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_events_time ON analytics_events(timestamp);

    -- This application-owned decoder works on PostgreSQL 14 and later. Leave
    -- an existing function intact when a runtime role reopens a provisioned DB.
    DO $install$
    BEGIN
        IF to_regprocedure('tldw_rag_search_metrics(text)') IS NULL THEN
            CREATE FUNCTION tldw_rag_search_metrics(value TEXT) RETURNS JSONB
            LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE AS $decode$
            BEGIN
                RETURN value::jsonb;
            EXCEPTION WHEN data_exception OR program_limit_exceeded THEN
                RETURN NULL;
            END;
            $decode$;
        END IF;
    END;
    $install$;
    """

    _INDEX_STATEMENTS: tuple[str, ...] = (
        "CREATE INDEX IF NOT EXISTS idx_search_timestamp ON search_analytics(timestamp DESC)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_document_performance_unique_hash ON document_performance(document_hash)",
        "CREATE INDEX IF NOT EXISTS idx_feedback_session ON feedback_analytics(session_hash)",
        "CREATE INDEX IF NOT EXISTS idx_error_type ON error_tracking(error_type, timestamp DESC)",
        "CREATE INDEX IF NOT EXISTS idx_feature_name ON feature_usage(feature_name, timestamp DESC)",
        "CREATE INDEX IF NOT EXISTS idx_query_pattern ON query_patterns(pattern_hash)",
        "CREATE INDEX IF NOT EXISTS idx_ab_test ON ab_testing(test_name, variant)",
        "CREATE INDEX IF NOT EXISTS idx_events_type ON analytics_events(event_type)",
        "CREATE INDEX IF NOT EXISTS idx_events_query ON analytics_events(query_hash)"
    )

    def __init__(
        self,
        db_path: str = DEFAULT_ANALYTICS_DB_PATH,
        *,
        backend: DatabaseBackend | None = None,
        config: ConfigParser | None = None,
    ) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._local = threading.local()
        self._config_parser = config or self._load_config()
        self._backend = self._resolve_backend(
            db_path=db_path,
            backend=backend,
            config=self._config_parser,
        )
        self._uses_shared_content_backend = backend is None and self._is_shared_content_backend(self._backend)

        if self._backend.backend_type == BackendType.SQLITE:
            path_obj = Path(db_path).expanduser().resolve()
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path_obj)

        logger.info("Initializing AnalyticsDatabase (backend={})", self._backend.backend_type.value)
        self._ensure_bootstrap_for_backend(self._backend)

    def _load_config(self) -> ConfigParser | None:
        try:
            cfg = load_comprehensive_config()
            return cfg if isinstance(cfg, ConfigParser) else None
        except Exception:  # noqa: BLE001 - best-effort config loading
            return None

    @property
    def backend(self) -> DatabaseBackend:
        pinned_backend = getattr(self._local, "backend_pin", None)
        if pinned_backend is not None:
            return pinned_backend
        return self._backend

    def _refresh_shared_backend_after_error(self) -> None:
        if not self._uses_shared_content_backend:
            return
        with self._lock:
            if not self._uses_shared_content_backend:
                return
            refreshed_backend = self._resolve_backend(
                db_path=self.db_path,
                backend=None,
                config=self._config_parser,
            )
            self._ensure_bootstrap_for_backend(refreshed_backend)
            self._backend = refreshed_backend
            self._uses_shared_content_backend = self._is_shared_content_backend(refreshed_backend)

    @property
    def backend_type(self) -> BackendType:
        return self.backend.backend_type

    def _is_shared_content_backend(self, backend: DatabaseBackend) -> bool:
        return getattr(backend, "backend_type", None) in {
            BackendType.POSTGRESQL,
            BackendType.MYSQL,
        }

    def _describe_backend(self, backend: DatabaseBackend) -> str:
        """Return the private bootstrap key. It may contain credentials and must never be logged."""
        if backend.backend_type == BackendType.SQLITE:
            return str(Path(self.db_path).expanduser())
        cfg = getattr(backend, "config", None)
        connection_string = getattr(cfg, "connection_string", None)
        if connection_string:
            return connection_string
        if cfg is None:
            return str(backend.backend_type)
        host = cfg.pg_host or "localhost"
        database = cfg.pg_database or "tldw_content"
        return f"{host}:{cfg.pg_port}/{database}"

    def _resolve_backend(
        self,
        *,
        db_path: str,
        backend: DatabaseBackend | None,
        config: ConfigParser | None,
    ) -> DatabaseBackend:
        if backend is not None:
            return backend

        parser = config or self._load_config()
        if parser is not None:
            candidate: DatabaseBackend | None = get_content_backend(parser)
            if candidate and self._is_shared_content_backend(candidate):
                return candidate

        sqlite_config = DatabaseConfig(
            backend_type=BackendType.SQLITE,
            sqlite_path=str(Path(db_path).expanduser()),
        )
        return DatabaseBackendFactory.create_backend(sqlite_config)

    def _ensure_bootstrap_for_backend(self, backend: DatabaseBackend) -> None:
        target = self._describe_backend(backend)
        with self._lock:
            if target in type(self)._bootstrapped_backend_targets:
                with backend.transaction() as conn:
                    if all(
                        backend.table_exists(table, connection=conn)
                        for table in self._REQUIRED_BOOTSTRAP_TABLES
                    ):
                        return
            self._bootstrap_backend_schema(backend, target)
            type(self)._bootstrapped_backend_targets.add(target)

    def _initialize_database(self) -> None:
        backend = self.backend
        self._ensure_bootstrap_for_backend(backend)

    def _bootstrap_backend_schema(
        self,
        backend: DatabaseBackend,
        target_identifier: str | None = None,
    ) -> None:
        """Retain the target for bootstrap hooks but only log the backend type."""
        schema = self._SCHEMA_SQLITE if backend.backend_type == BackendType.SQLITE else self._SCHEMA_POSTGRES
        try:
            with backend.transaction() as conn:
                if backend.backend_type == BackendType.POSTGRESQL:
                    # Catalog creation and legacy-column detection must serialize across processes.
                    self._execute_on_backend(
                        backend, conn, "SELECT pg_advisory_xact_lock(hashtext('rag_analytics_bootstrap'))"
                    )
                had_documents = backend.table_exists("document_performance", connection=conn)
                backend.create_tables(schema, connection=conn)
                if had_documents:
                    self._migrate_document_scores(backend, conn)
                for statement in self._INDEX_STATEMENTS:
                    self._execute_on_backend(backend, conn, statement)
            logger.info("Analytics database initialized (backend={})", backend.backend_type.value)
        except Exception as exc:
            logger.bind(exception_type=type(exc).__name__).error(
                "Failed to initialize analytics database (backend={})", backend.backend_type.value
            )
            raise

    def _migrate_document_scores(self, backend: DatabaseBackend, conn) -> None:
        """Keep one sample per known historical mean and combine duplicate hash rows."""
        columns = backend.get_table_info("document_performance", connection=conn)
        if any(column["name"] == "relevance_score_count" for column in columns):
            return

        # PostgreSQL takes an exclusive table lock at the first ALTER; SQLite's
        # BEGIN IMMEDIATE already holds the write lock through unique-index creation.
        backend.create_tables(
            """
            ALTER TABLE document_performance ADD COLUMN relevance_score_sum DOUBLE PRECISION NOT NULL DEFAULT 0;
            ALTER TABLE document_performance ADD COLUMN relevance_score_count BIGINT NOT NULL DEFAULT 0;
            UPDATE document_performance
               SET relevance_score_sum = avg_relevance_score, relevance_score_count = 1
             WHERE avg_relevance_score IS NOT NULL;
            UPDATE document_performance
               SET retrieval_count = totals.retrievals, citation_count = totals.citations,
                   feedback_positive = totals.positive, feedback_negative = totals.negative,
                   relevance_score_sum = totals.score_sum, relevance_score_count = totals.samples,
                   avg_relevance_score = totals.mean, last_accessed = totals.latest
              FROM (
                  SELECT MIN(id) AS keep_id, SUM(retrieval_count) AS retrievals,
                         SUM(citation_count) AS citations, SUM(feedback_positive) AS positive,
                         SUM(feedback_negative) AS negative, SUM(relevance_score_sum) AS score_sum,
                         SUM(relevance_score_count) AS samples, AVG(avg_relevance_score) AS mean,
                         MAX(last_accessed) AS latest
                    FROM document_performance GROUP BY document_hash HAVING COUNT(*) > 1
              ) AS totals
             WHERE document_performance.id = totals.keep_id;
            DELETE FROM document_performance
             WHERE id NOT IN (SELECT MIN(id) FROM document_performance GROUP BY document_hash);
            DROP INDEX IF EXISTS idx_document_hash;
            """,
            connection=conn,
        )

    def _prepare_backend_statement(
        self,
        query: str,
        params: tuple | list | dict | None = None,
        backend_type: BackendType | None = None,
    ) -> tuple[str, tuple | dict | None]:
        resolved_backend_type = backend_type or self.backend_type
        return prepare_backend_statement(
            resolved_backend_type,
            query,
            params,
            ensure_returning=resolved_backend_type == BackendType.POSTGRESQL,
        )

    def _execute(
        self,
        conn,
        query: str,
        params: tuple | list | dict | None = None,
    ):
        return self._execute_on_backend(self.backend, conn, query, params)

    def _execute_on_backend(
        self,
        backend: DatabaseBackend,
        conn,
        query: str,
        params: tuple | list | dict | None = None,
    ):
        prepared_query, prepared_params = self._prepare_backend_statement(
            query,
            params,
            backend_type=backend.backend_type,
        )

        if backend.backend_type == BackendType.SQLITE:
            cursor = conn.cursor()
            cursor.execute(prepared_query, prepared_params or ())
            return cursor

        try:
            result = backend.execute(
                prepared_query,
                prepared_params,
                connection=conn,
            )
            return BackendCursorAdapter(result)
        except BackendDatabaseError as exc:
            logger.bind(exception_type=type(exc).__name__).error("Analytics backend execute failed")
            self._refresh_shared_backend_after_error()
            raise

    def _fetchone(
        self,
        conn,
        query: str,
        params: tuple | list | dict | None = None,
    ) -> dict[str, Any] | None:
        cursor = self._execute(conn, query, params)
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    def _fetchall(
        self,
        conn,
        query: str,
        params: tuple | list | dict | None = None,
    ) -> list[dict[str, Any]]:
        cursor = self._execute(conn, query, params)
        rows = cursor.fetchall() or []
        return [dict(r) for r in rows]

    @contextmanager
    def transaction(self):
        backend = self.backend
        previous_backend = getattr(self._local, "backend_pin", None)
        self._local.backend_pin = backend
        try:
            with backend.transaction() as conn:
                yield conn
        finally:
            if previous_backend is None:
                try:
                    del self._local.backend_pin
                except AttributeError:
                    pass
            else:
                self._local.backend_pin = previous_backend

    def record_search(self, search_data: dict[str, Any]) -> None:
        try:
            with self.transaction() as conn:
                query_hash = hashlib.sha256(search_data.get('query', '').encode()).hexdigest()[:16]
                raw_query = (
                    """
                    INSERT INTO search_analytics (
                        query_hash, query_length, query_complexity, search_type,
                        results_count, max_score, avg_score, response_time_ms,
                        cache_hit, reranking_used, expansion_used, filters_used,
                        error_occurred, error_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                )
                raw_params = (
                    query_hash,
                    search_data.get('query_length'),
                    search_data.get('query_complexity'),
                    search_data.get('search_type'),
                    search_data.get('results_count'),
                    search_data.get('max_score'),
                    search_data.get('avg_score'),
                    search_data.get('response_time_ms'),
                    search_data.get('cache_hit', False),
                    search_data.get('reranking_used', False),
                    search_data.get('expansion_used', False),
                    json.dumps(search_data.get('filters_used', [])),
                    search_data.get('error_occurred', False),
                    search_data.get('error_type'),
                )
                prepared_query, prepared_params = self._prepare_backend_statement(raw_query, raw_params)
                self._execute(conn, prepared_query, prepared_params)
                logger.debug("Recorded search analytics for query hash: {}", query_hash)
        except Exception as exc:  # noqa: BLE001 - analytics should not break request flow
            logger.error("Failed to record search analytics: {}", exc)

    def record_document_performance(self, doc_data: dict[str, Any]) -> None:
        """Record one document observation for existing callers."""
        try:
            self.record_document_performance_batch([doc_data.get("document_id", "")], doc_data)
        except Exception:  # noqa: BLE001 - single-document analytics are best effort
            logger.error("Failed to record document performance")

    def record_document_performance_batch(self, document_ids: list[str], doc_data: dict[str, Any]) -> None:
        """Apply one submission to its distinct documents atomically, in bounded statements."""
        # Use the same lock acquisition order across chunk boundaries on PostgreSQL.
        hashes = sorted({hashlib.sha256(str(doc).encode()).hexdigest()[:16] for doc in document_ids})
        if not hashes:
            return
        score = doc_data.get("relevance_score")
        metrics = (
            doc_data.get("document_type"), doc_data.get("chunk_size"),
            int(bool(doc_data.get("retrieved"))), int(bool(doc_data.get("cited"))),
            int(doc_data.get("feedback") == "positive"), int(doc_data.get("feedback") == "negative"),
            score, score if score is not None else 0.0, int(score is not None),
        )
        with self.transaction() as conn:
            for offset in range(0, len(hashes), self._DOCUMENT_BATCH_SIZE):
                chunk = hashes[offset:offset + self._DOCUMENT_BATCH_SIZE]
                statement = self._DOCUMENT_UPSERT.format(hash_rows=", ".join(["(?)"] * len(chunk)))
                self._execute(conn, statement, (*chunk, *metrics))

    def record_feedback(self, feedback_data: dict[str, Any]) -> None:
        try:
            with self.transaction() as conn:
                session_hash = hashlib.sha256(str(feedback_data.get('session_id', '')).encode()).hexdigest()[:16]
                query_hash = hashlib.sha256(feedback_data.get('query', '').encode()).hexdigest()[:16]
                self._execute(
                    conn,
                    """
                    INSERT INTO feedback_analytics (
                        session_hash, query_hash, feedback_type, rating,
                        response_quality, retrieval_accuracy,
                        response_time_acceptable, categories, improvement_areas
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_hash,
                        query_hash,
                        feedback_data.get('feedback_type'),
                        feedback_data.get('rating'),
                        feedback_data.get('response_quality'),
                        feedback_data.get('retrieval_accuracy'),
                        feedback_data.get('response_time_acceptable'),
                        json.dumps(feedback_data.get('categories', [])),
                        json.dumps(feedback_data.get('improvement_areas', [])),
                    ),
                )
                logger.debug("Recorded feedback for session: {}", session_hash)
        except Exception as exc:  # noqa: BLE001 - analytics should not break request flow
            logger.error("Failed to record feedback: {}", exc)

    def record_event(self, event_data: dict[str, Any]) -> None:
        try:
            with self.transaction() as conn:
                event_type = event_data.get("event_type")
                query_hash = event_data.get("query_hash")
                metrics = event_data.get("metrics", {})
                if not isinstance(metrics, str):
                    metrics = json.dumps(metrics)

                timestamp = event_data.get("timestamp")
                if isinstance(timestamp, str):
                    try:
                        parsed = datetime.fromisoformat(timestamp)
                    except ValueError:
                        parsed = None
                else:
                    parsed = timestamp
                if isinstance(parsed, datetime) and parsed.utcoffset() is not None:
                    # PostgreSQL's timestamp column otherwise discards the offset.
                    timestamp = parsed.astimezone(timezone.utc).replace(tzinfo=None).isoformat()
                raw_params: tuple[Any, ...]
                if timestamp:
                    raw_query = """
                        INSERT INTO analytics_events (timestamp, event_type, query_hash, metrics)
                        VALUES (?, ?, ?, ?)
                    """
                    raw_params = (timestamp, event_type, query_hash, metrics)
                else:
                    raw_query = """
                        INSERT INTO analytics_events (event_type, query_hash, metrics)
                        VALUES (?, ?, ?)
                    """
                    raw_params = (event_type, query_hash, metrics)

                prepared_query, prepared_params = self._prepare_backend_statement(raw_query, raw_params)
                self._execute(conn, prepared_query, prepared_params)
                logger.debug("Recorded analytics event type: {}", event_type)
        except Exception as exc:  # noqa: BLE001 - analytics should not break request flow
            logger.error("Failed to record analytics event: {}", exc)

    def record_error(self, error_data: dict[str, Any]) -> None:
        try:
            with self.transaction() as conn:
                error_hash = hashlib.sha256(
                    f"{error_data.get('error_type', '')}:{error_data.get('component', '')}".encode()
                ).hexdigest()[:16]
                stack_hash = None
                if error_data.get('stack_trace'):
                    stack_hash = hashlib.sha256(error_data['stack_trace'].encode()).hexdigest()[:16]

                existing = self._fetchone(
                    conn,
                    """
                    SELECT id, frequency FROM error_tracking
                     WHERE error_hash = ? AND resolved = FALSE
                    """,
                    (error_hash,),
                )

                if existing:
                    self._execute(
                        conn,
                        """
                        UPDATE error_tracking
                           SET frequency = frequency + 1,
                               timestamp = CURRENT_TIMESTAMP
                         WHERE id = ?
                        """,
                        (existing['id'],),
                    )
                else:
                    self._execute(
                        conn,
                        """
                        INSERT INTO error_tracking (
                            error_type, error_category, error_hash, component,
                            severity, frequency, stack_trace_hash
                        ) VALUES (?, ?, ?, ?, ?, 1, ?)
                        """,
                        (
                            error_data.get('error_type'),
                            error_data.get('error_category'),
                            error_hash,
                            error_data.get('component'),
                            error_data.get('severity', 'medium'),
                            stack_hash,
                        ),
                    )
                logger.debug("Recorded error: {}", error_hash)
        except Exception as exc:  # noqa: BLE001 - analytics should not break request flow
            logger.error("Failed to record error: {}", exc)

    def record_feature_usage(self, feature_data: dict[str, Any]) -> None:
        try:
            with self.transaction() as conn:
                feature_name = feature_data.get('feature_name')
                today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
                tomorrow_start = today_start + timedelta(days=1)

                existing = self._fetchone(
                    conn,
                    """
                    SELECT id FROM feature_usage
                     WHERE feature_name = ?
                       AND timestamp >= ?
                       AND timestamp < ?
                    """,
                    (
                        feature_name,
                        today_start.isoformat(),
                        tomorrow_start.isoformat(),
                    ),
                )

                if existing:
                    self._execute(
                        conn,
                        """
                        UPDATE feature_usage
                           SET usage_count = usage_count + 1,
                               success_count = success_count + ?,
                               failure_count = failure_count + ?,
                               avg_execution_time_ms =
                                   (avg_execution_time_ms * usage_count + ?) /
                                   (usage_count + 1),
                               last_used = CURRENT_TIMESTAMP
                         WHERE id = ?
                        """,
                        (
                            1 if feature_data.get('success') else 0,
                            1 if not feature_data.get('success') else 0,
                            feature_data.get('execution_time_ms', 0),
                            existing['id'],
                        ),
                    )
                else:
                    self._execute(
                        conn,
                        """
                        INSERT INTO feature_usage (
                            feature_name, usage_count, success_count,
                            failure_count, avg_execution_time_ms, last_used
                        ) VALUES (?, 1, ?, ?, ?, CURRENT_TIMESTAMP)
                        """,
                        (
                            feature_name,
                            1 if feature_data.get('success') else 0,
                            1 if not feature_data.get('success') else 0,
                            feature_data.get('execution_time_ms', 0),
                        ),
                    )
                logger.debug("Recorded feature usage: {}", feature_name)
        except Exception as exc:  # noqa: BLE001 - analytics should not break request flow
            logger.error("Failed to record feature usage: {}", exc)

    def _timestamp_window(self, threshold: datetime) -> tuple[str, int | datetime]:
        """Return the indexed UTC timestamp expression and a matching bound."""
        if self.backend_type != BackendType.SQLITE:
            return "timestamp", threshold
        elapsed = threshold - datetime(1970, 1, 1)
        return self._SQLITE_TIMESTAMP_US, elapsed // timedelta(microseconds=1)

    def _search_stats(self, conn, threshold: datetime) -> dict[str, Any]:
        """Count the two existing search producers, reading only SEARCH journal records."""
        event_time, event_cutoff = self._timestamp_window(threshold)
        if self.backend_type == BackendType.SQLITE:
            payload = "CASE WHEN json_valid(metrics) THEN metrics END"
            latency = ("CASE WHEN json_type(payload, '$.latency_ms') IN ('integer', 'real') "
                       "THEN json_extract(payload, '$.latency_ms') END")
            results = ("CASE WHEN json_type(payload, '$.results_count') IN ('integer', 'real') "
                       "THEN json_extract(payload, '$.results_count') END")
            hit = "json_type(payload, '$.cache_hit') = 'true'"
        else:
            payload = "tldw_rag_search_metrics(metrics)"
            latency = ("CASE WHEN jsonb_typeof(payload->'latency_ms') = 'number' "
                       "THEN (payload->>'latency_ms')::numeric END")
            results = ("CASE WHEN jsonb_typeof(payload->'results_count') = 'number' "
                       "THEN (payload->>'results_count')::numeric END")
            hit = "(payload->'cache_hit') = 'true'::jsonb"

        def average(column: str) -> str:
            if self.backend_type != BackendType.SQLITE:
                return f"AVG({column})"
            # SQLite accumulates doubles. Scaling by an exact power of two lets
            # even its maximum row count (2**63 - 1) sum finite samples safely.
            # Preserve the unscaled mean for ordinary and subnormal values.
            scale = float(2**63)
            return (f"CASE WHEN AVG({column}) <= 1.7976931348623157e308 THEN AVG({column}) "
                    f"ELSE MIN(MAX({column}), AVG({column} / {scale}) * {scale}) END")

        query = f"""
            WITH events AS (
                SELECT {payload} AS payload FROM analytics_events
                 WHERE event_type = 'search' AND {event_time} > ?
            ), samples AS (
                SELECT {latency} AS latency, {results} AS result_count, {hit} AS hit FROM events
            ), searches AS (
                SELECT response_time_ms, results_count, cache_hit, error_occurred
                  FROM search_analytics WHERE timestamp >= ? AND {event_time} > ?
                UNION ALL
                SELECT CASE WHEN latency BETWEEN 0 AND 1.7976931348623157e308 THEN latency END,
                       CASE WHEN result_count BETWEEN 0 AND 1.7976931348623157e308 THEN result_count END,
                       hit, FALSE FROM samples
            )
            SELECT COUNT(*) AS total_searches, {average("response_time_ms")} AS avg_response_time,
                   {average("results_count")} AS avg_results,
                   COALESCE(AVG(CASE WHEN cache_hit THEN 100.0 ELSE 0 END), 0) AS cache_hit_rate,
                   COALESCE(AVG(CASE WHEN error_occurred THEN 100.0 ELSE 0 END), 0) AS error_rate
              FROM searches
            """  # nosec B608 - fixed backend expressions; values are bound.
        # The cheap lower bound lets legacy rows use their ordinary timestamp index;
        # the exact check also understands historic SQLite ISO strings and UTC offsets.
        first_day = (threshold - timedelta(days=1)).date().isoformat()
        return self._fetchone(conn, query, (event_cutoff, first_day, event_cutoff)) or {}

    def get_analytics_summary(self, days: int = 7) -> dict[str, Any]:
        try:
            with self._lock:
                threshold = datetime.utcnow() - timedelta(days=days)
                threshold_iso = threshold.isoformat()
                with self.transaction() as conn:
                    search_stats = self._search_stats(conn, threshold)

                    doc_stats = self._fetchone(
                        conn,
                        """
                        SELECT
                            COUNT(*) AS total_documents,
                            SUM(retrieval_count) AS total_retrievals,
                            SUM(citation_count) AS total_citations,
                            AVG(avg_relevance_score) AS avg_relevance,
                            SUM(feedback_positive) AS positive_feedback,
                            SUM(feedback_negative) AS negative_feedback
                          FROM document_performance
                         WHERE timestamp > ?
                        """,
                        (threshold_iso,),
                    ) or {
                        'total_documents': 0,
                        'total_retrievals': 0,
                        'total_citations': 0,
                        'avg_relevance': 0,
                        'positive_feedback': 0,
                        'negative_feedback': 0,
                    }

                    top_features = self._fetchall(
                        conn,
                        """
                        SELECT
                            feature_name,
                            SUM(usage_count) AS total_usage,
                            CASE WHEN SUM(usage_count) = 0 THEN 0
                                 ELSE SUM(success_count) * 100.0 / SUM(usage_count)
                            END AS success_rate
                          FROM feature_usage
                         WHERE timestamp > ?
                         GROUP BY feature_name
                         ORDER BY total_usage DESC
                         LIMIT 5
                        """,
                        (threshold_iso,),
                    )

                    top_errors = self._fetchall(
                        conn,
                        """
                        SELECT
                            error_type,
                            COUNT(*) AS occurrences,
                            MAX(timestamp) AS last_seen
                          FROM error_tracking
                         WHERE timestamp > ?
                         GROUP BY error_type
                         ORDER BY occurrences DESC
                         LIMIT 5
                        """,
                        (threshold_iso,),
                    )

                return {
                    'period_days': days,
                    'search_analytics': search_stats,
                    'document_performance': doc_stats,
                    'top_features': top_features,
                    'top_errors': top_errors,
                    'generated_at': datetime.utcnow().isoformat(),
                }
        except Exception as exc:  # noqa: BLE001 - analytics summary best-effort
            logger.error("Failed to get analytics summary: {}", exc)
            return {}

    def cleanup_old_data(self, days_to_keep: int = 90) -> int:
        try:
            threshold = datetime.utcnow() - timedelta(days=days_to_keep)
            timestamp, cutoff = self._timestamp_window(threshold)
            # A raw date bound can use existing indexes on the older analytics tables.
            last_day = (threshold + timedelta(days=2)).date().isoformat()
            total_deleted = 0

            with self.transaction() as conn:
                for table in (
                    'search_analytics',
                    'document_performance',
                    'feedback_analytics',
                    'citation_analytics',
                    'error_tracking',
                    'system_performance',
                    'feature_usage',
                    'ab_testing',
                    'analytics_events',
                ):
                    cursor = self._execute(
                        conn,
                        f"DELETE FROM {table} WHERE timestamp < ? AND {timestamp} < ?",  # nosec B608 - fixed identifiers
                        (last_day, cutoff),
                    )
                    total_deleted += cursor.rowcount or 0

            if total_deleted and self.backend_type == BackendType.SQLITE:
                try:
                    self.backend.vacuum()
                except Exception as exc:  # noqa: BLE001 - vacuum best-effort
                    logger.warning("SQLite vacuum failed after cleanup: {}", exc)

            logger.info("Cleanup complete. Deleted {} total records", total_deleted)
        except Exception as exc:  # noqa: BLE001 - cleanup best-effort
            logger.error("Failed to cleanup old data: {}", exc)
            return 0
        else:
            return total_deleted

    def close(self) -> None:
        logger.debug("AnalyticsDatabase.close called for backend {}", self.backend_type.value)


_analytics_db: AnalyticsDatabase | None = None
_analytics_lock = threading.Lock()


def get_analytics_db(
    db_path: str = DEFAULT_ANALYTICS_DB_PATH,
    *,
    backend: DatabaseBackend | None = None,
    config: ConfigParser | None = None,
) -> AnalyticsDatabase:
    global _analytics_db

    with _analytics_lock:
        if _analytics_db is None:
            _analytics_db = AnalyticsDatabase(db_path, backend=backend, config=config)
        return _analytics_db
