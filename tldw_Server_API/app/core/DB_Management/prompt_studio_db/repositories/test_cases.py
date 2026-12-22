"""Prompt Studio test cases: inputs and expected outputs a prompt is evaluated against."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager, nullcontext, suppress
from typing import Any, Optional, Union

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import FTSQueryTranslator
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories._common import (
    DB_ERRORS,
    is_unique_violation,
    json_or_none,
)
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError, DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.retry_policy import run_with_contention_retry

_EXPORT_PAGE_SIZE = 500
_ORDER = " ORDER BY is_golden DESC, created_at DESC, id DESC"
_JSON_FIELDS = frozenset({"inputs", "expected_outputs", "actual_outputs"})
_BOOL_FIELDS = frozenset({"is_golden", "is_generated"})
# Other keys in `updates` are ignored, as before; column names are interpolated.
_UPDATABLE_FIELDS = _JSON_FIELDS | _BOOL_FIELDS | {"name", "description", "tags", "signature_id"}

_INSERT_SQL = """
    INSERT INTO prompt_studio_test_cases (
        uuid, project_id, signature_id, name, description,
        inputs, expected_outputs, actual_outputs, tags, tag_list_json,
        is_golden, is_generated, client_id
    ) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
    WHERE ? = '' OR NOT EXISTS (
        SELECT 1 FROM prompt_studio_test_cases WHERE project_id = ? AND name = ? AND deleted = FALSE
    )
    RETURNING *
"""


def ensure_review_columns(conn: Any, *, postgres: bool) -> None:
    """Provision the capture columns and indexes on fresh and existing case tables."""
    columns = ("grading_mode", "family_uuid", "capture_uuid", "capture_creator", "capture_digest", "review_evidence")
    if postgres:
        rows = conn.execute("SELECT attname FROM pg_attribute WHERE attrelid = 'prompt_studio_test_cases'::regclass "
                            "AND NOT attisdropped").fetchall()
        present = {row[0] for row in rows}
    else:
        present = {row[1] for row in conn.execute("PRAGMA table_info(prompt_studio_test_cases)").fetchall()}
    for name in columns:
        if name not in present:
            modifier = "IF NOT EXISTS " if postgres else ""
            conn.execute(f"ALTER TABLE prompt_studio_test_cases ADD COLUMN {modifier}{name} TEXT")  # nosec B608 - fixed schema names
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_ps_case_capture "
                 "ON prompt_studio_test_cases(project_id, capture_creator, capture_uuid) WHERE capture_uuid IS NOT NULL")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ps_case_family "
                 "ON prompt_studio_test_cases(project_id, family_uuid) WHERE family_uuid IS NOT NULL")


def _tag_columns(tags: str | Iterable[str] | None) -> tuple[str | None, str | None]:
    """Keep searchable legacy text and record boundaries only when a list needs them."""
    if isinstance(tags, str) or tags is None:
        return tags, None
    try:
        values = [str(tag).strip() for tag in tags if str(tag).strip()]
    except TypeError:
        return None, None
    boundaries = json.dumps(values, ensure_ascii=False) if any("," in tag for tag in values) else None
    return ",".join(values) or None, boundaries


def _parse_tags(value: Any, boundaries: Any = None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(tag).strip() for tag in value if str(tag).strip()]
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return []
    if isinstance(value, str):
        if isinstance(boundaries, str):
            with suppress(ValueError, RecursionError):
                tags = json.loads(boundaries)
                if isinstance(tags, list) and all(isinstance(tag, str) for tag in tags) and ",".join(tags) == value:
                    return tags  # An older writer may have replaced only the searchable text.
        return [segment.strip() for segment in value.split(",") if segment.strip()]
    return []


def _format_record(record: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Tags as a list, flags as bools and JSON decoded, whichever backend produced the row."""
    if record is None:
        return None
    normalised = dict(record)
    for private in ("capture_creator", "capture_digest", "capture_uuid", "review_evidence"):
        normalised.pop(private, None)
    if normalised.get("grading_mode") is None:
        normalised.pop("grading_mode", None)
        normalised.pop("family_uuid", None)
    normalised["tags"] = _parse_tags(normalised.get("tags"), normalised.pop("tag_list_json", None))
    for field in ("is_golden", "is_generated", "deleted"):
        if normalised.get(field) is not None:
            normalised[field] = bool(normalised[field])
    for field in _JSON_FIELDS:
        value = normalised.get(field)
        if isinstance(value, str):
            with suppress(json.JSONDecodeError, TypeError):
                normalised[field] = json.loads(value)
    return normalised


class TestCasesRepository:
    __test__ = False  # not a pytest class

    def __init__(self, session: Any):
        self.session = session

    # --- helpers -------------------------------------------------------------

    def _format(self, cursor: Any, row: Any) -> Optional[dict[str, Any]]:
        return _format_record(self.session._row_to_dict(cursor, row)) if row else None

    def _rows(self, query: str, params: Any) -> list[dict[str, Any]]:
        db = self.session

        def _read() -> list[dict[str, Any]]:
            cursor = db._execute(query, params)
            return [self._format(cursor, row) for row in cursor.fetchall() if row]

        return run_with_contention_retry(_read)

    @contextmanager
    def _create_transaction(self, project_id: int) -> Iterator[Any]:
        """Serialize named creates per project inside the caller's write transaction."""
        db = self.session
        # A waiting writer may hold the process lock while the caller owns the database row.
        lock = db._write_lock if db._active_write_connection is None else nullcontext()
        with lock, db.transaction() as conn:
            if db.backend_type == BackendType.POSTGRESQL:
                db._cursor_exec(
                    conn, "SELECT id FROM prompt_studio_projects WHERE id = ? FOR NO KEY UPDATE", (project_id,),
                )
            yield conn

    def _insert(self, conn: Any, project_id: int, case: dict[str, Any], client_id: Optional[str]) -> dict[str, Any]:
        db = self.session
        name = str(case.get("name") or "").strip()
        params = (
            str(uuid.uuid4()),
            project_id,
            case.get("signature_id"),
            name,
            case.get("description"),
            json.dumps(case.get("inputs") or {}),
            json_or_none(case.get("expected_outputs")),
            json_or_none(case.get("actual_outputs")),
            *_tag_columns(case.get("tags")),
            bool(case.get("is_golden", False)),
            bool(case.get("is_generated", False)),
            client_id or case.get("client_id") or db.client_id,
            name,
            project_id,
            name,
        )
        try:
            cursor = db._cursor_exec(conn, _INSERT_SQL, params)
        except (*DB_ERRORS, ConflictError) as exc:
            if is_unique_violation(exc):
                raise ConflictError("Test case conflicts with an existing record") from exc
            raise
        row = cursor.fetchone()
        if row is None:
            raise ConflictError(f"Test case with name '{name}' already exists")
        return self._format(cursor, row) or {}

    # --- writes --------------------------------------------------------------

    def create(
        self,
        project_id: int,
        name: str,
        *,
        inputs: dict[str, Any],
        description: Optional[str] = None,
        expected_outputs: Optional[dict[str, Any]] = None,
        actual_outputs: Optional[dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        is_golden: bool = False,
        is_generated: bool = False,
        signature_id: Optional[int] = None,
        client_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not name or not name.strip():
            raise InputError("Test case name cannot be empty")  # noqa: TRY003
        case = {
            "name": name, "description": description, "inputs": inputs, "expected_outputs": expected_outputs,
            "actual_outputs": actual_outputs, "tags": tags, "is_golden": is_golden, "is_generated": is_generated,
            "signature_id": signature_id,
        }

        return self.create_bulk(project_id, [case], client_id=client_id)[0]

    def create_reviewed(self, project_id: int, case: dict[str, Any], capture: dict[str, Any],
                        *, creator: str, limit: int) -> dict[str, Any]:
        """Resolve the source, replay a prior confirmation or create inside one transaction."""
        try:
            canonical = json.dumps([case, capture], sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InputError("Capture must contain finite JSON values") from exc
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        key = capture["capture_uuid"]
        db = self.session

        def save() -> dict[str, Any]:
            with self._create_transaction(project_id) as conn:
                source = db._cursor_exec(conn, "SELECT uuid, family_uuid FROM prompt_studio_prompts "
                                         "WHERE id = ? AND project_id = ? AND deleted = FALSE",
                                         (capture["source_prompt_id"], project_id)).fetchone()
                if source is None:
                    raise InputError("Source prompt not found")
                if not source[1]:
                    raise ConflictError("The source prompt family is unavailable")
                cursor = db._cursor_exec(conn, "SELECT * FROM prompt_studio_test_cases WHERE project_id = ? "
                                         "AND capture_creator = ? AND capture_uuid = ?", (project_id, creator, key))
                row = cursor.fetchone()
                if row is not None:
                    existing = db._row_to_dict(cursor, row)
                    if existing["capture_digest"] != digest or existing["deleted"]:
                        raise ConflictError("Capture key has already been used")
                    return _format_record(existing) or {}
                total = db._cursor_exec(conn, "SELECT COUNT(*) FROM prompt_studio_test_cases WHERE project_id = ? "
                                        "AND deleted = FALSE", (project_id,)).fetchone()[0]
                if total >= limit:
                    raise InputError("Project test case limit reached")
                record = self._insert(conn, project_id, {**case, "name": case.get("name") or f"Review {key}"}, None)
                evidence = {**capture, "source_prompt_uuid": str(source[0]), "family_uuid": str(source[1])}
                updated = db._cursor_exec(conn, "UPDATE prompt_studio_test_cases SET grading_mode = ?, family_uuid = ?, "
                                          "capture_uuid = ?, capture_creator = ?, capture_digest = ?, review_evidence = ? "
                                          "WHERE id = ? RETURNING *", (capture["grading_mode"], source[1], key, creator,
                                                                       digest, json.dumps(evidence), record["id"]))
                return self._format(updated, updated.fetchone()) or {}

        try:
            return run_with_contention_retry(save)
        except DB_ERRORS as exc:
            raise DatabaseError("Failed to save reviewed case") from exc

    def reviewed_detail(self, test_case_id: int) -> dict[str, Any] | None:
        """Only the authorized detail projection includes the original observed output."""
        cursor = self.session._execute("SELECT * FROM prompt_studio_test_cases WHERE id = ? AND deleted = FALSE",
                                       (test_case_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        record = self.session._row_to_dict(cursor, row)
        formatted = _format_record(record) or {}
        if record.get("review_evidence"):
            formatted["review_capture"] = json.loads(record["review_evidence"])
        return formatted

    def create_bulk(
        self,
        project_id: int,
        test_cases: list[dict[str, Any]],
        *,
        signature_id: Optional[int] = None,
        client_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Insert the ordered batch atomically, checking active names within its project."""
        if not test_cases:
            return []

        def _create_all() -> list[dict[str, Any]]:
            with self._create_transaction(project_id) as conn:
                return [
                    self._insert(
                        conn,
                        project_id,
                        {**case, "signature_id": signature_id or case.get("signature_id")},
                        client_id,
                    )
                    for case in test_cases
                ]

        try:
            return run_with_contention_retry(_create_all)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to create test cases in bulk: {exc}") from exc  # noqa: TRY003

    def update(self, test_case_id: int, updates: dict[str, Any]) -> dict[str, Any]:
        applied = {key: value for key, value in updates.items() if key in _UPDATABLE_FIELDS}
        if not applied:
            existing = self.get(test_case_id)
            if existing is None:
                raise InputError(f"Test case {test_case_id} not found or already deleted")  # noqa: TRY003
            return existing

        db = self.session
        params: list[Any] = []
        if "tags" in applied:
            applied["tags"], applied["tag_list_json"] = _tag_columns(applied["tags"])
        for field, value in applied.items():
            if field in _JSON_FIELDS and value is not None:
                value = json.dumps(value)
            elif field in _BOOL_FIELDS and value is not None:
                value = bool(value)  # PostgreSQL rejects an integer for a boolean column
            params.append(value)
        params.append(test_case_id)
        update_sql = (
            "UPDATE prompt_studio_test_cases SET "  # nosec B608 - allowlisted columns
            + ", ".join(f"{field} = ?" for field in applied)
            + ", updated_at = CURRENT_TIMESTAMP WHERE id = ? AND deleted = FALSE RETURNING *"
        )

        def _update() -> dict[str, Any]:
            with db._write_lock, db.transaction() as conn:
                cursor = db._cursor_exec(conn, update_sql, params)
                row = cursor.fetchone()
                if not row:
                    raise InputError(f"Test case {test_case_id} not found or already deleted")  # noqa: TRY003
                return self._format(cursor, row)

        try:
            return run_with_contention_retry(_update)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to update test case {test_case_id}: {exc}") from exc  # noqa: TRY003

    def delete(self, test_case_id: int, *, hard_delete: bool = False) -> bool:
        db = self.session
        if hard_delete:
            sql = "DELETE FROM prompt_studio_test_cases WHERE id = ? RETURNING id"
        else:
            sql = (
                "UPDATE prompt_studio_test_cases SET deleted = TRUE, deleted_at = CURRENT_TIMESTAMP"
                " WHERE id = ? AND deleted = FALSE RETURNING id"
            )

        def _delete() -> bool:
            with db._write_lock, db.transaction() as conn:
                return db._cursor_exec(conn, sql, (test_case_id,)).fetchone() is not None

        try:
            return run_with_contention_retry(_delete)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to delete test case {test_case_id}: {exc}") from exc  # noqa: TRY003

    # --- reads ---------------------------------------------------------------

    def get(self, test_case_id: int, *, include_deleted: bool = False) -> Optional[dict[str, Any]]:
        query = "SELECT * FROM prompt_studio_test_cases WHERE id = ?"
        if not include_deleted:
            query += " AND deleted = FALSE"
        try:
            rows = self._rows(query, (test_case_id,))
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to fetch test case {test_case_id}: {exc}") from exc  # noqa: TRY003
        return rows[0] if rows else None

    def get_by_ids(self, test_case_ids: Iterable[int], *, include_deleted: bool = False) -> list[dict[str, Any]]:
        identifiers = list(dict.fromkeys(test_case_ids))
        if not identifiers:
            return []
        query = f"SELECT * FROM prompt_studio_test_cases WHERE id IN ({','.join('?' * len(identifiers))})"  # nosec B608
        if not include_deleted:
            query += " AND deleted = FALSE"
        try:
            return self._rows(query, identifiers)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to fetch test cases: {exc}") from exc  # noqa: TRY003

    def _selection(
        self,
        project_id: int,
        *,
        signature_id: int | None = None,
        is_golden: bool | None = None,
        tags: list[str] | None = None,
        search: str | None = None,
        include_deleted: bool = False,
        family_uuid: str | None = None,
    ) -> tuple[str, list[Any]]:
        db = self.session
        conditions = ["project_id = ?"]
        params: list[Any] = [project_id]
        if family_uuid is not None:
            conditions.append("family_uuid = ?")
            params.append(family_uuid)
        if not include_deleted:
            conditions.append("deleted = FALSE")
        if signature_id is not None:
            conditions.append("signature_id = ?")
            params.append(signature_id)
        if is_golden is not None:
            conditions.append("is_golden = ?")
            params.append(bool(is_golden))
        requested_tags = list(dict.fromkeys(tag.strip() for tag in tags or () if tag.strip()))
        if requested_tags:
            if db.backend_type == BackendType.POSTGRESQL:
                conditions.append('public.tldw_studio_case_tags(tags, tag_list_json) COLLATE "C" && CAST(? AS text[])')
                params.append(requested_tags)
            else:
                conditions.append(
                    "EXISTS (SELECT 1 FROM json_each(tldw_studio_case_tags(tags, tag_list_json)) AS stored "
                    "WHERE stored.value IN (SELECT value FROM json_each(?)))"
                )
                params.append(json.dumps(requested_tags))
        if search:
            comparator = "ILIKE" if db.backend_type == BackendType.POSTGRESQL else "LIKE"
            conditions.append(f"(name {comparator} ? OR description {comparator} ?)")
            params.extend([f"%{search}%"] * 2)
        return " WHERE " + " AND ".join(conditions), params

    def for_export(self, project_id: int, *, is_golden: bool | None = None, tags: list[str] | None = None) -> list[dict[str, Any]]:
        """Read export fields in batches from one ordered statement snapshot."""
        db = self.session
        where_clause, params = self._selection(project_id, is_golden=is_golden, tags=tags)
        query = (
            "SELECT name, description, inputs, expected_outputs, tags, tag_list_json, is_golden "
            f"FROM prompt_studio_test_cases{where_clause}{_ORDER}"  # nosec B608
        )

        def _read() -> list[dict[str, Any]]:
            records: list[dict[str, Any]] = []
            if db.backend_type == BackendType.POSTGRESQL:
                # Backend execute buffers each result. A transaction-local portal keeps each
                # fetch bounded and applies the usual tenant session on its owned connection.
                with db.transaction() as conn:
                    conn.execute("DECLARE ps_case_export NO SCROLL CURSOR FOR " + query, params)
                    while True:
                        cursor = conn.execute(f"FETCH FORWARD {_EXPORT_PAGE_SIZE} FROM ps_case_export")
                        rows = cursor.fetchall()
                        records.extend(record for row in rows if (record := self._format(cursor, row)) is not None)
                        if len(rows) < _EXPORT_PAGE_SIZE:
                            break
                    conn.execute("CLOSE ps_case_export")
            else:
                # An active SQLite SELECT pins its view without requesting a writer lock.
                with closing(db._execute(query, params)) as cursor:
                    while rows := cursor.fetchmany(_EXPORT_PAGE_SIZE):
                        records.extend(record for row in rows if (record := self._format(cursor, row)) is not None)
            return records

        try:
            return run_with_contention_retry(_read)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to export test cases for project {project_id}: {exc}") from exc

    def list(
        self,
        project_id: int,
        *,
        signature_id: Optional[int] = None,
        is_golden: Optional[bool] = None,
        tags: Optional[list[str]] = None,
        search: Optional[str] = None,
        include_deleted: bool = False,
        page: int = 1,
        per_page: int = 20,
        return_pagination: bool = False,
        family_uuid: str | None = None,
    ) -> Union[dict[str, Any], list[dict[str, Any]]]:
        db = self.session
        where_clause, params = self._selection(
            project_id, signature_id=signature_id, is_golden=is_golden, tags=tags,
            search=search, include_deleted=include_deleted, family_uuid=family_uuid,
        )
        list_sql = (
            f"SELECT * FROM prompt_studio_test_cases{where_clause}"  # nosec B608
            f"{_ORDER} LIMIT ? OFFSET ?"
        )

        def _read() -> tuple[int, list[dict[str, Any]]]:
            count_row = db._execute(f"SELECT COUNT(*) FROM prompt_studio_test_cases{where_clause}", params).fetchone()  # nosec B608
            cursor = db._execute(list_sql, [*params, per_page, max(page - 1, 0) * per_page])
            records = [self._format(cursor, row) for row in cursor.fetchall() if row]
            return (int(count_row[0]) if count_row else 0), records

        try:
            total, records = run_with_contention_retry(_read)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to list test cases for project {project_id}: {exc}") from exc  # noqa: TRY003
        if not return_pagination:
            return records
        return {
            "test_cases": records,
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total": total,
                "total_pages": (total + per_page - 1) // per_page if per_page else 0,
            },
        }

    def search(self, project_id: int, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        db = self.session
        if db.backend_type == BackendType.POSTGRESQL:
            fts_query = FTSQueryTranslator.normalize_query(query, "postgresql") or query
            fts_column = db.get_fts_column("prompt_studio_test_cases") or "prompt_studio_test_cases_tsv"
            search_sql = f"""
                SELECT tc.*, ts_rank({fts_column}, to_tsquery('english', ?)) AS rank
                FROM prompt_studio_test_cases tc
                WHERE tc.project_id = ? AND tc.deleted = FALSE
                  AND {fts_column} @@ to_tsquery('english', ?)
                ORDER BY rank DESC
                LIMIT ?
            """  # nosec B608 - column name from the schema config
            params: list[Any] = [fts_query, project_id, fts_query, limit]
        else:
            search_sql = """
                SELECT tc.*
                FROM prompt_studio_test_cases tc
                JOIN prompt_studio_test_cases_fts ON tc.id = prompt_studio_test_cases_fts.rowid
                WHERE tc.project_id = ? AND tc.deleted = FALSE
                  AND prompt_studio_test_cases_fts MATCH ?
                ORDER BY bm25(prompt_studio_test_cases_fts)
                LIMIT ?
            """
            params = [project_id, query, limit]
        try:
            return [{k: v for k, v in row.items() if k != "rank"} for row in self._rows(search_sql, params)]
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to search test cases in project {project_id}: {exc}") from exc  # noqa: TRY003

    def get_by_signature(self, signature_id: int) -> list[dict[str, Any]]:
        try:
            return self._rows(
                "SELECT * FROM prompt_studio_test_cases WHERE signature_id = ? AND deleted = FALSE"
                " ORDER BY is_golden DESC, created_at DESC, id DESC",
                (signature_id,),
            )
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to fetch test cases for signature {signature_id}: {exc}") from exc  # noqa: TRY003

    def get_golden(self, project_id: int, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        try:
            return self._rows(
                "SELECT * FROM prompt_studio_test_cases WHERE project_id = ? AND is_golden = TRUE AND deleted = FALSE"
                " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (project_id, limit, offset),
            )
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to fetch golden test cases for project {project_id}: {exc}") from exc  # noqa: TRY003

    def stats(self, project_id: int) -> dict[str, Any]:
        db = self.session
        live = "FROM prompt_studio_test_cases WHERE project_id = ? AND deleted = FALSE"

        def _count(extra: str) -> int:
            row = db._execute(f"SELECT COUNT(*) {live}{extra}", (project_id,)).fetchone()  # nosec B608
            return int(row[0]) if row else 0

        def _read() -> dict[str, Any]:
            by_signature = db._execute(
                f"SELECT signature_id, COUNT(*) {live} AND signature_id IS NOT NULL GROUP BY signature_id",  # nosec B608
                (project_id,),
            ).fetchall()
            tag_counts: dict[str, int] = {}
            for row in db._execute(f"SELECT tags, tag_list_json {live} AND tags IS NOT NULL", (project_id,)).fetchall():  # nosec B608
                for tag in _parse_tags(row[0], row[1]):
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
            return {
                "total": _count(""),
                "golden": _count(" AND is_golden = TRUE"),
                "generated": _count(" AND is_generated = TRUE"),
                "with_expected": _count(" AND expected_outputs IS NOT NULL"),
                "by_signature": {row[0]: row[1] for row in by_signature if row and row[0] is not None},
                # Ties by name, so the order does not depend on the backend's row order.
                "top_tags": sorted(tag_counts.items(), key=lambda item: (-item[1], item[0]))[:10],
            }

        try:
            return run_with_contention_retry(_read)
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to compute test case stats for project {project_id}: {exc}") from exc  # noqa: TRY003

    @staticmethod
    def sqlite_tag_array(tags: str | bytes | None, boundaries: str | None) -> str:
        """Expose the same tag list to SQLite membership queries as the public row decoder."""
        return json.dumps(_parse_tags(tags, boundaries))

    @staticmethod
    def ensure_postgres_tag_function(backend: Any, conn: Any) -> None:
        """Install exact tag projection once, including on old PostgreSQL versions without IS JSON."""
        exists = "SELECT 1 WHERE pg_catalog.to_regprocedure('public.tldw_studio_case_tags(text,text)') IS NOT NULL"
        if backend.execute(exists, connection=conn).rows:
            return
        # Keep installation under the advisory lock even when the backend autocommits individual statements.
        backend.execute(
            r"""
            DO $install$
            BEGIN
                PERFORM pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtext('public.tldw_studio_case_tags(text,text)'));
                IF pg_catalog.to_regprocedure('public.tldw_studio_case_tags(text,text)') IS NOT NULL THEN
                    RETURN;
                END IF;
                CREATE FUNCTION public.tldw_studio_case_tags(raw_tags text, boundaries text) RETURNS text[]
                LANGUAGE plpgsql IMMUTABLE SET search_path = pg_catalog AS $tags$
                DECLARE
                    decoded jsonb;
                    members text[];
                    -- The Unicode whitespace recognized by Python str.strip(), independent of database locale.
                    whitespace CONSTANT text :=
                        U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680'
                        || U&'\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000';
                BEGIN
                    IF boundaries IS NOT NULL THEN
                        BEGIN
                            decoded := boundaries::jsonb;
                            IF jsonb_typeof(decoded) = 'array' THEN
                                SELECT array_agg(value #>> '{}' ORDER BY ordinality)
                                  INTO members FROM jsonb_array_elements(decoded) WITH ORDINALITY
                                  HAVING bool_and(jsonb_typeof(value) = 'string');
                                IF array_to_string(members, ',') COLLATE "C" = raw_tags THEN
                                    RETURN members;
                                END IF;
                            END IF;
                        EXCEPTION WHEN data_exception OR program_limit_exceeded THEN
                            NULL; -- Unusable historical boundaries fall back to the legacy comma-separated text.
                        END;
                    END IF;
                    RETURN ARRAY(SELECT member FROM (
                        SELECT btrim(tag, whitespace) AS member FROM unnest(string_to_array(raw_tags, ',')) AS tag
                    ) AS legacy WHERE member <> '');
                END;
                $tags$;
            EXCEPTION WHEN duplicate_function THEN
                -- A concurrent installer can commit after this transaction took its catalog snapshot.
                NULL;
            END;
            $install$
            """,
            connection=conn,
        )
