"""Private comparison schema for SQLite 106 and PostgreSQL 112 (ADR-360)."""

from __future__ import annotations

from .private_workspace_schema import PrivateSchema

_SCOPE = "owner_id, workspace_id, comparison_id"
_FIELDS = "owner_id TEXT NOT NULL, workspace_id TEXT NOT NULL, comparison_id TEXT NOT NULL"
_HEAD_FK = f"FOREIGN KEY ({_SCOPE}) REFERENCES workspace_comparison_heads({_SCOPE}) ON DELETE CASCADE"
_OPERATION_FK = f"FOREIGN KEY ({_SCOPE}, operation_id) REFERENCES workspace_comparison_operations({_SCOPE}, operation_id) ON DELETE CASCADE"
_ATTEMPT = (
    "job_uuid TEXT NOT NULL, attempt_id TEXT NOT NULL, completion_digest TEXT NOT NULL, candidate_digest TEXT NOT NULL"
)
_TABLES = {
    "workspace_comparison_heads": f"""
        {_FIELDS}, revision BIGINT NOT NULL CHECK (revision >= 0), run_id TEXT, created_at TEXT NOT NULL,
        deleted_at TEXT,
        PRIMARY KEY ({_SCOPE}),
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE""",
    "workspace_comparison_operations": f"""
        {_FIELDS}, operation_id TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('run','edit','delete')),
        request_digest TEXT NOT NULL, base_revision BIGINT NOT NULL, request_json TEXT, job_uuid TEXT,
        outcome_id TEXT, failure_code TEXT, created_at TEXT NOT NULL, recovery_deadline TEXT,
        PRIMARY KEY ({_SCOPE}, operation_id),
        UNIQUE (owner_id, workspace_id, operation_id),
        {_HEAD_FK}""",
    "workspace_comparison_runs": f"""
        {_FIELDS}, run_id TEXT NOT NULL, operation_id TEXT NOT NULL, {_ATTEMPT},
        schema_version INTEGER NOT NULL, body_json TEXT NOT NULL, body_digest TEXT NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, run_id),
        UNIQUE ({_SCOPE}, operation_id),
        {_OPERATION_FK}""",
    "workspace_comparison_versions": f"""
        {_FIELDS}, revision BIGINT NOT NULL CHECK (revision > 0), run_id TEXT NOT NULL,
        event_id TEXT NOT NULL, operation_id TEXT NOT NULL, kind TEXT NOT NULL, target_event_id TEXT,
        edit_json TEXT, view_json TEXT NOT NULL, actor TEXT NOT NULL CHECK (actor = owner_id), created_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, revision),
        UNIQUE ({_SCOPE}, event_id),
        UNIQUE ({_SCOPE}, operation_id),
        {_OPERATION_FK},
        FOREIGN KEY ({_SCOPE}, run_id) REFERENCES workspace_comparison_runs({_SCOPE}, run_id) ON DELETE CASCADE""",
    "workspace_comparison_candidates": f"""
        {_FIELDS}, operation_id TEXT NOT NULL, {_ATTEMPT}, findings_json TEXT NOT NULL, expires_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, operation_id, attempt_id),
        {_OPERATION_FK}""",
}
_INDEXES = {"workspace_comparison_expiry": ("workspace_comparison_candidates", "expires_at")}

_SCHEMA = PrivateSchema("comparison", "workspace_comparison_tenant", _TABLES, _INDEXES)
statements = _SCHEMA.statements
verify_sqlite = _SCHEMA.verify_sqlite
verify_postgres = _SCHEMA.verify_postgres
