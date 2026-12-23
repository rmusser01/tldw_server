"""Private Claim Ledger schema for SQLite 105 and PostgreSQL 111 (ADR-348)."""

from __future__ import annotations

from .private_workspace_schema import PrivateSchema

_SCOPE = "owner_id, workspace_id, artifact_id, ledger_id"
_FIELDS = "owner_id TEXT NOT NULL, workspace_id TEXT NOT NULL, artifact_id TEXT NOT NULL, ledger_id TEXT NOT NULL"
_LEDGER_FK = f"FOREIGN KEY ({_SCOPE}) REFERENCES workspace_claim_ledgers({_SCOPE}) ON DELETE CASCADE"
_OPERATION_FK = f"FOREIGN KEY ({_SCOPE}, operation_id) REFERENCES workspace_claim_operations({_SCOPE}, operation_id) ON DELETE CASCADE"
_TABLES = {
    "workspace_claim_ledgers": f"""
        {_FIELDS}, current_run_id TEXT, revision BIGINT NOT NULL CHECK (revision >= 0), created_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}),
        UNIQUE (owner_id, workspace_id, artifact_id),
        FOREIGN KEY (workspace_id, artifact_id) REFERENCES workspace_artifacts(workspace_id, id) ON DELETE CASCADE""",
    "workspace_claim_operations": f"""
        {_FIELDS}, operation_id TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('decision','recheck')),
        request_digest TEXT NOT NULL, artifact_version_id TEXT NOT NULL, base_run_id TEXT,
        base_revision BIGINT NOT NULL, source_revision TEXT NOT NULL, inputs_digest TEXT NOT NULL,
        targets_json TEXT NOT NULL, job_uuid TEXT, outcome_id TEXT, failure_code TEXT,
        created_at TEXT NOT NULL, recovery_deadline TEXT,
        PRIMARY KEY ({_SCOPE}, operation_id),
        {_LEDGER_FK}""",
    "workspace_claim_runs": f"""
        {_FIELDS}, run_id TEXT NOT NULL, operation_id TEXT NOT NULL, parent_run_id TEXT,
        version INTEGER NOT NULL, artifact_version_id TEXT NOT NULL, content_digest TEXT NOT NULL,
        parser_version TEXT NOT NULL, policy_digest TEXT NOT NULL, source_revision TEXT NOT NULL,
        sources_json TEXT NOT NULL, verdict TEXT NOT NULL, expected_units INTEGER NOT NULL,
        checked_units INTEGER NOT NULL, issues_json TEXT NOT NULL, checked_at TEXT NOT NULL,
        attempt_id TEXT NOT NULL, completion_digest TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, run_id),
        UNIQUE ({_SCOPE}, operation_id),
        {_OPERATION_FK}""",
    "workspace_claim_occurrences": f"""
        {_FIELDS}, run_id TEXT NOT NULL, occurrence_id TEXT NOT NULL, unit_key TEXT NOT NULL,
        unit_ordinal INTEGER NOT NULL, claim_id TEXT, claim_ordinal INTEGER NOT NULL,
        assertion_digest TEXT NOT NULL, context_digest TEXT NOT NULL, machine_status TEXT NOT NULL,
        issues_json TEXT NOT NULL, evidence_json TEXT NOT NULL, evidence_digest TEXT NOT NULL,
        origin_run_id TEXT, origin_occurrence_id TEXT, checked_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, run_id, occurrence_id),
        UNIQUE ({_SCOPE}, run_id, unit_ordinal, claim_ordinal),
        FOREIGN KEY ({_SCOPE}, run_id) REFERENCES workspace_claim_runs({_SCOPE}, run_id) ON DELETE CASCADE""",
    "workspace_claim_decisions": f"""
        {_FIELDS}, run_id TEXT NOT NULL, occurrence_id TEXT NOT NULL,
        review_version INTEGER NOT NULL CHECK (review_version > 0),
        event_id TEXT NOT NULL, previous_event_id TEXT, operation_id TEXT NOT NULL,
        action TEXT NOT NULL CHECK (action IN ('approve','flag','reject','reopen')), reason TEXT,
        actor TEXT NOT NULL CHECK (actor = owner_id), decided_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, run_id, occurrence_id, review_version),
        UNIQUE ({_SCOPE}, event_id),
        UNIQUE ({_SCOPE}, operation_id),
        {_OPERATION_FK},
        FOREIGN KEY ({_SCOPE}, run_id, occurrence_id)
            REFERENCES workspace_claim_occurrences({_SCOPE}, run_id, occurrence_id) ON DELETE CASCADE""",
    "workspace_claim_candidates": f"""
        {_FIELDS}, operation_id TEXT NOT NULL, attempt_id TEXT NOT NULL, job_uuid TEXT NOT NULL,
        candidate_digest TEXT NOT NULL, findings_json TEXT NOT NULL, manifest_json TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        PRIMARY KEY ({_SCOPE}, operation_id, attempt_id),
        {_OPERATION_FK}""",
}
_INDEXES = {
    "workspace_claim_run_history": ("workspace_claim_runs", f"{_SCOPE}, artifact_version_id, checked_at, run_id"),
    "workspace_claim_run_page": ("workspace_claim_occurrences", f"{_SCOPE}, run_id, unit_ordinal, occurrence_id"),
    "workspace_claim_candidate_expiry": ("workspace_claim_candidates", "expires_at"),
}

_SCHEMA = PrivateSchema("Claim Ledger", "workspace_claim_tenant", _TABLES, _INDEXES)
statements = _SCHEMA.statements
verify_sqlite = _SCHEMA.verify_sqlite
verify_postgres = _SCHEMA.verify_postgres
