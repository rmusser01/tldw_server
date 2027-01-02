"""
PostgreSQL additive migrations (runtime ensure) for AuthNZ-related extras.

This module centralizes small, idempotent DDL helpers that are safe to call
at startup on Postgres backends. They complement the SQLite migrations in
``migrations.py`` and help keep inline runtime SQL out of business logic.
"""

from __future__ import annotations

import json
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.DB_Management.admin_storage import ensure_admin_storage_pg
from tldw_Server_API.app.core.DB_Management.authnz_session_schema import (
    ensure_postgres_session_last_activity,
)
from tldw_Server_API.app.core.DB_Management.authnz_usage_rollup_schema import (
    ADD_POSTGRES_LATENCY_SAMPLES,
    USAGE_ROLLUP_RETENTION_DDL,
)
from tldw_Server_API.app.core.DB_Management.backends.pg_sharing_schema import (
    apply_postgres_sharing_schema,
    postgres_sharing_schema_issues,
)
from tldw_Server_API.app.core.DB_Management.calendar_permission_schema import (
    postgres_calendar_rbac_tables_exist,
)
from tldw_Server_API.app.core.DB_Management.media_original_usage import ensure_media_original_usage
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import (
    POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL,
)
from tldw_Server_API.app.core.DB_Management.provider_credential_scope import ensure_provider_policy
from tldw_Server_API.app.core.exceptions import (
    PGUsageSchemaError,
    SchemaReadinessError,
    raise_detached_error,
)

from .database import DatabasePool, get_db_pool
from .exceptions import DatabaseError as AuthNZDatabaseError
from .exceptions import TransactionError
from .pg_setup_scope import current_pg_setup
from .postgres_profile_version_schema import (
    ensure_postgres_profile_version_on_connection,
    ensure_postgres_user_timestamp_timezones_on_connection,
    lock_postgres_profile_version_migration,
)
from .profile_candidate_schema import (
    repair_postgres_profile_candidate_timestamps,
    validate_postgres_profile_candidate_schema,
)

_PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS = (
    AuthNZDatabaseError,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,
)


_BUDGET_FIELD_KEYS = {
    "budget_day_usd",
    "budget_month_usd",
    "budget_day_tokens",
    "budget_month_tokens",
}

_CREATE_TOOL_CATALOGS = [
    # tool_catalogs
    (
        """
        CREATE TABLE IF NOT EXISTS tool_catalogs (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            org_id INTEGER NULL REFERENCES organizations(id) ON DELETE SET NULL,
            team_id INTEGER NULL REFERENCES teams(id) ON DELETE SET NULL,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_tool_catalogs_scope UNIQUE (name, org_id, team_id)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_tool_catalogs_org_team ON tool_catalogs(org_id, team_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_tool_catalogs_name ON tool_catalogs(name)", ()),
    # tool_catalog_entries
    (
        """
        CREATE TABLE IF NOT EXISTS tool_catalog_entries (
            id SERIAL PRIMARY KEY,
            catalog_id INTEGER NOT NULL REFERENCES tool_catalogs(id) ON DELETE CASCADE,
            tool_name TEXT NOT NULL,
            module_id TEXT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_tool_catalog_entries UNIQUE (catalog_id, tool_name)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_tool_catalog_entries_catalog ON tool_catalog_entries(catalog_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_tool_catalog_entries_tool ON tool_catalog_entries(tool_name)", ()),
]


_CREATE_MCP_HUB_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_acp_profiles (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            profile_json TEXT NOT NULL DEFAULT '{}',
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_acp_profiles_scope UNIQUE (name, owner_scope_type, owner_scope_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_acp_profiles_scope "
        "ON mcp_acp_profiles(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_external_servers (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            enabled BOOLEAN DEFAULT TRUE,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            transport TEXT NOT NULL,
            config_json TEXT NOT NULL DEFAULT '{}',
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_external_servers_scope "
        "ON mcp_external_servers(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers "
        "ADD COLUMN IF NOT EXISTS server_source TEXT NOT NULL DEFAULT 'managed'",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers "
        "ADD COLUMN IF NOT EXISTS legacy_source_ref TEXT",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers "
        "ADD COLUMN IF NOT EXISTS superseded_by_server_id TEXT",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers ADD COLUMN IF NOT EXISTS last_discovery_at TIMESTAMPTZ",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers ADD COLUMN IF NOT EXISTS last_successful_discovery_at TIMESTAMPTZ",
        (),
    ),
    (
        "ALTER TABLE mcp_external_servers ADD COLUMN IF NOT EXISTS last_error_category TEXT",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_external_server_secrets (
            server_id TEXT PRIMARY KEY REFERENCES mcp_external_servers(id) ON DELETE CASCADE,
            encrypted_blob TEXT NOT NULL,
            key_hint TEXT NULL,
            updated_by INTEGER NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_external_server_secrets_updated_at "
        "ON mcp_external_server_secrets(updated_at)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_external_server_credential_slots (
            id SERIAL PRIMARY KEY,
            server_id TEXT NOT NULL REFERENCES mcp_external_servers(id) ON DELETE CASCADE,
            slot_name TEXT NOT NULL,
            display_name TEXT NOT NULL,
            secret_kind TEXT NOT NULL,
            privilege_class TEXT NOT NULL DEFAULT 'default',
            is_required BOOLEAN DEFAULT FALSE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_external_server_slots_server_slot "
        "ON mcp_external_server_credential_slots(server_id, slot_name)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_external_server_slots_server "
        "ON mcp_external_server_credential_slots(server_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_external_server_slot_secrets (
            slot_id INTEGER PRIMARY KEY REFERENCES mcp_external_server_credential_slots(id) ON DELETE CASCADE,
            encrypted_blob TEXT NOT NULL,
            key_hint TEXT NULL,
            updated_by INTEGER NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_external_server_slot_secrets_updated_at "
        "ON mcp_external_server_slot_secrets(updated_at)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_permission_profiles (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            mode TEXT NOT NULL DEFAULT 'custom',
            policy_document_json TEXT NOT NULL DEFAULT '{}',
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_permission_profiles_scope UNIQUE (name, owner_scope_type, owner_scope_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_permission_profiles_scope "
        "ON mcp_permission_profiles(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_permission_profiles "
        "ADD COLUMN IF NOT EXISTS path_scope_object_id INTEGER",
        (),
    ),
    (
        "ALTER TABLE mcp_permission_profiles "
        "ADD COLUMN IF NOT EXISTS is_immutable BOOLEAN NOT NULL DEFAULT FALSE",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_permission_profiles_path_scope_object "
        "ON mcp_permission_profiles(path_scope_object_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_path_scope_objects (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            path_scope_document_json TEXT NOT NULL DEFAULT '{}',
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_path_scope_objects_scope UNIQUE (name, owner_scope_type, owner_scope_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_path_scope_objects_scope "
        "ON mcp_path_scope_objects(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_policy_assignments (
            id SERIAL PRIMARY KEY,
            target_type TEXT NOT NULL,
            target_id TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            profile_id INTEGER NULL REFERENCES mcp_permission_profiles(id) ON DELETE SET NULL,
            inline_policy_document_json TEXT NOT NULL DEFAULT '{}',
            approval_policy_id INTEGER NULL,
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_assignments_scope "
        "ON mcp_policy_assignments(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_assignments_target "
        "ON mcp_policy_assignments(target_type, target_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_policy_assignments "
        "ADD COLUMN IF NOT EXISTS path_scope_object_id INTEGER",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_assignments_path_scope_object "
        "ON mcp_policy_assignments(path_scope_object_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_policy_assignment_workspaces (
            assignment_id INTEGER NOT NULL REFERENCES mcp_policy_assignments(id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL,
            created_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_policy_assignment_workspaces UNIQUE (assignment_id, workspace_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_assignment_workspaces_assignment "
        "ON mcp_policy_assignment_workspaces(assignment_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_workspace_set_objects (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_workspace_set_objects_scope UNIQUE (name, owner_scope_type, owner_scope_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_workspace_set_objects_scope "
        "ON mcp_workspace_set_objects(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_shared_workspaces (
            id SERIAL PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            absolute_root TEXT NOT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'team',
            owner_scope_id INTEGER NULL,
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_shared_workspaces_scope_workspace UNIQUE (owner_scope_type, owner_scope_id, workspace_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_shared_workspaces_scope "
        "ON mcp_shared_workspaces(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_workspace_set_object_members (
            workspace_set_object_id INTEGER NOT NULL REFERENCES mcp_workspace_set_objects(id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL,
            created_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CONSTRAINT uq_mcp_workspace_set_object_members UNIQUE (workspace_set_object_id, workspace_id)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_workspace_set_object_members_object "
        "ON mcp_workspace_set_object_members(workspace_set_object_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_policy_assignments "
        "ADD COLUMN IF NOT EXISTS workspace_source_mode TEXT",
        (),
    ),
    (
        "ALTER TABLE mcp_policy_assignments "
        "ADD COLUMN IF NOT EXISTS workspace_set_object_id INTEGER",
        (),
    ),
    (
        "ALTER TABLE mcp_policy_assignments "
        "ADD COLUMN IF NOT EXISTS is_immutable BOOLEAN NOT NULL DEFAULT FALSE",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_assignments_workspace_set_object "
        "ON mcp_policy_assignments(workspace_set_object_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_policy_overrides (
            id SERIAL PRIMARY KEY,
            assignment_id INTEGER NOT NULL UNIQUE REFERENCES mcp_policy_assignments(id) ON DELETE CASCADE,
            override_document_json TEXT NOT NULL DEFAULT '{}',
            is_active BOOLEAN DEFAULT TRUE,
            broadens_access BOOLEAN DEFAULT FALSE,
            grant_authority_snapshot_json TEXT NOT NULL DEFAULT '{}',
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "ALTER TABLE mcp_policy_overrides "
        "ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_policy_overrides_assignment "
        "ON mcp_policy_overrides(assignment_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_approval_policies (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            mode TEXT NOT NULL,
            rules_json TEXT NOT NULL DEFAULT '{}',
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_approval_policies_scope "
        "ON mcp_approval_policies(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_approval_policies "
        "ADD COLUMN IF NOT EXISTS is_immutable BOOLEAN NOT NULL DEFAULT FALSE",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_capability_adapter_mappings (
            id SERIAL PRIMARY KEY,
            mapping_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'global',
            owner_scope_id INTEGER NULL,
            capability_name TEXT NOT NULL,
            adapter_contract_version INTEGER NOT NULL,
            resolved_policy_document_json TEXT NOT NULL DEFAULT '{}',
            supported_environment_requirements_json TEXT NOT NULL DEFAULT '[]',
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_capability_adapter_mappings_scope "
        "ON mcp_capability_adapter_mappings(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_capability_adapter_mappings_mapping_id "
        "ON mcp_capability_adapter_mappings(mapping_id)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_capability_adapter_mappings_active_scope_capability "
        "ON mcp_capability_adapter_mappings("
        "owner_scope_type, COALESCE(owner_scope_id, -1), capability_name"
        ") WHERE is_active",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_governance_packs (
            id SERIAL PRIMARY KEY,
            pack_id TEXT NOT NULL,
            pack_version TEXT NOT NULL,
            pack_schema_version INTEGER NOT NULL,
            capability_taxonomy_version INTEGER NOT NULL,
            adapter_contract_version INTEGER NOT NULL,
            title TEXT NOT NULL,
            description TEXT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            bundle_digest TEXT NOT NULL,
            manifest_json TEXT NOT NULL DEFAULT '{}',
            normalized_ir_json TEXT NOT NULL DEFAULT '{}',
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_governance_packs_scope "
        "ON mcp_governance_packs(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_governance_packs_scope_version "
        "ON mcp_governance_packs(pack_id, pack_version, owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS is_active_install BOOLEAN NOT NULL DEFAULT TRUE",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS superseded_by_governance_pack_id INTEGER NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS installed_from_upgrade_id INTEGER NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_type TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_location TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_ref_requested TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_ref_kind TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_subpath TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_commit_resolved TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS pack_content_digest TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_verified BOOLEAN NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_verification_mode TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS signer_fingerprint TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS signer_identity TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS verified_object_type TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS verification_result_code TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS verification_warning_code TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS source_fetched_at TIMESTAMPTZ NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_packs "
        "ADD COLUMN IF NOT EXISTS fetched_by INTEGER NULL",
        (),
    ),
    (
        """
        UPDATE mcp_governance_packs
        SET is_active_install = FALSE
        WHERE NOT EXISTS (
            SELECT 1
            FROM pg_indexes
            WHERE indexname = 'uq_mcp_governance_packs_active_scope'
              AND schemaname = ANY (current_schemas(false))
        )
        """,
        (),
    ),
    (
        """
        WITH latest AS (
            SELECT MAX(id) AS id
            FROM mcp_governance_packs
            GROUP BY pack_id, owner_scope_type, COALESCE(owner_scope_id, -1)
        )
        UPDATE mcp_governance_packs
        SET is_active_install = TRUE
        WHERE id IN (SELECT id FROM latest)
          AND NOT EXISTS (
              SELECT 1
              FROM pg_indexes
              WHERE indexname = 'uq_mcp_governance_packs_active_scope'
                AND schemaname = ANY (current_schemas(false))
          )
        """,
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_governance_packs_active_scope "
        "ON mcp_governance_packs(pack_id, owner_scope_type, COALESCE(owner_scope_id, -1)) "
        "WHERE is_active_install",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_governance_pack_objects (
            id SERIAL PRIMARY KEY,
            governance_pack_id INTEGER NOT NULL REFERENCES mcp_governance_packs(id) ON DELETE CASCADE,
            object_type TEXT NOT NULL,
            object_id TEXT NOT NULL,
            source_object_id TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_governance_pack_objects_pack "
        "ON mcp_governance_pack_objects(governance_pack_id)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_governance_pack_objects_pack_source "
        "ON mcp_governance_pack_objects(governance_pack_id, object_type, source_object_id)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_governance_pack_objects_object "
        "ON mcp_governance_pack_objects(object_type, object_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_governance_pack_upgrades (
            id SERIAL PRIMARY KEY,
            pack_id TEXT NOT NULL,
            owner_scope_type TEXT NOT NULL DEFAULT 'user',
            owner_scope_id INTEGER NULL,
            from_governance_pack_id INTEGER NOT NULL REFERENCES mcp_governance_packs(id) ON DELETE CASCADE,
            to_governance_pack_id INTEGER NOT NULL REFERENCES mcp_governance_packs(id) ON DELETE CASCADE,
            from_pack_version TEXT NOT NULL,
            to_pack_version TEXT NOT NULL,
            status TEXT NOT NULL,
            planned_by INTEGER NULL,
            executed_by INTEGER NULL,
            planner_inputs_fingerprint TEXT NULL,
            adapter_state_fingerprint TEXT NULL,
            plan_summary_json TEXT NOT NULL DEFAULT '{}',
            accepted_resolutions_json TEXT NOT NULL DEFAULT '{}',
            failure_summary TEXT NULL,
            planned_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            executed_at TIMESTAMPTZ NULL
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_governance_pack_upgrades_scope "
        "ON mcp_governance_pack_upgrades(pack_id, owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_governance_pack_source_candidates (
            id SERIAL PRIMARY KEY,
            source_type TEXT NOT NULL,
            source_location TEXT NOT NULL,
            source_ref_requested TEXT NULL,
            source_ref_kind TEXT NULL,
            source_subpath TEXT NULL,
            source_commit_resolved TEXT NULL,
            pack_content_digest TEXT NOT NULL,
            pack_document_json TEXT NOT NULL DEFAULT '{}',
            source_verified BOOLEAN NULL,
            source_verification_mode TEXT NULL,
            signer_fingerprint TEXT NULL,
            signer_identity TEXT NULL,
            verified_object_type TEXT NULL,
            verification_result_code TEXT NULL,
            verification_warning_code TEXT NULL,
            source_fetched_at TIMESTAMPTZ NULL,
            fetched_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_governance_pack_source_candidates_source "
        "ON mcp_governance_pack_source_candidates(source_type, source_location)",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS source_ref_kind TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS pack_document_json TEXT NOT NULL DEFAULT '{}'",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS signer_fingerprint TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS signer_identity TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS verified_object_type TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS verification_result_code TEXT NULL",
        (),
    ),
    (
        "ALTER TABLE mcp_governance_pack_source_candidates "
        "ADD COLUMN IF NOT EXISTS verification_warning_code TEXT NULL",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_governance_pack_trust_policy (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            policy_document_json TEXT NOT NULL DEFAULT '{}',
            updated_by INTEGER NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_approval_decisions (
            id SERIAL PRIMARY KEY,
            approval_policy_id INTEGER NULL REFERENCES mcp_approval_policies(id) ON DELETE SET NULL,
            context_key TEXT NOT NULL,
            conversation_id TEXT NULL,
            tool_name TEXT NOT NULL,
            scope_key TEXT NOT NULL,
            decision TEXT NOT NULL,
            consume_on_match BOOLEAN DEFAULT FALSE,
            expires_at TIMESTAMPTZ NULL,
            consumed_at TIMESTAMPTZ NULL,
            created_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE mcp_approval_decisions ADD COLUMN IF NOT EXISTS consume_on_match BOOLEAN DEFAULT FALSE", ()),
    ("ALTER TABLE mcp_approval_decisions ADD COLUMN IF NOT EXISTS consumed_at TIMESTAMPTZ", ()),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_approval_decisions_context "
        "ON mcp_approval_decisions(context_key, conversation_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_approval_decisions_active "
        "ON mcp_approval_decisions(context_key, conversation_id, tool_name, scope_key, decision, consumed_at)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_credential_bindings (
            id SERIAL PRIMARY KEY,
            binding_target_type TEXT NOT NULL,
            binding_target_id TEXT NULL,
            external_server_id TEXT NOT NULL REFERENCES mcp_external_servers(id) ON DELETE CASCADE,
            credential_ref TEXT NOT NULL,
            binding_mode TEXT NOT NULL DEFAULT 'grant',
            usage_rules_json TEXT NOT NULL DEFAULT '{}',
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_credential_bindings_target "
        "ON mcp_credential_bindings(binding_target_type, binding_target_id)",
        (),
    ),
    (
        "ALTER TABLE mcp_credential_bindings "
        "ADD COLUMN IF NOT EXISTS binding_mode TEXT NOT NULL DEFAULT 'grant'",
        (),
    ),
    (
        "ALTER TABLE mcp_credential_bindings "
        "ADD COLUMN IF NOT EXISTS slot_name TEXT NOT NULL DEFAULT ''",
        (),
    ),
    (
        """
        UPDATE mcp_credential_bindings
        SET binding_mode = CASE
            WHEN usage_rules_json LIKE '%"binding_mode":"disable"%'
              OR usage_rules_json LIKE '%"binding_mode": "disable"%'
            THEN 'disable'
            ELSE COALESCE(NULLIF(TRIM(binding_mode), ''), 'grant')
        END
        """,
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mcp_credential_bindings_target_server_slot "
        "ON mcp_credential_bindings(binding_target_type, binding_target_id, external_server_id, slot_name)",
        (),
    ),
    (
        """
        INSERT INTO mcp_external_server_credential_slots (
            server_id, slot_name, display_name, secret_kind, privilege_class, is_required,
            created_by, updated_by, created_at, updated_at
        )
        SELECT
            s.id,
            CASE
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'bearer_token' THEN 'bearer_token'
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'api_key_header' THEN 'api_key'
                ELSE NULL
            END,
            CASE
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'bearer_token' THEN 'Bearer Token'
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'api_key_header' THEN 'Api Key'
                ELSE NULL
            END,
            CASE
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'bearer_token' THEN 'bearer_token'
                WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'api_key_header' THEN 'api_key'
                ELSE NULL
            END,
            'default',
            TRUE,
            s.created_by,
            s.updated_by,
            s.created_at,
            s.updated_at
        FROM mcp_external_servers s
        WHERE COALESCE(s.server_source, 'managed') = 'managed'
          AND s.superseded_by_server_id IS NULL
          AND LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) IN ('bearer_token', 'api_key_header')
        ON CONFLICT (server_id, slot_name) DO NOTHING
        """,
        (),
    ),
    (
        """
        UPDATE mcp_credential_bindings b
        SET slot_name = CASE
            WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'bearer_token' THEN 'bearer_token'
            WHEN LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) = 'api_key_header' THEN 'api_key'
            ELSE b.slot_name
        END
        FROM mcp_external_servers s
        WHERE b.external_server_id = s.id
          AND COALESCE(BTRIM(b.slot_name), '') = ''
          AND LOWER(COALESCE(s.config_json::jsonb -> 'auth' ->> 'mode', '')) IN ('bearer_token', 'api_key_header')
        """,
        (),
    ),
    (
        """
        INSERT INTO mcp_external_server_slot_secrets (slot_id, encrypted_blob, key_hint, updated_by, updated_at)
        SELECT slot.id, sec.encrypted_blob, sec.key_hint, sec.updated_by, sec.updated_at
        FROM mcp_external_server_credential_slots slot
        JOIN mcp_external_server_secrets sec ON sec.server_id = slot.server_id
        WHERE slot.slot_name IN ('bearer_token', 'api_key')
        ON CONFLICT (slot_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS mcp_policy_audit_history (
            id SERIAL PRIMARY KEY,
            resource_type TEXT NOT NULL,
            resource_id TEXT NOT NULL,
            action TEXT NOT NULL,
            previous_value_json TEXT NOT NULL DEFAULT '{}',
            new_value_json TEXT NOT NULL DEFAULT '{}',
            broadened_access BOOLEAN DEFAULT FALSE,
            actor_id INTEGER NULL,
            grant_authority_snapshot_json TEXT NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_mcp_policy_audit_history_resource "
        "ON mcp_policy_audit_history(resource_type, resource_id)",
        (),
    ),
]


_CREATE_PRIVILEGE_SNAPSHOTS = [
    (
        """
        CREATE TABLE IF NOT EXISTS privilege_snapshots (
            snapshot_id TEXT PRIMARY KEY,
            generated_at TIMESTAMPTZ NOT NULL,
            generated_by TEXT NOT NULL,
            org_id TEXT NULL,
            team_id TEXT NULL,
            catalog_version TEXT NOT NULL,
            summary_json TEXT NULL,
            scope_index TEXT NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_priv_snapshots_generated_at ON privilege_snapshots(generated_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_priv_snapshots_org ON privilege_snapshots(org_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_priv_snapshots_team ON privilege_snapshots(team_id)",
        (),
    ),
    ("ALTER TABLE privilege_snapshots ADD COLUMN IF NOT EXISTS scope_index TEXT", ()),
    ("ALTER TABLE privilege_snapshots ADD COLUMN IF NOT EXISTS target_scope TEXT", ()),
    ("ALTER TABLE privilege_snapshots ADD COLUMN IF NOT EXISTS downsampled INTEGER DEFAULT 0", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS privilege_snapshot_details (
            snapshot_id TEXT NOT NULL,
            row_index INTEGER NOT NULL,
            row_json TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (snapshot_id, row_index)
        )
        """,
        (),
    ),
]


_CREATE_AUTHNZ_CORE_TABLES = [
    # audit_logs
    (
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id SERIAL PRIMARY KEY,
            user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            action VARCHAR(255) NOT NULL,
            resource_type VARCHAR(128),
            resource_id INTEGER,
            ip_address VARCHAR(45),
            user_agent TEXT,
            status VARCHAR(32),
            details TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_audit_logs_user_id ON audit_logs(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_audit_logs_action ON audit_logs(action)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON audit_logs(created_at)", ()),
    # Match the serialized setting values and ISO timestamps in SQLite migration 082.
    (
        """
        CREATE TABLE IF NOT EXISTS admin_settings (
            setting_key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        (),
    ),
    # retention policy overrides
    (
        """
        CREATE TABLE IF NOT EXISTS retention_policy_overrides (
            policy_key TEXT PRIMARY KEY,
            days INTEGER NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    # sessions (core columns + additive columns/indexes)
    (
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL,
            token_hash VARCHAR(64) NOT NULL,
            refresh_token_hash VARCHAR(64),
            encrypted_token TEXT,
            encrypted_refresh TEXT,
            expires_at TIMESTAMP NOT NULL,
            refresh_expires_at TIMESTAMP,
            ip_address VARCHAR(45),
            user_agent TEXT,
            device_id TEXT,
            is_active BOOLEAN DEFAULT TRUE,
            is_revoked BOOLEAN DEFAULT FALSE,
            revoked_at TIMESTAMP,
            revoked_by INTEGER,
            revoke_reason TEXT,
            access_jti VARCHAR(128),
            refresh_jti VARCHAR(128),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """,
        (),
    ),
    ("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS refresh_expires_at TIMESTAMP", ()),
    ("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS is_revoked BOOLEAN DEFAULT FALSE", ()),
    ("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS access_jti VARCHAR(128)", ()),
    ("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS refresh_jti VARCHAR(128)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_sessions_access_jti ON sessions(access_jti)", ()),
    # Admin activity summaries filter sessions by a created_at time window
    # (admin perf plan A, stage 3); keep it an index range scan.
    ("CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON sessions(created_at)", ()),
    # password_history
    (
        """
        CREATE TABLE IF NOT EXISTS password_history (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_password_history_user_created_at "
        "ON password_history(user_id, created_at DESC, id DESC)",
        (),
    ),
    # password_reset_tokens (TASK-15678)
    (
        """
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            token_hash TEXT UNIQUE,
            expires_at TIMESTAMPTZ NOT NULL,
            used_at TIMESTAMPTZ,
            ip_address TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON password_reset_tokens(user_id)", ()),
    # registration_codes
    (
        """
        CREATE TABLE IF NOT EXISTS registration_codes (
            id SERIAL PRIMARY KEY,
            code VARCHAR(128) UNIQUE NOT NULL,
            role_to_grant VARCHAR(50) DEFAULT 'user',
            max_uses INTEGER DEFAULT 1,
            uses INTEGER DEFAULT 0,
            expires_at TIMESTAMP,
            created_by INTEGER,
            metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS times_used INTEGER DEFAULT 0", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS description TEXT", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS allowed_email_domain TEXT", ()),
    ("ALTER TABLE IF EXISTS org_invites ADD COLUMN IF NOT EXISTS allowed_email_domain TEXT", ()),
    # RBAC core tables
    (
        """
        CREATE TABLE IF NOT EXISTS roles (
            id SERIAL PRIMARY KEY,
            name VARCHAR(64) UNIQUE NOT NULL,
            description TEXT,
            is_system BOOLEAN DEFAULT FALSE
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS permissions (
            id SERIAL PRIMARY KEY,
            name VARCHAR(128) UNIQUE NOT NULL,
            description TEXT,
            category VARCHAR(64)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS role_permissions (
            role_id INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
            permission_id INTEGER NOT NULL REFERENCES permissions(id) ON DELETE CASCADE,
            PRIMARY KEY (role_id, permission_id)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS user_roles (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            role_id INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
            granted_by INTEGER,
            expires_at TIMESTAMP,
            PRIMARY KEY (user_id, role_id)
        )
        """,
        (),
    ),
    # Backstop for older/minimal schemas (tests) that created user_roles without these columns.
    ("ALTER TABLE user_roles ADD COLUMN IF NOT EXISTS granted_by INTEGER", ()),
    ("ALTER TABLE user_roles ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS user_permissions (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            permission_id INTEGER NOT NULL REFERENCES permissions(id) ON DELETE CASCADE,
            granted BOOLEAN NOT NULL DEFAULT TRUE,
            expires_at TIMESTAMP,
            PRIMARY KEY (user_id, permission_id)
        )
        """,
        (),
    ),
    # RBAC rate limits
    (
        """
        CREATE TABLE IF NOT EXISTS rbac_role_rate_limits (
            role_id INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
            resource VARCHAR(128) NOT NULL,
            limit_per_min INTEGER,
            burst INTEGER,
            PRIMARY KEY (role_id, resource)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS rbac_user_rate_limits (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            resource VARCHAR(128) NOT NULL,
            limit_per_min INTEGER,
            burst INTEGER,
            PRIMARY KEY (user_id, resource)
        )
        """,
        (),
    ),
    # Organizations and teams hierarchy
    (
        """
        CREATE TABLE IF NOT EXISTS public.organizations (
            id SERIAL PRIMARY KEY,
            uuid VARCHAR(64) UNIQUE,
            name VARCHAR(255) UNIQUE NOT NULL,
            slug VARCHAR(255) UNIQUE,
            owner_user_id INTEGER REFERENCES public.users(id) ON DELETE SET NULL,
            is_active BOOLEAN DEFAULT TRUE,
            metadata JSONB,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_orgs_owner ON public.organizations(owner_user_id)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS public.org_members (
            org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
            role VARCHAR(32) DEFAULT 'member',
            status VARCHAR(32) DEFAULT 'active',
            added_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (org_id, user_id)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_members_user ON public.org_members(user_id)", ()),
    # Org-scoped admin joins filter org_members by org_id and join on user_id
    # (admin perf plan A, stage 3); the composite index covers both.
    (
        "CREATE INDEX IF NOT EXISTS idx_org_members_org_user "
        "ON public.org_members(org_id, user_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS public.teams (
            id SERIAL PRIMARY KEY,
            org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
            name VARCHAR(255) NOT NULL,
            slug VARCHAR(255),
            description TEXT,
            is_active BOOLEAN DEFAULT TRUE,
            metadata JSONB,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (org_id, name)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_teams_org ON public.teams(org_id)", ()),
    # SQLite migration 051: shared org/team storage quotas used by upload admission.
    (
        """
        CREATE TABLE IF NOT EXISTS public.storage_quotas (
            id SERIAL PRIMARY KEY,
            org_id INTEGER REFERENCES public.organizations(id) ON DELETE CASCADE,
            team_id INTEGER REFERENCES public.teams(id) ON DELETE CASCADE,
            quota_mb INTEGER NOT NULL DEFAULT 10240,
            used_mb DOUBLE PRECISION DEFAULT 0,
            soft_limit_pct INTEGER DEFAULT 80,
            hard_limit_pct INTEGER DEFAULT 100,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            CHECK ((org_id IS NOT NULL AND team_id IS NULL) OR
                   (org_id IS NULL AND team_id IS NOT NULL) OR
                   (org_id IS NULL AND team_id IS NULL))
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_storage_quotas_org_id ON public.storage_quotas(org_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_storage_quotas_team_id ON public.storage_quotas(team_id)", ()),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_storage_quotas_org_unique "
        "ON public.storage_quotas(org_id) WHERE org_id IS NOT NULL",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_storage_quotas_team_unique "
        "ON public.storage_quotas(team_id) WHERE team_id IS NOT NULL",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS public.team_members (
            team_id INTEGER NOT NULL REFERENCES public.teams(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
            role VARCHAR(32) DEFAULT 'member',
            status VARCHAR(32) DEFAULT 'active',
            added_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (team_id, user_id)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_team_members_user ON public.team_members(user_id)", ()),
    # Profile candidate overrides depend on the hierarchy above.
    (
        """
        CREATE TABLE IF NOT EXISTS public.user_config_overrides (
            user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
            key TEXT NOT NULL,
            value_json TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            created_by INTEGER,
            updated_by INTEGER,
            PRIMARY KEY (user_id, key)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_user_config_overrides_user_id ON public.user_config_overrides(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_user_config_overrides_key ON public.user_config_overrides(key)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS public.org_config_overrides (
            org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
            key TEXT NOT NULL,
            value_json TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            created_by INTEGER,
            updated_by INTEGER,
            PRIMARY KEY (org_id, key)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_config_overrides_org_id ON public.org_config_overrides(org_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_org_config_overrides_key ON public.org_config_overrides(key)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS public.team_config_overrides (
            team_id INTEGER NOT NULL REFERENCES public.teams(id) ON DELETE CASCADE,
            key TEXT NOT NULL,
            value_json TEXT,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            created_by INTEGER,
            updated_by INTEGER,
            PRIMARY KEY (team_id, key)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_team_config_overrides_team_id ON public.team_config_overrides(team_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_team_config_overrides_key ON public.team_config_overrides(key)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS org_invites (
            id SERIAL PRIMARY KEY,
            code TEXT UNIQUE NOT NULL,
            org_id INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
            team_id INTEGER REFERENCES teams(id) ON DELETE CASCADE,
            role_to_grant TEXT DEFAULT 'member',
            created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            max_uses INTEGER DEFAULT 1,
            uses_count INTEGER DEFAULT 0,
            is_active BOOLEAN DEFAULT TRUE,
            allowed_email_domain TEXT,
            description TEXT,
            metadata JSONB
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_invites_code ON org_invites(code)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_org_invites_org_active ON org_invites(org_id, is_active)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_org_invites_expires ON org_invites(expires_at)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS org_invite_redemptions (
            id SERIAL PRIMARY KEY,
            invite_id INTEGER NOT NULL REFERENCES org_invites(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            redeemed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ip_address TEXT,
            user_agent TEXT,
            UNIQUE(invite_id, user_id)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_invite_redemptions_invite ON org_invite_redemptions(invite_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_invite_redemptions_user ON org_invite_redemptions(user_id)", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS org_id INTEGER REFERENCES organizations(id) ON DELETE SET NULL", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS org_role VARCHAR(50)", ()),
    ("ALTER TABLE registration_codes ADD COLUMN IF NOT EXISTS team_id INTEGER REFERENCES teams(id) ON DELETE SET NULL", ()),
]


_CREATE_BILLING_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS org_budgets (
            org_id INTEGER PRIMARY KEY REFERENCES organizations(id) ON DELETE CASCADE,
            budgets_json JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_budgets_org ON org_budgets(org_id)", ()),
]


_CREATE_API_KEYS_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS api_keys (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            key_hash TEXT UNIQUE NOT NULL,
            key_id VARCHAR(32),
            key_prefix VARCHAR(16) NOT NULL,
            name VARCHAR(255),
            description TEXT,
            scope VARCHAR(50),
            status VARCHAR(20) DEFAULT 'active',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP,
            last_used_at TIMESTAMP,
            last_used_ip VARCHAR(45),
            usage_count INTEGER DEFAULT 0,
            rate_limit INTEGER,
            allowed_ips TEXT,
            metadata JSONB,
            rotated_from INTEGER REFERENCES api_keys(id),
            rotated_to INTEGER REFERENCES api_keys(id),
            revoked_at TIMESTAMP,
            revoked_by INTEGER,
            revoke_reason TEXT
        )
        """,
        (),
    ),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scope VARCHAR(50)", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS status VARCHAR(20) DEFAULT 'active'", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS key_id VARCHAR(32)", ()),
    ("ALTER TABLE api_keys ALTER COLUMN key_hash TYPE TEXT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS metadata JSONB", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS rotated_from INTEGER REFERENCES api_keys(id)", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS rotated_to INTEGER REFERENCES api_keys(id)", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMP", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS revoked_by INTEGER", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS revoke_reason TEXT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS suspended_at TIMESTAMPTZ", ()),
    # Virtual key fields
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS is_virtual BOOLEAN DEFAULT FALSE", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS parent_key_id INTEGER REFERENCES api_keys(id)", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS org_id INTEGER REFERENCES organizations(id) ON DELETE SET NULL", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS team_id INTEGER REFERENCES teams(id) ON DELETE SET NULL", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_budget_day_tokens BIGINT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_budget_month_tokens BIGINT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_budget_day_usd DOUBLE PRECISION", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_budget_month_usd DOUBLE PRECISION", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_allowed_endpoints TEXT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_allowed_providers TEXT", ()),
    ("ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS llm_allowed_models TEXT", ()),
    # Helpful indexes
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys(key_hash)", ()),
    ("CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_key_id ON api_keys(key_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_status ON api_keys(status)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_expires_at ON api_keys(expires_at)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_virtual ON api_keys(is_virtual)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_org ON api_keys(org_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_keys_team ON api_keys(team_id)", ()),
    # Audit log
    (
        """
        CREATE TABLE IF NOT EXISTS api_key_audit_log (
            id SERIAL PRIMARY KEY,
            api_key_id INTEGER NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
            action VARCHAR(50) NOT NULL,
            user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            ip_address VARCHAR(45),
            user_agent TEXT,
            details JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_api_key_audit_log_api_key_id ON api_key_audit_log(api_key_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_api_key_audit_log_created_at ON api_key_audit_log(created_at)", ()),
]

_CREATE_USER_PROVIDER_SECRETS = [
    (
        """
        CREATE TABLE IF NOT EXISTS user_provider_secrets (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            provider TEXT NOT NULL,
            encrypted_blob TEXT NOT NULL,
            key_hint TEXT,
            metadata TEXT,
            created_by INTEGER,
            updated_by INTEGER,
            revoked_by INTEGER,
            revoked_at TIMESTAMP WITH TIME ZONE,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            last_used_at TIMESTAMP WITH TIME ZONE,
            CONSTRAINT uq_user_provider_secrets UNIQUE (user_id, provider)
        )
        """,
        (),
    ),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS encrypted_blob TEXT", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS key_hint TEXT", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS metadata TEXT", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS created_by INTEGER", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS updated_by INTEGER", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS revoked_by INTEGER", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMP WITH TIME ZONE", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE user_provider_secrets ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMP WITH TIME ZONE", ()),
    ("CREATE INDEX IF NOT EXISTS idx_user_provider_secrets_user_id ON user_provider_secrets(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_user_provider_secrets_provider ON user_provider_secrets(provider)", ()),
]

_CREATE_ORG_PROVIDER_SECRETS = [
    (
        """
        CREATE TABLE IF NOT EXISTS org_provider_secrets (
            id SERIAL PRIMARY KEY,
            scope_type TEXT NOT NULL,
            scope_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            encrypted_blob TEXT NOT NULL,
            key_hint TEXT,
            metadata TEXT,
            created_by INTEGER,
            updated_by INTEGER,
            revoked_by INTEGER,
            revoked_at TIMESTAMP WITH TIME ZONE,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            last_used_at TIMESTAMP WITH TIME ZONE,
            CONSTRAINT uq_org_provider_secrets UNIQUE (scope_type, scope_id, provider)
        )
        """,
        (),
    ),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS encrypted_blob TEXT", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS key_hint TEXT", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS metadata TEXT", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS created_by INTEGER", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS updated_by INTEGER", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS revoked_by INTEGER", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMP WITH TIME ZONE", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE org_provider_secrets ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMP WITH TIME ZONE", ()),
    ("CREATE INDEX IF NOT EXISTS idx_org_provider_secrets_scope ON org_provider_secrets(scope_type, scope_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_org_provider_secrets_provider ON org_provider_secrets(provider)", ()),
]

_CREATE_IDENTITY_PROVIDERS = [
    (
        """
        CREATE TABLE IF NOT EXISTS identity_providers (
            id SERIAL PRIMARY KEY,
            slug TEXT NOT NULL,
            provider_type TEXT NOT NULL DEFAULT 'oidc',
            owner_scope_type TEXT NOT NULL DEFAULT 'global',
            owner_scope_id INTEGER NULL,
            enabled BOOLEAN NOT NULL DEFAULT FALSE,
            display_name TEXT NULL,
            issuer TEXT NOT NULL,
            discovery_url TEXT NULL,
            authorization_url TEXT NULL,
            token_url TEXT NULL,
            jwks_url TEXT NULL,
            client_id TEXT NULL,
            client_secret_ref TEXT NULL,
            claim_mapping_json TEXT NOT NULL DEFAULT '{}',
            provisioning_policy_json TEXT NOT NULL DEFAULT '{}',
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS provider_type TEXT NOT NULL DEFAULT 'oidc'", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS owner_scope_type TEXT NOT NULL DEFAULT 'global'", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS owner_scope_id INTEGER", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS enabled BOOLEAN NOT NULL DEFAULT FALSE", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS display_name TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS issuer TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS discovery_url TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS authorization_url TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS token_url TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS jwks_url TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS client_id TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS client_secret_ref TEXT", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS claim_mapping_json TEXT NOT NULL DEFAULT '{}'", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS provisioning_policy_json TEXT NOT NULL DEFAULT '{}'", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS created_by INTEGER", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS updated_by INTEGER", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE identity_providers ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    (
        "CREATE INDEX IF NOT EXISTS idx_identity_providers_scope "
        "ON identity_providers(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_identity_providers_enabled "
        "ON identity_providers(enabled)",
        (),
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_identity_providers_scope_slug "
        "ON identity_providers(slug, owner_scope_type, COALESCE(owner_scope_id, 0))",
        (),
    ),
]

_CREATE_FEDERATED_IDENTITIES = [
    (
        """
        CREATE TABLE IF NOT EXISTS federated_identities (
            id SERIAL PRIMARY KEY,
            identity_provider_id INTEGER NOT NULL REFERENCES identity_providers(id) ON DELETE CASCADE,
            external_subject TEXT NOT NULL,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            external_username TEXT NULL,
            external_email TEXT NULL,
            last_claims_hash TEXT NULL,
            last_seen_at TIMESTAMPTZ NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS external_username TEXT", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS external_email TEXT", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS last_claims_hash TEXT", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMPTZ", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE federated_identities ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_federated_identities_provider_subject "
        "ON federated_identities(identity_provider_id, external_subject)",
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_federated_identities_user_id ON federated_identities(user_id)", ()),
    (
        "CREATE INDEX IF NOT EXISTS idx_federated_identities_provider_id "
        "ON federated_identities(identity_provider_id)",
        (),
    ),
]

_CREATE_SECRET_BACKENDS = [
    (
        """
        CREATE TABLE IF NOT EXISTS secret_backends (
            name TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'enabled',
            capabilities_json TEXT NOT NULL DEFAULT '{}',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS display_name TEXT", ()),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'enabled'", ()),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS capabilities_json TEXT NOT NULL DEFAULT '{}'", ()),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS metadata_json TEXT NOT NULL DEFAULT '{}'", ()),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE secret_backends ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("CREATE INDEX IF NOT EXISTS idx_secret_backends_status ON secret_backends(status)", ()),
]

_CREATE_MANAGED_SECRET_REFS = [
    (
        """
        CREATE TABLE IF NOT EXISTS managed_secret_refs (
            id SERIAL PRIMARY KEY,
            backend_name TEXT NOT NULL REFERENCES secret_backends(name) ON DELETE RESTRICT,
            owner_scope_type TEXT NOT NULL,
            owner_scope_id INTEGER NOT NULL,
            provider_key TEXT NOT NULL,
            backend_ref TEXT NULL,
            display_name TEXT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            last_resolved_at TIMESTAMPTZ NULL,
            expires_at TIMESTAMPTZ NULL,
            created_by INTEGER NULL,
            updated_by INTEGER NULL,
            revoked_by INTEGER NULL,
            revoked_at TIMESTAMPTZ NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS backend_ref TEXT", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS display_name TEXT", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS metadata_json TEXT NOT NULL DEFAULT '{}'", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS last_resolved_at TIMESTAMPTZ", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS created_by INTEGER", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS updated_by INTEGER", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS revoked_by INTEGER", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMPTZ", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE managed_secret_refs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_managed_secret_refs_scope_provider "
        "ON managed_secret_refs(backend_name, owner_scope_type, owner_scope_id, provider_key)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_managed_secret_refs_scope "
        "ON managed_secret_refs(owner_scope_type, owner_scope_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_managed_secret_refs_status "
        "ON managed_secret_refs(status)",
        (),
    ),
]

_CREATE_FEDERATED_MANAGED_GRANTS = [
    (
        """
        CREATE TABLE IF NOT EXISTS federated_managed_grants (
            id SERIAL PRIMARY KEY,
            identity_provider_id INTEGER NOT NULL REFERENCES identity_providers(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            grant_kind TEXT NOT NULL,
            target_ref TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE federated_managed_grants ADD COLUMN IF NOT EXISTS grant_kind TEXT NOT NULL DEFAULT 'org'", ()),
    ("ALTER TABLE federated_managed_grants ADD COLUMN IF NOT EXISTS target_ref TEXT NOT NULL DEFAULT ''", ()),
    ("ALTER TABLE federated_managed_grants ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE federated_managed_grants ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP", ()),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_federated_managed_grants_target "
        "ON federated_managed_grants(identity_provider_id, user_id, grant_kind, target_ref)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_federated_managed_grants_user_id "
        "ON federated_managed_grants(user_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_federated_managed_grants_provider_id "
        "ON federated_managed_grants(identity_provider_id)",
        (),
    ),
]

_CREATE_BYOK_OAUTH_STATE = [
    (
        """
        CREATE TABLE IF NOT EXISTS byok_oauth_state (
            state TEXT NOT NULL,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            provider TEXT NOT NULL,
            auth_session_id TEXT NOT NULL,
            redirect_uri TEXT NOT NULL,
            pkce_verifier_encrypted TEXT NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP WITH TIME ZONE NOT NULL,
            consumed_at TIMESTAMP WITH TIME ZONE,
            return_path TEXT,
            PRIMARY KEY (state, user_id)
        )
        """,
        (),
    ),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS provider TEXT", ()),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS auth_session_id TEXT", ()),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS redirect_uri TEXT", ()),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS pkce_verifier_encrypted TEXT", ()),
    (
        "ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS created_at "
        "TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP",
        (),
    ),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP WITH TIME ZONE", ()),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS consumed_at TIMESTAMP WITH TIME ZONE", ()),
    ("ALTER TABLE byok_oauth_state ADD COLUMN IF NOT EXISTS return_path TEXT", ()),
    (
        "CREATE INDEX IF NOT EXISTS idx_byok_oauth_state_provider_expires "
        "ON byok_oauth_state(provider, expires_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_byok_oauth_state_user_provider_consumed "
        "ON byok_oauth_state(user_id, provider, consumed_at)",
        (),
    ),
]

_CREATE_LLM_PROVIDER_OVERRIDES = [
    (
        """
        CREATE TABLE IF NOT EXISTS llm_provider_overrides (
            provider TEXT PRIMARY KEY,
            is_enabled BOOLEAN,
            allowed_models TEXT,
            config_json TEXT,
            secret_blob TEXT,
            api_key_hint TEXT,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS is_enabled BOOLEAN", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS allowed_models TEXT", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS denied_models TEXT", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS config_json TEXT", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS secret_blob TEXT", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS api_key_hint TEXT", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("ALTER TABLE llm_provider_overrides ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_provider_overrides_enabled ON llm_provider_overrides(is_enabled)", ()),
]


_CREATE_USAGE_TABLES = [
    (USAGE_ROLLUP_RETENTION_DDL, ()),
    # usage_log + usage_daily
    (
        """
        CREATE TABLE IF NOT EXISTS usage_log (
            id SERIAL PRIMARY KEY,
            ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            key_id INTEGER REFERENCES api_keys(id) ON DELETE SET NULL,
            endpoint TEXT,
            status INTEGER,
            latency_ms INTEGER,
            bytes BIGINT,
            bytes_in BIGINT,
            meta JSONB,
            request_id TEXT
        )
        """,
        (),
    ),
    ("ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS request_id TEXT", ()),
    ("ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS bytes_in BIGINT", ()),
    ("CREATE INDEX IF NOT EXISTS idx_usage_log_ts ON usage_log(ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_usage_log_user ON usage_log(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_usage_log_status ON usage_log(status)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_usage_log_endpoint ON usage_log(endpoint)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_usage_log_request_id ON usage_log(request_id)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS usage_daily (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            day DATE NOT NULL,
            requests INTEGER DEFAULT 0,
            errors INTEGER DEFAULT 0,
            bytes_total BIGINT DEFAULT 0,
            bytes_in_total BIGINT DEFAULT 0,
            latency_avg_ms DOUBLE PRECISION,
            PRIMARY KEY (user_id, day)
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_usage_daily_day_user ON usage_daily(day, user_id)", ()),
    ("ALTER TABLE usage_daily ADD COLUMN IF NOT EXISTS bytes_in_total BIGINT", ()),
    (ADD_POSTGRES_LATENCY_SAMPLES, ()),
    # llm_usage_log + llm_usage_daily
    (
        """
        CREATE TABLE IF NOT EXISTS llm_usage_log (
            id SERIAL PRIMARY KEY,
            ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            key_id INTEGER REFERENCES api_keys(id) ON DELETE SET NULL,
            endpoint TEXT,
            operation TEXT,
            provider TEXT,
            model TEXT,
            status INTEGER,
            latency_ms INTEGER,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            prompt_cost_usd DOUBLE PRECISION,
            completion_cost_usd DOUBLE PRECISION,
            total_cost_usd DOUBLE PRECISION,
            currency TEXT DEFAULT 'USD',
            estimated BOOLEAN DEFAULT FALSE,
            request_id TEXT,
            remote_ip TEXT,
            user_agent TEXT,
            token_name TEXT,
            conversation_id TEXT,
            cached_input_tokens INTEGER,
            cache_write_input_tokens INTEGER,
            cache_read_input_tokens INTEGER,
            billable_input_tokens INTEGER,
            reasoning_tokens INTEGER,
            choice_count INTEGER,
            estimate_source TEXT,
            prompt_fingerprint TEXT,
            prompt_fingerprint_version TEXT,
            world_book_fingerprint TEXT,
            raw_usage_metadata_json TEXT,
            credential_source TEXT
        )
        """,
        (),
    ),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS remote_ip TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS user_agent TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS token_name TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS conversation_id TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS cached_input_tokens INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS cache_write_input_tokens INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS cache_read_input_tokens INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS billable_input_tokens INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS reasoning_tokens INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS choice_count INTEGER", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS estimate_source TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS prompt_fingerprint TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS prompt_fingerprint_version TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS world_book_fingerprint TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS raw_usage_metadata_json TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS credential_source TEXT", ()),
    ("ALTER TABLE llm_usage_log ADD COLUMN IF NOT EXISTS billing_org_id BIGINT", ()),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_llm_usage_mcp_execution "
        "ON llm_usage_log(request_id) "
        "WHERE operation = 'mcp_model_completion' AND request_id IS NOT NULL",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS provider_usage_scope_locks (
            billing_scope_type TEXT NOT NULL CHECK (billing_scope_type IN ('user', 'team', 'org')),
            billing_scope_id BIGINT NOT NULL CHECK (billing_scope_id > 0),
            PRIMARY KEY (billing_scope_type, billing_scope_id)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS provider_usage_reservations (
            execution_id TEXT PRIMARY KEY CHECK (execution_id ~ '^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'),
            insertion_owner TEXT,
            user_id BIGINT NOT NULL CHECK (user_id > 0),
            active_team_id BIGINT CHECK (active_team_id IS NULL OR active_team_id > 0),
            active_organization_id BIGINT CHECK (active_organization_id IS NULL OR active_organization_id > 0),
            billing_scope_type TEXT NOT NULL CHECK (billing_scope_type IN ('user', 'team', 'org')),
            billing_scope_id BIGINT NOT NULL CHECK (billing_scope_id > 0),
            provider TEXT NOT NULL CHECK (length(trim(provider)) > 0),
            model TEXT NOT NULL CHECK (length(trim(model)) > 0),
            credential_source TEXT CHECK (
                credential_source IS NULL
                OR credential_source IN ('user', 'team', 'org', 'server_default', 'user_unmetered')
            ),
            reserved_input_tokens BIGINT NOT NULL CHECK (reserved_input_tokens >= 0),
            reserved_output_tokens BIGINT NOT NULL CHECK (reserved_output_tokens >= 0),
            reserved_cost_units BIGINT NOT NULL CHECK (reserved_cost_units >= 0),
            actual_input_tokens BIGINT CHECK (actual_input_tokens IS NULL OR actual_input_tokens BETWEEN 0 AND reserved_input_tokens),
            actual_output_tokens BIGINT CHECK (actual_output_tokens IS NULL OR actual_output_tokens BETWEEN 0 AND reserved_output_tokens),
            actual_cost_units BIGINT CHECK (actual_cost_units IS NULL OR actual_cost_units BETWEEN 0 AND reserved_cost_units),
            state TEXT NOT NULL CHECK (state IN ('reserved', 'dispatched', 'ambiguous', 'reconciled', 'released')),
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            dispatched_at TIMESTAMPTZ,
            resolved_at TIMESTAMPTZ,
            CHECK (reserved_input_tokens <= 9223372036854775807 - reserved_output_tokens),
            CHECK (
                (active_organization_id IS NOT NULL AND billing_scope_type = 'org' AND billing_scope_id = active_organization_id)
                OR (active_organization_id IS NULL AND active_team_id IS NOT NULL AND billing_scope_type = 'team' AND billing_scope_id = active_team_id)
                OR (active_organization_id IS NULL AND active_team_id IS NULL AND billing_scope_type = 'user' AND billing_scope_id = user_id)
            ),
            CHECK (
                (state = 'reconciled' AND actual_input_tokens IS NOT NULL AND actual_output_tokens IS NOT NULL AND actual_cost_units IS NOT NULL)
                OR (state != 'reconciled' AND actual_input_tokens IS NULL AND actual_output_tokens IS NULL AND actual_cost_units IS NULL)
            ),
            CHECK ((state IN ('released', 'reconciled') AND resolved_at IS NOT NULL) OR (state NOT IN ('released', 'reconciled') AND resolved_at IS NULL)),
            CHECK ((state IN ('reserved', 'released') AND dispatched_at IS NULL) OR (state NOT IN ('reserved', 'released') AND dispatched_at IS NOT NULL))
        )
        """,
        (),
    ),
    (
        "ALTER TABLE provider_usage_reservations ADD COLUMN IF NOT EXISTS insertion_owner TEXT",
        (),
    ),
    (
        "ALTER TABLE provider_usage_reservations ADD COLUMN IF NOT EXISTS credential_source TEXT "
        "CHECK (credential_source IS NULL "
        "OR credential_source IN ('user', 'team', 'org', 'server_default', 'user_unmetered'))",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_provider_usage_reservations_scope "
        "ON provider_usage_reservations(billing_scope_type, billing_scope_id, state)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_provider_usage_reservations_user_state "
        "ON provider_usage_reservations(user_id, state)",
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_ts ON llm_usage_log(ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_user ON llm_usage_log(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_user_ts ON llm_usage_log(user_id, ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_provider_model ON llm_usage_log(provider, model)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_op_ts ON llm_usage_log(operation, ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_key_ts ON llm_usage_log(key_id, ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_operation ON llm_usage_log(operation)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_remote_ip_ts ON llm_usage_log(remote_ip, ts)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_llm_usage_log_token_name_ts ON llm_usage_log(token_name, ts)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS llm_usage_daily (
            day DATE NOT NULL,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            operation TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            requests INTEGER DEFAULT 0,
            errors INTEGER DEFAULT 0,
            input_tokens BIGINT DEFAULT 0,
            output_tokens BIGINT DEFAULT 0,
            total_tokens BIGINT DEFAULT 0,
            total_cost_usd DOUBLE PRECISION DEFAULT 0.0,
            latency_avg_ms DOUBLE PRECISION,
            PRIMARY KEY (day, user_id, operation, provider, model)
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_llm_usage_daily_day_user_op_prov_model ON llm_usage_daily(day, user_id, operation, provider, model)",
        (),
    ),
    # org/team role permissions (scoped RBAC)
    (
        """
        CREATE TABLE IF NOT EXISTS org_role_permissions (
            org_role TEXT NOT NULL,
            permission_id INTEGER NOT NULL REFERENCES permissions(id) ON DELETE CASCADE,
            PRIMARY KEY (org_role, permission_id),
            CHECK (org_role IN ('owner', 'admin', 'lead', 'member'))
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_role_permissions_permission_id ON org_role_permissions(permission_id)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS team_role_permissions (
            team_role TEXT NOT NULL,
            permission_id INTEGER NOT NULL REFERENCES permissions(id) ON DELETE CASCADE,
            PRIMARY KEY (team_role, permission_id),
            CHECK (team_role IN ('owner', 'admin', 'lead', 'member'))
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_team_role_permissions_permission_id ON team_role_permissions(permission_id)", ()),
    (
        """
        INSERT INTO org_role_permissions (org_role, permission_id)
        SELECT 'owner', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'admin'
        ON CONFLICT (org_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO org_role_permissions (org_role, permission_id)
        SELECT 'admin', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'admin'
        ON CONFLICT (org_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO org_role_permissions (org_role, permission_id)
        SELECT 'lead', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'reviewer'
        ON CONFLICT (org_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO org_role_permissions (org_role, permission_id)
        SELECT 'member', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'user'
        ON CONFLICT (org_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO team_role_permissions (team_role, permission_id)
        SELECT 'owner', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'admin'
        ON CONFLICT (team_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO team_role_permissions (team_role, permission_id)
        SELECT 'admin', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'admin'
        ON CONFLICT (team_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO team_role_permissions (team_role, permission_id)
        SELECT 'lead', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'reviewer'
        ON CONFLICT (team_role, permission_id) DO NOTHING
        """,
        (),
    ),
    (
        """
        INSERT INTO team_role_permissions (team_role, permission_id)
        SELECT 'member', rp.permission_id
        FROM role_permissions rp
        JOIN roles r ON r.id = rp.role_id
        WHERE r.name = 'user'
        ON CONFLICT (team_role, permission_id) DO NOTHING
        """,
        (),
    ),
]


_CREATE_VK_COUNTERS = [
    (
        """
        CREATE TABLE IF NOT EXISTS vk_jwt_counters (
            jti TEXT NOT NULL,
            counter_type TEXT NOT NULL,
            count BIGINT DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (jti, counter_type)
        )
        """,
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS vk_api_key_counters (
            api_key_id INTEGER NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
            counter_type TEXT NOT NULL,
            count BIGINT DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (api_key_id, counter_type)
        )
        """,
        (),
    ),
]


_CREATE_GENERATED_FILES_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS generated_files (
            id SERIAL PRIMARY KEY,
            uuid TEXT UNIQUE NOT NULL,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            org_id INTEGER REFERENCES organizations(id) ON DELETE SET NULL,
            team_id INTEGER REFERENCES teams(id) ON DELETE SET NULL,
            filename TEXT NOT NULL,
            original_filename TEXT,
            storage_path TEXT NOT NULL,
            mime_type TEXT,
            file_size_bytes BIGINT NOT NULL DEFAULT 0,
            checksum TEXT,
            file_category TEXT NOT NULL,
            source_feature TEXT NOT NULL,
            source_ref TEXT,
            folder_tag TEXT,
            tags JSONB,
            is_transient BOOLEAN DEFAULT FALSE,
            expires_at TIMESTAMP,
            retention_policy TEXT DEFAULT 'user_default',
            is_deleted BOOLEAN DEFAULT FALSE,
            deleted_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            accessed_at TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_user_id ON generated_files(user_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_org_id ON generated_files(org_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_team_id ON generated_files(team_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_uuid ON generated_files(uuid)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_category ON generated_files(file_category)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_source_feature ON generated_files(source_feature)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_folder_tag ON generated_files(folder_tag)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_is_deleted ON generated_files(is_deleted)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_expires_at ON generated_files(expires_at)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_generated_files_created_at ON generated_files(created_at)", ()),
    (
        "CREATE INDEX IF NOT EXISTS idx_generated_files_user_category "
        "ON generated_files(user_id, file_category, is_deleted)",
        (),
    ),
]

_CREATE_ORG_STT_SETTINGS = [
    (
        """
        CREATE TABLE IF NOT EXISTS org_stt_settings (
            org_id INTEGER PRIMARY KEY REFERENCES organizations(id) ON DELETE CASCADE,
            delete_audio_after_success BOOLEAN NOT NULL DEFAULT TRUE,
            audio_retention_hours DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            redact_pii BOOLEAN NOT NULL DEFAULT FALSE,
            allow_unredacted_partials BOOLEAN NOT NULL DEFAULT FALSE,
            redact_categories_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            updated_by INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_org_stt_settings_updated_by ON org_stt_settings(updated_by)", ()),
]

_CREATE_DATA_SUBJECT_REQUESTS_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS public.data_subject_requests (
            id SERIAL PRIMARY KEY,
            client_request_id TEXT NOT NULL UNIQUE,
            requester_identifier TEXT NOT NULL,
            resolved_user_id INTEGER NULL REFERENCES public.users(id) ON DELETE SET NULL,
            request_type TEXT NOT NULL,
            status TEXT NOT NULL,
            selected_categories JSONB NOT NULL DEFAULT '[]'::jsonb,
            preview_summary JSONB NOT NULL DEFAULT '[]'::jsonb,
            coverage_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            requested_by_user_id INTEGER NULL REFERENCES public.users(id) ON DELETE SET NULL,
            requested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            notes TEXT NULL
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_data_subject_requests_requester "
        "ON public.data_subject_requests(requester_identifier)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_data_subject_requests_resolved_user "
        "ON public.data_subject_requests(resolved_user_id)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_data_subject_requests_type "
        "ON public.data_subject_requests(request_type)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_data_subject_requests_status "
        "ON public.data_subject_requests(status)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_data_subject_requests_requested_at "
        "ON public.data_subject_requests(requested_at)",
        (),
    ),
]


_CREATE_ADMIN_MONITORING_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS admin_alert_rules (
            id SERIAL PRIMARY KEY,
            metric TEXT NOT NULL,
            operator TEXT NOT NULL,
            threshold DOUBLE PRECISION NOT NULL,
            duration_minutes INTEGER NOT NULL,
            severity TEXT NOT NULL,
            enabled BOOLEAN DEFAULT TRUE,
            created_by_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            updated_by_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_rules_created_at "
        "ON admin_alert_rules(created_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_rules_metric_enabled "
        "ON admin_alert_rules(metric, enabled)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS admin_alert_state (
            alert_identity TEXT PRIMARY KEY,
            assigned_to_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            snoozed_until TIMESTAMPTZ NULL,
            escalated_severity TEXT NULL,
            acknowledged_at TIMESTAMPTZ NULL,
            dismissed_at TIMESTAMPTZ NULL,
            updated_by_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_state_updated_at "
        "ON admin_alert_state(updated_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_state_assigned_user "
        "ON admin_alert_state(assigned_to_user_id)",
        (),
    ),
    (
        """
        CREATE TABLE IF NOT EXISTS admin_alert_events (
            id SERIAL PRIMARY KEY,
            alert_identity TEXT NOT NULL,
            action TEXT NOT NULL,
            actor_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            details_json TEXT NULL,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_events_identity_created "
        "ON admin_alert_events(alert_identity, created_at DESC)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_admin_alert_events_created_at "
        "ON admin_alert_events(created_at DESC)",
        (),
    ),
]

_CREATE_BACKUP_SCHEDULES_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS backup_schedules (
            id TEXT PRIMARY KEY,
            dataset TEXT NOT NULL,
            target_user_id INTEGER NULL,
            target_scope_key TEXT NOT NULL,
            frequency TEXT NOT NULL,
            time_of_day TEXT NOT NULL,
            timezone TEXT NOT NULL,
            anchor_day_of_week INTEGER NULL,
            anchor_day_of_month INTEGER NULL,
            retention_count INTEGER NOT NULL,
            is_paused BOOLEAN NOT NULL DEFAULT FALSE,
            created_by_user_id INTEGER NULL,
            updated_by_user_id INTEGER NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            next_run_at TIMESTAMPTZ NULL,
            last_run_at TIMESTAMPTZ NULL,
            last_status TEXT NULL,
            last_job_id TEXT NULL,
            last_error TEXT NULL,
            deleted_at TIMESTAMPTZ NULL
        )
        """,
        (),
    ),
    (
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_backup_schedules_target_scope_active
        ON backup_schedules(target_scope_key)
        WHERE deleted_at IS NULL
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_backup_schedules_next_run_at ON backup_schedules(next_run_at)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_backup_schedules_deleted_at ON backup_schedules(deleted_at)", ()),
    (
        """
        CREATE TABLE IF NOT EXISTS backup_schedule_runs (
            id TEXT PRIMARY KEY,
            schedule_id TEXT NOT NULL REFERENCES backup_schedules(id) ON DELETE CASCADE,
            scheduled_for TIMESTAMPTZ NOT NULL,
            run_slot_key TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL,
            job_id TEXT NULL,
            error TEXT NULL,
            enqueued_at TIMESTAMPTZ NULL,
            started_at TIMESTAMPTZ NULL,
            completed_at TIMESTAMPTZ NULL
        )
        """,
        (),
    ),
    ("CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_schedule_id ON backup_schedule_runs(schedule_id)", ()),
    ("CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_scheduled_for ON backup_schedule_runs(scheduled_for)", ()),
]

_CREATE_MAINTENANCE_ROTATION_RUNS_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS maintenance_rotation_runs (
            id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            status TEXT NOT NULL,
            domain TEXT NULL,
            queue TEXT NULL,
            job_type TEXT NULL,
            fields_json TEXT NOT NULL,
            "limit" INTEGER NULL,
            affected_count INTEGER NULL,
            requested_by_user_id INTEGER NULL,
            requested_by_label TEXT NULL,
            confirmation_recorded BOOLEAN NOT NULL DEFAULT FALSE,
            job_id TEXT NULL,
            scope_summary TEXT NOT NULL,
            key_source TEXT NOT NULL,
            error_message TEXT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            started_at TIMESTAMPTZ NULL,
            completed_at TIMESTAMPTZ NULL
        )
        """,
        (),
    ),
    (
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_maintenance_rotation_runs_active_execute
        ON maintenance_rotation_runs(mode)
        WHERE mode = 'execute' AND status IN ('queued', 'running')
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_maintenance_rotation_runs_created_at "
        "ON maintenance_rotation_runs(created_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_maintenance_rotation_runs_status "
        "ON maintenance_rotation_runs(status)",
        (),
    ),
]

_CREATE_BYOK_VALIDATION_RUNS_TABLES = [
    (
        """
        CREATE TABLE IF NOT EXISTS byok_validation_runs (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            org_id INTEGER NULL,
            provider TEXT NULL,
            keys_checked INTEGER NULL,
            valid_count INTEGER NULL,
            invalid_count INTEGER NULL,
            error_count INTEGER NULL,
            requested_by_user_id INTEGER NULL,
            requested_by_label TEXT NULL,
            job_id TEXT NULL,
            scope_summary TEXT NOT NULL,
            error_message TEXT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            started_at TIMESTAMPTZ NULL,
            completed_at TIMESTAMPTZ NULL
        )
        """,
        (),
    ),
    (
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_byok_validation_runs_active
        ON byok_validation_runs((1))
        WHERE status IN ('queued', 'running')
        """,
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_byok_validation_runs_created_at "
        "ON byok_validation_runs(created_at)",
        (),
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_byok_validation_runs_status "
        "ON byok_validation_runs(status)",
        (),
    ),
]


async def ensure_tool_catalogs_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure tool catalogs tables exist on PostgreSQL backends.

    Returns True if ensured (or not needed), False if skipped due to non-PG backend.
    """
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False  # not postgres
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"PG ensure authnz core tables before tool catalogs failed: {exc}")
        for sql, params in _CREATE_TOOL_CATALOGS:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                # Continue attempting subsequent statements; log and surface at the end
                logger.debug(f"PG ensure tool catalogs DDL failed: {exc}")
        logger.info("Ensured PostgreSQL tool catalogs tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL tool catalogs tables: {exc}")
        return False


async def ensure_backup_schedules_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure backup schedule tables exist on PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"PG ensure authnz core tables before backup schedules failed: {exc}")
        for sql, params in _CREATE_BACKUP_SCHEDULES_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure backup schedules DDL failed: {exc}")
        logger.info("Ensured PostgreSQL backup schedule tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL backup schedule tables: {exc}")
        return False


async def ensure_maintenance_rotation_runs_table_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure maintenance rotation run tables exist on PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                f"PG ensure authnz core tables before maintenance rotation runs failed: {exc}"
            )
        for sql, params in _CREATE_MAINTENANCE_ROTATION_RUNS_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure maintenance rotation run DDL failed: {exc}")
        logger.info("Ensured PostgreSQL maintenance rotation runs table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL maintenance rotation runs table: {exc}")
        return False


async def ensure_byok_validation_runs_table_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure BYOK validation run tables exist on PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                f"PG ensure authnz core tables before BYOK validation runs failed: {exc}"
            )
        for sql, params in _CREATE_BYOK_VALIDATION_RUNS_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure BYOK validation run DDL failed: {exc}")
        await ensure_provider_policy(db_pool, "byok_validation_runs")
        logger.info("Ensured PostgreSQL BYOK validation runs table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL BYOK validation runs table: {exc}")
        return False


CANONICAL_ADMIN_WEBHOOK_POSTGRES_DDL = (
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_sequences (
        name TEXT PRIMARY KEY CHECK (char_length(name) BETWEEN 1 AND 64),
        next_value BIGINT NOT NULL CHECK (next_value BETWEEN 1 AND 9223372036854775807)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_registrations (
        id BIGINT PRIMARY KEY CHECK (id BETWEEN 1 AND 9223372036854775807),
        description TEXT NOT NULL DEFAULT '' CHECK (char_length(description) <= 500),
        target_ciphertext_json TEXT NOT NULL CHECK (
            jsonb_typeof(target_ciphertext_json::jsonb) = 'object'
            AND octet_length(target_ciphertext_json) <= 8192
        ),
        target_key_id TEXT NOT NULL CHECK (char_length(target_key_id) BETWEEN 1 AND 128),
        target_hostname TEXT NOT NULL CHECK (char_length(target_hostname) BETWEEN 1 AND 253),
        target_display TEXT NOT NULL CHECK (octet_length(target_display) BETWEEN 1 AND 512),
        event_types_json TEXT NOT NULL CHECK (
            jsonb_typeof(event_types_json::jsonb) = 'array'
            AND octet_length(event_types_json) BETWEEN 2 AND 4096
        ),
        active BOOLEAN NOT NULL DEFAULT FALSE,
        timeout_seconds INTEGER NOT NULL DEFAULT 10 CHECK (timeout_seconds BETWEEN 1 AND 30),
        delivery_config_version BIGINT NOT NULL DEFAULT 1 CHECK (delivery_config_version >= 1),
        target_version BIGINT NOT NULL DEFAULT 1 CHECK (target_version >= 1),
        secret_ciphertext_json TEXT NOT NULL CHECK (
            jsonb_typeof(secret_ciphertext_json::jsonb) = 'object'
            AND octet_length(secret_ciphertext_json) <= 8192
        ),
        secret_key_id TEXT NOT NULL CHECK (char_length(secret_key_id) BETWEEN 1 AND 128),
        secret_version BIGINT NOT NULL DEFAULT 1 CHECK (secret_version >= 1),
        secret_rotation_required BOOLEAN NOT NULL DEFAULT FALSE,
        revision BIGINT NOT NULL DEFAULT 1 CHECK (revision >= 1),
        created_by_user_id BIGINT NOT NULL CHECK (created_by_user_id >= 1),
        updated_by_user_id BIGINT NOT NULL CHECK (updated_by_user_id >= 1),
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        deleted_at TIMESTAMPTZ,
        deleted_by_user_id BIGINT CHECK (deleted_by_user_id IS NULL OR deleted_by_user_id >= 1),
        CHECK (
            (deleted_at IS NULL AND deleted_by_user_id IS NULL)
            OR (deleted_at IS NOT NULL AND deleted_by_user_id IS NOT NULL)
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_events (
        id TEXT PRIMARY KEY CHECK (char_length(id) BETWEEN 1 AND 128),
        event_type TEXT NOT NULL CHECK (char_length(event_type) BETWEEN 1 AND 64),
        api_version TEXT NOT NULL CHECK (char_length(api_version) BETWEEN 1 AND 32),
        source_kind TEXT NOT NULL CHECK (source_kind IN ('aggregate', 'command')),
        aggregate_type TEXT CHECK (aggregate_type IS NULL OR char_length(aggregate_type) BETWEEN 1 AND 64),
        aggregate_id TEXT CHECK (aggregate_id IS NULL OR char_length(aggregate_id) BETWEEN 1 AND 255),
        aggregate_version TEXT CHECK (aggregate_version IS NULL OR char_length(aggregate_version) BETWEEN 1 AND 255),
        source_command_id TEXT CHECK (source_command_id IS NULL OR char_length(source_command_id) BETWEEN 1 AND 255),
        source_component TEXT NOT NULL CHECK (char_length(source_component) BETWEEN 1 AND 64),
        source_request_id TEXT CHECK (source_request_id IS NULL OR char_length(source_request_id) BETWEEN 1 AND 128),
        body_ciphertext_json TEXT NOT NULL CHECK (
            jsonb_typeof(body_ciphertext_json::jsonb) = 'object'
            AND octet_length(body_ciphertext_json) <= 131072
        ),
        body_key_id TEXT NOT NULL CHECK (char_length(body_key_id) BETWEEN 1 AND 128),
        body_size_bytes INTEGER NOT NULL CHECK (body_size_bytes BETWEEN 0 AND 65536),
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CHECK (
            (
                source_kind = 'aggregate'
                AND aggregate_type IS NOT NULL
                AND aggregate_id IS NOT NULL
                AND aggregate_version IS NOT NULL
                AND source_command_id IS NULL
            )
            OR (
                source_kind = 'command'
                AND aggregate_type IS NULL
                AND aggregate_id IS NULL
                AND aggregate_version IS NULL
                AND source_command_id IS NOT NULL
            )
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_deliveries (
        id TEXT PRIMARY KEY CHECK (char_length(id) BETWEEN 1 AND 128),
        event_id TEXT NOT NULL REFERENCES admin_webhook_events(id) ON DELETE RESTRICT,
        webhook_id BIGINT NOT NULL REFERENCES admin_webhook_registrations(id) ON DELETE RESTRICT,
        kind TEXT NOT NULL CHECK (kind IN ('automatic', 'manual', 'test')),
        delivery_config_version BIGINT NOT NULL CHECK (delivery_config_version >= 1),
        secret_version BIGINT NOT NULL CHECK (secret_version >= 1),
        jobs_job_id TEXT CHECK (jobs_job_id IS NULL OR char_length(jobs_job_id) BETWEEN 1 AND 255),
        enqueue_claim_token TEXT CHECK (enqueue_claim_token IS NULL OR char_length(enqueue_claim_token) BETWEEN 1 AND 255),
        enqueue_claim_expires_at TIMESTAMPTZ,
        state TEXT NOT NULL CHECK (
            state IN (
                'pending', 'enqueue_claimed', 'queued', 'processing',
                'retry_wait', 'succeeded', 'dead', 'canceled', 'superseded'
            )
        ),
        attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count BETWEEN 0 AND 4),
        current_attempt_id TEXT CHECK (current_attempt_id IS NULL OR char_length(current_attempt_id) BETWEEN 1 AND 128),
        status_code INTEGER CHECK (status_code IS NULL OR status_code BETWEEN 100 AND 599),
        latency_ms BIGINT CHECK (latency_ms IS NULL OR latency_ms >= 0),
        reason_code TEXT CHECK (reason_code IS NULL OR char_length(reason_code) BETWEEN 1 AND 128),
        pending_jobs_disposition TEXT CHECK (
            pending_jobs_disposition IS NULL
            OR pending_jobs_disposition IN ('complete', 'retry', 'fail', 'cancel', 'defer')
        ),
        pending_jobs_disposition_delay_seconds INTEGER CHECK (
            pending_jobs_disposition_delay_seconds IS NULL
            OR pending_jobs_disposition_delay_seconds BETWEEN 1 AND 1800
        ),
        jobs_disposition_applied BOOLEAN NOT NULL DEFAULT FALSE,
        completed_after_config_change BOOLEAN NOT NULL DEFAULT FALSE,
        terminal_at TIMESTAMPTZ,
        expires_at TIMESTAMPTZ NOT NULL,
        redelivery_of_id TEXT REFERENCES admin_webhook_deliveries(id) ON DELETE RESTRICT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CHECK (
            (enqueue_claim_token IS NULL AND enqueue_claim_expires_at IS NULL)
            OR (enqueue_claim_token IS NOT NULL AND enqueue_claim_expires_at IS NOT NULL)
        ),
        CHECK (
            (pending_jobs_disposition IS NULL AND pending_jobs_disposition_delay_seconds IS NULL)
            OR (
                pending_jobs_disposition = 'retry'
                AND pending_jobs_disposition_delay_seconds IS NOT NULL
            )
            OR (
                pending_jobs_disposition IN ('complete', 'fail', 'cancel', 'defer')
                AND pending_jobs_disposition_delay_seconds IS NULL
            )
        ),
        CHECK (NOT jobs_disposition_applied OR pending_jobs_disposition IS NOT NULL),
        CHECK (
            (
                state IN ('succeeded', 'dead', 'canceled', 'superseded')
                AND terminal_at IS NOT NULL
            )
            OR (
                state NOT IN ('succeeded', 'dead', 'canceled', 'superseded')
                AND terminal_at IS NULL
            )
        ),
        CHECK (kind != 'automatic' OR redelivery_of_id IS NULL),
        CHECK (redelivery_of_id IS NULL OR redelivery_of_id != id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_delivery_attempts (
        id TEXT PRIMARY KEY CHECK (char_length(id) BETWEEN 1 AND 128),
        delivery_id TEXT NOT NULL REFERENCES admin_webhook_deliveries(id) ON DELETE CASCADE,
        attempt_number INTEGER NOT NULL CHECK (attempt_number BETWEEN 1 AND 4),
        jobs_job_id TEXT CHECK (jobs_job_id IS NULL OR char_length(jobs_job_id) BETWEEN 1 AND 255),
        jobs_lease_id TEXT CHECK (jobs_lease_id IS NULL OR char_length(jobs_lease_id) BETWEEN 1 AND 255),
        test_attempt_token TEXT CHECK (test_attempt_token IS NULL OR char_length(test_attempt_token) BETWEEN 1 AND 255),
        started_at TIMESTAMPTZ NOT NULL,
        finished_at TIMESTAMPTZ,
        state TEXT NOT NULL CHECK (
            state IN (
                'processing', 'succeeded', 'retryable', 'failed',
                'canceled', 'superseded', 'outcome_unknown'
            )
        ),
        status_code INTEGER CHECK (status_code IS NULL OR status_code BETWEEN 100 AND 599),
        latency_ms BIGINT CHECK (latency_ms IS NULL OR latency_ms >= 0),
        reason_code TEXT CHECK (reason_code IS NULL OR char_length(reason_code) BETWEEN 1 AND 128),
        requested_retry_delay_seconds INTEGER CHECK (
            requested_retry_delay_seconds IS NULL
            OR requested_retry_delay_seconds BETWEEN 1 AND 1800
        ),
        jobs_disposition_applied BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE (delivery_id, attempt_number),
        CHECK (
            (
                jobs_job_id IS NOT NULL
                AND jobs_lease_id IS NOT NULL
                AND test_attempt_token IS NULL
            )
            OR (
                jobs_job_id IS NULL
                AND jobs_lease_id IS NULL
                AND test_attempt_token IS NOT NULL
            )
        ),
        CHECK (
            (state = 'processing' AND finished_at IS NULL)
            OR (state != 'processing' AND finished_at IS NOT NULL)
        ),
        CONSTRAINT admin_webhook_attempt_retry_delay_state CHECK (
            (state = 'retryable' AND requested_retry_delay_seconds IS NOT NULL)
            OR (
                state = 'outcome_unknown'
                AND (
                    requested_retry_delay_seconds IS NULL
                    OR requested_retry_delay_seconds BETWEEN 1 AND 1800
                )
            )
            OR (
                state NOT IN ('retryable', 'outcome_unknown')
                AND requested_retry_delay_seconds IS NULL
            )
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_idempotency (
        id BIGSERIAL PRIMARY KEY,
        lookup_digest TEXT NOT NULL UNIQUE CHECK (lookup_digest ~ '^sha256:[0-9a-f]{64}$'),
        actor_id TEXT NOT NULL CHECK (char_length(actor_id) BETWEEN 1 AND 128),
        operation TEXT NOT NULL CHECK (char_length(operation) BETWEEN 1 AND 64),
        route TEXT NOT NULL CHECK (char_length(route) BETWEEN 1 AND 512),
        webhook_id BIGINT CHECK (webhook_id IS NULL OR webhook_id >= 1),
        delivery_id TEXT CHECK (delivery_id IS NULL OR char_length(delivery_id) BETWEEN 1 AND 128),
        request_fingerprint TEXT NOT NULL CHECK (
            request_fingerprint ~ '^hmac-sha256:[0-9a-f]{64}$'
        ),
        state TEXT NOT NULL CHECK (state IN ('in_progress', 'completed')),
        resource_id BIGINT CHECK (resource_id IS NULL OR resource_id >= 1),
        resource_version BIGINT CHECK (resource_version IS NULL OR resource_version >= 1),
        secret_version BIGINT CHECK (secret_version IS NULL OR secret_version >= 1),
        replay_secret_ciphertext_json TEXT CHECK (
            replay_secret_ciphertext_json IS NULL
            OR (
                jsonb_typeof(replay_secret_ciphertext_json::jsonb) = 'object'
                AND octet_length(replay_secret_ciphertext_json) <= 8192
            )
        ),
        replay_secret_key_id TEXT CHECK (
            replay_secret_key_id IS NULL OR char_length(replay_secret_key_id) BETWEEN 1 AND 128
        ),
        test_delivery_id TEXT CHECK (test_delivery_id IS NULL OR char_length(test_delivery_id) BETWEEN 1 AND 128),
        test_attempt_id TEXT CHECK (test_attempt_id IS NULL OR char_length(test_attempt_id) BETWEEN 1 AND 128),
        response_status INTEGER CHECK (response_status IS NULL OR response_status BETWEEN 100 AND 599),
        response_metadata_json TEXT CHECK (
            response_metadata_json IS NULL
            OR (
                jsonb_typeof(response_metadata_json::jsonb) = 'object'
                AND octet_length(response_metadata_json) <= 16384
            )
        ),
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        expires_at TIMESTAMPTZ NOT NULL,
        CHECK (
            (replay_secret_ciphertext_json IS NULL AND replay_secret_key_id IS NULL)
            OR (replay_secret_ciphertext_json IS NOT NULL AND replay_secret_key_id IS NOT NULL)
        ),
        CHECK (
            (test_delivery_id IS NULL AND test_attempt_id IS NULL)
            OR (test_delivery_id IS NOT NULL AND test_attempt_id IS NOT NULL)
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_migration_state (
        singleton_id SMALLINT PRIMARY KEY CHECK (singleton_id = 1),
        schema_version INTEGER NOT NULL CHECK (schema_version = 1),
        state_revision BIGINT NOT NULL DEFAULT 1 CHECK (state_revision >= 1),
        phase TEXT NOT NULL CHECK (
            phase IN (
                'migration_pending', 'artifacts_pending', 'artifacts_ready',
                'database_committed', 'complete'
            )
        ),
        import_operation_id TEXT CHECK (import_operation_id IS NULL OR char_length(import_operation_id) BETWEEN 1 AND 128),
        import_operator_id BIGINT CHECK (import_operator_id IS NULL OR import_operator_id >= 1),
        import_started_at TIMESTAMPTZ,
        import_approved_at TIMESTAMPTZ,
        artifacts_ready_at TIMESTAMPTZ,
        database_committed_at TIMESTAMPTZ,
        fingerprint_key_id TEXT CHECK (fingerprint_key_id IS NULL OR char_length(fingerprint_key_id) BETWEEN 1 AND 128),
        active_primary_key_id TEXT CHECK (active_primary_key_id IS NULL OR char_length(active_primary_key_id) BETWEEN 1 AND 128),
        system_ops_webhook_fingerprint TEXT CHECK (
            system_ops_webhook_fingerprint IS NULL
            OR system_ops_webhook_fingerprint ~ '^hmac-sha256:[0-9a-f]{64}$'
        ),
        legacy_table_fingerprint TEXT CHECK (
            legacy_table_fingerprint IS NULL
            OR legacy_table_fingerprint ~ '^hmac-sha256:[0-9a-f]{64}$'
        ),
        source_mapping_json TEXT NOT NULL DEFAULT '{}' CHECK (
            jsonb_typeof(source_mapping_json::jsonb) = 'object'
            AND octet_length(source_mapping_json) <= 1048576
        ),
        redacted_report_digest TEXT CHECK (
            redacted_report_digest IS NULL
            OR redacted_report_digest ~ '^sha256:[0-9a-f]{64}$'
        ),
        protected_backup_ciphertext_digest TEXT CHECK (
            protected_backup_ciphertext_digest IS NULL
            OR protected_backup_ciphertext_digest ~ '^sha256:[0-9a-f]{64}$'
        ),
        source_rejections_json TEXT NOT NULL DEFAULT '[]' CHECK (
            jsonb_typeof(source_rejections_json::jsonb) = 'array'
            AND octet_length(source_rejections_json) <= 1048576
        ),
        completed_at TIMESTAMPTZ,
        active_report_path TEXT CHECK (active_report_path IS NULL OR octet_length(active_report_path) BETWEEN 1 AND 4096),
        active_backup_path TEXT CHECK (active_backup_path IS NULL OR octet_length(active_backup_path) BETWEEN 1 AND 4096),
        active_key_path TEXT CHECK (active_key_path IS NULL OR octet_length(active_key_path) BETWEEN 1 AND 4096),
        staging_report_path TEXT CHECK (staging_report_path IS NULL OR octet_length(staging_report_path) BETWEEN 1 AND 4096),
        staging_backup_path TEXT CHECK (staging_backup_path IS NULL OR octet_length(staging_backup_path) BETWEEN 1 AND 4096),
        staging_key_path TEXT CHECK (staging_key_path IS NULL OR octet_length(staging_key_path) BETWEEN 1 AND 4096),
        report_owner_id BIGINT CHECK (report_owner_id IS NULL OR report_owner_id >= 0),
        report_group_id BIGINT CHECK (report_group_id IS NULL OR report_group_id >= 0),
        report_mode INTEGER CHECK (report_mode IS NULL OR report_mode = 384),
        report_file_identity TEXT CHECK (report_file_identity IS NULL OR char_length(report_file_identity) BETWEEN 1 AND 255),
        backup_owner_id BIGINT CHECK (backup_owner_id IS NULL OR backup_owner_id >= 0),
        backup_group_id BIGINT CHECK (backup_group_id IS NULL OR backup_group_id >= 0),
        backup_mode INTEGER CHECK (backup_mode IS NULL OR backup_mode = 384),
        backup_file_identity TEXT CHECK (backup_file_identity IS NULL OR char_length(backup_file_identity) BETWEEN 1 AND 255),
        rollback_key_owner_id BIGINT CHECK (rollback_key_owner_id IS NULL OR rollback_key_owner_id >= 0),
        rollback_key_group_id BIGINT CHECK (rollback_key_group_id IS NULL OR rollback_key_group_id >= 0),
        rollback_key_mode INTEGER CHECK (rollback_key_mode IS NULL OR rollback_key_mode = 384),
        rollback_key_file_identity TEXT CHECK (rollback_key_file_identity IS NULL OR char_length(rollback_key_file_identity) BETWEEN 1 AND 255),
        rollback_expires_at TIMESTAMPTZ,
        rollback_retirement_phase TEXT NOT NULL DEFAULT 'not_applicable' CHECK (
            rollback_retirement_phase IN (
                'not_applicable', 'retained',
                'rollback_retirement_in_progress', 'retired'
            )
        ),
        rollback_retirement_operator_id BIGINT CHECK (
            rollback_retirement_operator_id IS NULL OR rollback_retirement_operator_id >= 1
        ),
        rollback_retirement_started_at TIMESTAMPTZ,
        rollback_retirement_completed_at TIMESTAMPTZ,
        expected_ciphertext_digest TEXT CHECK (
            expected_ciphertext_digest IS NULL
            OR expected_ciphertext_digest ~ '^sha256:[0-9a-f]{64}$'
        ),
        first_canonical_activity_at TIMESTAMPTZ,
        first_canonical_activity_kind TEXT CHECK (
            first_canonical_activity_kind IS NULL
            OR first_canonical_activity_kind IN (
                'registration_mutation', 'event_capture', 'delivery_attempt'
            )
        ),
        rotation_operation_id TEXT CHECK (rotation_operation_id IS NULL OR char_length(rotation_operation_id) BETWEEN 1 AND 128),
        rotation_source_key_id TEXT CHECK (rotation_source_key_id IS NULL OR char_length(rotation_source_key_id) BETWEEN 1 AND 128),
        rotation_target_key_id TEXT CHECK (rotation_target_key_id IS NULL OR char_length(rotation_target_key_id) BETWEEN 1 AND 128),
        rotation_phase TEXT CHECK (
            rotation_phase IS NULL
            OR rotation_phase IN (
                'rewriting', 'verifying', 'awaiting_primary_cutover', 'complete'
            )
        ),
        rotation_table_cursor TEXT CHECK (rotation_table_cursor IS NULL OR char_length(rotation_table_cursor) BETWEEN 1 AND 128),
        rotation_key_cursor TEXT CHECK (rotation_key_cursor IS NULL OR char_length(rotation_key_cursor) BETWEEN 1 AND 255),
        rotation_processed_count BIGINT NOT NULL DEFAULT 0 CHECK (rotation_processed_count >= 0),
        rotation_verified_count BIGINT NOT NULL DEFAULT 0 CHECK (rotation_verified_count >= 0),
        rotation_started_at TIMESTAMPTZ,
        rotation_completed_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CHECK (
            (first_canonical_activity_at IS NULL AND first_canonical_activity_kind IS NULL)
            OR (first_canonical_activity_at IS NOT NULL AND first_canonical_activity_kind IS NOT NULL)
        ),
        CHECK (
            system_ops_webhook_fingerprint IS NULL
            OR fingerprint_key_id IS NOT NULL
        ),
        CHECK (legacy_table_fingerprint IS NULL OR fingerprint_key_id IS NOT NULL),
        CHECK (
            (
                phase = 'migration_pending'
                AND import_operation_id IS NULL
                AND import_operator_id IS NULL
                AND import_started_at IS NULL
                AND import_approved_at IS NULL
                AND artifacts_ready_at IS NULL
                AND database_committed_at IS NULL
                AND fingerprint_key_id IS NULL
                AND active_primary_key_id IS NULL
                AND system_ops_webhook_fingerprint IS NULL
                AND legacy_table_fingerprint IS NULL
                AND redacted_report_digest IS NULL
                AND protected_backup_ciphertext_digest IS NULL
                AND completed_at IS NULL
                AND active_report_path IS NULL
                AND active_backup_path IS NULL
                AND active_key_path IS NULL
                AND staging_report_path IS NULL
                AND staging_backup_path IS NULL
                AND staging_key_path IS NULL
                AND report_owner_id IS NULL
                AND report_group_id IS NULL
                AND report_mode IS NULL
                AND report_file_identity IS NULL
                AND backup_owner_id IS NULL
                AND backup_group_id IS NULL
                AND backup_mode IS NULL
                AND backup_file_identity IS NULL
                AND rollback_key_owner_id IS NULL
                AND rollback_key_group_id IS NULL
                AND rollback_key_mode IS NULL
                AND rollback_key_file_identity IS NULL
                AND rollback_expires_at IS NULL
                AND rollback_retirement_phase = 'not_applicable'
                AND expected_ciphertext_digest IS NULL
            )
            OR (
                phase != 'migration_pending'
                AND import_operation_id ~ '^whmig_[0-9a-f]{32}$'
                AND import_operator_id IS NOT NULL
                AND import_started_at IS NOT NULL
                AND import_approved_at IS NOT NULL
                AND fingerprint_key_id IS NOT NULL
                AND active_primary_key_id IS NOT NULL
                AND system_ops_webhook_fingerprint IS NOT NULL
                AND legacy_table_fingerprint IS NOT NULL
                AND redacted_report_digest IS NOT NULL
                AND active_report_path IS NOT NULL
                AND staging_report_path IS NOT NULL
                AND report_owner_id IS NOT NULL
                AND report_group_id IS NOT NULL
                AND report_mode = 384
                AND report_file_identity IS NOT NULL
            )
        ),
        CHECK (
            (
                active_backup_path IS NULL
                AND active_key_path IS NULL
                AND staging_backup_path IS NULL
                AND staging_key_path IS NULL
                AND backup_owner_id IS NULL
                AND backup_group_id IS NULL
                AND backup_mode IS NULL
                AND backup_file_identity IS NULL
                AND rollback_key_owner_id IS NULL
                AND rollback_key_group_id IS NULL
                AND rollback_key_mode IS NULL
                AND rollback_key_file_identity IS NULL
                AND protected_backup_ciphertext_digest IS NULL
                AND expected_ciphertext_digest IS NULL
            )
            OR (
                active_backup_path IS NOT NULL
                AND active_key_path IS NOT NULL
                AND staging_backup_path IS NOT NULL
                AND staging_key_path IS NOT NULL
                AND backup_owner_id IS NOT NULL
                AND backup_group_id IS NOT NULL
                AND backup_mode = 384
                AND backup_file_identity IS NOT NULL
                AND rollback_key_owner_id IS NOT NULL
                AND rollback_key_group_id IS NOT NULL
                AND rollback_key_mode = 384
                AND rollback_key_file_identity IS NOT NULL
            )
        ),
        CHECK (
            phase != 'artifacts_ready'
            OR (
                active_backup_path IS NOT NULL
                AND artifacts_ready_at IS NOT NULL
                AND protected_backup_ciphertext_digest IS NOT NULL
                AND expected_ciphertext_digest IS NOT NULL
            )
        ),
        CHECK (
            artifacts_ready_at IS NULL
            OR (
                active_backup_path IS NOT NULL
                AND protected_backup_ciphertext_digest IS NOT NULL
                AND expected_ciphertext_digest IS NOT NULL
            )
        ),
        CHECK (
            (
                phase IN ('database_committed', 'complete')
                AND database_committed_at IS NOT NULL
            )
            OR (
                phase NOT IN ('database_committed', 'complete')
                AND database_committed_at IS NULL
            )
        ),
        CHECK (
            (phase = 'complete' AND completed_at IS NOT NULL)
            OR (phase != 'complete' AND completed_at IS NULL)
        ),
        CHECK (
            phase = 'complete'
            OR rotation_phase IS NULL
            OR rotation_phase = 'complete'
        ),
        CHECK (
            (
                rotation_phase IS NULL
                AND rotation_operation_id IS NULL
                AND rotation_source_key_id IS NULL
                AND rotation_target_key_id IS NULL
                AND rotation_table_cursor IS NULL
                AND rotation_key_cursor IS NULL
                AND rotation_processed_count = 0
                AND rotation_verified_count = 0
                AND rotation_started_at IS NULL
                AND rotation_completed_at IS NULL
            )
            OR (
                rotation_phase IS NOT NULL
                AND rotation_operation_id IS NOT NULL
                AND rotation_source_key_id IS NOT NULL
                AND rotation_target_key_id IS NOT NULL
                AND rotation_source_key_id != rotation_target_key_id
                AND rotation_started_at IS NOT NULL
                AND (
                    (rotation_phase = 'complete' AND rotation_completed_at IS NOT NULL)
                    OR (rotation_phase != 'complete' AND rotation_completed_at IS NULL)
                )
            )
        ),
        CHECK (
            (
                rollback_retirement_phase IN ('not_applicable', 'retained')
                AND rollback_retirement_operator_id IS NULL
                AND rollback_retirement_started_at IS NULL
                AND rollback_retirement_completed_at IS NULL
            )
            OR (
                rollback_retirement_phase = 'rollback_retirement_in_progress'
                AND
                rollback_retirement_operator_id IS NOT NULL
                AND rollback_retirement_started_at IS NOT NULL
                AND rollback_retirement_completed_at IS NULL
            )
            OR (
                rollback_retirement_phase = 'retired'
                AND rollback_retirement_operator_id IS NOT NULL
                AND rollback_retirement_started_at IS NOT NULL
                AND rollback_retirement_completed_at IS NOT NULL
            )
        ),
        CHECK (
            active_backup_path IS NOT NULL
            OR rollback_retirement_phase = 'not_applicable'
        ),
        CHECK (
            phase != 'complete'
            OR active_backup_path IS NULL
            OR (
                rollback_expires_at IS NOT NULL
                AND rollback_retirement_phase IN (
                    'retained', 'rollback_retirement_in_progress', 'retired'
                )
            )
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_registrations_active
    ON admin_webhook_registrations(active, id DESC)
    WHERE deleted_at IS NULL
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_admin_webhook_events_aggregate_source
    ON admin_webhook_events(event_type, aggregate_type, aggregate_id, aggregate_version)
    WHERE source_kind = 'aggregate'
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_admin_webhook_events_command_source
    ON admin_webhook_events(event_type, source_command_id)
    WHERE source_kind = 'command'
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_admin_webhook_deliveries_automatic
    ON admin_webhook_deliveries(event_id, webhook_id)
    WHERE kind = 'automatic'
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_deliveries_state
    ON admin_webhook_deliveries(state, expires_at, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_deliveries_webhook
    ON admin_webhook_deliveries(webhook_id, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_delivery_attempts_delivery
    ON admin_webhook_delivery_attempts(delivery_id, attempt_number)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_idempotency_expiry
    ON admin_webhook_idempotency(expires_at)
    """,
)


ADMIN_WEBHOOK_DELIVERY_RECOVERY_POSTGRES_DDL = (
    """
    ALTER TABLE admin_webhook_deliveries
    ADD COLUMN IF NOT EXISTS pending_jobs_disposition_token TEXT
        CHECK (
            pending_jobs_disposition_token IS NULL
            OR pending_jobs_disposition_token ~ '^[0-9a-f]{64}$'
        )
    """,
    """
    ALTER TABLE admin_webhook_deliveries
    ADD COLUMN IF NOT EXISTS pending_jobs_disposition_not_before_at TIMESTAMPTZ
    """,
    """
    ALTER TABLE admin_webhook_delivery_attempts
    ADD COLUMN IF NOT EXISTS request_timeout_seconds INTEGER
        CHECK (
            request_timeout_seconds IS NULL
            OR request_timeout_seconds BETWEEN 1 AND 30
        )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_webhook_runtime_heartbeats (
        component TEXT NOT NULL CHECK (
            component IN ('worker', 'reconciler', 'retention')
        ),
        instance_id TEXT NOT NULL CHECK (char_length(instance_id) BETWEEN 1 AND 128),
        ready BOOLEAN NOT NULL,
        reason_code TEXT CHECK (
            (ready AND reason_code IS NULL)
            OR (
                NOT ready
                AND reason_code IS NOT NULL
                AND reason_code IN (
                    'mode_off',
                    'mode_migrate',
                    'schema_unready',
                    'migration_pending',
                    'key_unavailable',
                    'key_configuration_mismatch',
                    'jobs_unavailable',
                    'database_unavailable',
                    'worker_unavailable',
                    'reconciler_unavailable',
                    'retention_unavailable',
                    'heartbeat_stale'
                )
            )
        ),
        heartbeat_at TIMESTAMPTZ NOT NULL,
        last_success_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (component, instance_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_deliveries_recovery
    ON admin_webhook_deliveries(
        state, enqueue_claim_expires_at, expires_at, created_at
    )
    WHERE state IN ('pending', 'enqueue_claimed')
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_deliveries_disposition_recovery
    ON admin_webhook_deliveries(
        jobs_disposition_applied,
        pending_jobs_disposition_not_before_at,
        updated_at
    )
    WHERE pending_jobs_disposition IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_admin_webhook_runtime_heartbeats_freshness
    ON admin_webhook_runtime_heartbeats(component, ready, heartbeat_at DESC)
    """,
)


_ADMIN_WEBHOOK_RETRY_DELAY_STATE_CONSTRAINT = (
    "admin_webhook_attempt_retry_delay_state"
)

_ADMIN_WEBHOOK_RETRY_DELAY_STATE_POSTGRES_DDL = """
ALTER TABLE admin_webhook_delivery_attempts
ADD CONSTRAINT admin_webhook_attempt_retry_delay_state CHECK (
    (
        state = 'retryable'
        AND requested_retry_delay_seconds IS NOT NULL
    )
    OR (
        state = 'outcome_unknown'
        AND (
            requested_retry_delay_seconds IS NULL
            OR requested_retry_delay_seconds BETWEEN 1 AND 1800
        )
    )
    OR (
        state NOT IN ('retryable', 'outcome_unknown')
        AND requested_retry_delay_seconds IS NULL
    )
)
"""


async def ensure_admin_webhook_canonical_tables_pg(
    pool: DatabasePool | None = None,
) -> bool:
    """Ensure the canonical admin-webhook schema in one PostgreSQL transaction."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        async with db_pool.transaction() as conn:
            for statement in CANONICAL_ADMIN_WEBHOOK_POSTGRES_DDL:
                await conn.execute(statement)
            legacy_constraints = await conn.fetch(
                """
                SELECT conname
                FROM pg_constraint
                WHERE conrelid = 'admin_webhook_delivery_attempts'::regclass
                  AND contype = 'c'
                  AND conname != $1
                  AND pg_get_constraintdef(oid) LIKE '%state%'
                  AND pg_get_constraintdef(oid)
                      LIKE '%requested_retry_delay_seconds%'
                """,
                _ADMIN_WEBHOOK_RETRY_DELAY_STATE_CONSTRAINT,
            )
            for constraint in legacy_constraints:
                quoted_name = await conn.fetchval(
                    "SELECT quote_ident($1)", constraint["conname"]
                )
                await conn.execute(
                    "ALTER TABLE admin_webhook_delivery_attempts "
                    f"DROP CONSTRAINT {quoted_name}"
                )
            constraint_exists = await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_constraint
                    WHERE conrelid =
                        'admin_webhook_delivery_attempts'::regclass
                      AND conname = $1
                )
                """,
                _ADMIN_WEBHOOK_RETRY_DELAY_STATE_CONSTRAINT,
            )
            if not constraint_exists:
                await conn.execute(
                    _ADMIN_WEBHOOK_RETRY_DELAY_STATE_POSTGRES_DDL
                )
            for statement in ADMIN_WEBHOOK_DELIVERY_RECOVERY_POSTGRES_DDL:
                await conn.execute(statement)
            await conn.execute(
                """
                INSERT INTO admin_webhook_sequences (name, next_value)
                VALUES ($1, $2)
                ON CONFLICT (name) DO NOTHING
                """,
                "registration",
                1,
            )
            await conn.execute(
                """
                INSERT INTO admin_webhook_migration_state (
                    singleton_id, schema_version, state_revision, phase
                ) VALUES ($1, $2, $3, $4)
                ON CONFLICT (singleton_id) DO NOTHING
                """,
                1,
                1,
                1,
                "migration_pending",
            )
        logger.info("Ensured PostgreSQL canonical admin webhook tables")
        return True
    except AuthNZDatabaseError as exc:
        logger.warning(f"Failed to ensure PostgreSQL canonical admin webhook tables: {exc}")
        return False
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL canonical admin webhook tables: {exc}")
        return False


async def ensure_mcp_permission_profile_revisions_pg(conn: asyncpg.Connection, *, hub_schema: str) -> None:
    """Install Hub revision evidence in ``public`` on an explicit migration-role connection.

    Run after the ordinary Hub ensure on the Hub's AuthNZ database. The caller
    must name ``public`` and resolve the Hub table there. The guarded serving
    pool intentionally cannot install triggers.
    """
    if hub_schema != "public":
        raise SchemaReadinessError("MCP Hub revision migration only supports the public schema")
    # tgtype 23 is a row-level BEFORE INSERT OR UPDATE trigger.
    trigger_ready = """
        SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_trigger AS t
            WHERE t.tgrelid = pg_catalog.to_regclass('public.mcp_permission_profiles')
              AND t.tgname = 'mcp_permission_profiles_revision_guard'
              AND t.tgfoid = pg_catalog.to_regprocedure('public.mcp_permission_profiles_advance_revisions()')
              AND t.tgenabled IN ('O', 'A') AND t.tgtype = 23 AND NOT t.tgisinternal
              AND t.tgqual IS NULL AND t.tgnargs = 0
              AND 6 = (
                  SELECT count(*) FROM pg_catalog.pg_attribute AS a
                  WHERE a.attrelid = t.tgrelid AND NOT a.attisdropped
                    AND a.attnum = ANY(t.tgattr::pg_catalog.int2[])
                    AND a.attname IN ('is_active', 'owner_scope_type', 'owner_scope_id', 'path_scope_object_id',
                                      'mode', 'policy_document_json')
              )
              AND 2 = (
                  SELECT count(*) FROM pg_catalog.pg_attribute AS a
                  WHERE a.attrelid = t.tgrelid AND NOT a.attisdropped AND a.attnotnull
                    AND ((a.attname = 'eligibility_epoch' AND a.atttypid = 'pg_catalog.text'::pg_catalog.regtype)
                      OR (a.attname = 'review_revision' AND a.atttypid = 'pg_catalog.int8'::pg_catalog.regtype))
              )
        )
        """
    async with conn.transaction():
        target = await conn.fetchrow("""
            SELECT pg_catalog.current_schema() AS selected_schema,
                   pg_catalog.to_regclass('mcp_permission_profiles')::pg_catalog.oid AS visible_profile_oid,
                   c.oid AS public_profile_oid,
                   pg_catalog.pg_has_role(current_user, c.relowner, 'USAGE')
                       AND pg_catalog.has_schema_privilege(current_user, c.relnamespace, 'CREATE') AS can_migrate,
                   COALESCE((
                       SELECT pg_catalog.pg_has_role(current_user, p.proowner, 'USAGE')
                       FROM pg_catalog.pg_proc AS p
                       WHERE p.oid = pg_catalog.to_regprocedure('public.mcp_permission_profiles_advance_revisions()')
                   ), TRUE) AS can_repair_function
            FROM pg_catalog.pg_class AS c
            WHERE c.oid = pg_catalog.to_regclass('public.mcp_permission_profiles') AND c.relkind = 'r'
            """)
        if (
            target is None
            or target["selected_schema"] != hub_schema
            or target["public_profile_oid"] is None
            or target["visible_profile_oid"] != target["public_profile_oid"]
        ):
            raise SchemaReadinessError(
                "MCP Hub revision migration requires current schema and visible profile table in public"
            )
        if not target["can_migrate"]:
            raise SchemaReadinessError("MCP Hub revision migration requires migration authority on the public profile table")
        if await conn.fetchval(trigger_ready):
            return
        if not target["can_repair_function"]:
            raise SchemaReadinessError("MCP Hub revision migration requires authority on the existing revision function")
        await conn.execute("LOCK TABLE public.mcp_permission_profiles IN ACCESS EXCLUSIVE MODE")
        if await conn.fetchval(trigger_ready):
            return
        # Backfill and install the guard under one lock. Without a guard, existing epochs are not trusted.
        await conn.execute("""
            DROP TRIGGER IF EXISTS mcp_permission_profiles_revision_guard ON public.mcp_permission_profiles;
            ALTER TABLE public.mcp_permission_profiles
                ADD COLUMN IF NOT EXISTS eligibility_epoch TEXT,
                ADD COLUMN IF NOT EXISTS review_revision BIGINT NOT NULL DEFAULT 1 CHECK (review_revision > 0);
            UPDATE public.mcp_permission_profiles
                SET eligibility_epoch = pg_catalog.replace(pg_catalog.gen_random_uuid()::text, '-', '');
            ALTER TABLE public.mcp_permission_profiles ALTER COLUMN eligibility_epoch SET NOT NULL;

            CREATE OR REPLACE FUNCTION public.mcp_permission_profiles_advance_revisions() RETURNS trigger
            LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
            BEGIN
                IF TG_OP = 'INSERT' THEN
                    NEW.eligibility_epoch := replace(gen_random_uuid()::text, '-', '');
                    NEW.review_revision := 1;
                ELSE
                    IF (OLD.is_active, OLD.owner_scope_type, OLD.owner_scope_id, OLD.path_scope_object_id)
                      IS DISTINCT FROM (NEW.is_active, NEW.owner_scope_type, NEW.owner_scope_id, NEW.path_scope_object_id)
                    THEN
                        NEW.eligibility_epoch := replace(gen_random_uuid()::text, '-', '');
                    END IF;
                    IF (OLD.mode, OLD.policy_document_json) IS DISTINCT FROM (NEW.mode, NEW.policy_document_json) THEN
                        NEW.review_revision := OLD.review_revision + 1;
                    END IF;
                END IF;
                RETURN NEW;
            END;
            $$;

            CREATE TRIGGER mcp_permission_profiles_revision_guard
            BEFORE INSERT OR UPDATE OF is_active, owner_scope_type, owner_scope_id, path_scope_object_id,
                mode, policy_document_json ON public.mcp_permission_profiles
            FOR EACH ROW EXECUTE FUNCTION public.mcp_permission_profiles_advance_revisions();
            """)
        if not await conn.fetchval(trigger_ready):
            raise SchemaReadinessError("MCP Hub revision migration did not establish the expected columns and trigger")


async def ensure_mcp_hub_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Bootstrap atomically as the schema owner or verify the serving role's tables."""
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import MCP_HUB_REQUIRED_TABLES

    try:
        db_pool = pool or await get_db_pool()
        if db_pool.pool is None:
            return False
        async with db_pool.transaction() as conn:
            can_migrate = await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL)
        if can_migrate and not await ensure_authnz_core_tables_pg(db_pool):
            return False
        async with db_pool.transaction() as conn:
            if can_migrate:
                for sql, params in _CREATE_MCP_HUB_TABLES:
                    await conn.execute(sql, *params)
            # AuthNZ runtime connections cannot drop indexes. A legacy
            # single-binding index must be retired by the schema owner.
            if await conn.fetchval("SELECT to_regclass('public.uq_mcp_credential_bindings_target_server') IS NOT NULL"):
                logger.warning("MCP Hub requires the legacy single-binding index migration")
                raise RuntimeError("Obsolete MCP Hub credential binding index")
            rows = await conn.fetch(
                """
                SELECT c.relname AS table_name
                FROM pg_catalog.pg_class AS c
                WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p')
                  AND c.relname = ANY($1::text[])
                  AND pg_catalog.pg_table_is_visible(c.oid)
                  AND pg_catalog.has_table_privilege(c.oid, 'SELECT')
                """,
                list(MCP_HUB_REQUIRED_TABLES),
            )
            if MCP_HUB_REQUIRED_TABLES.difference(row["table_name"] for row in rows):
                raise RuntimeError("PostgreSQL MCP Hub schema incomplete")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(exception_type=type(exc).__name__).warning("PostgreSQL MCP Hub schema is not ready")
        return False


async def ensure_privilege_snapshots_table_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure privilege_snapshots table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        for sql, params in _CREATE_PRIVILEGE_SNAPSHOTS:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure privilege_snapshots DDL failed: {exc}")
        logger.info("Ensured PostgreSQL privilege_snapshots table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL privilege_snapshots table: {exc}")
        return False


async def ensure_mcp_prompt_read_permission_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure prompts.read and default admin/user grants exist on PostgreSQL."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        async with db_pool.transaction() as conn:
            existing_tables = await conn.fetch(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_name = ANY($1::text[])
                """,
                ["roles", "permissions", "role_permissions"],
            )
            table_names = {str(row["table_name"]) for row in existing_tables}
            if {"roles", "permissions", "role_permissions"} - table_names:
                logger.debug("PG MCP prompts.read seed skipped; RBAC core tables are incomplete")
                return False

            await conn.execute(
                """
                INSERT INTO permissions (name, description, category)
                VALUES ($1, $2, $3)
                ON CONFLICT (name) DO NOTHING
                """,
                "prompts.read",
                "Read MCP prompts",
                "prompts",
            )
            await conn.execute(
                """
                INSERT INTO role_permissions (role_id, permission_id)
                SELECT r.id, p.id
                FROM roles r
                JOIN permissions p ON p.name = $1
                WHERE r.name = ANY($2::text[])
                ON CONFLICT (role_id, permission_id) DO NOTHING
                """,
                "prompts.read",
                ["admin", "user"],
            )

        logger.info("Ensured PostgreSQL MCP prompts.read permission and default grants")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(exception_type=type(exc).__name__).warning(
            "Failed to ensure PostgreSQL MCP prompts.read permission"
        )
        return False


async def ensure_calendar_permissions_pg(pool: DatabasePool | None = None) -> bool:
    """Backfill Calendar grants in one PostgreSQL transaction.

    Return False for non-PostgreSQL pools or incomplete RBAC schemas, and True
    after the baseline seed succeeds. Lookup and seed failures propagate.
    """
    db_pool = pool or await get_db_pool()
    if getattr(db_pool, "pool", None) is None:
        return False

    async with db_pool.transaction() as conn:
        if not await postgres_calendar_rbac_tables_exist(conn):
            return False
        from tldw_Server_API.app.core.AuthNZ.rbac_seed import ensure_baseline_rbac_seed

        await ensure_baseline_rbac_seed(conn, include_mcp_permissions=True, is_postgres=True)
    return True


async def ensure_notification_permissions_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure notification grants and matching legacy role memberships on PostgreSQL."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        permissions = (
            ("notifications.read", "Read personal notifications", "notifications"),
            ("notifications.control", "Manage personal notifications", "notifications"),
        )
        interactive_roles = ["admin", "user", "moderator", "reviewer", "viewer"]

        async with db_pool.transaction() as conn:
            existing_tables = await conn.fetch(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_name = ANY($1::text[])
                """,
                ["users", "roles", "permissions", "role_permissions", "user_roles"],
            )
            table_names = {str(row["table_name"]) for row in existing_tables}
            if {"users", "roles", "permissions", "role_permissions", "user_roles"} - table_names:
                logger.debug("PG notification seed skipped; AuthNZ RBAC tables are incomplete")
                return False

            for name, description, category in permissions:
                await conn.execute(
                    """
                    INSERT INTO permissions (name, description, category)
                    VALUES ($1, $2, $3)
                    ON CONFLICT (name) DO NOTHING
                    """,
                    name,
                    description,
                    category,
                )

            await conn.execute(
                """
                INSERT INTO role_permissions (role_id, permission_id)
                SELECT r.id, p.id
                FROM roles r
                CROSS JOIN permissions p
                WHERE r.is_system IS TRUE
                  AND r.name = ANY($1::text[])
                  AND p.name = ANY($2::text[])
                ON CONFLICT (role_id, permission_id) DO NOTHING
                """,
                interactive_roles,
                [permission[0] for permission in permissions],
            )
            await conn.execute(
                """
                INSERT INTO user_roles (user_id, role_id)
                SELECT u.id, r.id
                FROM users u
                JOIN roles r ON r.name = u.role
                ON CONFLICT (user_id, role_id) DO NOTHING
                """
            )

        logger.info("Ensured PostgreSQL notification permissions and legacy role memberships")
        return True
    except AuthNZDatabaseError as exc:
        logger.warning(f"Failed to ensure PostgreSQL notification permissions: {exc}")
        return False
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL notification permissions: {exc}")
        return False


async def ensure_user_timestamp_timezones_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure legacy PostgreSQL users timestamp columns accept aware UTC datetimes."""
    db_pool = pool or await get_db_pool()
    if getattr(db_pool, "pool", None) is None:
        return False
    async with db_pool.transaction() as conn:
        await ensure_postgres_user_timestamp_timezones_on_connection(conn)
    logger.info("Ensured PostgreSQL users timestamp columns use TIMESTAMPTZ")
    return True


async def ensure_user_profile_version_pg(pool: DatabasePool | None = None) -> bool:
    """Transactionally add, backfill, and verify users.profile_version."""
    db_pool = pool or await get_db_pool()
    if getattr(db_pool, "pool", None) is None:
        return False

    async with db_pool.acquire() as conn:
        async with conn.transaction():
            await ensure_postgres_profile_version_on_connection(conn)

    logger.info("Ensured PostgreSQL users.profile_version anchor")
    return True


_USERS_EMAIL_CHANGE_COLUMNS = (
    ("previous_email", "ALTER TABLE public.users ADD COLUMN IF NOT EXISTS previous_email VARCHAR(255)"),
    ("email_changed_at", "ALTER TABLE public.users ADD COLUMN IF NOT EXISTS email_changed_at TIMESTAMPTZ"),
)


async def _ensure_users_email_change_columns(conn: Any) -> None:
    """Add the email-change columns only when missing, so a normal start never locks ``users`` (TASK-15640)."""
    for column, alter_statement in _USERS_EMAIL_CHANGE_COLUMNS:
        present = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'users' AND column_name = $1)",
            column,
        )
        if present is not True:
            await conn.execute(alter_statement)


_ACCOUNT_LOCK_COLUMNS = (
    ("users", "security_locked_at"),
    ("users", "credentials_valid_after"),
)


async def _ensure_account_lock_columns(conn: Any) -> None:
    """Add the users lock columns only when missing, so a normal start never locks ``users`` (TASK-15679)."""
    for table, column in _ACCOUNT_LOCK_COLUMNS:
        present = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = $1 AND column_name = $2)",
            table,
            column,
        )
        if present is not True:
            await conn.execute(f"ALTER TABLE public.{table} ADD COLUMN IF NOT EXISTS {column} TIMESTAMPTZ")


async def _ensure_users_previous_email_index(conn: Any) -> None:
    """Index ``LOWER(users.previous_email)`` for the previous-address lookups.

    Only when missing, so a normal start never locks users; called under the profile-version advisory lock, so
    concurrent owner starts build it once (TASK-15685).
    """
    if await conn.fetchval("SELECT to_regclass('public.idx_users_previous_email_lower')") is None:
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_previous_email_lower ON public.users (LOWER(previous_email))"
        )


async def ensure_authnz_core_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure core AuthNZ tables exist for PostgreSQL backends.

    This covers audit_logs, sessions, registration_codes, RBAC tables,
    role/user rate-limits, and the organizations/teams hierarchy. It is
    intended as a bootstrap guardrail for Postgres deployments that have
    not yet run dedicated migrations for these tables. A serving role without
    migration authority does not run or wait for owner migrations.
    """
    db_pool = pool or await get_db_pool()
    physical_pool = getattr(db_pool, "pool", None)
    if physical_pool is None:
        return False
    setup = current_pg_setup()
    if setup is not None:
        if setup.ready_pool is physical_pool:
            return True
        setup.ready_pool = None

    try:
        async with db_pool.transaction() as conn:
            if not await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL):
                return False
            await lock_postgres_profile_version_migration(conn)
            for sql, params in _CREATE_AUTHNZ_CORE_TABLES:
                await conn.execute(sql, *params)
            from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
                native_quota_schema_statements,
            )
            await ensure_media_original_usage(conn, postgres=True)
            for statement in native_quota_schema_statements(postgres=True):
                await conn.execute(statement)
            await ensure_postgres_session_last_activity(conn)
            await _ensure_users_email_change_columns(conn)
            await _ensure_account_lock_columns(conn)
            has_legacy_uses = await conn.fetchval(
                "SELECT EXISTS ("
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = 'public' "
                "AND table_name = 'registration_codes' "
                "AND column_name = 'uses'"
                ")"
            )
            if has_legacy_uses is True:
                await conn.execute(
                    "UPDATE public.registration_codes "
                    "SET times_used = uses "
                    "WHERE times_used IS NULL OR times_used = 0"
                )
            await ensure_postgres_profile_version_on_connection(conn)
            from tldw_Server_API.app.core.DB_Management.authnz_account_indexes import ensure_postgres_account_indexes

            await ensure_postgres_account_indexes(conn)
            await _ensure_users_previous_email_index(conn)
            await repair_postgres_profile_candidate_timestamps(conn)
            await validate_postgres_profile_candidate_schema(conn)
    except TransactionError as exc:
        # Sanitized at the transaction boundary; it keeps only a readiness reason.
        logger.warning("Failed to ensure PostgreSQL AuthNZ core tables: {}", exc)
        return False
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(exception_type=type(exc).__name__).warning(
            "Failed to ensure PostgreSQL AuthNZ core tables"
        )
        return False

    if not await ensure_mcp_prompt_read_permission_pg(db_pool):
        return False

    if setup is not None and db_pool.pool is physical_pool:
        setup.ready_pool = physical_pool

    logger.info(
        "Ensured PostgreSQL AuthNZ core tables "
        "(audit_logs, sessions, registration_codes, RBAC, orgs/teams)"
    )
    return True


async def ensure_sharing_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure canonical sharing tables exist on PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        await apply_postgres_sharing_schema(db_pool)
        issues = await postgres_sharing_schema_issues(db_pool)
        if issues:
            logger.warning(
                "PostgreSQL sharing schema contract mismatch: {}",
                "; ".join(issues),
            )
            return False
        logger.info("Ensured PostgreSQL sharing tables (idempotent)")
        return True
    except (
        AuthNZDatabaseError,
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        asyncpg.InternalClientError,
    ) as exc:
        logger.warning(f"Failed to ensure PostgreSQL sharing tables: {exc}")
        return False
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL sharing tables: {exc}")
        return False


async def sharing_schema_issues_pg(pool: DatabasePool) -> list[str]:
    """Return PostgreSQL sharing schema contract violations."""
    return await postgres_sharing_schema_issues(pool)


def _parse_json_payload_pg(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.debug(f"PG budgets: invalid JSON payload: {exc}")
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _normalize_threshold_list_pg(values: Any) -> list[int] | None:
    if not isinstance(values, list):
        return None
    if not values:
        return None
    cleaned: list[int] = []
    for val in values:
        try:
            num = int(val)
        except (TypeError, ValueError):
            continue
        if num < 1 or num > 100:
            continue
        cleaned.append(num)
    if not cleaned:
        return None
    return sorted(set(cleaned))


def _coerce_alert_thresholds_pg(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return {"global": value}
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        if "global" in value:
            out["global"] = value.get("global")
        if "per_metric" in value:
            out["per_metric"] = value.get("per_metric")
        return out or None
    return None


def _coerce_enforcement_mode_pg(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return {"global": value}
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        if "global" in value:
            out["global"] = value.get("global")
        if "per_metric" in value:
            out["per_metric"] = value.get("per_metric")
        return out or None
    return None


def _normalize_alert_thresholds_pg(value: Any) -> dict[str, Any] | None:
    payload = _coerce_alert_thresholds_pg(value)
    if payload is None:
        return None
    out: dict[str, Any] = {}
    global_values = payload.get("global")
    if global_values is not None:
        normalized = _normalize_threshold_list_pg(global_values)
        if normalized:
            out["global"] = normalized
    per_metric = payload.get("per_metric")
    if isinstance(per_metric, dict):
        cleaned: dict[str, Any] = {}
        for key, values in per_metric.items():
            if key not in _BUDGET_FIELD_KEYS:
                continue
            normalized = _normalize_threshold_list_pg(values)
            if normalized:
                cleaned[key] = normalized
        if cleaned:
            out["per_metric"] = cleaned
    return out or None


def _normalize_enforcement_mode_pg(value: Any) -> dict[str, Any] | None:
    payload = _coerce_enforcement_mode_pg(value)
    if payload is None:
        return None
    out: dict[str, Any] = {}
    global_value = payload.get("global")
    if isinstance(global_value, str) and global_value in {"none", "soft", "hard"}:
        out["global"] = global_value
    per_metric = payload.get("per_metric")
    if isinstance(per_metric, dict):
        cleaned: dict[str, Any] = {}
        for key, val in per_metric.items():
            if key not in _BUDGET_FIELD_KEYS:
                continue
            if isinstance(val, str) and val in {"none", "soft", "hard"}:
                cleaned[key] = val
        if cleaned:
            out["per_metric"] = cleaned
    return out or None


def _normalize_budget_payload_pg(raw: Any) -> dict[str, Any]:
    data = _parse_json_payload_pg(raw)
    if not data:
        return {}
    budgets: dict[str, Any] = {}
    if isinstance(data.get("budgets"), dict):
        budgets.update(data.get("budgets") or {})
    for key in _BUDGET_FIELD_KEYS:
        if key in data and key not in budgets:
            budgets[key] = data[key]
    payload: dict[str, Any] = {}
    for key in _BUDGET_FIELD_KEYS:
        if key in budgets:
            payload[key] = budgets[key]
    thresholds = _normalize_alert_thresholds_pg(data.get("alert_thresholds"))
    if thresholds:
        payload["alert_thresholds"] = thresholds
    enforcement = _normalize_enforcement_mode_pg(data.get("enforcement_mode"))
    if enforcement:
        payload["enforcement_mode"] = enforcement
    return payload


async def _normalize_org_budgets_pg(db_pool: DatabasePool) -> None:
    try:
        rows = await db_pool.fetch(
            "SELECT org_id, budgets_json FROM org_budgets WHERE budgets_json IS NOT NULL"
        )
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(f"PG budgets normalize fetch failed: {exc}")
        return

    for row in rows:
        org_id = row.get("org_id") if isinstance(row, dict) else None
        if org_id is None:
            continue
        raw_payload = row.get("budgets_json")
        normalized = _normalize_budget_payload_pg(raw_payload)
        if not normalized:
            continue
        try:
            current = _parse_json_payload_pg(raw_payload)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS:
            current = {}
        if json.dumps(current, sort_keys=True) == json.dumps(normalized, sort_keys=True):
            continue
        try:
            await db_pool.execute(
                """
                UPDATE org_budgets
                SET budgets_json = $2::jsonb, updated_at = CURRENT_TIMESTAMP
                WHERE org_id = $1
                """,
                org_id,
                json.dumps(normalized),
            )
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"PG budgets normalize update failed for org_id={org_id}: {exc}")


async def ensure_billing_tables_pg(
    pool: DatabasePool | None = None,
    *,
    run_backfill: bool = True,
) -> bool:
    """Ensure only OSS budget compatibility tables exist for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_billing_tables_pg: core table ensure skipped/failed: {exc}")

        for sql, params in _CREATE_BILLING_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure billing DDL failed: {exc}")

        if run_backfill:
            try:
                await _normalize_org_budgets_pg(db_pool)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG budgets normalize skipped/failed: {exc}")

        logger.info(
            "Ensured PostgreSQL OSS budget compatibility tables "
            "(org_budgets only; retired billing tables are left untouched if present)"
        )
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL OSS budget compatibility tables: {exc}")
        return False


async def ensure_api_keys_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure api_keys + api_key_audit_log tables exist for PostgreSQL backends.

    Returns True when ensured (or already present), False when skipped due to a non-PG backend.
    """
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        # api_keys includes optional org/team-scoped columns with FK references.
        # Ensure the core AuthNZ tables (including organizations/teams) exist first
        # so additive `ALTER TABLE ... REFERENCES organizations/teams` statements
        # succeed in minimal test schemas.
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_api_keys_tables_pg: core table ensure skipped/failed: {exc}")

        errors: list[Exception] = []
        for sql, params in _CREATE_API_KEYS_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                errors.append(exc)
                logger.debug(f"PG ensure api keys DDL failed: {exc}")

        try:
            api_keys_ok = await db_pool.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_schema = 'public' AND table_name = 'api_keys'
                )
                """
            )
            audit_ok = await db_pool.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_schema = 'public' AND table_name = 'api_key_audit_log'
                )
                """
            )
            if not api_keys_ok or not audit_ok:
                logger.warning(
                    "PostgreSQL api_keys schema ensure did not complete "
                    f"(api_keys={bool(api_keys_ok)}, api_key_audit_log={bool(audit_ok)})"
                )
                return False
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            # Treat verification failure as non-fatal; callers can detect missing tables later.
            logger.debug(f"PG ensure api_keys table verification failed: {exc}")

        if errors:
            logger.info(
                "Ensured PostgreSQL api_keys tables (idempotent) with "
                f"{len(errors)} non-fatal DDL errors"
            )
        else:
            logger.info("Ensured PostgreSQL api_keys tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL api_keys tables: {exc}")
        return False


async def ensure_provider_credentials_pg(pool: DatabasePool) -> None:
    """Require all credential stores and their policies during owner bootstrap."""
    for ensure in (
        ensure_user_provider_secrets_pg,
        ensure_org_provider_secrets_pg,
        ensure_byok_oauth_state_pg,
        ensure_llm_provider_overrides_pg,
        ensure_byok_validation_runs_table_pg,
    ):
        if not await ensure(pool):
            raise RuntimeError("PostgreSQL provider credential migration failed")


async def ensure_user_provider_secrets_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure user_provider_secrets table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        # Ensure users table exists before adding the FK-backed BYOK table.
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_user_provider_secrets_pg: core table ensure skipped/failed: {exc}")

        for sql, params in _CREATE_USER_PROVIDER_SECRETS:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure user_provider_secrets DDL failed: {exc}")

        await ensure_provider_policy(db_pool, "user_provider_secrets")
        logger.info("Ensured PostgreSQL user_provider_secrets table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL user_provider_secrets table: {exc}")
        return False


async def ensure_org_provider_secrets_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure org_provider_secrets table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        # Ensure core tables exist first (org/team scaffolding)
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_org_provider_secrets_pg: core table ensure skipped/failed: {exc}")

        for sql, params in _CREATE_ORG_PROVIDER_SECRETS:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure org_provider_secrets DDL failed: {exc}")

        await ensure_provider_policy(db_pool, "org_provider_secrets")
        logger.info("Ensured PostgreSQL org_provider_secrets table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL org_provider_secrets table: {exc}")
        return False


def _looks_like_postgres(obj: Any) -> bool:
    """Detect Postgres-compatible DB handles including raw asyncpg connections."""
    if isinstance(obj, DatabasePool):
        return True
    if getattr(obj, "pool", None) is not None:
        return True
    module = getattr(type(obj), "__module__", "")
    return isinstance(module, str) and module.startswith("asyncpg")


async def ensure_org_stt_settings_pg(pool: Any | None = None) -> bool:
    """Ensure org_stt_settings table exists for PostgreSQL backends."""
    try:
        db_target = pool or await get_db_pool()
        if not callable(getattr(db_target, "execute", None)):
            return False

        if _looks_like_postgres(db_target):
            try:
                await ensure_authnz_core_tables_pg(db_target)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"ensure_org_stt_settings_pg: core table ensure skipped/failed: {exc}")

        for sql, params in _CREATE_ORG_STT_SETTINGS:
            try:
                await db_target.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure org_stt_settings DDL failed: {exc}")
                return False

        logger.info("Ensured PostgreSQL org_stt_settings table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL org_stt_settings table: {exc}")
        return False


async def ensure_identity_federation_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure identity federation tables exist for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_identity_federation_tables_pg: core table ensure skipped/failed: {exc}")

        for ddl_group in (
            _CREATE_IDENTITY_PROVIDERS,
            _CREATE_FEDERATED_IDENTITIES,
            _CREATE_FEDERATED_MANAGED_GRANTS,
        ):
            for sql, params in ddl_group:
                try:
                    await db_pool.execute(sql, *params)
                except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug(f"PG ensure identity federation DDL failed: {exc}")

        logger.info("Ensured PostgreSQL identity federation tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL identity federation tables: {exc}")
        return False


async def ensure_secret_backend_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure secret backend registry/reference tables exist for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_secret_backend_tables_pg: core table ensure skipped/failed: {exc}")

        for ddl_group in (
            _CREATE_SECRET_BACKENDS,
            _CREATE_MANAGED_SECRET_REFS,
        ):
            for sql, params in ddl_group:
                try:
                    await db_pool.execute(sql, *params)
                except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug(f"PG ensure secret backend DDL failed: {exc}")

        logger.info("Ensured PostgreSQL secret backend tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL secret backend tables: {exc}")
        return False


async def ensure_byok_oauth_state_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure byok_oauth_state table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        # Ensure users table exists before FK-backed BYOK OAuth state table.
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"ensure_byok_oauth_state_pg: core table ensure skipped/failed: {exc}")

        for sql, params in _CREATE_BYOK_OAUTH_STATE:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure byok_oauth_state DDL failed: {exc}")

        await ensure_provider_policy(db_pool, "byok_oauth_state")
        logger.info("Ensured PostgreSQL byok_oauth_state table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL byok_oauth_state table: {exc}")
        return False


async def ensure_llm_provider_overrides_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure llm_provider_overrides table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False

        for sql, params in _CREATE_LLM_PROVIDER_OVERRIDES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure llm_provider_overrides DDL failed: {exc}")

        await ensure_provider_policy(db_pool, "llm_provider_overrides")
        logger.info("Ensured PostgreSQL llm_provider_overrides table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL llm_provider_overrides table: {exc}")
        return False

async def ensure_storage_quota_overrides_backfill_pg(pool: DatabasePool) -> bool:
    """Copy users.storage_quota_mb into limits.storage_quota_mb overrides once (spec 2 §8).

    A marker row claimed in the same transaction makes it run once, so an override an
    admin later deletes is never re-created from the stale column.
    """
    from tldw_Server_API.app.core.AuthNZ.storage_quota_backfill import (
        PG_BACKFILL_MARKER,
        STORAGE_QUOTA_KEY,
        skip_values,
    )

    try:
        async with pool.transaction() as conn:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS authnz_data_backfills ("
                "name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
            )
            claimed = await conn.fetchval(
                "INSERT INTO authnz_data_backfills (name) VALUES ($1) "
                "ON CONFLICT (name) DO NOTHING RETURNING name",
                PG_BACKFILL_MARKER,
            )
            if claimed is None:
                return True
            status = await conn.execute(
                """
                INSERT INTO user_config_overrides (user_id, key, value_json, created_at, updated_at)
                SELECT id, $1, storage_quota_mb::text, NOW(), NOW()
                FROM users
                WHERE storage_quota_mb IS NOT NULL AND NOT (storage_quota_mb = ANY($2::int[]))
                ON CONFLICT (user_id, key) DO NOTHING
                """,
                STORAGE_QUOTA_KEY,
                skip_values(),
            )
        logger.info("Postgres storage quota backfill copied rows ({})", status)
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(
            "Postgres storage quota backfill failed ({}): {}; it will retry at the next start",
            type(exc).__name__,
            exc,
        )
        return False


async def ensure_usage_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure usage and LLM usage tables exist for PostgreSQL backends.

    Mirrors the SQLite migrations (usage_log/usage_daily, llm_usage_log/llm_usage_daily)
    but uses Postgres types and indexes. Intended as bootstrap guardrails when running
    against Postgres without having executed dedicated migrations.
    """

    transient_failure = False
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        async with db_pool.transaction() as conn:
            body_failure: BaseException | None = None
            try:
                # A savepoint rolls back transient DDL before the outer lifecycle
                # must positively finish. Opaque cleanup failures remain fatal.
                async with conn.transaction():
                    try:
                        for sql, params in _CREATE_USAGE_TABLES:
                            await conn.execute(sql, *params)
                    except (TimeoutError, OSError) as exc:
                        body_failure = exc
                        raise
            except (TimeoutError, OSError) as exc:
                if exc is not body_failure:
                    raise_detached_error(PGUsageSchemaError())
                transient_failure = True
            except Exception:  # noqa: BLE001 - no unknown schema failure may become nonfatal
                raise_detached_error(PGUsageSchemaError())
            finally:
                body_failure = None
    except PGUsageSchemaError:
        raise
    except Exception:  # noqa: BLE001 - acquisition, entry, commit and release are readiness boundaries
        raise_detached_error(PGUsageSchemaError())
    if transient_failure:
        logger.bind(exception_type="TransactionError").warning(
            "PG ensure usage tables DDL failed; usage schema is unavailable"
        )
        raise_detached_error(TransactionError("PostgreSQL usage schema"))
    logger.info("Ensured PostgreSQL usage tables and durable provider reservations")
    return True


async def ensure_generated_files_table_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure generated_files table exists for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"PG ensure authnz core tables before generated_files failed: {exc}")
        for sql, params in _CREATE_GENERATED_FILES_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure generated_files DDL failed: {exc}")
        logger.info("Ensured PostgreSQL generated_files table (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL generated_files table: {exc}")
        return False


async def ensure_data_subject_requests_table_pg(pool: DatabasePool | None = None) -> bool:
    """Provision DSR storage atomically as owner, or check it without DDL as a serving role."""
    from tldw_Server_API.app.core.AuthNZ.postgres_runtime_schema import POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL

    db_pool = pool or await get_db_pool()
    if db_pool.pool is None:
        return False
    try:
        async with db_pool.transaction() as conn:
            authority = await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL)
            if authority is True:
                await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('data_subject_requests', 0))")
                for sql, params in _CREATE_DATA_SUBJECT_REQUESTS_TABLES:
                    await conn.execute(sql, *params)
            elif authority is not False:
                raise SchemaReadinessError("PostgreSQL data_subject_requests migration authority is unavailable")

            await conn.fetch(
                """SELECT id, client_request_id, requester_identifier, resolved_user_id,
                          request_type, status, selected_categories, preview_summary,
                          coverage_metadata, requested_by_user_id, requested_at, notes
                   FROM public.data_subject_requests LIMIT 0"""
            )
            unique = await conn.fetchval(
                """SELECT EXISTS (
                       SELECT 1 FROM pg_index i
                       JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
                       WHERE i.indrelid = 'public.data_subject_requests'::regclass
                         AND i.indisunique AND i.indisvalid AND i.indimmediate
                         AND i.indpred IS NULL AND i.indnkeyatts = 1 AND a.attname = 'client_request_id'
                   )"""
            )
            if not unique:
                raise SchemaReadinessError("PostgreSQL data_subject_requests requires a unique client_request_id")
    except (AuthNZDatabaseError, asyncpg.PostgresError, asyncpg.InterfaceError, SchemaReadinessError) as exc:
        logger.bind(exception_type=type(exc).__name__).warning("PostgreSQL data_subject_requests setup failed")
        return False
    return True


async def ensure_admin_monitoring_tables_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure admin monitoring control-plane tables exist for PostgreSQL backends."""
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        try:
            await ensure_authnz_core_tables_pg(db_pool)
        except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"PG ensure authnz core tables before admin monitoring failed: {exc}")
        if not await ensure_admin_storage_pg(db_pool):
            return False
        for sql, params in _CREATE_ADMIN_MONITORING_TABLES:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure admin monitoring DDL failed: {exc}")
        logger.info("Ensured PostgreSQL admin monitoring tables (idempotent)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL admin monitoring tables: {exc}")
        return False


async def ensure_virtual_key_counters_pg(pool: DatabasePool | None = None) -> bool:
    """Ensure virtual-key counter tables exist for PostgreSQL backends.

    These tables back cross-instance quota counters for JWTs and API keys.
    Runtime guardrails also defensively create them, but this helper centralizes
    the Postgres DDL for bootstrap flows.
    """
    try:
        db_pool = pool or await get_db_pool()
        if getattr(db_pool, "pool", None) is None:
            return False
        for sql, params in _CREATE_VK_COUNTERS:
            try:
                await db_pool.execute(sql, *params)
            except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"PG ensure virtual-key counters DDL failed: {exc}")
        logger.info("Ensured PostgreSQL virtual-key counters tables (vk_jwt_counters, vk_api_key_counters)")
        return True
    except _PG_MIGRATIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to ensure PostgreSQL virtual-key counters tables: {exc}")
        return False


async def ensure_authnz_lockout_tables_pg(db_pool: DatabasePool) -> bool:
    """Provision login protection as owner or validate it read-only when serving."""
    from .repos.rate_limits_repo import AuthnzRateLimitsRepo

    await AuthnzRateLimitsRepo(db_pool).ensure_schema()
    return True


async def ensure_authnz_token_blacklist_pg(db_pool: DatabasePool) -> bool:
    """Provision revocation storage as owner or validate it read-only when serving."""
    from .repos.token_blacklist_repo import AuthnzTokenBlacklistRepo

    await AuthnzTokenBlacklistRepo(db_pool).ensure_schema()
    return True


async def ensure_resource_daily_ledger_pg(db_pool: DatabasePool) -> bool:
    """Provision accounting as owner or validate its runtime schema read-only."""
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger

    await ResourceDailyLedger(db_pool=db_pool).initialize()
    return True
