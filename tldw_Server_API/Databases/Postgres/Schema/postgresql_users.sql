-- PostgreSQL AuthNZ bootstrap schema (users core table)
-- This file is consumed by app/core/AuthNZ/database.py during PG startup.

CREATE TABLE IF NOT EXISTS public.users (
    id SERIAL PRIMARY KEY,
    uuid UUID UNIQUE NOT NULL DEFAULT gen_random_uuid(),
    username VARCHAR(255) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    role VARCHAR(50) NOT NULL DEFAULT 'user',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    is_verified BOOLEAN NOT NULL DEFAULT FALSE,
    is_superuser BOOLEAN NOT NULL DEFAULT FALSE,
    failed_login_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TIMESTAMPTZ,
    storage_quota_mb INTEGER NOT NULL DEFAULT 5120,
    storage_used_mb DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    profile_version TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMPTZ,
    email_verified BOOLEAN NOT NULL DEFAULT FALSE,
    email_verified_at TIMESTAMPTZ,
    two_factor_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    two_factor_secret TEXT,
    totp_secret TEXT,
    backup_codes TEXT,
    created_by INTEGER REFERENCES public.users(id) ON DELETE SET NULL,
    password_changed_at TIMESTAMPTZ
);

-- Organizations/teams bootstrap so pg_migrations_extra can safely add
-- org/team-referencing tables during first startup.
CREATE TABLE IF NOT EXISTS public.organizations (
    id SERIAL PRIMARY KEY,
    uuid VARCHAR(64) UNIQUE,
    name VARCHAR(255) UNIQUE NOT NULL,
    slug VARCHAR(255) UNIQUE,
    owner_user_id INTEGER REFERENCES public.users(id) ON DELETE SET NULL,
    is_active BOOLEAN DEFAULT TRUE,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS public.teams (
    id SERIAL PRIMARY KEY,
    org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(255),
    description TEXT,
    is_active BOOLEAN DEFAULT TRUE,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (org_id, name)
);

CREATE TABLE IF NOT EXISTS public.org_members (
    org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    role VARCHAR(32) DEFAULT 'member',
    status VARCHAR(32) DEFAULT 'active',
    added_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (org_id, user_id)
);

CREATE TABLE IF NOT EXISTS public.team_members (
    team_id INTEGER NOT NULL REFERENCES public.teams(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    role VARCHAR(32) DEFAULT 'member',
    status VARCHAR(32) DEFAULT 'active',
    added_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (team_id, user_id)
);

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
    CHECK (org_id IS NULL OR team_id IS NULL)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_storage_quotas_org_unique
    ON public.storage_quotas(org_id) WHERE org_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_storage_quotas_team_unique
    ON public.storage_quotas(team_id) WHERE team_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS public.user_config_overrides (
    user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value_json TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by INTEGER,
    updated_by INTEGER,
    PRIMARY KEY (user_id, key)
);

CREATE TABLE IF NOT EXISTS public.org_config_overrides (
    org_id INTEGER NOT NULL REFERENCES public.organizations(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value_json TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by INTEGER,
    updated_by INTEGER,
    PRIMARY KEY (org_id, key)
);

CREATE TABLE IF NOT EXISTS public.team_config_overrides (
    team_id INTEGER NOT NULL REFERENCES public.teams(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value_json TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by INTEGER,
    updated_by INTEGER,
    PRIMARY KEY (team_id, key)
);

CREATE TABLE IF NOT EXISTS audio_studio_media_tickets (
    id BIGSERIAL PRIMARY KEY,
    token_hash TEXT UNIQUE NOT NULL,
    user_id BIGINT NOT NULL,
    project_id TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    purpose TEXT NOT NULL CHECK (purpose IN ('playback', 'download')),
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_by_auth_mode TEXT,
    last_redeemed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_users_username ON public.users(username);
CREATE INDEX IF NOT EXISTS idx_users_email ON public.users(email);
CREATE INDEX IF NOT EXISTS idx_users_uuid ON public.users(uuid);
CREATE INDEX IF NOT EXISTS idx_users_role ON public.users(role);
CREATE INDEX IF NOT EXISTS idx_users_is_active ON public.users(is_active);
CREATE INDEX IF NOT EXISTS idx_orgs_owner ON public.organizations(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_teams_org ON public.teams(org_id);
CREATE INDEX IF NOT EXISTS idx_audio_studio_media_tickets_hash ON audio_studio_media_tickets(token_hash);
CREATE INDEX IF NOT EXISTS idx_audio_studio_media_tickets_expiry ON audio_studio_media_tickets(expires_at);
CREATE INDEX IF NOT EXISTS idx_audio_studio_media_tickets_artifact ON audio_studio_media_tickets(user_id, project_id, artifact_id);

-- Native retained chat accounting; released keys remain terminal.
CREATE TABLE IF NOT EXISTS native_chat_quota_reservations (
            user_id BIGINT NOT NULL,
            user_uuid TEXT NOT NULL,
            owner_key TEXT NOT NULL,
            candidate_key TEXT NOT NULL,
            scope_type TEXT NOT NULL CHECK (scope_type IN ('global', 'workspace')),
            workspace_id TEXT,
            org_id BIGINT,
            team_id BIGINT,
            size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
            state TEXT NOT NULL CHECK (state IN ('active', 'released')),
            PRIMARY KEY (user_id, candidate_key),
            CHECK (team_id IS NULL OR org_id IS NOT NULL),
            CHECK ((scope_type = 'global' AND workspace_id IS NULL) OR (scope_type = 'workspace' AND workspace_id IS NOT NULL))
        );
CREATE INDEX IF NOT EXISTS native_chat_quota_user ON native_chat_quota_reservations(user_id, user_uuid, state);
CREATE INDEX IF NOT EXISTS native_chat_quota_org ON native_chat_quota_reservations(org_id, state);
CREATE INDEX IF NOT EXISTS native_chat_quota_team ON native_chat_quota_reservations(team_id, state);

-- Ingestion sources share the AuthNZ lifecycle for API and standalone workers.
CREATE TABLE IF NOT EXISTS ingestion_sources (
    id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    user_id INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    sink_type TEXT NOT NULL,
    policy TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    schedule_enabled INTEGER NOT NULL DEFAULT 0,
    schedule_config_json TEXT NOT NULL DEFAULT '{}',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_source_state (
    source_id INTEGER PRIMARY KEY,
    active_job_id TEXT,
    last_successful_snapshot_id INTEGER,
    last_sync_started_at TEXT,
    last_sync_completed_at TEXT,
    last_sync_status TEXT,
    last_error TEXT,
    FOREIGN KEY(source_id) REFERENCES ingestion_sources(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_source_schedule_occurrences (
    source_id BIGINT PRIMARY KEY REFERENCES ingestion_sources(id) ON DELETE CASCADE,
    due_at BIGINT NOT NULL,
    queue TEXT NOT NULL,
    dispatch_until BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_source_attempts (
    source_id BIGINT NOT NULL REFERENCES ingestion_sources(id) ON DELETE CASCADE,
    job_uuid TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    result_json TEXT,
    PRIMARY KEY (source_id, job_uuid)
);

CREATE TABLE IF NOT EXISTS ingestion_source_sink_acks (
    source_id BIGINT NOT NULL REFERENCES ingestion_sources(id) ON DELETE CASCADE,
    item_path TEXT NOT NULL,
    receipt_id TEXT NOT NULL,
    PRIMARY KEY (source_id, item_path)
);

CREATE TABLE IF NOT EXISTS ingestion_source_snapshots (
    id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    source_id INTEGER NOT NULL,
    snapshot_kind TEXT NOT NULL,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES ingestion_sources(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_source_items (
    id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    source_id INTEGER NOT NULL,
    normalized_relative_path TEXT NOT NULL,
    content_hash TEXT,
    sync_status TEXT NOT NULL DEFAULT 'pending',
    binding_json TEXT NOT NULL DEFAULT '{}',
    present_in_source INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_id, normalized_relative_path),
    FOREIGN KEY(source_id) REFERENCES ingestion_sources(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_item_events (
    id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    source_id INTEGER NOT NULL,
    item_path TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES ingestion_sources(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_source_artifacts (
    id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    source_id INTEGER NOT NULL,
    snapshot_id INTEGER,
    artifact_kind TEXT NOT NULL,
    status TEXT NOT NULL,
    storage_path TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES ingestion_sources(id) ON DELETE CASCADE,
    FOREIGN KEY(snapshot_id) REFERENCES ingestion_source_snapshots(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_sources_user_id
    ON ingestion_sources(user_id, id);

CREATE INDEX IF NOT EXISTS idx_ingestion_sources_scheduler
    ON ingestion_sources(enabled, schedule_enabled, id);

CREATE INDEX IF NOT EXISTS idx_ingestion_source_state_active_job
    ON ingestion_source_state(active_job_id, source_id);

CREATE INDEX IF NOT EXISTS idx_ingestion_source_snapshots_source_status_id
    ON ingestion_source_snapshots(source_id, status, id DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_source_artifacts_source_kind_status
    ON ingestion_source_artifacts(source_id, artifact_kind, status, id DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_item_events_source_item
    ON ingestion_item_events(source_id, item_path, id DESC);

-- Existing bindings predate presence tracking and initially count as present.
ALTER TABLE ingestion_source_items ADD COLUMN IF NOT EXISTS present_in_source INTEGER NOT NULL DEFAULT 1;

-- PostgreSQL counterpart of SQLite AuthNZ migration 081.
CREATE TABLE IF NOT EXISTS public.admin_dependency_health_history (
    id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    service_name TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER,
    error_message TEXT,
    checked_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_admin_dep_health_service_checked
    ON public.admin_dependency_health_history(service_name, checked_at DESC);
