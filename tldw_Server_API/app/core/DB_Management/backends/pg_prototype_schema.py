"""PostgreSQL counterpart of AuthNZ migration 086 for prototype workspace metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL
from tldw_Server_API.app.core.exceptions import DatabaseError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


# Composite references prevent sessions, handles and promotions crossing workspace boundaries.
_PROTOTYPE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS public.prototype_workspaces (
        id TEXT PRIMARY KEY,
        owner_user_id BIGINT NOT NULL,
        title TEXT NOT NULL,
        description TEXT,
        creation_source TEXT NOT NULL
            CHECK (creation_source IN ('prompt', 'template', 'existing_workspace')),
        canonical_snapshot_id TEXT,
        last_known_good_snapshot_id TEXT,
        canonical_preview_status TEXT,
        publish_validation_status TEXT,
        preview_policy_json JSONB NOT NULL DEFAULT '{}',
        share_policy_json JSONB NOT NULL DEFAULT '{}',
        runtime_policy_json JSONB NOT NULL DEFAULT '{}',
        designated_promoter_ids_json JSONB NOT NULL DEFAULT '[]',
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        archived_at TIMESTAMPTZ,
        FOREIGN KEY (owner_user_id) REFERENCES public.users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_workspaces_owner_updated
    ON public.prototype_workspaces(owner_user_id, updated_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_workspaces_archived_at_cleanup
    ON public.prototype_workspaces(archived_at)
    WHERE archived_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS public.prototype_snapshots (
        id TEXT PRIMARY KEY,
        prototype_workspace_id TEXT NOT NULL,
        parent_snapshot_id TEXT,
        created_from_session_id TEXT,
        author_user_id BIGINT,
        author_shared_actor_id TEXT,
        storage_ref TEXT,
        diff_summary_json JSONB NOT NULL DEFAULT '{}',
        prompt_summary TEXT,
        preview_health_json JSONB NOT NULL DEFAULT '{}',
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (prototype_workspace_id) REFERENCES public.prototype_workspaces(id) ON DELETE CASCADE,
        UNIQUE (id, prototype_workspace_id),
        CHECK (
            (author_user_id IS NOT NULL AND author_shared_actor_id IS NULL)
            OR (author_user_id IS NULL AND author_shared_actor_id IS NOT NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_snapshots_workspace_created
    ON public.prototype_snapshots(prototype_workspace_id, created_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS public.prototype_shared_actors (
        id TEXT PRIMARY KEY,
        prototype_workspace_id TEXT NOT NULL,
        share_link_id BIGINT NOT NULL,
        display_name TEXT NOT NULL,
        session_binding_id TEXT,
        runtime_policy_profile TEXT NOT NULL,
        quota_policy_json JSONB NOT NULL DEFAULT '{}',
        last_activity_at TIMESTAMPTZ,
        expires_at TIMESTAMPTZ,
        revoked_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (prototype_workspace_id) REFERENCES public.prototype_workspaces(id) ON DELETE CASCADE,
        UNIQUE (id, prototype_workspace_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_shared_actors_workspace
    ON public.prototype_shared_actors(prototype_workspace_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_shared_actors_active_lookup
    ON public.prototype_shared_actors(prototype_workspace_id, revoked_at, expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_shared_actors_expires_revoked_cleanup
    ON public.prototype_shared_actors(expires_at, revoked_at)
    WHERE expires_at IS NOT NULL AND revoked_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_shared_actors_share_link_revoked
    ON public.prototype_shared_actors(share_link_id, revoked_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS public.prototype_sessions (
        id TEXT PRIMARY KEY,
        prototype_workspace_id TEXT NOT NULL,
        base_snapshot_id TEXT NOT NULL,
        actor_user_id BIGINT,
        actor_shared_actor_id TEXT,
        actor_type TEXT NOT NULL
            CHECK (actor_type IN ('owner', 'internal_collaborator', 'external_collaborator')),
        share_link_id BIGINT,
        acp_session_id TEXT,
        sandbox_session_id TEXT,
        sandbox_run_id TEXT,
        runtime_status TEXT,
        preview_handle TEXT,
        preview_status TEXT,
        last_saved_snapshot_id TEXT,
        last_activity_at TIMESTAMPTZ,
        expires_at TIMESTAMPTZ,
        revoked_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (prototype_workspace_id) REFERENCES public.prototype_workspaces(id) ON DELETE CASCADE,
        FOREIGN KEY (actor_user_id) REFERENCES public.users(id),
        FOREIGN KEY (base_snapshot_id, prototype_workspace_id)
            REFERENCES public.prototype_snapshots(id, prototype_workspace_id),
        FOREIGN KEY (actor_shared_actor_id, prototype_workspace_id)
            REFERENCES public.prototype_shared_actors(id, prototype_workspace_id),
        UNIQUE (id, prototype_workspace_id),
        CHECK (
            (actor_type = 'external_collaborator'
                AND actor_user_id IS NULL
                AND actor_shared_actor_id IS NOT NULL)
            OR (
                actor_type IN ('owner', 'internal_collaborator')
                AND actor_user_id IS NOT NULL
                AND actor_shared_actor_id IS NULL
            )
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_sessions_workspace_updated
    ON public.prototype_sessions(prototype_workspace_id, updated_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_sessions_workspace_active_updated
    ON public.prototype_sessions(prototype_workspace_id, revoked_at, updated_at, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_sessions_active_lookup
    ON public.prototype_sessions(
        prototype_workspace_id, base_snapshot_id, actor_type, actor_user_id,
        actor_shared_actor_id, share_link_id, revoked_at, expires_at, updated_at
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_sessions_revoked_at_cleanup
    ON public.prototype_sessions(revoked_at)
    WHERE revoked_at IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_sessions_expires_at_cleanup
    ON public.prototype_sessions(expires_at)
    WHERE expires_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS public.prototype_preview_handles (
        id TEXT PRIMARY KEY,
        preview_scope TEXT NOT NULL
            CHECK (preview_scope IN ('canonical', 'session')),
        scope_id TEXT NOT NULL,
        prototype_workspace_id TEXT NOT NULL,
        prototype_session_id TEXT,
        actor_key TEXT NOT NULL,
        target_ref TEXT NOT NULL,
        runtime_policy_profile TEXT NOT NULL,
        metadata_json JSONB NOT NULL DEFAULT '{}',
        is_active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        revoked_at TIMESTAMPTZ,
        FOREIGN KEY (prototype_workspace_id) REFERENCES public.prototype_workspaces(id) ON DELETE CASCADE,
        FOREIGN KEY (prototype_session_id, prototype_workspace_id)
            REFERENCES public.prototype_sessions(id, prototype_workspace_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_preview_handles_workspace
    ON public.prototype_preview_handles(prototype_workspace_id, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_preview_handles_session
    ON public.prototype_preview_handles(prototype_session_id, created_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_preview_handles_scope_active
    ON public.prototype_preview_handles(scope_id, is_active)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_prototype_preview_handles_active_scope
    ON public.prototype_preview_handles(scope_id)
    WHERE is_active
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_preview_handles_inactive_revoked_cleanup
    ON public.prototype_preview_handles(is_active, revoked_at)
    WHERE NOT is_active AND revoked_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS public.prototype_promotion_requests (
        id TEXT PRIMARY KEY,
        prototype_workspace_id TEXT NOT NULL,
        prototype_session_id TEXT NOT NULL,
        candidate_snapshot_id TEXT NOT NULL,
        requested_by_user_id BIGINT,
        requested_by_shared_actor_id TEXT,
        status TEXT NOT NULL
            CHECK (status IN ('pending', 'approved', 'rejected', 'promoted', 'stale')),
        reviewed_by_user_id BIGINT,
        review_notes TEXT,
        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (prototype_workspace_id) REFERENCES public.prototype_workspaces(id) ON DELETE CASCADE,
        FOREIGN KEY (prototype_session_id) REFERENCES public.prototype_sessions(id) ON DELETE CASCADE,
        FOREIGN KEY (candidate_snapshot_id, prototype_workspace_id)
            REFERENCES public.prototype_snapshots(id, prototype_workspace_id),
        FOREIGN KEY (prototype_session_id, prototype_workspace_id)
            REFERENCES public.prototype_sessions(id, prototype_workspace_id),
        CHECK (
            (requested_by_user_id IS NOT NULL AND requested_by_shared_actor_id IS NULL)
            OR (requested_by_user_id IS NULL AND requested_by_shared_actor_id IS NOT NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_promotion_requests_workspace_status
    ON public.prototype_promotion_requests(prototype_workspace_id, status)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prototype_promotion_requests_workspace_status_updated
    ON public.prototype_promotion_requests(prototype_workspace_id, status, updated_at)
    """,
)


async def ensure_prototype_tables_pg(pool: DatabasePool) -> bool:
    """Provision missing relations and indexes atomically after the users table exists."""
    try:
        async with pool.transaction() as conn:
            if not await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL):
                return False
            await acquire_schema_lock(conn.execute, "authnz", "prototype_workspaces")
            for statement in _PROTOTYPE_SCHEMA:
                await conn.execute(statement)
    except DatabaseError as exc:
        logger.bind(error_type=type(exc).__name__).error("PostgreSQL prototype schema installation failed")
        return False
    return True
