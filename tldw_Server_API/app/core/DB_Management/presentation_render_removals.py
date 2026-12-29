"""Remember permanently removed render publications across every Outputs deletion path."""

from typing import Any

from .backends.base import BackendType, DatabaseBackend, DatabaseError
from .backends.pg_rls_policies import COLLECTIONS_LEDGER_OWNER

# Collections startup requires this to be the table's only policy, under this name.
_OWNER = f"({COLLECTIONS_LEDGER_OWNER})"
_PG_ISOLATION = (
    "ALTER TABLE public.removed_presentation_renders ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE public.removed_presentation_renders FORCE ROW LEVEL SECURITY",
    "DROP POLICY IF EXISTS collections_owner ON public.removed_presentation_renders",
    "CREATE POLICY collections_owner ON public.removed_presentation_renders "
    f"USING {_OWNER} WITH CHECK {_OWNER}",
)

_TABLE = """
CREATE TABLE IF NOT EXISTS removed_presentation_renders (
    user_id TEXT NOT NULL,
    render_key TEXT NOT NULL,
    file_token TEXT NOT NULL,
    PRIMARY KEY (user_id, render_key)
)
"""

# Capture identity at deletion so rows from older workers are covered without a
# history scan. Keep only the opaque filename token, never the path or metadata.
_SQLITE_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS record_removed_presentation_render
AFTER DELETE ON outputs FOR EACH ROW
WHEN OLD.type = 'presentation_render' AND OLD.job_id IS NOT NULL AND OLD.format IN ('mp4', 'webm')
BEGIN
    INSERT INTO removed_presentation_renders (user_id, render_key, file_token)
    SELECT OLD.user_id, render_key,
           CASE WHEN length(token) = 32 AND token NOT GLOB '*[^0-9a-f]*'
                     AND substr(OLD.storage_path, -length(OLD.format)-34, 1) = '-'
                     AND substr(OLD.storage_path, -length(OLD.format)-1) = '.' || OLD.format
                THEN token ELSE '' END
    FROM (
        SELECT CASE
            WHEN OLD.idempotency_key LIKE 'presentation-render:%' THEN OLD.idempotency_key
            WHEN OLD.idempotency_key IS NULL AND json_valid(OLD.metadata_json) THEN
                CASE WHEN json_type(OLD.metadata_json, '$.presentation_id') = 'text'
                           AND json_type(OLD.metadata_json, '$.presentation_version') IN ('integer', 'real', 'true')
                           AND json_extract(OLD.metadata_json, '$.presentation_version') =
                               CAST(json_extract(OLD.metadata_json, '$.presentation_version') AS INTEGER)
                THEN 'legacy-presentation-render:' || OLD.job_id || ':' ||
                     json_extract(OLD.metadata_json, '$.presentation_id') || ':' ||
                     CAST(json_extract(OLD.metadata_json, '$.presentation_version') AS INTEGER) || ':' || OLD.format END
            END AS render_key,
            substr(OLD.storage_path, -length(OLD.format)-33, 32) AS token
    ) WHERE render_key IS NOT NULL
    ON CONFLICT (user_id, render_key) DO NOTHING;
END
"""

_PG_FUNCTION = """
CREATE OR REPLACE FUNCTION public.record_removed_presentation_render() RETURNS trigger
LANGUAGE plpgsql AS $body$
DECLARE
    render_key text;
    metadata jsonb;
    version numeric;
BEGIN
    IF OLD.idempotency_key LIKE 'presentation-render:%' THEN
        render_key := OLD.idempotency_key;
    ELSIF OLD.idempotency_key IS NULL THEN
        BEGIN
            metadata := OLD.metadata_json::jsonb;
        EXCEPTION WHEN data_exception THEN
            RETURN OLD;
        END;
        IF jsonb_typeof(metadata->'presentation_version') = 'number' THEN
            version := (metadata->>'presentation_version')::numeric;
        ELSIF metadata->'presentation_version' = 'true'::jsonb THEN
            version := 1;
        END IF;
        IF jsonb_typeof(metadata->'presentation_id') = 'string' AND version = trunc(version)
            AND version BETWEEN 1 AND 9223372036854775807 THEN
            render_key := 'legacy-presentation-render:' || OLD.job_id || ':' ||
                (metadata->>'presentation_id') || ':' || trunc(version)::text || ':' || OLD.format;
        END IF;
    END IF;
    IF render_key IS NOT NULL THEN
        INSERT INTO public.removed_presentation_renders (user_id, render_key, file_token)
        VALUES (OLD.user_id, render_key,
                COALESCE(substring(OLD.storage_path FROM '-([0-9a-f]{32})[.](mp4|webm)$'), ''))
        ON CONFLICT DO NOTHING;
    END IF;
    RETURN OLD;
END
$body$
"""

_PG_TRIGGER = """
CREATE TRIGGER record_removed_presentation_render AFTER DELETE ON public.outputs FOR EACH ROW
WHEN (OLD.type = 'presentation_render' AND OLD.job_id IS NOT NULL AND OLD.format IN ('mp4', 'webm'))
EXECUTE FUNCTION public.record_removed_presentation_render()
"""


def render_removals_ready(backend: DatabaseBackend, connection: Any | None = None) -> bool:
    """Check the actual table and enabled delete trigger on the current catalog."""
    if backend.backend_type == BackendType.POSTGRESQL:
        query = """
        SELECT EXISTS (
            SELECT 1 FROM pg_class c JOIN pg_policy p ON p.polrelid = c.oid
            WHERE c.oid = to_regclass('public.removed_presentation_renders')
              AND c.relrowsecurity AND c.relforcerowsecurity
            GROUP BY c.oid
            HAVING count(*) = 1 AND bool_and(
                p.polname = 'collections_owner' AND p.polcmd = '*' AND p.polpermissive
                AND p.polroles = ARRAY[0::oid]
                AND pg_get_expr(p.polqual, c.oid) = ?
                AND pg_get_expr(p.polwithcheck, c.oid) = ?
            )
        ) AND EXISTS (
            SELECT 1 FROM pg_trigger WHERE tgrelid = to_regclass('public.outputs')
            AND tgname = 'record_removed_presentation_render' AND tgenabled IN ('O', 'A')
            AND tgtype = 9 AND tgfoid = to_regprocedure('public.record_removed_presentation_render()')
        ) AS ready
        """
    else:
        query = """
        SELECT count(*) = 2 AS ready FROM sqlite_master
        WHERE (type = 'table' AND name = 'removed_presentation_renders')
           OR (type = 'trigger' AND tbl_name = 'outputs' AND name = 'record_removed_presentation_render')
        """
    params = (_OWNER, _OWNER) if backend.backend_type == BackendType.POSTGRESQL else ()
    row = backend.execute(query, params, connection=connection).first
    return row is not None and bool(row["ready"])


def ensure_render_removals(backend: DatabaseBackend) -> None:
    """Install the deletion receipt atomically as the Collections schema owner."""
    if render_removals_ready(backend):
        return
    with backend.transaction() as connection:
        if backend.backend_type == BackendType.POSTGRESQL:
            # Two owner processes upgrading the same catalog must agree before
            # any physical deletion can outlive its receipt.
            backend.execute("LOCK TABLE public.outputs IN SHARE ROW EXCLUSIVE MODE", connection=connection)
            if render_removals_ready(backend, connection):
                return
            backend.execute(_TABLE, connection=connection)
            for statement in _PG_ISOLATION:
                backend.execute(statement, connection=connection)
            backend.execute(_PG_FUNCTION, connection=connection)
            backend.execute(
                "DROP TRIGGER IF EXISTS record_removed_presentation_render ON public.outputs", connection=connection
            )
            backend.execute(_PG_TRIGGER, connection=connection)
            if not render_removals_ready(backend, connection):
                raise DatabaseError("Render removal trigger or owner policy failed validation")
        else:
            backend.execute(_TABLE, connection=connection)
            backend.execute(_SQLITE_TRIGGER, connection=connection)
