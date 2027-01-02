"""Durable allocation of a Watchlist run's output publication numbers."""

from __future__ import annotations

from typing import Any

from .backends.base import BackendType, DatabaseBackend, DatabaseError
from .backends.pg_rls_policies import COLLECTIONS_LEDGER_OWNER

_TABLE = """
    CREATE TABLE IF NOT EXISTS watchlist_output_versions (
        user_id TEXT NOT NULL,
        run_id BIGINT NOT NULL,
        last_version BIGINT NOT NULL CHECK (last_version >= 0),
        PRIMARY KEY (user_id, run_id)
    )
"""

# Both native stores ignore malformed metadata, negative versions and nonnumeric text.
# Numeric JSON values follow the historical int() truncation. An oversized legacy
# number exhausts its own run instead of restarting the sequence.
_PG_VERSION = """
    CREATE OR REPLACE FUNCTION public.watchlist_legacy_output_version(metadata TEXT)
    RETURNS BIGINT LANGUAGE plpgsql IMMUTABLE STRICT AS $version$
    DECLARE value json; digits text; n numeric;
    BEGIN
        value := metadata::json -> 'version';
        IF json_typeof(value)='number' THEN
            n := trunc((value::text)::numeric);
        ELSIF json_typeof(value)='string' THEN
            digits := btrim(value #>> '{}', E' \t\r\n');
            IF digits !~ '^[+]{0,1}[0-9]+(_[0-9]+)*$' THEN RETURN 0; END IF;
            digits := ltrim(replace(digits, '_', ''), '+0');
            IF length(digits) > 19 THEN RETURN 9223372036854775807; END IF;
            n := coalesce(nullif(digits,''), '0')::numeric;
        ELSIF value::text='true' THEN
            RETURN 1;
        ELSE
            RETURN 0;
        END IF;
        RETURN least(greatest(n, 0), 9223372036854775807)::bigint;
    EXCEPTION
        WHEN numeric_value_out_of_range THEN
            RETURN CASE WHEN left(value::text,1)='-' THEN 0 ELSE 9223372036854775807 END;
        WHEN data_exception THEN RETURN 0;
    END;
    $version$
"""

_UPSERT = """
    ON CONFLICT(user_id, run_id) DO UPDATE SET last_version=excluded.last_version
    WHERE excluded.last_version > watchlist_output_versions.last_version
"""

_PG_TRIGGER = f"""
    CREATE OR REPLACE FUNCTION public.record_watchlist_output_version() RETURNS trigger
    LANGUAGE plpgsql AS $record$
    DECLARE version_number bigint;
    BEGIN
        IF NEW.run_id IS NOT NULL THEN
            version_number := public.watchlist_legacy_output_version(NEW.metadata_json);
            IF TG_OP = 'UPDATE'
               AND OLD.user_id IS NOT DISTINCT FROM NEW.user_id
               AND OLD.run_id IS NOT DISTINCT FROM NEW.run_id
               AND version_number <= COALESCE(public.watchlist_legacy_output_version(OLD.metadata_json), 0)
            THEN
                RETURN NEW;
            END IF;
            IF version_number > 0 THEN
                INSERT INTO public.watchlist_output_versions(user_id, run_id, last_version)
                VALUES(NEW.user_id, NEW.run_id, version_number)
                {_UPSERT};
            END IF;
        END IF;
        RETURN NEW;
    END;
    $record$
"""  # nosec B608 -- Only the fixed conflict clause is interpolated.


def _sqlite_backfill(*, inserted_row: bool = False) -> str:
    """Build the initial aggregate or one trigger's upsert from fixed SQL projections."""
    source = (
        "SELECT NEW.user_id, NEW.run_id, NEW.metadata_json"
        if inserted_row
        else "SELECT user_id, run_id, metadata_json FROM outputs"
    )
    return f"""
        INSERT INTO watchlist_output_versions(user_id, run_id, last_version)
        SELECT user_id, run_id, max(version) FROM (
            WITH source(user_id, run_id, metadata) AS ({source}),
            parsed AS (
                SELECT user_id, run_id, CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.version') END AS raw
                FROM source WHERE run_id IS NOT NULL
            ), normalized AS (
                SELECT user_id, run_id, raw, trim(raw, ' ' || char(9) || char(10) || char(13)) AS txt FROM parsed
            ), digits AS (
                SELECT user_id, run_id, raw, CASE WHEN substr(txt,1,1)='+' THEN substr(txt,2) ELSE txt END AS num
                FROM normalized
            )
            SELECT user_id, run_id, CASE
                WHEN typeof(raw) IN ('integer','real') THEN cast(raw AS integer)
                WHEN typeof(raw)='text' AND num<>'' AND num NOT GLOB '*[^0-9_]*'
                     AND substr(num,1,1)<>'_' AND substr(num,-1)<>'_' AND instr(num,'__')=0
                     THEN cast(replace(num, '_', '') AS integer)
                ELSE 0 END AS version
            FROM digits
        ) WHERE version > 0 GROUP BY user_id, run_id
        {_UPSERT}
    """  # nosec B608 -- Both projections and the conflict clause are fixed SQL.


def output_versions_ready(backend: DatabaseBackend, connection: Any | None = None) -> bool:
    """A restored pre-upgrade database needs its ledger and active write triggers."""
    if backend.backend_type == BackendType.POSTGRESQL:
        sql = """
            SELECT to_regclass('public.watchlist_output_versions') IS NOT NULL AND EXISTS (
                SELECT 1 FROM pg_trigger WHERE tgrelid=to_regclass('public.outputs')
                AND tgname='record_watchlist_output_version' AND tgenabled IN ('O','A')
                AND tgfoid=to_regprocedure('public.record_watchlist_output_version()')
                AND to_regprocedure('public.watchlist_legacy_output_version(text)') IS NOT NULL
            ) AS ready
        """
    else:
        sql = """
            SELECT count(*)=3 AS ready FROM sqlite_master
            WHERE (type='table' AND name='watchlist_output_versions') OR
                (type='trigger' AND tbl_name='outputs' AND name IN
                 ('record_watchlist_output_version_insert','record_watchlist_output_version_update'))
        """
    return bool(backend.execute(sql, connection=connection).rows[0]["ready"])


def ensure_output_versions(backend: DatabaseBackend) -> None:
    """Capture retained versions once while serializing catalog repair with output writers."""
    if output_versions_ready(backend):
        return
    with backend.transaction() as conn:

        def execute(sql: str) -> None:
            backend.execute(sql, connection=conn)

        if backend.backend_type == BackendType.POSTGRESQL:
            execute("LOCK TABLE public.outputs IN SHARE ROW EXCLUSIVE MODE")
            if output_versions_ready(backend, conn):
                return
            execute(_TABLE.replace("watchlist_output_versions", "public.watchlist_output_versions"))
            # A partial restore can leave a forced owner policy but lose a trigger.
            # The schema owner must reseed every owner in this locked transaction.
            execute("ALTER TABLE public.watchlist_output_versions NO FORCE ROW LEVEL SECURITY")
            execute(_PG_VERSION)
            execute(_PG_TRIGGER)
            execute("DROP TRIGGER IF EXISTS record_watchlist_output_version ON public.outputs")
            execute(
                "CREATE TRIGGER record_watchlist_output_version AFTER INSERT OR UPDATE OF user_id, run_id, metadata_json "
                "ON public.outputs FOR EACH ROW EXECUTE FUNCTION public.record_watchlist_output_version()"
            )
            execute(
                f"""
                INSERT INTO public.watchlist_output_versions(user_id, run_id, last_version)
                SELECT user_id, run_id, max(public.watchlist_legacy_output_version(metadata_json))
                FROM public.outputs WHERE run_id IS NOT NULL GROUP BY user_id,run_id
                HAVING max(public.watchlist_legacy_output_version(metadata_json)) > 0
                {_UPSERT}
            """  # nosec B608 -- Only the fixed conflict clause is interpolated.
            )
            execute("ALTER TABLE public.watchlist_output_versions ENABLE ROW LEVEL SECURITY")
            execute("ALTER TABLE public.watchlist_output_versions FORCE ROW LEVEL SECURITY")
            execute("DROP POLICY IF EXISTS collections_owner ON public.watchlist_output_versions")
            execute(
                f"CREATE POLICY collections_owner ON public.watchlist_output_versions "
                f"USING ({COLLECTIONS_LEDGER_OWNER}) WITH CHECK ({COLLECTIONS_LEDGER_OWNER})"
            )
        else:
            execute(_TABLE)
            if output_versions_ready(backend, conn):
                return
            observe = _sqlite_backfill(inserted_row=True)
            for name, event in (("insert", "INSERT"), ("update", "UPDATE OF user_id, run_id, metadata_json")):
                execute(
                    f"CREATE TRIGGER IF NOT EXISTS record_watchlist_output_version_{name} AFTER {event} "
                    f"ON outputs WHEN NEW.run_id IS NOT NULL BEGIN {observe}; END"
                )
            execute(_sqlite_backfill())


class WatchlistOutputVersionExhaustedError(DatabaseError):
    """Raised when a run's Watchlist output version counter reaches INT64_MAX."""


def allocate_output_version(backend: DatabaseBackend, user_id: str, run_id: int) -> int:
    """Reserve one number for a publication group, retaining it after failure or deletion."""
    row = backend.execute(
        """
        INSERT INTO watchlist_output_versions(user_id, run_id, last_version) VALUES(?, ?, 1)
        ON CONFLICT(user_id, run_id) DO UPDATE SET last_version=watchlist_output_versions.last_version+1
        WHERE watchlist_output_versions.last_version < 9223372036854775807
        RETURNING last_version
        """,
        (user_id, run_id),
    ).first
    if row is None:
        raise WatchlistOutputVersionExhaustedError("Watchlist output version range is exhausted")
    return int(row["last_version"])
