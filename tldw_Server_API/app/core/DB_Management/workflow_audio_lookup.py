"""Indexed Watchlist run correlation for Workflow history, including pre-key rows."""

from __future__ import annotations

# Workflow JSON columns are TEXT. A malformed historical field must not prevent an
# index build or hide a valid lower-precedence field in the same row.
POSTGRES_JSON_HELPER = """
CREATE FUNCTION public.workflow_audio_json(value text) RETURNS jsonb
LANGUAGE plpgsql IMMUTABLE STRICT SET search_path = pg_catalog AS $$
BEGIN
    RETURN value::jsonb;
EXCEPTION WHEN data_exception THEN
    RETURN NULL;
END;
$$
"""


def _field(key: str, postgres: bool) -> str:
    """Match the projection's per-field precedence, including snapshot metadata."""
    values = []
    for column in ("metadata_json", "definition_snapshot_json", "inputs_json"):
        nested = column == "definition_snapshot_json"
        if postgres:
            path = "->'metadata'" if nested else ""
            values.append(f"public.workflow_audio_json({column}){path}->>'{key}'")
        else:
            path = "$.metadata" if nested else "$"
            values.append(
                f"CASE WHEN json_valid({column}) THEN CAST(json_extract({column}, '{path}.{key}') AS TEXT) END"
            )
    return "COALESCE(" + ", ".join(values) + ")"


def _audio_source(postgres: bool) -> str:
    """Keep source-less historical rows while excluding unrelated workflow sources."""
    source = _field("source", postgres)
    return f"({source} IS NULL OR {source} = 'watchlist_audio_briefing')"


def audio_indexes(postgres: bool) -> tuple[str, str]:
    """Index both request-specific and historical newest-first lookups."""
    run = _field("watchlist_run_id", postgres)
    request = _field("audio_request_id", postgres)
    # Bound B-tree entries even for unrelated workflows with oversized inputs.
    prefix = f"ON workflow_runs (tenant_id, user_id, substr({run}, 1, 32), "
    suffix = f"created_at DESC, run_id DESC) WHERE {run} IS NOT NULL AND {_audio_source(postgres)}"
    return (
        "CREATE INDEX IF NOT EXISTS idx_runs_audio_history_scoped " + prefix + suffix,
        "CREATE INDEX IF NOT EXISTS idx_runs_audio_request_scoped "
        + prefix
        + f"substr(trim({request}), 1, 128), "
        + suffix,
    )


def audio_lookup(
    *,
    postgres: bool,
    tenant_id: str,
    user_id: str,
    run_id: int,
    job_id: str | int | None,
    audio_request_id: str | None,
) -> tuple[str, tuple[str, ...]]:
    """Use fixed SQL expressions shared with the indexes. Bind all caller data."""
    run = _field("watchlist_run_id", postgres)
    clauses = [
        "tenant_id = ?",
        "user_id = ?",
        f"{run} IS NOT NULL",
        f"substr({run}, 1, 32) = ?",
        f"{run} = ?",
        _audio_source(postgres),
    ]
    params = [tenant_id, user_id, str(run_id)[:32], str(run_id)]
    normalized_request = audio_request_id.strip() if audio_request_id else ""
    if normalized_request:
        request = _field("audio_request_id", postgres)
        clauses.extend([f"substr(trim({request}), 1, 128) = ?", f"trim({request}) = ?"])
        params.extend([normalized_request[:128], normalized_request])
    if job_id is not None:
        job = _field("watchlist_job_id", postgres)
        clauses.append(f"({job} IS NULL OR {job} = ?)")
        params.append(str(job_id))
    query = " ".join(
        ("SELECT * FROM workflow_runs WHERE", " AND ".join(clauses), "ORDER BY created_at DESC, run_id DESC LIMIT 1")
    )
    return query, tuple(params)
