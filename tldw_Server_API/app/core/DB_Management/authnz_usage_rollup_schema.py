"""Additive AuthNZ schema for HTTP and LLM retention coverage on both stores."""

USAGE_ROLLUP_RETENTION_DDL = """
    CREATE TABLE IF NOT EXISTS usage_rollup_retention (
        stream TEXT PRIMARY KEY,
        partial_through DATE NOT NULL
    )
"""

# A null weight identifies pre-upgrade summaries. A zero records no timed requests.
ADD_SQLITE_LATENCY_SAMPLES = "ALTER TABLE usage_daily ADD COLUMN latency_samples INTEGER"
ADD_POSTGRES_LATENCY_SAMPLES = "ALTER TABLE usage_daily ADD COLUMN IF NOT EXISTS latency_samples BIGINT"


def needs_latency_samples(columns: set[str]) -> bool:
    """Skip incomplete bootstrap layouts where usage_daily does not yet exist."""
    return bool(columns) and "latency_samples" not in columns
