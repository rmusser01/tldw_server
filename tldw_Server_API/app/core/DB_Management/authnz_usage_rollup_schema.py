"""Additive AuthNZ schema for HTTP and LLM retention coverage on both stores."""

USAGE_ROLLUP_RETENTION_DDL = """
    CREATE TABLE IF NOT EXISTS usage_rollup_retention (
        stream TEXT PRIMARY KEY,
        partial_through DATE NOT NULL
    )
"""
