"""Parameterized privilege trend statements shared by SQLite and PostgreSQL."""

# Stay within SQLite's legacy 999-bind budget even on older builds.
SNAPSHOT_BATCH_SIZE = 90  # 11 parameters per row
BASELINE_BATCH_SIZE = 900  # one parameter per key plus six shared parameters


def snapshot_upsert_sql(size: int) -> str:
    """Replace the values of each existing bucket at this exact timestamp."""
    # Only fixed placeholder groups are repeated. All values are bound.
    rows = ", ".join(["(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"] * size)
    return f"""
        INSERT INTO privilege_trend_history (
            scope, group_by, bucket_key, team_bucket, org_bucket, generated_at,
            users, endpoints, scopes, catalog_version, metadata_json
        ) VALUES {rows}
        ON CONFLICT (scope, group_by, bucket_key, team_bucket, org_bucket, generated_at)
        DO UPDATE SET users = excluded.users, endpoints = excluded.endpoints,
                      scopes = excluded.scopes, catalog_version = excluded.catalog_version,
                      metadata_json = excluded.metadata_json
    """  # nosec B608


def baseline_sql(size: int) -> str:
    """Pick one timestamp per requested key, then fetch the matching counts."""
    # Only question marks are interpolated. All keys and filters are bound.
    keys = ", ".join(["?"] * size)
    return f"""
        WITH baselines AS (
            SELECT scope, group_by, bucket_key, team_bucket, org_bucket,
                   COALESCE(
                       MAX(CASE WHEN generated_at <= ? THEN generated_at END),
                       MIN(CASE WHEN generated_at > ? THEN generated_at END)
                   ) AS generated_at
            FROM privilege_trend_history
            WHERE scope = ? AND group_by = ? AND team_bucket = ? AND org_bucket = ?
              AND bucket_key IN ({keys})
            GROUP BY scope, group_by, bucket_key, team_bucket, org_bucket
        )
        SELECT bucket_key, users, endpoints, scopes, generated_at
        FROM baselines JOIN privilege_trend_history
        USING (scope, group_by, bucket_key, team_bucket, org_bucket, generated_at)
    """  # nosec B608
