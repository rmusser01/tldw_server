"""Shared database selection for privilege snapshot cleanup and its admin preview."""

from __future__ import annotations

from datetime import datetime, timedelta

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows
from tldw_Server_API.app.core.PrivilegeMaps.db_utils import execute_transaction_sql


def _cutoffs(
    now: datetime,
    primary_days: int,
    weekly_days: int,
    is_postgres: bool,
) -> tuple[datetime | str | None, datetime | str | None]:
    """Compute both bounds at one instant, flooring weekly retention at the primary period."""

    def bound(days: int) -> datetime | str | None:
        if days <= 0:
            return None
        cutoff = now - timedelta(days=days)
        return cutoff if is_postgres else cutoff.isoformat()

    return bound(primary_days), bound(max(primary_days, weekly_days))


def _snapshot_sql(is_postgres: bool) -> tuple[str, str]:
    """Return the timestamp expression and duplicate rows used by both the preview and cleanup."""
    timestamp = "generated_at::timestamptz" if is_postgres else "generated_at"
    # The ISO week's Thursday identifies both the week and its year on SQLite.
    week = (
        "to_char(generated_at::timestamptz, 'IYYY-IW')"
        if is_postgres
        else "date(replace(replace(generated_at, 'Z', ''), '+00:00', ''), '-3 days', 'weekday 4')"
    )
    # Keep the scheduler's scope buckets and deterministic ordering for weekly representatives.
    duplicates = f"""
        SELECT snapshot_id, snapshot_time FROM (
            SELECT snapshot_id, {timestamp} AS snapshot_time, ROW_NUMBER() OVER (
                PARTITION BY COALESCE(org_id, '__global__'), COALESCE(team_id, '__none__'), {week}
                ORDER BY {timestamp}, snapshot_id ASC
            ) AS position
            FROM privilege_snapshots
            WHERE {timestamp} >= ? AND {timestamp} < ?
        ) AS weekly_snapshots WHERE position > 1
    """  # nosec B608
    return timestamp, duplicates


async def count_newly_prunable_snapshots(
    db_pool: DatabasePool,
    *,
    now: datetime,
    primary_days: int,
    weekly_days: int,
    proposed_primary_days: int,
    proposed_weekly_days: int,
) -> int:
    """Count IDs newly selected by a proposal, including any change of weekly representative."""
    is_postgres = db_pool.pool is not None
    timestamp, duplicates = _snapshot_sql(is_postgres)
    old_primary, old_weekly = _cutoffs(now, primary_days, weekly_days, is_postgres)
    new_primary, new_weekly = _cutoffs(now, proposed_primary_days, proposed_weekly_days, is_postgres)
    if new_weekly is None:
        return 0
    # Snapshots beyond the old weekly cutoff were already eligible. Bound the age scan to the difference.
    aged_out = f"{timestamp} < ?"
    age_params = [new_weekly]
    if old_weekly is not None:
        aged_out += f" AND {timestamp} >= ?"
        age_params.append(old_weekly)
    # A weekly extension can promote an expired row and displace the old representative.
    # Rank the entire proposed window first, then exclude rows the old age rule already removes.
    query = f"""
        WITH newly_expired AS (SELECT snapshot_id FROM privilege_snapshots WHERE {aged_out}),
             proposed_duplicates AS ({duplicates}),
             existing_duplicates AS ({duplicates})
        SELECT COUNT(*) FROM (
            SELECT snapshot_id FROM newly_expired
            UNION ALL
            SELECT snapshot_id FROM proposed_duplicates WHERE snapshot_time >= COALESCE(?, snapshot_time)
            EXCEPT
            SELECT snapshot_id FROM existing_duplicates
        ) AS newly_prunable
    """  # nosec B608
    return int(
        await db_pool.fetchval(query, *age_params, new_weekly, new_primary, old_weekly, old_primary, old_weekly) or 0
    )


async def prune_privilege_snapshots(
    db_pool: DatabasePool,
    *,
    now: datetime,
    primary_days: int,
    weekly_days: int,
) -> tuple[int, int]:
    """Purge aged and duplicate snapshots in one transaction, returning the two metric counts."""
    is_postgres = db_pool.pool is not None
    timestamp, duplicate_rows = _snapshot_sql(is_postgres)
    primary_cutoff, weekly_cutoff = _cutoffs(now, primary_days, weekly_days, is_postgres)
    if weekly_cutoff is None:
        return 0, 0
    duplicates_pruned = 0
    async with db_pool.transaction() as conn:
        expired = await execute_transaction_sql(
            db_pool,
            conn,
            f"DELETE FROM privilege_snapshots WHERE {timestamp} < ?",  # nosec B608
            (weekly_cutoff,),
        )
        if primary_cutoff is not None and primary_cutoff != weekly_cutoff:
            duplicates = await execute_transaction_sql(
                db_pool,
                conn,
                "DELETE FROM privilege_snapshots WHERE snapshot_id IN ("  # nosec B608
                f"SELECT snapshot_id FROM ({duplicate_rows}) AS duplicates)",
                (weekly_cutoff, primary_cutoff),
            )
            duplicates_pruned = max(0, affected_rows(duplicates))
    return max(0, affected_rows(expired)), duplicates_pruned
