"""Read admin LLM reports on the caller's AuthNZ transaction."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.transaction_queries import as_dict, fetch_all


async def tokens_today(db: Any, *, postgres: bool) -> dict[str, Any]:
    """Sum one UTC day using the timestamp index on both backends."""
    select = """
        SELECT COALESCE(SUM(prompt_tokens), 0) AS prompt,
               COALESCE(SUM(completion_tokens), 0) AS completion,
               COALESCE(SUM(total_tokens), 0) AS total
        FROM llm_usage_log
    """
    if postgres:
        row = await db.fetchrow(select + """
            WHERE ts >= date_trunc('day', CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
              AND ts < date_trunc('day', CURRENT_TIMESTAMP AT TIME ZONE 'UTC') + INTERVAL '1 day'
            """)
    else:
        # Bound the index scan by local dates, allowing one day either side
        # for ISO offsets. Compare the actual instants inside that range.
        cursor = await db.execute(select + """
            WHERE ts >= date('now', '-1 day') AND ts < date('now', '+2 days')
              AND julianday(ts) >= julianday('now', 'start of day')
              AND julianday(ts) < julianday('now', 'start of day', '+1 day')
            """)
        row = await cursor.fetchone()
    return as_dict(row, ("prompt", "completion", "total"))


async def cost_attribution(
    db: Any, *, postgres: bool, by_org: bool, org_ids: list[int] | None, range_days: int
) -> list[dict[str, Any]]:
    """Group recorded prices once per call, leaving incomplete totals unknown.

    Explicit billing scope wins. For legacy non-MCP rows the recorded API
    key can identify an organization. Current memberships cannot establish
    which organization incurred a particular call. Apply that same scope to
    user reports so an org cannot see another org's share of a user's spend.
    """
    if org_ids == []:
        return []

    entity = "org_id" if by_org else "user_id"
    args: list[Any]
    if postgres:
        window = """ts >= (CURRENT_TIMESTAMP AT TIME ZONE 'UTC') - (? * INTERVAL '1 day')
                    AND ts <= (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')"""
        args = [int(range_days)]
    else:
        # SQLite text order differs from UTC order for ISO offsets and T separators.
        modifier = f"-{int(range_days)} days"
        window = """ts >= date('now', ?, '-1 day') AND ts < date('now', '+2 days')
                    AND julianday(ts) BETWEEN julianday('now', ?) AND julianday('now')"""
        args = [modifier, modifier]

    scope = ""
    if org_ids is not None:
        if postgres:
            scope = "AND org_id = ANY(?)"
            args.append(org_ids)
        else:
            scope = "AND org_id IN (" + ",".join("?" for _ in org_ids) + ")"
            args.extend(org_ids)

    # Interpolated fragments are fixed expressions or placeholders. Bind all values.
    sql = f"""
        WITH attributed AS (
            SELECT llm_usage_log.user_id,
                   COALESCE(billing_org_id, ak.org_id) AS org_id,
                   total_tokens, prompt_tokens, completion_tokens, total_cost_usd
            FROM llm_usage_log
            LEFT JOIN api_keys ak ON llm_usage_log.key_id = ak.id
              AND COALESCE(operation, '') <> 'mcp_model_completion'
            WHERE {window}
        )
        SELECT {entity} AS entity_id, COUNT(*) AS request_count,
               COALESCE(SUM(total_tokens), 0) AS total_tokens,
               COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
               COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
               CASE WHEN COUNT(total_cost_usd) = COUNT(*) THEN SUM(total_cost_usd) END AS estimated_cost_usd
        FROM attributed
        WHERE {entity} IS NOT NULL {scope}
        GROUP BY {entity}
        ORDER BY total_tokens DESC, entity_id
        LIMIT 50
    """  # nosec B608
    return await fetch_all(
        db,
        postgres,
        sql,
        args,
        ("entity_id", "request_count", "total_tokens", "prompt_tokens", "completion_tokens", "estimated_cost_usd"),
    )
