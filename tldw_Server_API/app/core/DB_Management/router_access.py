"""Queries for full router access populations on current and legacy usage ledgers."""


def access_summary_sql(columns: set[str], join_clause: str, where_clause: str) -> str:
    """Reuse the report's bound scope and group absent legacy dimensions as unknown."""
    token, ip, agent = (
        f"COALESCE(NULLIF(TRIM({name}), ''), 'unknown')" if name in columns else "'unknown'"
        for name in ("token_name", "remote_ip", "user_agent")
    )
    return (
        "SELECT "  # nosec B608 - fixed expressions and internal clauses with bound parameters
        f"COUNT(DISTINCT {token}) AS token_names_total, "
        f"COUNT(DISTINCT {ip}) AS remote_ips_total, "
        f"COUNT(DISTINCT {agent}) AS user_agents_total, "
        f"COUNT(CASE WHEN {ip} = 'unknown' THEN 1 END) AS anonymous_requests "
        f"FROM llm_usage_log{join_clause}{where_clause}"
    )
