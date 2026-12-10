"""Estimate explicit Governor audience metadata using authoritative admin scope and grouped usage."""

import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management import governor_audience_repository as repository
from tldw_Server_API.app.services import admin_scope_service, admin_usage_service

_READ_ERRORS = (sqlite3.Error, asyncpg.PostgresError, asyncpg.InterfaceError, DatabaseError, OSError, RuntimeError, ValueError)


async def estimate_audiences(
    db, principal: AuthPrincipal, scopes: list[tuple[str, str]], user_id: int | None = None,
) -> list[dict[str, Any]]:
    """Count each user once per audience and retain unavailable sources as null."""
    if not scopes:
        return []
    org_ids = await admin_scope_service.get_admin_org_ids(principal, active_only=True)
    if user_id is not None:
        await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
    postgres = admin_usage_service._is_postgres_connection(db)
    people = await repository.visible_users(db, postgres, org_ids)
    users = {int(row[0]) for row in people}
    roles = {value.lower() for scope, value in scopes if scope == "role"}
    orgs = {int(value) for scope, value in scopes if scope == "org" and value.isdecimal()}
    if org_ids is not None:
        orgs.intersection_update(org_ids)
    role_members: dict[str, set[int]] = defaultdict(set)
    org_members: dict[int, set[int]] = defaultdict(set)
    for uid, role in people:
        if role in roles:
            role_members[role].add(int(uid))
    if roles:
        try:
            for uid, role in await repository.assigned_roles(db, postgres, sorted(roles)):
                if uid in users:
                    role_members[role].add(int(uid))
        except _READ_ERRORS as exc:
            logger.warning("Governor audience roles unavailable ({})", type(exc).__name__)
            roles.clear()
    if orgs:
        try:
            for uid, org in await repository.organization_members(db, postgres, sorted(orgs)):
                if uid in users:
                    org_members[int(org)].add(int(uid))
        except _READ_ERRORS as exc:
            logger.warning("Governor audience memberships unavailable ({})", type(exc).__name__)
            orgs.clear()

    usage = None
    if user_id is None:
        now = datetime.now(timezone.utc)
        lower = now - timedelta(days=1)
        # AuthNZ stores UTC without a timezone in PostgreSQL and ISO text in SQLite.
        start = lower.replace(tzinfo=None) if postgres else lower.isoformat()
        end = now.replace(tzinfo=None) if postgres else now.isoformat()
        try:
            rows = await admin_usage_service.fetch_llm_usage_summary(
                db, group_by="user", provider=None, org_ids=org_ids,
                start=start, end=end,
            )
            usage = {int(row["group_value"]): int(row["requests"]) for row in rows if str(row["group_value"]).isdecimal()}
        except _READ_ERRORS as exc:
            logger.warning("Governor audience usage unavailable ({})", type(exc).__name__)

    result = []
    for scope, value in scopes:
        members = None
        if scope == "global":
            members = users
        elif scope == "user" and value.isdecimal():
            members = users.intersection((int(value),))
        elif scope == "org" and value.isdecimal() and int(value) in orgs:
            members = org_members[int(value)]
        elif scope == "role" and value.lower() in roles:
            members = role_members[value.lower()]
        result.append({
            "scope": scope, "scope_id": value, "users": len(members) if members is not None else None,
            "requests_24h": sum(usage.get(uid, 0) for uid in members) if members is not None and usage is not None else None,
            "includes_user": user_id in members if members is not None and user_id is not None else None,
        })
    return result
