"""Private, keyset-paged reads for the administrative BYOK validation worker."""

from __future__ import annotations

import string
from collections.abc import AsyncIterator
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import row_dict
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import (
    ProviderCredentialAliasConflictError,
    fold_provider_credential_rows,
)
from tldw_Server_API.app.core.Utils.provider_identity import (
    PROVIDER_ALIASES,
    canonical_provider_name,
    provider_lookup_names,
)


async def _validation_pages(
    pool: DatabasePool,
    *,
    shared: bool,
    org_id: int | None,
    provider: str | None,
    page_size: int,
) -> AsyncIterator[dict[str, Any]]:
    """Release the connection between pages and order duplicate spellings together."""
    if page_size <= 0:
        raise ValueError("A positive validation page size is required")
    if shared:
        query = """
            WITH candidates AS (
            SELECT s.scope_type, s.scope_id, s.provider, s.encrypted_blob, s.revoked_at,
                   lower(trim(s.provider, ?)) AS spelling
            FROM org_provider_secrets s
            WHERE s.scope_type IN ('org', 'team')
        """
        owner_filter = """
            AND ((s.scope_type = 'org' AND s.scope_id = ?)
                OR (s.scope_type = 'team' AND EXISTS (
                    SELECT 1 FROM teams t WHERE t.id = s.scope_id AND t.org_id = ?
                )))
        """
    else:
        query = """
            WITH candidates AS (
            SELECT 'user' AS scope_type, s.user_id AS scope_id, s.provider, s.encrypted_blob, s.revoked_at,
                   lower(trim(s.provider, ?)) AS spelling
            FROM user_provider_secrets s
            JOIN users u ON u.id = s.user_id
            WHERE 1 = 1
        """
        owner_filter = """
            AND EXISTS (SELECT 1 FROM org_members m
                        WHERE m.user_id = s.user_id AND m.org_id = ? AND m.status = 'active')
        """

    if pool.pool is not None:
        query = query.replace("trim(", "btrim(")
    params: list[Any] = [string.whitespace]
    if org_id is not None:
        query += owner_filter
        params.extend([org_id, org_id] if shared else [org_id])
    query += ") SELECT scope_type, scope_id, provider, encrypted_blob, revoked_at, spelling FROM candidates WHERE 1 = 1"
    if provider:
        names = provider_lookup_names(provider)
        query += " AND spelling IN (" + ", ".join("?" for _ in names) + ")"
        params.extend(names)

    cursor: tuple[Any, ...] = ()
    while True:
        sql = query
        if cursor:
            sql += " AND (scope_type, scope_id, spelling, provider) > (?, ?, ?, ?)"
        sql += " ORDER BY scope_type, scope_id, spelling, provider LIMIT ?"
        rows = await pool.fetchall(sql, *params, *cursor, page_size)
        for raw in rows:
            yield row_dict(raw)
        if len(rows) < page_size:
            break
        last = row_dict(rows[-1])
        cursor = (last["scope_type"], last["scope_id"], last["spelling"], last["provider"])


async def iter_validation_rows(
    pool: DatabasePool,
    *,
    shared: bool,
    org_id: int | None,
    provider: str | None,
    page_size: int,
) -> AsyncIterator[dict[str, Any]]:
    """Fold aliases across pages without extending the public metadata projections.

    Keep only the current owner's registered alias groups and a single adjacent
    spelling for providers without aliases. Revoked canonical rows take priority.
    """
    owner = None
    pending: dict[str, list[dict[str, Any]]] = {}
    adjacent: str | None = None
    async for row in _validation_pages(
        pool, shared=shared, org_id=org_id, provider=provider, page_size=page_size
    ):
        identity = (row["scope_type"], row["scope_id"])
        canonical = canonical_provider_name(row["provider"])
        if owner != identity:
            for group in pending.values():
                for resolved in fold_provider_credential_rows(group):
                    yield resolved
            pending.clear()
            owner = identity
        elif adjacent is not None and adjacent != canonical:
            for resolved in fold_provider_credential_rows(pending.pop(adjacent)):
                yield resolved

        adjacent = None if canonical in PROVIDER_ALIASES else canonical
        group = pending.setdefault(canonical, [])
        if row["spelling"] == canonical:
            if group and group[0]["spelling"] == canonical:
                raise ProviderCredentialAliasConflictError("conflicting canonical provider credentials")
            group[:] = [row]
        elif len(group) < 2:
            # Two legacy rows suffice to report a conflict if no canonical row follows.
            group.append(row)

    for group in pending.values():
        for resolved in fold_provider_credential_rows(group):
            yield resolved
