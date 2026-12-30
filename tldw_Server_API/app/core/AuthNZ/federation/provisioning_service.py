from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.account_lock import assert_identity_write_allowed
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _has_postgres_concurrency_sqlstate
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseConcurrencyConflict, TransactionError
from tldw_Server_API.app.core.AuthNZ.federation.grant_plan import Grant, GrantPlan, apply_result
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    AnchorOwnership,
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import (
    FederatedIdentityConflict,
    FederatedIdentityRepo,
)
from tldw_Server_API.app.core.AuthNZ.repos.federated_managed_grant_repo import FederatedManagedGrantRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import (
    AuthnzOrgsTeamsRepo,
)
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.transaction_policy import get_authnz_transaction_policy
from tldw_Server_API.app.core.DB_Management import federated_grants as storage

_FEDERATION_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(
    trusted_reason=TrustedMembershipReason.BOOTSTRAP,
)

UNVERIFIED_EMAIL_REFUSAL = (
    "The identity provider did not confirm this email address (email_verified), "
    "so it cannot be used to link or create an account."
)
UNVERIFIED_EMAIL_WARNING = (
    "The identity provider did not confirm this email address (email_verified); "
    "set provisioning_policy.assume_email_verified only if it verifies every address"
)


def email_claim_trusted(provider: Mapping[str, Any], mapped_claims: Mapping[str, Any]) -> bool:
    """True when the provider vouched for the mapped email, by claim or by policy."""
    verified = mapped_claims.get("email_verified")
    if verified is None:
        return (provider.get("provisioning_policy") or {}).get("assume_email_verified") is True
    return verified is True


def _claims_hash(claims: dict[str, Any]) -> str:
    serialized = json.dumps(claims, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _coerce_distinct_ints(values: Any) -> list[int]:
    result: set[int] = set()
    if not isinstance(values, (list, tuple, set)):
        return []
    for raw_value in values:
        try:
            result.add(int(raw_value))
        except (TypeError, ValueError):
            continue
    return sorted(result)


def _coerce_distinct_strings(values: Any) -> list[str]:
    result: set[str] = set()
    if not isinstance(values, (list, tuple, set)):
        return []
    for raw_value in values:
        if raw_value is None:
            continue
        normalized = str(raw_value).strip()
        if normalized:
            result.add(normalized)
    return sorted(result)


_FEDERATED_GRANT_MODES = frozenset(
    {
        "jit_grant_only",
        "jit_grant_and_revoke",
        "sync_managed_only",
    }
)
_FEDERATED_REVOKE_MODES = frozenset({"jit_grant_and_revoke", "sync_managed_only"})


@asynccontextmanager
async def _attempt(conn: Any, postgres: bool, *, operation: str) -> AsyncIterator[None]:
    """Roll back only the failed grant. A failed rollback or cancellation aborts the transaction."""
    if postgres:
        nested = conn.transaction()
        await nested.start()
    else:
        await conn.create_savepoint("federated_grant")
    try:
        yield
    except Exception as exc:
        if postgres:
            await nested.rollback()
        else:
            await conn.rollback_savepoint("federated_grant")
            await conn.release_savepoint("federated_grant")
        if isinstance(exc, (DatabaseConcurrencyConflict, TransactionError)) or (
            postgres and _has_postgres_concurrency_sqlstate(exc)
        ):
            raise
        logger.bind(error_type=type(exc).__name__).warning("Failed to {}", operation)
    else:
        if postgres:
            await nested.commit()
        else:
            await conn.release_savepoint("federated_grant")


def _order(key: Grant, *, revoke: bool = False) -> tuple[int, int | str]:
    kind, ref = key
    ranks = {"team": 0, "role": 1, "org": 2} if revoke else {"org": 0, "team": 1, "role": 2}
    return ranks[kind], ref if kind == "role" else int(ref)


@dataclass
class FederationProvisioningService:
    """Resolve local users for federated OIDC logins."""

    db_pool: DatabasePool

    async def resolve_user_for_login(
        self,
        *,
        provider: dict[str, Any],
        mapped_claims: dict[str, Any],
    ) -> dict[str, Any] | None:
        subject = str(mapped_claims.get("subject") or "").strip()
        email = str(mapped_claims.get("email") or "").strip().lower()

        users_repo = AuthnzUsersRepo(db_pool=self.db_pool)
        links_repo = FederatedIdentityRepo(db_pool=self.db_pool)
        await links_repo.ensure_tables()

        if subject:
            existing_link = await links_repo.get_by_provider_subject(
                identity_provider_id=int(provider["id"]),
                external_subject=subject,
            )
            if existing_link:
                user = await users_repo.get_user_by_id(int(existing_link["user_id"]))
                if not user or existing_link.get("status") != "active":
                    raise FederatedIdentityConflict()
                return user

        policy = provider.get("provisioning_policy") or {}
        if policy.get("allow_email_account_linking") is True and email and email_claim_trusted(provider, mapped_claims):
            return await users_repo.get_user_by_email(email)

        return None

    async def dry_run_login_resolution(
        self,
        *,
        provider: dict[str, Any],
        mapped_claims: dict[str, Any],
    ) -> dict[str, Any]:
        subject = str(mapped_claims.get("subject") or "").strip()
        email = str(mapped_claims.get("email") or "").strip().lower()
        warnings: list[str] = []

        users_repo = AuthnzUsersRepo(db_pool=self.db_pool)
        links_repo = FederatedIdentityRepo(db_pool=self.db_pool)
        await links_repo.ensure_tables()

        if not subject:
            warnings.append("OIDC claims did not resolve a subject")
            return {
                "provisioning_action": "deny_missing_subject",
                "matched_user_id": None,
                "identity_link_found": False,
                "email_match_found": False,
                "warnings": warnings,
            }

        policy = provider.get("provisioning_policy") or {}
        allow_email_account_linking = policy.get("allow_email_account_linking") is True
        jit_create = policy.get("jit_create") is True

        existing_link = await links_repo.get_by_provider_subject(
            identity_provider_id=int(provider.get("id") or 0),
            external_subject=subject,
        )
        if existing_link:
            user = await users_repo.get_user_by_id(int(existing_link["user_id"]))
            if user:
                action = "subject_already_linked"
                if existing_link.get("status") != "active" or not bool(user.get("is_active", True)):
                    warnings.append("Linked local user is inactive")
                    action = "deny_inactive_user"
                return {
                    "provisioning_action": action,
                    "matched_user_id": int(user["id"]),
                    "identity_link_found": True,
                    "email_match_found": bool(email and str(user.get("email") or "").strip().lower() == email),
                    "warnings": warnings,
                }
            return {
                "provisioning_action": "deny_inactive_user",
                "matched_user_id": None,
                "identity_link_found": True,
                "email_match_found": False,
                "warnings": ["Federated identity link points to a missing local user"],
            }

        if email and (allow_email_account_linking or jit_create) and mapped_claims.get("email_verified") is not True:
            return {
                "provisioning_action": "deny_unverified_email",
                "matched_user_id": None,
                "identity_link_found": False,
                "email_match_found": False,
                "warnings": ["The provider must verify the mapped email address"],
            }

        if email and (allow_email_account_linking or jit_create) and not email_claim_trusted(provider, mapped_claims):
            return {
                "provisioning_action": "deny_unverified_email",
                "matched_user_id": None,
                "identity_link_found": False,
                "email_match_found": False,
                "warnings": [*warnings, UNVERIFIED_EMAIL_WARNING],
            }

        email_user = await users_repo.get_user_by_email(email) if email else None
        email_match_found = email_user is not None
        matched_user_id = int(email_user["id"]) if email_user else None

        if email_user and allow_email_account_linking:
            action = "link_existing_user"
            if not bool(email_user.get("is_active", True)):
                warnings.append("Matched local user is inactive")
                action = "deny_inactive_user"
            return {
                "provisioning_action": action,
                "matched_user_id": matched_user_id,
                "identity_link_found": False,
                "email_match_found": True,
                "warnings": warnings,
            }

        if jit_create:
            if not email:
                warnings.append("OIDC claims did not resolve an email for JIT provisioning")
                return {
                    "provisioning_action": "deny_missing_email_for_jit_create",
                    "matched_user_id": None,
                    "identity_link_found": False,
                    "email_match_found": False,
                    "warnings": warnings,
                }
            if email_user:
                warnings.append("Federated email already belongs to a local user")
                return {
                    "provisioning_action": "deny_email_collision",
                    "matched_user_id": matched_user_id,
                    "identity_link_found": False,
                    "email_match_found": True,
                    "warnings": warnings,
                }
            return {
                "provisioning_action": "create_new_user",
                "matched_user_id": None,
                "identity_link_found": False,
                "email_match_found": False,
                "warnings": warnings,
            }

        if email_user and not allow_email_account_linking:
            warnings.append("Existing email match found but automatic account linking is disabled")

        return {
            "provisioning_action": "deny_unlinked_user",
            "matched_user_id": matched_user_id,
            "identity_link_found": False,
            "email_match_found": email_match_found,
            "warnings": warnings,
        }

    async def upsert_identity_link(
        self,
        *,
        provider: dict[str, Any],
        user_id: int,
        mapped_claims: dict[str, Any],
        raw_claims: dict[str, Any],
        credential_checked_at: int | None = None,
    ) -> dict[str, Any]:
        """Link the subject to the user, under the identity-write guard (TASK-15685 #12).

        ``AccountSecurityLockedError`` when the account is locked; ``StaleCredentialError`` when an unlock or
        take-back completed after ``credential_checked_at`` (whole seconds, taken before the account was read).
        """
        links_repo = FederatedIdentityRepo(db_pool=self.db_pool)
        await links_repo.ensure_tables()
        # the guard and the link on one connection: a take-back waits for it or refuses it
        async with self.db_pool.transaction() as conn:
            await assert_identity_write_allowed(
                conn,
                int(user_id),
                is_postgres=getattr(self.db_pool, "pool", None) is not None,
                token_iat=credential_checked_at,
            )
            return await links_repo.upsert_identity(
                identity_provider_id=int(provider["id"]),
                external_subject=str(mapped_claims.get("subject") or "").strip(),
                user_id=int(user_id),
                external_username=(
                    str(mapped_claims.get("username")).strip() if mapped_claims.get("username") else None
                ),
                external_email=(
                    str(mapped_claims.get("email")).strip().lower() if mapped_claims.get("email") else None
                ),
                last_claims_hash=_claims_hash(raw_claims),
                last_seen_at=datetime.now(timezone.utc),
                status="active",
                conn=conn,
            )

    async def _plan(
        self,
        conn: Any,
        provider_id: int | None,
        user_id: int | None,
        claims: dict[str, Any],
    ) -> GrantPlan:
        """Load scoped inputs once. No per-target checks are needed for unchanged access."""
        postgres = self.db_pool.pool is not None
        plan = GrantPlan()
        team_ids = _coerce_distinct_ints(claims.get("derived_team_ids"))
        org_ids = set(_coerce_distinct_ints(claims.get("derived_org_ids")))
        if team_ids:
            parents = None
            async with _attempt(conn, postgres, operation="resolve mapped teams"):
                parents = await storage.team_parents(conn, postgres, team_ids)
            plan.resolution_failed = parents is None
            if parents is not None and len(parents) != len(team_ids):
                logger.warning("Skipping {} missing or inactive mapped teams", len(team_ids) - len(parents))
            for team_id in team_ids:
                if parents is None:
                    plan.warnings.append(f"Failed to resolve mapped team {team_id}")
                elif team_id not in parents:
                    plan.warnings.append(f"Mapped team {team_id} is missing or inactive")
                else:
                    team = ("team", str(team_id))
                    plan.wanted.add(team)
                    plan.parents[team] = ("org", str(parents[team_id]))
                    org_ids.add(parents[team_id])
        plan.wanted.update(("org", str(org_id)) for org_id in org_ids)
        plan.wanted.update(("role", name) for name in _coerce_distinct_strings(claims.get("derived_roles")))
        if user_id is None:
            return plan
        if provider_id is not None:
            plan.read_ownership(await storage.ownership_rows(conn, postgres, user_id), provider_id)
        roles = None
        async with _attempt(conn, postgres, operation="read federated role assignments"):
            roles = await storage.active_roles(conn, postgres, user_id)
        if roles is None:
            plan.skip_unavailable({"role"})
        else:
            plan.held.update(("role", name) for name in roles)
        memberships = None
        async with _attempt(conn, postgres, operation="read federated memberships"):
            memberships = await storage.membership_rows(conn, postgres, user_id)
        if memberships is None:
            plan.skip_unavailable({"org", "team"})
        else:
            plan.read_memberships(memberships)
        return plan

    async def preview_mapped_grants(
        self,
        *,
        provider: dict[str, Any],
        user_id: int | None,
        mapped_claims: dict[str, Any],
    ) -> dict[str, Any]:
        """Calculate the effective grant delta on a stable read-only snapshot."""
        mode = str((provider.get("provisioning_policy") or {}).get("mode") or "").strip().lower()
        revoke = mode in _FEDERATED_REVOKE_MODES
        if mode not in _FEDERATED_GRANT_MODES:
            return GrantPlan().preview(mode, revoke)
        provider_id = int(provider.get("id") or 0) or None
        if provider_id is not None and user_id is not None:
            await FederatedManagedGrantRepo(self.db_pool).ensure_tables()
        async with self.db_pool.transaction(read_only=True) as conn:
            plan = await self._plan(conn, provider_id, user_id, mapped_claims)
        if provider_id is None and user_id is not None and revoke:
            plan.warnings.append("Revocation preview requires provider_id context for existing managed grants")
        return plan.preview(mode, revoke)

    async def _change_access(
        self,
        conn: Any,
        user_id: int,
        key: Grant,
        *,
        add: bool,
    ) -> bool:
        """Recheck mutations through the ADR-085 writer or conditional role DML."""
        kind, ref = key
        if kind == "role":
            change = storage.assign_role if add else storage.remove_role
            return await change(conn, self.db_pool.pool is not None, user_id, ref)
        orgs = AuthnzOrgsTeamsRepo(self.db_pool)
        common = {
            "conn": conn,
            "user_id": user_id,
            "context": _FEDERATION_MEMBERSHIP_CONTEXT,
            "anchor_ownership": AnchorOwnership.WRITER_OWNS_ANCHOR,
            "operation_time": datetime.now(timezone.utc),
        }
        if add and kind == "org":
            result = await orgs.provision_org_membership_on_connection(
                org_id=int(ref),
                org_role="member",
                team_id=None,
                team_role=None,
                team_failure_is_best_effort=False,
                **common,
            )
            return result.org_membership.changed
        if add:
            team_result = await orgs.add_team_member_on_connection(
                team_id=int(ref), role="member", include_changed=True, **common
            )
            # A row that another writer inserted first is not this provider's to manage.
            return not team_result.get("error") and bool(team_result.get("changed"))
        if kind == "team":
            removal = await orgs.remove_team_member_on_connection(team_id=int(ref), **common)
        else:
            removal = await orgs.remove_org_member_on_connection(
                org_id=int(ref),
                preserve_non_default_teams=True,
                **common,
            )
        return bool(removal.get("removed"))

    async def _apply_plan(
        self,
        conn: Any,
        plan: GrantPlan,
        provider_id: int,
        user_id: int,
        mode: str,
    ) -> dict[str, Any]:
        """Keep each provenance mutation and its access change in one savepoint."""
        managed = FederatedManagedGrantRepo(self.db_pool)
        postgres = self.db_pool.pool is not None
        owner = {"conn": conn, "identity_provider_id": provider_id, "user_id": user_id}
        applied = plan.wanted & plan.owned & plan.held
        # A second provider may join an existing managed grant, never a manual assignment.
        additions = (plan.wanted - plan.held) | ((plan.wanted & plan.others) - plan.owned - plan.protected)
        stale = plan.stale(mode in _FEDERATED_REVOKE_MODES)
        removals = plan.removals(stale)
        if postgres:
            # The writer still rechecks each changed membership under its own locks.
            scopes = plan.affected_organizations((additions - plan.held) | removals)
            await storage.lock_organizations(conn, scopes)
        for key in sorted(additions, key=_order):
            kind, ref = key
            parent = plan.parents.get(key)
            if parent and parent not in plan.held and parent not in applied:
                continue
            async with _attempt(conn, postgres, operation=f"apply federated {kind} grant"):
                if key not in plan.held and not await self._change_access(conn, user_id, key, add=True):
                    raise RuntimeError("Access grant not confirmed")
                if not await managed.upsert_grant(grant_kind=kind, target_ref=ref, **owner):
                    raise RuntimeError("Missing grant ownership")
                applied.add(key)

        removed: set[Grant] = set()
        for key in sorted(stale, key=lambda item: _order(item, revoke=True)):
            kind, ref = key
            if kind == "org" and any(
                child in removals and child not in removed for child in plan.children.get(int(ref), ())
            ):
                # A failed child revocation must not strand the parent without its provenance.
                continue
            async with _attempt(conn, postgres, operation=f"revoke federated {kind} grant"):
                if key in removals and not await self._change_access(conn, user_id, key, add=False):
                    raise RuntimeError("Access revocation not confirmed")
                if not await managed.delete_grant(grant_kind=kind, target_ref=ref, **owner):
                    raise RuntimeError("Grant ownership changed")
                if key in removals:
                    removed.add(key)
        return apply_result(mode, applied, removed)

    async def apply_mapped_grants(
        self,
        *,
        provider: dict[str, Any],
        user_id: int,
        mapped_claims: dict[str, Any],
    ) -> dict[str, Any]:
        """Serialize one user's callbacks before deciding which existing grants are manual."""
        mode = str((provider.get("provisioning_policy") or {}).get("mode") or "").strip().lower()
        if mode not in _FEDERATED_GRANT_MODES:
            return apply_result(mode, set(), set())
        provider_id = int(provider["id"])
        await FederatedManagedGrantRepo(self.db_pool).ensure_tables()
        async with self.db_pool.transaction(
            acquire_timeout_seconds=get_authnz_transaction_policy().db_pool_acquire_timeout_seconds,
        ) as conn:
            await storage.lock_user(conn, self.db_pool.pool is not None, user_id)
            plan = await self._plan(conn, provider_id, user_id, mapped_claims)
            return await self._apply_plan(conn, plan, provider_id, user_id, mode)
