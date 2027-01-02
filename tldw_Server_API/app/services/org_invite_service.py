"""
org_invite_service.py

Service for organization invite code management.
Handles invite creation, validation, redemption, and cleanup.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import (
    ConnectionPoolExhaustedError,
    DatabaseConcurrencyConflict,
    DatabaseLockError,
)
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    AnchorOwnership,
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import AuthnzOrgInvitesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.transaction_policy import (
    get_authnz_transaction_policy,
)

_INVITE_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(
    trusted_reason=TrustedMembershipReason.REGISTRATION,
)


class InviteStatus(str, Enum):
    """Status of an invite for validation."""
    VALID = "valid"
    EXPIRED = "expired"
    EXHAUSTED = "exhausted"
    REVOKED = "revoked"
    NOT_FOUND = "not_found"


@dataclass
class InviteValidationResult:
    """Result of invite validation."""
    status: InviteStatus
    invite: dict[str, Any] | None = None
    message: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.status == InviteStatus.VALID


@dataclass
class RedemptionResult:
    """The existing-member flag describes the organization, even for a new team grant."""
    success: bool
    invite_id: int | None = None
    org_id: int | None = None
    org_name: str | None = None
    team_id: int | None = None
    team_name: str | None = None
    role: str | None = None
    was_already_member: bool = False
    message: str | None = None


class OrgInviteService:
    """
    Service for managing organization invite codes.

    Provides high-level operations for:
    - Creating invites with validation
    - Validating invite codes
    - Redeeming invites (adds user to org/team)
    - Listing and revoking invites
    """

    def __init__(
        self,
        db_pool: DatabasePool | None = None,
        invites_repo: AuthnzOrgInvitesRepo | None = None,
        orgs_repo: AuthnzOrgsTeamsRepo | None = None,
    ):
        self._db_pool = db_pool
        self._invites_repo = invites_repo
        self._orgs_repo = orgs_repo

    async def _get_db_pool(self) -> DatabasePool:
        if self._db_pool is None:
            self._db_pool = await get_db_pool()
        return self._db_pool

    async def _get_invites_repo(self) -> AuthnzOrgInvitesRepo:
        if self._invites_repo is None:
            pool = await self._get_db_pool()
            self._invites_repo = AuthnzOrgInvitesRepo(db_pool=pool)
        return self._invites_repo

    async def _get_orgs_repo(self) -> AuthnzOrgsTeamsRepo:
        if self._orgs_repo is None:
            pool = await self._get_db_pool()
            self._orgs_repo = AuthnzOrgsTeamsRepo(db_pool=pool)
        return self._orgs_repo

    async def create_invite(
        self,
        *,
        org_id: int,
        created_by: int,
        team_id: int | None = None,
        role_to_grant: str = "member",
        max_uses: int = 1,
        expiry_days: int = 7,
        description: str | None = None,
        allowed_email_domain: str | None = None,
    ) -> dict[str, Any]:
        """
        Create a new organization invite code.

        Args:
            org_id: Organization ID
            created_by: User ID of the creator (must be org admin/owner)
            team_id: Optional team ID for team-specific invite
            role_to_grant: Role to assign (member, lead, admin). Cannot be 'owner'.
            max_uses: Maximum redemptions (1-1000)
            expiry_days: Days until expiration (1-365)
            description: Internal description
            allowed_email_domain: Restrict invite to an email domain

        Returns:
            Invite details including the generated code

        Raises:
            ValueError: If parameters are invalid
        """
        # Validate role
        valid_roles = ("member", "lead", "admin")
        if role_to_grant not in valid_roles:
            raise ValueError(f"role_to_grant must be one of {valid_roles}, got '{role_to_grant}'")

        # Validate max_uses
        if not 1 <= max_uses <= 1000:
            raise ValueError("max_uses must be between 1 and 1000")

        # Validate expiry_days
        if not 1 <= expiry_days <= 365:
            raise ValueError("expiry_days must be between 1 and 365")

        # If team_id is provided, verify it belongs to the org
        if team_id is not None:
            orgs_repo = await self._get_orgs_repo()
            team = await orgs_repo.get_team(team_id)
            if not team or team.get("org_id") != org_id:
                raise ValueError(f"Team {team_id} does not belong to organization {org_id}")

        normalized_domain = None
        if allowed_email_domain:
            candidate = str(allowed_email_domain).strip().lower()
            if not re.fullmatch(r"@?[a-z0-9.-]+", candidate):
                raise ValueError("allowed_email_domain must be a valid domain")
            normalized_domain = candidate.lstrip("@")

        invites_repo = await self._get_invites_repo()
        invite = await invites_repo.create_invite(
            org_id=org_id,
            created_by=created_by,
            team_id=team_id,
            role_to_grant=role_to_grant,
            max_uses=max_uses,
            expiry_days=expiry_days,
            description=description,
            allowed_email_domain=normalized_domain,
        )

        logger.info(
            f"Created invite {invite['id']} for org {org_id}"
            f"{f' team {team_id}' if team_id else ''} by user {created_by}"
        )

        return invite

    async def validate_invite(self, code: str) -> InviteValidationResult:
        """
        Validate an invite code.

        Checks if the invite exists, is active, not expired, and not exhausted.

        Args:
            code: The invite code to validate

        Returns:
            InviteValidationResult with status and details
        """
        invites_repo = await self._get_invites_repo()
        return self._validate_row(await invites_repo.get_invite_by_code(code))

    @staticmethod
    def _validate_row(invite: dict[str, Any] | None) -> InviteValidationResult:
        """Evaluate the row read by a preview or locked by a redemption."""
        if not invite:
            return InviteValidationResult(
                status=InviteStatus.NOT_FOUND,
                message="Invite code not found"
            )

        if not invite.get("is_active"):
            return InviteValidationResult(
                status=InviteStatus.REVOKED,
                invite=invite,
                message="This invite has been revoked"
            )

        # Check expiration
        expires_at = invite.get("expires_at")
        if expires_at:
            if isinstance(expires_at, str):
                expires_at = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if isinstance(expires_at, datetime) and expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            # Ensure both sides of the comparison are timezone-aware UTC
            now_utc = datetime.now(timezone.utc)
            if expires_at <= now_utc:
                return InviteValidationResult(
                    status=InviteStatus.EXPIRED,
                    invite=invite,
                    message="This invite has expired"
                )

        # Check if exhausted
        if invite.get("uses_count", 0) >= invite.get("max_uses", 1):
            return InviteValidationResult(
                status=InviteStatus.EXHAUSTED,
                invite=invite,
                message="This invite has reached its usage limit"
            )

        return InviteValidationResult(
            status=InviteStatus.VALID,
            invite=invite,
            message="Invite is valid"
        )

    async def preview_invite(self, code: str) -> dict[str, Any] | None:
        """
        Get a public preview of an invite (no auth required).

        Returns minimal info for displaying to unauthenticated users.

        Args:
            code: The invite code

        Returns:
            Dict with org_name, team_name (if applicable), role, expiration status
            None if invite not found
        """
        validation = await self.validate_invite(code)

        if validation.status == InviteStatus.NOT_FOUND:
            return None

        invite = validation.invite
        return {
            "org_name": invite.get("org_name"),
            "org_slug": invite.get("org_slug"),
            "team_name": invite.get("team_name"),
            "role_to_grant": invite.get("role_to_grant"),
            "is_valid": validation.is_valid,
            "status": validation.status.value,
            "message": validation.message,
            "expires_at": invite.get("expires_at"),
            "allowed_email_domain": invite.get("allowed_email_domain"),
        }

    async def redeem_invite(
        self,
        *,
        code: str,
        user_id: int,
        user_email: str | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
        require_active_user: bool = False,
    ) -> RedemptionResult:
        """Commit the grant, its use and its receipt together, or roll all three back."""
        pool = await self._get_db_pool()
        try:
            async with pool.transaction(
                acquire_timeout_seconds=get_authnz_transaction_policy().db_pool_acquire_timeout_seconds,
            ) as conn:
                if require_active_user:
                    from tldw_Server_API.app.services.auth_service import fetch_active_user_by_id

                    user = await fetch_active_user_by_id(conn, user_id)
                    if not user:
                        return RedemptionResult(success=False, message="User not found")
                    user_email = user.get("email")
                return await self._redeem_on_connection(
                    conn, code=code, user_id=user_id, user_email=user_email,
                    ip_address=ip_address, user_agent=user_agent,
                )
        except (ConnectionPoolExhaustedError, DatabaseConcurrencyConflict, DatabaseLockError, TimeoutError):
            raise
        except Exception:
            logger.error("Failed to add user to organization")
            return RedemptionResult(success=False, message="Failed to join organization")

    @staticmethod
    def _matches_domain(domain: str | None, email: str | None) -> bool:
        """Apply the same email restrictions to first use and replay."""
        if not domain:
            return True
        if not email or "@" not in email:
            return get_settings().ORG_INVITE_ALLOW_MISSING_EMAIL
        return email.strip().rsplit("@", 1)[-1].lower() == domain.strip().lower().lstrip("@")

    async def _redeem_on_connection(
        self,
        conn: Any,
        *,
        code: str,
        user_id: int,
        user_email: str | None,
        ip_address: str | None,
        user_agent: str | None,
    ) -> RedemptionResult:
        """Serialize decisions by invite, including replays of its last available use."""
        invites = await self._get_invites_repo()
        invite = await invites.get_invite_by_code(code, conn=conn)
        validation = self._validate_row(invite)
        if not invite or validation.status not in (InviteStatus.VALID, InviteStatus.EXHAUSTED):
            return RedemptionResult(success=False, message=validation.message)
        if not self._matches_domain(invite.get("allowed_email_domain"), user_email):
            return RedemptionResult(success=False, message="Invite is restricted to allowed email domain")

        invite_id = invite["id"]
        redeemed = await invites.has_user_redeemed(invite_id, user_id, conn=conn)
        if not redeemed and not validation.is_valid:
            return RedemptionResult(success=False, message=validation.message)
        orgs = await self._get_orgs_repo()
        org_id, team_id = invite["org_id"], invite.get("team_id")
        org = await orgs.get_org_member(org_id, user_id, conn=conn)
        team = await orgs.get_team_member(team_id, user_id, conn=conn) if team_id and org else None
        current = team if team_id else org
        # An old receipt without its grant could be a deliberate removal or an
        # incomplete historical grant. Both require a fresh invitation.
        if redeemed and not current:
            return RedemptionResult(success=False, message="Membership is missing. Request a new invitation.")
        if any(m and m.get("status", "active") != "active" for m in (org, team)):
            return RedemptionResult(success=False, message="Membership is no longer active")
        # A domain restriction needs the matching address to be the account's own, verified one.
        verified_email = user_email.strip() if invite.get("allowed_email_domain") and user_email else None
        if not redeemed and not await invites.redeemer_is_eligible(
            user_id, verified_email=verified_email, conn=conn
        ):
            return RedemptionResult(success=False, message="Invite unavailable for this account")
        if not redeemed and not await invites.increment_uses_count(invite_id, conn=conn):
            return RedemptionResult(success=False, message="Invite expired or reached its usage limit")

        role = invite["role_to_grant"]
        if not current:
            await self._grant_membership(conn, orgs, org_id, team_id, user_id, role, existing_org=bool(org))
        if not redeemed:
            await invites.record_redemption(
                invite_id=invite_id, user_id=user_id, ip_address=ip_address, user_agent=user_agent, conn=conn,
            )
        scope = "team" if team_id else "organization"
        message = f"You are already a member of this {scope}" if current else f"Successfully joined the {scope}"
        return RedemptionResult(
            success=True, invite_id=invite_id, org_id=org_id, org_name=invite.get("org_name"),
            team_id=team_id, team_name=invite.get("team_name"), role=current["role"] if current else role,
            was_already_member=bool(org),
            message=message,
        )

    @staticmethod
    async def _grant_membership(
        conn: Any, orgs: AuthnzOrgsTeamsRepo, org_id: int, team_id: int | None,
        user_id: int, role: str, *, existing_org: bool,
    ) -> None:
        """Grant the requested membership while preserving an existing organization role."""
        operation_time = datetime.now(timezone.utc)
        if existing_org and team_id is not None:
            if await orgs.get_team_parent_organization_id(team_id, conn=conn) != org_id:
                raise ValueError("Invalid invite team")
            await orgs.add_team_member_on_connection(
                conn=conn, team_id=team_id, user_id=user_id, role=role,
                context=_INVITE_MEMBERSHIP_CONTEXT,
                anchor_ownership=AnchorOwnership.WRITER_OWNS_ANCHOR,
                operation_time=operation_time,
            )
            return
        await orgs.provision_org_membership_on_connection(
            conn=conn, org_id=org_id, user_id=user_id, org_role=role,
            team_id=team_id, team_role=role if team_id is not None else None,
            team_failure_is_best_effort=False,
            context=_INVITE_MEMBERSHIP_CONTEXT,
            anchor_ownership=AnchorOwnership.WRITER_OWNS_ANCHOR,
            operation_time=operation_time,
        )

    async def list_org_invites(
        self,
        org_id: int,
        *,
        include_expired: bool = False,
        include_inactive: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        List invites for an organization.

        Args:
            org_id: Organization ID
            include_expired: Include expired invites
            include_inactive: Include revoked invites
            limit: Max results per page
            offset: Pagination offset

        Returns:
            Tuple of (list of invites, total count)
        """
        invites_repo = await self._get_invites_repo()
        return await invites_repo.list_org_invites(
            org_id,
            include_expired=include_expired,
            include_inactive=include_inactive,
            limit=limit,
            offset=offset,
        )

    async def revoke_invite(self, invite_id: int, org_id: int) -> bool:
        """
        Revoke an invite by deactivating it.

        Args:
            invite_id: Invite ID to revoke
            org_id: Organization ID (for authorization check)

        Returns:
            True if revoked, False if not found or doesn't belong to org
        """
        invites_repo = await self._get_invites_repo()
        result = await invites_repo.deactivate_invite(invite_id, org_id)

        if result:
            logger.info(f"Revoked invite {invite_id} for org {org_id}")
        else:
            logger.warning(f"Failed to revoke invite {invite_id} for org {org_id} - not found or wrong org")

        return result

    async def get_invite(self, invite_id: int) -> dict[str, Any] | None:
        """Get invite by ID."""
        invites_repo = await self._get_invites_repo()
        return await invites_repo.get_invite_by_id(invite_id)

    async def cleanup_expired_invites(self) -> int:
        """
        Clean up expired invites (background job).

        Returns:
            Number of invites deactivated
        """
        invites_repo = await self._get_invites_repo()
        count = await invites_repo.cleanup_expired_invites(deactivate_only=True)
        if count > 0:
            logger.info(f"Deactivated {count} expired invites")
        return count


# Singleton instance
_invite_service: OrgInviteService | None = None


async def get_invite_service() -> OrgInviteService:
    """Get or create the invite service singleton."""
    global _invite_service
    if _invite_service is None:
        _invite_service = OrgInviteService()
    return _invite_service


async def reset_invite_service() -> None:
    """Reset the invite service singleton (primarily for tests)."""
    global _invite_service
    _invite_service = None
