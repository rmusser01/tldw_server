# registration_service.py
# Description: User registration service with transaction safety and directory management
#
# Imports
import asyncio
import hashlib
import json
import os
import secrets
import shutil
import stat
import string
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import UUID, uuid4

#
# 3rd-party imports
from loguru import logger

from tldw_Server_API.app.core.Admin_Webhooks.domain import EventSourceKind
from tldw_Server_API.app.core.Admin_Webhooks.producer import (
    AdminWebhookEventProducer,
    build_admin_webhook_event_producer,
    build_user_created_data,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import (
    DirectoryCreationError,
    DuplicateUserError,
    InvalidRegistrationCodeError,
    RegistrationCodeExhaustedError,
    RegistrationCodeExpiredError,
    RegistrationDisabledError,
    RegistrationError,
)
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    AnchorOwnership,
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService, get_password_service
from tldw_Server_API.app.core.AuthNZ.profile_version import (
    VersionedUserWriteGateway,
    normalize_profile_version,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import (
    AuthnzOrgsTeamsRepo,
)

#
# Local imports
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings, get_settings
from tldw_Server_API.app.core.AuthNZ.transaction_policy import (
    get_authnz_transaction_policy,
)
from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.user_profile_writes import (
    email_recently_released_by_another_user,
)
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.services import admin_system_ops_service

_OWNER_ONLY_DIR_MODE = stat.S_IRWXU
_REGISTRATION_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(
    trusted_reason=TrustedMembershipReason.REGISTRATION,
)

#######################################################################################################################
#
# Registration Service Class

class RegistrationService:
    """Service for user registration with full transaction safety"""

    def __init__(
        self,
        db_pool: Optional[DatabasePool] = None,
        password_service: Optional[PasswordService] = None,
        settings: Optional[Settings] = None,
        webhook_event_producer: AdminWebhookEventProducer | None = None,
        command_id_factory: Callable[[], str] | None = None,
    ):
        """Initialize registration service"""
        self.settings = settings or get_settings()
        self.db_pool = db_pool
        self.password_service = password_service or get_password_service()
        self._webhook_event_producer = webhook_event_producer
        self._command_id_factory = command_id_factory or (lambda: str(uuid4()))

        # Check if registration is enabled
        self.registration_enabled = self.settings.ENABLE_REGISTRATION
        self.require_code = self.settings.REQUIRE_REGISTRATION_CODE

        logger.info(
            f"RegistrationService initialized (enabled={self.registration_enabled}, "
            f"require_code={self.require_code})"
        )

    def _is_postgres_backend(self) -> bool:
        """
        Return True when this service is operating on a PostgreSQL backend.

        Backend selection is derived from DatabasePool state instead of probing
        connection method presence, because shim connections can expose methods
        that do not reflect the active backend.
        """
        if not self.db_pool:
            return False
        if getattr(self.db_pool, "pool", None):
            return True
        backend = getattr(self.db_pool, "backend", None)
        if isinstance(backend, str):
            return backend.strip().lower() in {"postgres", "postgresql", "pg"}
        return False

    async def initialize(self):
        """Initialize the registration service"""
        if not self.db_pool:
            self.db_pool = await get_db_pool()

    def _event_producer(self) -> AdminWebhookEventProducer:
        if self.db_pool is None:
            raise RuntimeError("registration database is unavailable")
        if self._webhook_event_producer is None:
            self._webhook_event_producer = build_admin_webhook_event_producer(
                self.db_pool
            )
        return self._webhook_event_producer

    async def _user_event_snapshot(
        self,
        conn,
        *,
        user_id: int,
        gateway: VersionedUserWriteGateway,
    ) -> tuple[bool, datetime, datetime, datetime]:
        if self._is_postgres_backend():
            row = await conn.fetchrow(
                "SELECT is_active, created_at, updated_at FROM users WHERE id = $1",
                user_id,
            )
            if row is None:
                raise RegistrationError("Registered user could not be read")
            is_active = bool(row["is_active"])
            created_at = row["created_at"]
            updated_at = row["updated_at"]
        else:
            cursor = await conn.execute(
                "SELECT is_active, created_at, updated_at FROM users WHERE id = ?",
                (user_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise RegistrationError("Registered user could not be read")
            is_active = bool(row[0])
            created_at = row[1]
            updated_at = row[2]
        resource_version = await gateway.capture_floor(
            conn,
            user_id=user_id,
            lock_user=False,
        )
        return (
            is_active,
            normalize_profile_version(created_at, allow_naive=True),
            normalize_profile_version(updated_at, allow_naive=True),
            resource_version,
        )

    def generate_registration_code(self, length: int = 24) -> str:
        """
        Generate a secure registration code

        Args:
            length: Length of the code

        Returns:
            Secure random alphanumeric code
        """
        alphabet = string.ascii_letters + string.digits
        return ''.join(secrets.choice(alphabet) for _ in range(length))

    def _create_user_directories(self, user_id: int) -> bool:
        """
        Create user directories (runs in thread pool)

        Args:
            user_id: User's database ID

        Returns:
            True if successful, False otherwise
        """
        try:
            base_path = Path(self.settings.USER_DATA_BASE_PATH)
            user_dir = base_path / str(user_id)

            # Create main user directory
            user_dir.mkdir(parents=True, exist_ok=True)

            # Create subdirectories
            subdirs = ["media", "notes", "embeddings", "exports", "temp"]
            for subdir in subdirs:
                (user_dir / subdir).mkdir(exist_ok=True)

            # Create user-specific ChromaDB directory if configured
            if self.settings.CHROMADB_BASE_PATH:
                chroma_path = Path(self.settings.CHROMADB_BASE_PATH) / str(user_id)
                chroma_path.mkdir(parents=True, exist_ok=True)

            # Set permissions on Unix-like systems
            if os.name != 'nt':
                os.chmod(user_dir, _OWNER_ONLY_DIR_MODE)
                for subdir in subdirs:
                    os.chmod(user_dir / subdir, _OWNER_ONLY_DIR_MODE)

            logger.debug(f"Created directories for user {user_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to create directories for user {user_id}: {e}")
            return False

    def _cleanup_user_directories(self, user_id: int):
        """
        Clean up user directories (for rollback)

        Args:
            user_id: User's database ID
        """
        try:
            # Remove user data directory
            user_dir = Path(self.settings.USER_DATA_BASE_PATH) / str(user_id)
            if user_dir.exists():
                shutil.rmtree(user_dir, ignore_errors=True)

            # Remove ChromaDB directory
            if self.settings.CHROMADB_BASE_PATH:
                chroma_dir = Path(self.settings.CHROMADB_BASE_PATH) / str(user_id)
                if chroma_dir.exists():
                    shutil.rmtree(chroma_dir, ignore_errors=True)

            logger.debug(f"Cleaned up directories for user {user_id}")

        except Exception as e:
            logger.error(f"Error cleaning up directories for user {user_id}: {e}")

    def _merge_org_scope_from_metadata(self, code_info: dict[str, Any]) -> dict[str, Any]:
        metadata = code_info.get("metadata")
        if metadata:
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            elif not isinstance(metadata, dict):
                metadata = {}
        else:
            metadata = {}

        for key in ("org_id", "org_role", "team_id"):
            if code_info.get(key) is None and metadata.get(key) is not None:
                code_info[key] = metadata.get(key)

        for key in ("org_id", "team_id"):
            if code_info.get(key) is not None:
                try:
                    code_info[key] = int(code_info[key])
                except (TypeError, ValueError):
                    code_info[key] = None

        if code_info.get("org_role") is not None:
            code_info["org_role"] = str(code_info["org_role"]).lower()

        return code_info

    async def _ensure_org_membership(
        self,
        conn,
        *,
        user_id: int,
        org_id: int,
        org_role: Optional[str],
        team_id: Optional[int],
    ) -> bool:
        org_role_value = (org_role or "member").lower()
        if org_role_value not in {"owner", "admin", "lead", "member"}:
            org_role_value = "member"
        result = await AuthnzOrgsTeamsRepo(
            self.db_pool
        ).provision_org_membership_on_connection(
            conn=conn,
            org_id=org_id,
            user_id=user_id,
            org_role=org_role_value,
            team_id=team_id,
            team_role="member" if team_id is not None else None,
            team_failure_is_best_effort=False,
            context=_REGISTRATION_MEMBERSHIP_CONTEXT,
            anchor_ownership=AnchorOwnership.WRITER_OWNS_ANCHOR,
            operation_time=datetime.now(timezone.utc),
        )
        return not result.org_membership.changed

    async def _insert_role_membership(self, conn, *, user_id: int, role_name: str) -> None:
        """Resolve a role by name and persist the user's canonical membership."""
        if self._is_postgres_backend():
            role_id = await conn.fetchval(
                "SELECT id FROM roles WHERE name = $1",
                role_name,
            )
            if role_id is None:
                raise RegistrationError(f"Registration role '{role_name}' does not exist")
            await conn.execute(
                "INSERT INTO user_roles (user_id, role_id) VALUES ($1, $2)",
                user_id,
                role_id,
            )
            return

        cursor = await conn.execute(
            "SELECT id FROM roles WHERE name = ?",
            (role_name,),
        )
        role_row = await cursor.fetchone()
        if not role_row:
            raise RegistrationError(f"Registration role '{role_name}' does not exist")
        await conn.execute(
            "INSERT INTO user_roles (user_id, role_id) VALUES (?, ?)",
            (user_id, role_row[0]),
        )

    async def registered_user_id(
        self, reserved_user_uuid: str, *, username: str, email: str, password: str,
    ) -> str | None:
        """Recover only the reserved, active account after an interrupted invite registration."""
        from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

        if not self.db_pool:
            await self.initialize()
        if self.db_pool is None:
            raise RegistrationError("Registration database is unavailable")
        user = await AuthnzUsersRepo(self.db_pool).get_user_by_uuid(reserved_user_uuid)
        if not user:
            return None
        if (
            not user.get("is_active") or user.get("security_locked_at")
            or user.get("username") != username or user.get("email") != email
        ):
            raise RegistrationError("Cannot resume registration")
        matches, _ = await asyncio.to_thread(
            self.password_service.verify_password, password, user["password_hash"]
        )
        if not matches:
            raise RegistrationError("Cannot resume registration")
        return str(user["id"])

    async def _preflight_registration_invitation(
        self,
        conn: Any,
        *,
        invitation_token: str,
        email: str,
        privileged_creation: bool,
        registration_code: Optional[str],
    ) -> str:
        if privileged_creation or registration_code is not None:
            raise InvalidRegistrationCodeError()
        if self._is_postgres_backend():
            # SQLite acquires its write lock at transaction entry. On
            # PostgreSQL serialize redeemers before checking the store.
            await acquire_schema_lock(
                conn.execute,
                "authnz_registration_invitation",
                hashlib.sha256(invitation_token.encode()).hexdigest(),
            )
        invited_role = await asyncio.to_thread(
            admin_system_ops_service.registration_invitation_role,
            token=invitation_token,
            email=email,
        )
        if not invited_role:
            raise InvalidRegistrationCodeError()
        return invited_role

    async def _claim_registration_invitation(
        self,
        *,
        invitation_token: str,
        email: str,
        role: str,
        user_uuid: str,
        mark_accepted: Callable[[str], None],
    ) -> None:
        """Claim the invitation after all writes, shielding file I/O from cancellation."""
        claim = asyncio.create_task(
            asyncio.to_thread(
                admin_system_ops_service.registration_invitation_role,
                token=invitation_token,
                email=email,
                accept_as=role,
                user_uuid=user_uuid,
            )
        )
        try:
            accepted = await asyncio.shield(claim)
        except asyncio.CancelledError:
            # A running file write cannot be cancelled. Wait for its
            # outcome before compensating the rolled-back transaction.
            while not claim.done():
                try:
                    await asyncio.shield(claim)
                except asyncio.CancelledError:
                    # Shutdown can follow a disconnect while the file write finishes.
                    continue
            if claim.result():
                mark_accepted(user_uuid)
            raise
        if not accepted:
            raise InvalidRegistrationCodeError()
        mark_accepted(user_uuid)

    async def _check_duplicate_user(
        self,
        conn: Any,
        *,
        username: str,
        email: str,
        created_by: Optional[int],
    ) -> None:
        if self._is_postgres_backend():
            existing = await conn.fetchrow(
                """
                SELECT username, email
                FROM users
                WHERE username = $1 OR email = $2
                """,
                username.lower(),
                email.lower(),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT username, email
                FROM users
                WHERE lower(username) = ? OR lower(email) = ?
                """,
                (username.lower(), email.lower()),
            )
            existing = await cursor.fetchone()

        if existing:
            if existing[0] and existing[0].lower() == username.lower():
                raise DuplicateUserError("username")
            raise DuplicateUserError("email")

        # an address another account released in the last 7 days: refused as one in use (TASK-15685)
        if created_by is None and await email_recently_released_by_another_user(
            conn, [email], user_id=0, is_postgres=self._is_postgres_backend()
        ):
            raise DuplicateUserError("email")

    async def _emit_user_created_event(
        self,
        conn: Any,
        *,
        event_producer: Any,
        event_preparation: Any,
        source_command_id: str | None,
        user_id: int,
        gateway: VersionedUserWriteGateway,
    ) -> None:
        persisted_active, created_at, updated_at, resource_version = await self._user_event_snapshot(
            conn,
            user_id=user_id,
            gateway=gateway,
        )
        await event_producer.capture_in_transaction(
            event_preparation,
            tx=event_producer.bind_transaction(conn),
            event_type="user.created",
            source_kind=EventSourceKind.COMMAND,
            aggregate_type=None,
            aggregate_id=None,
            aggregate_version=None,
            source_command_id=source_command_id,
            data=build_user_created_data(
                user_id=user_id,
                is_active=persisted_active,
                resource_version=resource_version,
                created_at=created_at,
                updated_at=updated_at,
            ),
        )

    async def register_user(
        self,
        username: str,
        email: str,
        password: str,
        registration_code: Optional[str] = None,
        created_by: Optional[int] = None,
        role_override: Optional[str] = None,
        is_active_override: Optional[bool] = None,
        is_verified_override: Optional[bool] = None,
        storage_quota_override: Optional[int] = None,
        system_provisioning: bool = False,
        source_request_id: str | None = None,
        *,
        reserved_user_uuid: str | None = None,
        invitation_token: str | None = None,
    ) -> dict[str, Any]:
        """
        Register a new user with full transaction safety

        Args:
            username: Username (must be unique)
            email: Email address (must be unique)
            password: Plain text password
            registration_code: Optional registration code
            invitation_token: One-time admin invitation for this email address
            created_by: ID of user creating this account (for admin creation)
            role_override: Optional admin-specified role for the new user
            is_active_override: Optional admin override for active status
            is_verified_override: Optional admin override for verification status
            storage_quota_override: Optional admin override for storage quota
            system_provisioning: Internal provisioning bypass for IdP/JIT-created users
            reserved_user_uuid: Server-issued recovery UUID for a household invite

        Returns:
            Dictionary with user information

        Raises:
            Various registration exceptions
        """
        privileged_creation = created_by is not None or system_provisioning

        # Check if registration is enabled
        if not self.registration_enabled and not privileged_creation:
            raise RegistrationDisabledError()

        # Initialize if needed
        if not self.db_pool:
            await self.initialize()

        if self.db_pool is None:
            raise RuntimeError("registration database is unavailable")

        # Validate password strength
        self.password_service.validate_password_strength(password, username)

        event_producer = self._event_producer()
        event_preparation = await event_producer.begin_capture(
            source_component="registration_service",
            source_request_id=source_request_id,
        )
        source_command_id = (
            self._command_id_factory() if event_preparation is not None else None
        )
        user_id = None
        accepted_uuid = None
        directories_created = False
        code_info: Optional[dict[str, Any]] = None

        try:
            async with self.db_pool.transaction(
                acquire_timeout_seconds=(
                    get_authnz_transaction_policy().db_pool_acquire_timeout_seconds
                ),
            ) as conn:
                invited_role = None
                if invitation_token is not None:
                    invited_role = await self._preflight_registration_invitation(
                        conn,
                        invitation_token=invitation_token,
                        email=email,
                        privileged_creation=privileged_creation,
                        registration_code=registration_code,
                    )

                await self._check_duplicate_user(
                    conn,
                    username=username,
                    email=email,
                    created_by=created_by,
                )

                # Validate registration code if required
                role = self.settings.DEFAULT_USER_ROLE
                storage_quota = self.settings.DEFAULT_STORAGE_QUOTA_MB

                if privileged_creation:
                    if role_override:
                        role = role_override
                    if storage_quota_override is not None and int(storage_quota_override) < 0:
                        raise ValueError("storage_quota_override must be non-negative")

                if invited_role:
                    role = invited_role
                elif registration_code and not privileged_creation:
                    # Validate and use registration code (optional when not required)
                    code_info = await self._validate_and_use_registration_code(
                        registration_code,
                        conn,
                        user_email=email,
                    )
                    role = code_info.get('role_to_grant', role)
                elif self.require_code and not privileged_creation:
                    raise InvalidRegistrationCodeError("Registration code required")

                # Hash the password
                password_hash = await asyncio.to_thread(
                    self.password_service.hash_password, password
                )

                # Generate UUID
                user_uuid = str(UUID(reserved_user_uuid)) if reserved_user_uuid else str(uuid4())

                # Create user
                is_active = True
                if privileged_creation and is_active_override is not None:
                    is_active = bool(is_active_override)

                is_verified = not self.require_code
                if privileged_creation:
                    is_verified = bool(is_verified_override) if is_verified_override is not None else True

                gateway = VersionedUserWriteGateway(
                    "postgres" if self._is_postgres_backend() else "sqlite"
                )
                insert_result = await gateway.insert_user(
                    conn,
                    values={
                        "uuid": user_uuid,
                        "username": username,
                        "email": email,
                        "password_hash": password_hash,
                        "role": role,
                        "is_active": is_active if self._is_postgres_backend() else int(is_active),
                        "is_verified": (
                            is_verified if self._is_postgres_backend() else int(is_verified)
                        ),
                        "created_by": created_by,
                        "storage_quota_mb": storage_quota,
                    },
                )
                user_id = insert_result.affected_user_ids[0]

                if privileged_creation and storage_quota_override is not None:
                    await UserProfileOverridesRepo(self.db_pool).upsert_override(
                        user_id=int(user_id),
                        key="limits.storage_quota_mb",
                        value=int(storage_quota_override),
                        updated_by=created_by,
                        db_conn=conn,
                    )

                await self._insert_role_membership(
                    conn,
                    user_id=user_id,
                    role_name=role,
                )

                # Add password to history
                await self._add_password_to_history(user_id, password_hash, conn)

                if code_info and code_info.get("org_id") is not None:
                    await self._ensure_org_membership(
                        conn,
                        user_id=user_id,
                        org_id=int(code_info["org_id"]),
                        org_role=code_info.get("org_role"),
                        team_id=code_info.get("team_id"),
                    )

                # Create user directories (before committing transaction)
                directories_created = await asyncio.to_thread(
                    self._create_user_directories,
                    user_id
                )

                if not directories_created:
                    if is_test_mode():
                        logger.warning(f"TEST_MODE: Skipping directory creation failure for user {user_id}")
                    else:
                        raise DirectoryCreationError(
                            f"user_databases/{user_id}",
                            "Failed to create user directories"
                        )

                # Log registration in audit log
                await self._log_registration(
                    user_id, username, email, role,
                    created_by,
                    registration_code is not None,
                    conn,
                    registration_code_id=code_info.get("id") if code_info else None,
                    registration_code_org_id=code_info.get("org_id") if code_info else None,
                    registration_code_org_role=code_info.get("org_role") if code_info else None,
                    registration_code_team_id=code_info.get("team_id") if code_info else None,
                    source_request_id=source_request_id,
                )

                if event_preparation is not None:
                    await self._emit_user_created_event(
                        conn,
                        event_producer=event_producer,
                        event_preparation=event_preparation,
                        source_command_id=source_command_id,
                        user_id=user_id,
                        gateway=gateway,
                    )

                if invitation_token is not None:
                    # Recheck after all other writes so revocation, expiry or resend
                    # during registration rolls back the entire account.
                    def _mark_accepted(uid: str) -> None:
                        nonlocal accepted_uuid
                        accepted_uuid = uid

                    await self._claim_registration_invitation(
                        invitation_token=invitation_token,
                        email=email,
                        role=role,
                        user_uuid=user_uuid,
                        mark_accepted=_mark_accepted,
                    )

                # If we get here, everything succeeded
                try:
                    _s = get_settings()
                    if getattr(_s, 'PII_REDACT_LOGS', False):
                        logger.info("User registration successful [redacted]")
                    else:
                        logger.info(
                            f"Successfully registered user: {username} (ID: {user_id}, Role: {role})"
                        )
                except Exception:
                    logger.info(
                        f"Successfully registered user: {username} (ID: {user_id}, Role: {role})"
                    )

                return {
                    "user_id": user_id,
                    "uuid": user_uuid,
                    "username": username,
                    "email": email,
                    "role": role,
                    "is_active": is_active,
                    "is_verified": is_verified,
                    "storage_quota_mb": (
                        int(storage_quota_override)
                        if privileged_creation and storage_quota_override is not None
                        else None
                    ),
                    "registration_code_id": code_info.get("id") if code_info else None,
                    "registration_code_org_id": code_info.get("org_id") if code_info else None,
                    "registration_code_org_role": code_info.get("org_role") if code_info else None,
                    "registration_code_team_id": code_info.get("team_id") if code_info else None,
                }

        except (Exception, asyncio.CancelledError) as e:
            # The admin store is outside AuthNZ. Never reopen the invitation
            # on an ambiguous commit until we can confirm the user is absent.
            if accepted_uuid is not None:
                if await AuthnzUsersRepo(self.db_pool).get_user_by_uuid(accepted_uuid) is None:
                    await asyncio.to_thread(
                        admin_system_ops_service.release_registration_invitation, user_uuid=accepted_uuid,
                    )
                else:
                    raise
            # Rollback: Clean up directories if they were created
            if user_id and directories_created:
                await asyncio.to_thread(self._cleanup_user_directories, user_id)

            logger.bind(error_type=type(e).__name__).error("Registration failed")

            # Re-raise the exception
            raise

    async def rollback_user_registration(self, user_id: int) -> bool:
        """Compensate a partially completed registration by tombstoning the user row."""
        if not self.db_pool:
            await self.initialize()

        tombstone = f"registration-rollback-{user_id}-{uuid4().hex[:12]}"
        tombstone_email = f"{tombstone}@invalid.local"

        try:
            async with self.db_pool.transaction() as conn:
                gateway = VersionedUserWriteGateway(
                    "postgres" if self._is_postgres_backend() else "sqlite"
                )
                if self._is_postgres_backend():
                    existing = await conn.fetchrow("SELECT id FROM users WHERE id = $1", user_id)
                    if not existing:
                        return False
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=(
                            "username",
                            "email",
                            "is_active",
                            "is_verified",
                        ),
                        statement=
                        """
                        UPDATE users
                        SET username = $2,
                            email = $3,
                            is_active = FALSE,
                            is_verified = FALSE,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = $1
                        """,
                        parameters=(user_id, tombstone, tombstone_email),
                    )
                else:
                    cursor = await conn.execute("SELECT id FROM users WHERE id = ?", (user_id,))
                    existing = await cursor.fetchone()
                    if not existing:
                        return False
                    await gateway.execute_update(
                        conn,
                        user_id=user_id,
                        profile_visible_fields=(
                            "username",
                            "email",
                            "is_active",
                            "is_verified",
                        ),
                        statement=
                        """
                        UPDATE users
                        SET username = ?,
                            email = ?,
                            is_active = 0,
                            is_verified = 0,
                            updated_at = datetime('now')
                        WHERE id = ?
                        """,
                        parameters=(tombstone, tombstone_email, user_id),
                    )

            await asyncio.to_thread(self._cleanup_user_directories, user_id)
            logger.warning(
                "Rolled back partially registered user {} after downstream provisioning failure",
                user_id,
            )
            return True
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error(
                "Failed to roll back partially registered user {}",
                user_id,
            )
            return False

    async def accept_org_invite_code(
        self,
        *,
        code: str,
        user_id: int,
    ) -> dict[str, Any]:
        """Accept an org-scoped registration code for an existing user."""
        if not self.registration_enabled:
            raise RegistrationDisabledError()

        if not self.db_pool:
            await self.initialize()

        async with self.db_pool.transaction(
            acquire_timeout_seconds=(
                get_authnz_transaction_policy().db_pool_acquire_timeout_seconds
            ),
        ) as conn:
            user_email = None
            if self._is_postgres_backend():
                user_row = await conn.fetchrow("SELECT email FROM users WHERE id = $1", user_id)
                if user_row:
                    user_email = user_row["email"]
            else:
                cursor = await conn.execute("SELECT email FROM users WHERE id = ?", (user_id,))
                row = await cursor.fetchone()
                if row:
                    user_email = row[0]

            code_info = await self._validate_and_use_registration_code(
                code,
                conn,
                user_email=user_email,
            )
            org_id = code_info.get("org_id")
            if org_id is None:
                raise InvalidRegistrationCodeError("Invite code does not grant organization access")

            was_already_member = await self._ensure_org_membership(
                conn,
                user_id=user_id,
                org_id=int(org_id),
                org_role=code_info.get("org_role"),
                team_id=code_info.get("team_id"),
            )

            return {
                "org_id": int(org_id),
                "org_role": code_info.get("org_role") or "member",
                "team_id": code_info.get("team_id"),
                "was_already_member": was_already_member,
                "registration_code_id": code_info.get("id"),
            }

    async def _validate_and_use_registration_code(
        self,
        code: str,
        conn,
        *,
        user_email: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Validate and consume a registration code

        Args:
            code: Registration code
            conn: Database connection (in transaction)

        Returns:
            Code information

        Raises:
            InvalidRegistrationCodeError: If code is invalid
        """
        if self._is_postgres_backend():
            # PostgreSQL - Use SELECT FOR UPDATE to lock the row
            code_row = await conn.fetchrow(
                """
                SELECT id, role_to_grant, times_used, max_uses,
                       expires_at, is_active, description, allowed_email_domain,
                       org_id, org_role, team_id, metadata
                FROM registration_codes
                WHERE code = $1
                FOR UPDATE
                """,
                code
            )

            if not code_row:
                raise InvalidRegistrationCodeError("Invalid registration code")

            # Check if active
            if not code_row['is_active']:
                raise InvalidRegistrationCodeError("Registration code is inactive")

            # Check expiration
            if code_row['expires_at'] < datetime.utcnow():
                raise RegistrationCodeExpiredError()

            # Check usage limit
            if code_row['times_used'] >= code_row['max_uses']:
                raise RegistrationCodeExhaustedError()

            code_info = dict(code_row)
            code_info = self._merge_org_scope_from_metadata(code_info)

            if code_info.get("org_id") is not None and not self.settings.ENABLE_ORG_SCOPED_REGISTRATION_CODES:
                raise InvalidRegistrationCodeError("Org-scoped registration codes are disabled")

            allowed_domain = code_info.get("allowed_email_domain")
            if allowed_domain:
                normalized = str(allowed_domain).strip().lower().lstrip("@")
                if not user_email:
                    raise InvalidRegistrationCodeError(
                        "Registration code is restricted to allowed email domain"
                    )
                email_domain = user_email.split("@")[-1].lower()
                if email_domain != normalized:
                    raise InvalidRegistrationCodeError(
                        "Registration code is restricted to allowed email domain"
                    )

            # Update usage count
            await conn.execute(
                """
                UPDATE registration_codes
                SET times_used = times_used + 1
                WHERE id = $1
                """,
                code_row['id']
            )

            return code_info

        else:
            # SQLite - Manual locking with transaction
            cursor = await conn.execute(
                """
                SELECT id, role_to_grant, times_used, max_uses,
                       expires_at, is_active, description, allowed_email_domain,
                       org_id, org_role, team_id, metadata
                FROM registration_codes
                WHERE code = ?
                """,
                (code,)
            )
            code_row = await cursor.fetchone()

            if not code_row:
                raise InvalidRegistrationCodeError("Invalid registration code")

            # Convert to dict for easier access
            code_info = {
                "id": code_row[0],
                "role_to_grant": code_row[1],
                "times_used": code_row[2],
                "max_uses": code_row[3],
                "expires_at": datetime.fromisoformat(code_row[4]),
                "is_active": code_row[5],
                "description": code_row[6],
                "allowed_email_domain": code_row[7],
                "org_id": code_row[8],
                "org_role": code_row[9],
                "team_id": code_row[10],
                "metadata": code_row[11],
            }

            # Validate
            if not code_info['is_active']:
                raise InvalidRegistrationCodeError("Registration code is inactive")

            if code_info['expires_at'] < datetime.utcnow():
                raise RegistrationCodeExpiredError()

            if code_info['times_used'] >= code_info['max_uses']:
                raise RegistrationCodeExhaustedError()

            code_info = self._merge_org_scope_from_metadata(code_info)

            if code_info.get("org_id") is not None and not self.settings.ENABLE_ORG_SCOPED_REGISTRATION_CODES:
                raise InvalidRegistrationCodeError("Org-scoped registration codes are disabled")

            allowed_domain = code_info.get("allowed_email_domain")
            if allowed_domain:
                normalized = str(allowed_domain).strip().lower().lstrip("@")
                if not user_email:
                    raise InvalidRegistrationCodeError(
                        "Registration code is restricted to allowed email domain"
                    )
                email_domain = user_email.split("@")[-1].lower()
                if email_domain != normalized:
                    raise InvalidRegistrationCodeError(
                        "Registration code is restricted to allowed email domain"
                    )

            # Update usage
            await conn.execute(
                """
                UPDATE registration_codes
                SET times_used = times_used + 1
                WHERE id = ?
                """,
                (code_info['id'],)
            )

            return code_info

    @asynccontextmanager
    async def _optional_registration_write(self, conn: Any, operation: str) -> AsyncIterator[None]:
        """Recover a failed optional insert only after restoring the account transaction.

        A nested asyncpg transaction is a savepoint. SQLite's guarded connection
        requires explicit rollback and release. Any savepoint management failure
        must reach the outer rollback and directory cleanup.
        """
        savepoint = conn.transaction() if self._is_postgres_backend() else None
        if savepoint is None:
            await conn.create_savepoint(operation)
        else:
            await savepoint.start()
        try:
            yield
        except Exception as exc:
            if savepoint is None:
                await conn.rollback_savepoint(operation)
                await conn.release_savepoint(operation)
            else:
                await savepoint.rollback()
            logger.bind(operation=operation, error_type=type(exc).__name__).warning(
                "Optional registration write failed"
            )
        else:
            if savepoint is None:
                await conn.release_savepoint(operation)
            else:
                await savepoint.commit()

    async def _add_password_to_history(
        self,
        user_id: int,
        password_hash: str,
        conn
    ):
        """Add password to user's password history; a failure must fail the registration."""
        if self._is_postgres_backend():
            await conn.execute(
                "INSERT INTO password_history (user_id, password_hash) VALUES ($1, $2)",
                user_id, password_hash
            )
        else:
            await conn.execute(
                "INSERT INTO password_history (user_id, password_hash) VALUES (?, ?)",
                (user_id, password_hash)
            )

    async def _log_registration(
        self,
        user_id: int,
        username: str,
        email: str,
        role: str,
        created_by: Optional[int],
        used_code: bool,
        conn,
        registration_code_id: Optional[int] = None,
        registration_code_org_id: Optional[int] = None,
        registration_code_org_role: Optional[str] = None,
        registration_code_team_id: Optional[int] = None,
        source_request_id: str | None = None,
    ):
        """Log registration in audit log"""
        async with self._optional_registration_write(conn, "registration_audit"):
            details = {
                "username": username,
                "email": email,
                "role": role,
                "used_registration_code": used_code,
                "created_by": created_by,
                "registration_code_id": registration_code_id,
                "registration_code_org_id": registration_code_org_id,
                "registration_code_org_role": registration_code_org_role,
                "registration_code_team_id": registration_code_team_id,
            }

            if source_request_id:
                details["request_id"] = source_request_id

            if self._is_postgres_backend():
                # PostgreSQL
                await conn.execute(
                    """
                    INSERT INTO audit_logs (
                        user_id, action, resource_type, resource_id,
                        status, details
                    )
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    user_id, 'user_registered', 'user', user_id,
                    'success', json.dumps(details)
                )
            else:
                # SQLite
                await conn.execute(
                    """
                    INSERT INTO audit_logs (
                        user_id, action, resource_type, resource_id,
                        status, details
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, 'user_registered', 'user', user_id,
                     'success', json.dumps(details))
                )

    async def create_registration_code(
        self,
        created_by: int,
        max_uses: int = 1,
        expires_in_days: Optional[int] = None,
        role_to_grant: str = "user",
        description: Optional[str] = None,
        allowed_email_domain: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Create a new registration code

        Args:
            created_by: ID of user creating the code
            max_uses: Maximum number of uses
            expires_in_days: Days until expiration
            role_to_grant: Role to grant to users
            description: Optional description
            allowed_email_domain: Restrict to email domain

        Returns:
            Registration code information
        """
        if not self.db_pool:
            await self.initialize()

        code = self.generate_registration_code()
        expires_at = datetime.utcnow() + timedelta(
            days=expires_in_days or self.settings.REGISTRATION_CODE_DEFAULT_EXPIRY_DAYS
        )

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    # PostgreSQL
                    code_id = await conn.fetchval(
                        """
                        INSERT INTO registration_codes (
                            code, max_uses, expires_at, created_by,
                            role_to_grant, description, allowed_email_domain
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        RETURNING id
                        """,
                        code, max_uses, expires_at, created_by,
                        role_to_grant, description, allowed_email_domain
                    )
                else:
                    # SQLite
                    cursor = await conn.execute(
                        """
                        INSERT INTO registration_codes (
                            code, max_uses, expires_at, created_by,
                            role_to_grant, description, allowed_email_domain
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (code, max_uses, expires_at.isoformat(), created_by,
                         role_to_grant, description, allowed_email_domain)
                    )
                    code_id = cursor.lastrowid
                    await conn.commit()

                logger.info(
                    f"Created registration code {code[:8]}... "
                    f"(max_uses={max_uses}, role={role_to_grant})"
                )

                return {
                    "id": code_id,
                    "code": code,
                    "max_uses": max_uses,
                    "expires_at": expires_at.isoformat(),
                    "role_to_grant": role_to_grant,
                    "description": description
                }

        except Exception as e:
            logger.error(f"Failed to create registration code: {e}")
            raise RegistrationError(f"Failed to create registration code: {e}") from e

    async def list_registration_codes(
        self,
        active_only: bool = True,
        created_by: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """
        List registration codes

        Args:
            active_only: Only show active codes
            created_by: Filter by creator

        Returns:
            List of registration codes
        """
        if not self.db_pool:
            await self.initialize()

        query_parts = ["SELECT * FROM registration_codes WHERE 1=1"]
        params = []

        if active_only:
            query_parts.append("AND is_active = ?")
            params.append(True if self._is_postgres_backend() else 1)
            query_parts.append("AND expires_at > ?")
            params.append(datetime.utcnow())

        if created_by:
            query_parts.append("AND created_by = ?")
            params.append(created_by)

        query_parts.append("ORDER BY created_at DESC")
        query = " ".join(query_parts)

        codes = await self.db_pool.fetchall(query, *params)
        return codes

    async def revoke_registration_code(self, code_id: int):
        """Revoke a registration code"""
        if not self.db_pool:
            await self.initialize()

        await self.db_pool.execute(
            "UPDATE registration_codes SET is_active = ? WHERE id = ?",
            False, code_id
        )
        logger.info(f"Revoked registration code {code_id}")

    async def shutdown(self):
        """Shutdown the registration service"""
        logger.info("RegistrationService shutdown complete (no dedicated executor)")


#######################################################################################################################
#
# Module Functions

# Global instance
_registration_service: Optional[RegistrationService] = None


async def get_registration_service() -> RegistrationService:
    """Get registration service singleton"""
    global _registration_service
    if not _registration_service:
        _registration_service = RegistrationService()
        await _registration_service.initialize()
    return _registration_service


async def reset_registration_service():
    """Reset registration service singleton (for testing)"""
    global _registration_service
    if _registration_service:
        await _registration_service.shutdown()
        _registration_service = None


#
# End of registration_service.py
#######################################################################################################################
