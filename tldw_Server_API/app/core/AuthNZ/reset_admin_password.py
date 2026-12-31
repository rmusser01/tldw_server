#!/usr/bin/env python3
"""
CLI for resetting an admin or standard user's password in multi-user mode.

This script works with both SQLite and PostgreSQL backends by using the same
UsersDB abstraction as the rest of the AuthNZ subsystem.

Usage:
    python -m tldw_Server_API.app.core.AuthNZ.reset_admin_password \\
        --username admin --new-password 'N3wS3cure!'

Add --disable-mfa to also turn off two-factor authentication.
"""

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType
from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock, write_account_audit
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService, replace_password_and_revoke_sessions
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import get_users_db


async def reset_user_password(
    username: str,
    new_password: str,
    *,
    disable_mfa: bool = False,
) -> bool:
    """Reset a user's password by username.

    With ``disable_mfa`` it also turns two-factor authentication off: the way back in for an owner who lost the
    authenticator and the backup codes (TASK-15680).

    Returns True on success, False on failure.
    Works with both SQLite and PostgreSQL backends.
    """
    settings = get_settings()

    if settings.AUTH_MODE != "multi_user":
        print("[reset-password] Not in multi_user mode; password reset is only for multi-user deployments.")
        return False

    # Validate password length against configured minimum
    password_service = PasswordService()
    if len(new_password) < password_service.min_length:
        print("[reset-password] Password does not meet the configured minimum requirements.")
        return False

    password_changed = False
    lock_handled = False
    try:
        users_db = await get_users_db()

        # Look up user by username
        user = await users_db.get_user_by_username(username)
        if not user:
            print(f"[reset-password] User '{username}' not found.")
            return False

        user_id = user["id"]
        user_role = user.get("role", "unknown")

        pool = users_db.db_pool
        if pool is None:
            raise RuntimeError("User database pool is unavailable")
        # Initialize TokenBlacklist before opening the write transaction so cold CLI runs
        # do not perform DDL, Redis pings, or second DB connections while holding a write lock.
        from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist

        await get_token_blacklist().initialize()
        new_hash = password_service.hash_password(new_password)
        async with pool.transaction() as connection:
            await replace_password_and_revoke_sessions(
                connection, user_id=user_id, new_password_hash=new_hash, now_utc=datetime.now(timezone.utc),
            )
        password_changed = True
        # The operator at the console is the recovery path for a locked account.
        unlocked_at = await clear_lock(user_id)

        print(f"[reset-password] Password updated for user '{username}' (id={user_id}, role={user_role}).")
        if unlocked_at is not None:
            await write_account_audit(AuditEventType.AUTH_ACCOUNT_UNLOCKED, user_id=user_id, metadata={"via": "cli"})
            print("[reset-password] The account's security lock was cleared.")
        lock_handled = True
        if disable_mfa:
            await AuthnzMfaRepo(await get_db_pool()).clear_mfa_config(
                user_id=user_id, updated_at=datetime.now(timezone.utc)
            )
            await write_account_audit(
                AuditEventType.CONFIG_CHANGED, user_id=user_id, metadata={"via": "cli", "action": "mfa_disabled"}
            )
            print("[reset-password] Two-factor authentication was turned off.")
        return True

    except Exception as e:
        if lock_handled:
            print(
                f"[reset-password] The password of user '{username}' was changed, but two-factor authentication"
                " could not be turned off. Check server logs for details."
            )
        elif password_changed:
            print(
                f"[reset-password] The password of user '{username}' was changed, but the account's security lock"
                " could not be cleared. Check server logs for details."
            )
        else:
            print(
                "[reset-password] Password reset and session sign-out did not complete. Check server logs and retry."
            )
        logger.bind(error_type=type(e).__name__).error("reset_user_password failed")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reset a user's password in multi-user mode.",
    )
    parser.add_argument(
        "--username",
        required=True,
        help="Username of the account to reset.",
    )
    parser.add_argument(
        "--new-password",
        required=True,
        help="New password (min 10 characters).",
    )
    parser.add_argument(
        "--disable-mfa",
        action="store_true",
        help="Also turn off two-factor authentication (a lost authenticator).",
    )

    args = parser.parse_args()

    success = asyncio.run(
        reset_user_password(
            username=args.username,
            new_password=args.new_password,
            disable_mfa=args.disable_mfa,
        )
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
