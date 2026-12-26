"""Self-service email change gate: the current password is required (TASK-15640)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jinja2
from loguru import logger

from tldw_Server_API.app.core.AuthNZ import account_lock, identity_write_limits, password_service, settings
from tldw_Server_API.app.core.AuthNZ.email_service import get_email_service
from tldw_Server_API.app.core.AuthNZ.transaction_hooks import defer_until_after_commit
from tldw_Server_API.app.core.DB_Management.user_profile_writes import (
    email_in_use_by_another_user,
    email_recently_released_by_another_user,
)

EMAIL_IN_USE = "email_in_use"
EMAIL_IN_USE_DETAIL = "This address is already used by another account."

_NOTICE_NONCRITICAL_EXCEPTIONS = (OSError, RuntimeError, ValueError, TypeError, KeyError, jinja2.TemplateError)


class EmailChangeRefused(Exception):
    """A self-service email change is refused; ``code`` is the API error code.

    ``command_service`` also raises it (409 ``EMAIL_IN_USE``) when an administrator changes another user's
    email to an address in use.

    ``status_code`` is 429 with ``retry_after`` (seconds) when a per-user limit refuses it, 409 for an address
    another account holds (``EMAIL_IN_USE``), else 403.
    """

    def __init__(self, code: str, detail: str, *, status_code: int = 403, retry_after: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.status_code = status_code
        self.retry_after = retry_after


def _refuse(
    user_id: int, code: str, detail: str, *, status_code: int = 403, retry_after: int | None = None
) -> EmailChangeRefused:
    """The refusal to raise; with ``retry_after`` it is a limit's refusal (429), else ``status_code``."""
    logger.info("Self-service email change refused for user {}: {}", user_id, code)
    if retry_after is None:
        return EmailChangeRefused(code, detail, status_code=status_code)
    return EmailChangeRefused(code, detail, status_code=429, retry_after=retry_after)


async def authorize_own_email_change(
    *,
    db_conn: Any,
    is_postgres: bool,
    user_id: int,
    new_emails: Sequence[str],
    current_password: str | None,
) -> None:
    """Return when the user may change their own email address; raise ``EmailChangeRefused`` otherwise.

    A locked account raises ``AccountSecurityLockedError`` (423); the user's row stays locked for the
    rest of ``db_conn``'s transaction (TASK-15679).

    Uses only ``db_conn``: a profile update must fit in its existing PostgreSQL transaction slot. It reads there,
    and a wrong password is counted there (TASK-15641): five in 15 minutes, or two changes in 24 hours, refuse
    with ``status_code`` 429 and ``retry_after``.
    ``new_emails`` holds every ``identity.email`` value in the request; one that differs from the
    stored address (ignoring case and surrounding whitespace) requires the password.
    After the password and the limits, an address another account holds, in any letter case, refuses with
    409 ``EMAIL_IN_USE`` (TASK-16023).
    """
    if settings.is_single_user_mode():
        # The API key is the only credential in single-user mode, so there is no password to ask for.
        return
    # A lock or take-back that starts now waits for this transaction; one that committed is seen (423).
    await account_lock.assert_identity_write_allowed(db_conn, user_id, is_postgres=is_postgres)
    email, password_hash = await password_service.fetch_email_and_password_hash(
        db_conn, user_id, is_postgres=is_postgres
    )
    stored = (email or "").strip().lower()
    if all(str(value).strip().lower() == stored for value in new_emails):
        return
    if not password_hash:
        raise _refuse(
            user_id,
            "email_change_requires_admin",
            "This account has no password. Ask an administrator to change its email address.",
        )
    if not current_password:
        raise _refuse(user_id, "current_password_required", "Enter your current password to change your email address.")
    wait = await identity_write_limits.seconds_until_allowed(db_conn, user_id, identity_write_limits.WRONG_PASSWORD)
    if wait is not None:
        raise _refuse(
            user_id, "current_password_rate_limited", "Too many wrong passwords. Try again later.", retry_after=wait
        )
    if not password_service.verify_password(current_password, password_hash)[0]:
        # Counted on the request's connection: the caller must answer this refusal with a returned response,
        # because a raise that rolls the request transaction back would lose the count.
        await identity_write_limits.count(db_conn, user_id, identity_write_limits.WRONG_PASSWORD)
        raise _refuse(
            user_id,
            "current_password_invalid",
            "Current password is incorrect. If you sign in with SSO or an email link, use Forgot password to set one first.",
        )
    # The change itself is counted where the address is written, so only a change that happened uses the allowance.
    wait = await identity_write_limits.seconds_until_allowed(db_conn, user_id, identity_write_limits.EMAIL_CHANGE)
    if wait is not None:
        raise _refuse(
            user_id,
            "email_change_rate_limited",
            "Too many email address changes. Try again later.",
            retry_after=wait,
        )
    changed = [value for value in new_emails if str(value).strip().lower() != stored]
    # ponytail: exact on SQLite (the request's BEGIN IMMEDIATE holds the write lock across read and write). On
    # PostgreSQL the read takes no lock: another account taking the address in between fails on the unique
    # constraint (500), or is stored beside it in another letter case. A row lock or catching the violation if it
    # shows up.
    if await email_in_use_by_another_user(db_conn, changed, user_id=user_id, is_postgres=is_postgres):
        raise _refuse(user_id, EMAIL_IN_USE, EMAIL_IN_USE_DETAIL, status_code=409)
    # Another account's owner can take its previous address back for 7 days (TASK-15679, Decision 18).
    if await email_recently_released_by_another_user(db_conn, changed, user_id=user_id, is_postgres=is_postgres):
        raise _refuse(
            user_id,
            "email_recently_released",
            "This address left another account in the last 7 days and cannot be used yet. Try again later.",
        )


async def notify_previous_address(
    *, user_id: int, old_email: str, new_email: str, username: str, ip_address: str
) -> None:
    """Send the email-changed notice to ``old_email`` once the request transaction commits.

    A failed send is logged (user id only) and never fails the change.
    """

    async def _send() -> None:
        reason = "send failed"
        try:
            sent = await get_email_service().send_email_changed_email(
                to_email=old_email, username=username, new_email=new_email, ip_address=ip_address
            )
        except _NOTICE_NONCRITICAL_EXCEPTIONS as exc:
            sent, reason = False, type(exc).__name__
        if not sent:
            logger.warning("Email-change notice to the previous address was not sent (user {}): {}", user_id, reason)

    if not defer_until_after_commit(_send):
        await _send()
