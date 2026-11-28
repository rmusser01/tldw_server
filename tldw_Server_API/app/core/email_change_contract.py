"""Stable self-service email refusal text shared by AuthNZ and profile adapters."""

from types import MappingProxyType

EMAIL_CHANGE_REFUSAL_DETAILS = MappingProxyType(
    {
        "email_change_requires_admin": "This account has no password. Ask an administrator to change its email address.",
        "current_password_required": "Enter your current password to change your email address.",
        "current_password_invalid": (
            "Current password is incorrect. If you sign in with SSO or an email link, use Forgot password to set one first."
        ),
        "email_recently_released": (
            "This address left another account in the last 7 days and cannot be used yet. Try again later."
        ),
    }
)
