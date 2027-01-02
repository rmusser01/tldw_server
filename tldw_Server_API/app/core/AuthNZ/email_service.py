# email_service.py
# Description: Email service with mock provider for development and testing
#
# Imports
import asyncio
import json
import os
import re
import secrets
import smtplib
from datetime import datetime, timezone
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Optional

#
# 3rd-party imports
from jinja2 import Environment, Template
from loguru import logger

# Shared Jinja2 environment with HTML autoescaping enabled for all HTML email templates.
_HTML_TEMPLATE_ENV = Environment(autoescape=True)

#
# Local imports
from tldw_Server_API.app.core.AuthNZ.settings import Settings, get_settings

#######################################################################################################################
#
# Email Templates
#

AUTH_ACTION_EMAIL_HTML = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{{ heading }}</title>
</head>
<body style="margin:0;background:#f4f6fa;color:#172033;font-family:Arial,sans-serif;font-size:16px;line-height:1.5">
    <div style="max-width:480px;margin:0 auto;padding:32px 16px">
        <div style="background:#fff;border:1px solid #dce2eb;border-radius:12px;padding:24px">
            <p style="margin:0 0 12px;font-weight:bold;color:#36435a">{{ app_name }}</p>
            <h1 style="margin:0 0 12px;font-size:26px;line-height:1.2">{{ heading }}</h1>
            <p style="margin:0 0 20px">{{ description }}</p>
            <p style="margin:0 0 16px">
                <a href="{{ action_url }}" style="display:inline-block;border-radius:6px;background:#1948ab;color:#fff;padding:12px 22px;font-weight:bold;text-decoration:none">{{ action }}</a>
            </p>
            <p style="margin:0;color:#48556c">This link expires in {{ expires_in }}.</p>
            {% if extension_token %}
            <p style="margin:20px 0 6px">Using the browser extension? Paste this token into the extension:</p>
            <div class="code-box" style="background:#f4f6fa;border-radius:6px;padding:12px;word-break:break-all">{{ extension_token }}</div>
            {% endif %}
            <p style="border-top:1px solid #dce2eb;margin:24px 0 0;padding-top:16px;color:#48556c">
                If you didn't request this email, you can ignore it.
            </p>
            {% if request_ip %}
            <p style="margin:8px 0 0;color:#48556c;font-size:14px">Requested from {{ request_ip }} on {{ timestamp }}.</p>
            {% endif %}
        </div>
    </div>
</body>
</html>
"""

AUTH_ACTION_EMAIL_TEXT = """{{ heading }}

{{ description }}

{{ action }}:
{{ action_url }}

This link expires in {{ expires_in }}.
{% if extension_token %}
Copy this token into the extension:
{{ extension_token }}
{% endif %}
If you didn't request this email, you can ignore it.
{% if request_ip %}
Requested from {{ request_ip }} on {{ timestamp }}.
{% endif %}
"""


EMAIL_TEMPLATES = {
    "password_reset": {
        "subject": "Reset your {{ app_name }} password",
        "html": AUTH_ACTION_EMAIL_HTML,
        "text": AUTH_ACTION_EMAIL_TEXT,
    },
    "email_verification": {
        "subject": "Verify Your Email - {{ app_name }}",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #28a745; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
        .button { display: inline-block; padding: 12px 30px; background-color: #28a745;
                  color: white; text-decoration: none; border-radius: 5px; margin: 20px 0; }
        .footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6;
                  font-size: 0.9em; color: #6c757d; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Welcome to {{ app_name }}!</h1>
        </div>
        <div class="content">
            <h2>Verify Your Email Address</h2>
            <p>Hello {{ username }},</p>
            <p>Thank you for registering! Please verify your email address to activate your account:</p>
            <center>
                <a href="{{ verification_link }}" class="button">Verify Email</a>
            </center>
            <p>Or copy and paste this link:</p>
            <p style="word-break: break-all; background: #fff; padding: 10px; border: 1px solid #dee2e6;">
                {{ verification_link }}
            </p>
            <p><strong>This link expires in {{ expiry_hours }} hours.</strong></p>
        </div>
        <div class="footer">
            <p>If you didn't create an account, please ignore this email.</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
Welcome to {{ app_name }}!

Hello {{ username }},

Thank you for registering! Please verify your email address by visiting:

{{ verification_link }}

This link expires in {{ expiry_hours }} hours.

If you didn't create an account, please ignore this email.
"""
    },
    "magic_link": {
        "subject": "Your sign-in link for {{ app_name }}",
        "html": AUTH_ACTION_EMAIL_HTML,
        "text": AUTH_ACTION_EMAIL_TEXT,
    },
    "account_locked": {
        "subject": "Your account was locked - {{ app_name }}",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #0f172a; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
        .button { display: inline-block; padding: 12px 30px; background-color: #2563eb;
                  color: white; text-decoration: none; border-radius: 5px; margin: 20px 0; }
        .code-box { background: #fff; border: 1px solid #e5e7eb; padding: 12px;
                    margin: 16px 0; border-radius: 6px; font-family: monospace; word-break: break-all; }
        .footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6;
                  font-size: 0.9em; color: #6c757d; }
        .note { background-color: #fff3cd; border: 1px solid #ffc107; padding: 10px;
                margin: 16px 0; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{{ app_name }}</h1>
        </div>
        <div class="content">
            <h2>Your account was locked</h2>
            <p>Hello{{ user_label }},</p>
            <p>Your account was locked from a signed-in session. Every session was signed out and nothing can
               sign in until you follow the link below.</p>
            {% if locked_at %}<p>Locked at {{ locked_at }} from {{ device }}{% if ip_address %} (IP {{ ip_address }}){% endif %}.</p>{% endif %}
            <p>This link unlocks the account and expires in {{ expiry_minutes }} minute(s).</p>
            <center>
                <a href="{{ unlock_link }}" class="button">Unlock my account</a>
            </center>
            <p>If the button does not work, copy the token below into the "Magic link token" field in Settings (WebUI or extension):</p>
            <div class="code-box">{{ magic_token }}</div>
            {% if restores_address %}<div class="note">Using this link makes this address the account's email again, removes the current password and turns off two-factor authentication.</div>{% else %}<p>If the account uses two-factor authentication, open the link instead: the token field cannot ask for the code.</p>{% endif %}
        </div>
        <div class="footer">
            <p>This is an automated message from {{ app_name }}.</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
Your account was locked - {{ app_name }}

Hello{{ user_label }},

Your account was locked from a signed-in session. Every session was signed out and nothing can sign in until you follow the link below.
{% if locked_at %}
Locked at {{ locked_at }} from {{ device }}{% if ip_address %} (IP {{ ip_address }}){% endif %}.
{% endif %}
Use this link to unlock the account (expires in {{ expiry_minutes }} minute(s)):
{{ unlock_link }}

Or copy this token into the "Magic link token" field in Settings (WebUI or extension):
{{ magic_token }}
{% if restores_address %}
Using this link makes this address the account's email again, removes the current password and turns off two-factor authentication.
{% else %}
If the account uses two-factor authentication, open the link instead: the token field cannot ask for the code.
{% endif %}
"""
    },
    "admin_reauth": {
        "subject": "Confirm admin action - {{ app_name }}",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #7c2d12; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
        .button { display: inline-block; padding: 12px 30px; background-color: #b45309;
                  color: white; text-decoration: none; border-radius: 5px; margin: 20px 0; }
        .code-box { background: #fff; border: 1px solid #e5e7eb; padding: 12px;
                    margin: 16px 0; border-radius: 6px; font-family: monospace; word-break: break-all; }
        .footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6;
                  font-size: 0.9em; color: #6c757d; }
        .note { background-color: #fff7ed; border: 1px solid #fdba74; padding: 10px;
                margin: 16px 0; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{{ app_name }}</h1>
        </div>
        <div class="content">
            <h2>Confirm this admin action</h2>
            <p>Hello{{ user_label }},</p>
            <p>Use the link below to complete your admin reauthentication. This link expires in {{ expiry_minutes }} minute(s).</p>
            <center>
                <a href="{{ reauth_link }}" class="button">Confirm admin action</a>
            </center>
            <div class="note">
                <strong>Security notice:</strong> This step-up token only authorizes a high-risk admin action. If you did not request this, ignore the email.
            </div>
        </div>
        <div class="footer">
            <p>This is an automated message from {{ app_name }}.</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
Confirm admin action in {{ app_name }}

Hello{{ user_label }},

Use this link to complete your admin reauthentication (expires in {{ expiry_minutes }} minute(s)):
{{ reauth_link }}

If you did not request this, ignore this email.
"""
    },
    "user_invitation": {
        "subject": "You've been invited to {{ app_name }}",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #2563eb; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
        .button { display: inline-block; padding: 12px 30px; background-color: #2563eb;
                  color: white; text-decoration: none; border-radius: 5px; margin: 20px 0; }
        .footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6;
                  font-size: 0.9em; color: #6c757d; }
        .note { background-color: #eff6ff; border: 1px solid #bfdbfe; padding: 10px;
                margin: 16px 0; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{{ app_name }}</h1>
        </div>
        <div class="content">
            <h2>You're Invited!</h2>
            <p>Hello,</p>
            <p>You have been invited to join <strong>{{ app_name }}</strong> as a <strong>{{ role }}</strong>.</p>
            <p>Click the button below to create your account:</p>
            <center>
                <a href="{{ invite_url }}" class="button">Accept Invitation</a>
            </center>
            <p>Or copy and paste this link into your browser:</p>
            <p style="word-break: break-all; background: #fff; padding: 10px; border: 1px solid #dee2e6;">
                {{ invite_url }}
            </p>
            <div class="note">
                <strong>Note:</strong> This invitation expires in {{ expiry_days }} day(s).
            </div>
        </div>
        <div class="footer">
            <p>If you did not expect this invitation, you can safely ignore this email.</p>
            <p>This is an automated message from {{ app_name }}.</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
You're Invited to {{ app_name }}!

Hello,

You have been invited to join {{ app_name }} as a {{ role }}.

To accept your invitation and create your account, visit:
{{ invite_url }}

This invitation expires in {{ expiry_days }} day(s).

If you did not expect this invitation, you can safely ignore this email.
"""
    },
    "mfa_enabled": {
        "subject": "Two-Factor Authentication Enabled - {{ app_name }}",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #17a2b8; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
        .footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6;
                  font-size: 0.9em; color: #6c757d; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Two-Factor Authentication Enabled</h1>
        </div>
        <div class="content">
            <p>Hello {{ username }},</p>
            <p>Two-factor authentication was turned on for your account.</p>
            <p>Your backup codes were shown on the page where you turned it on. They are not in this email.</p>
            <p>If you did not turn this on, someone else has access to your account. Contact your administrator.</p>
        </div>
        <div class="footer">
            <p>Enabled from IP: {{ ip_address }}<br>
            Time: {{ timestamp }}</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
Two-Factor Authentication Enabled - {{ app_name }}

Hello {{ username }},

Two-factor authentication was turned on for your account.

Your backup codes were shown on the page where you turned it on. They are not in this email.

If you did not turn this on, someone else has access to your account. Contact your administrator.

Enabled from IP: {{ ip_address }}
Time: {{ timestamp }}
"""
    },
    "email_changed": {
        "subject": "Your {{ app_name }} email address was changed",
        "html": """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #17a2b8; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f8f9fa; padding: 30px; margin-top: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Your {{ app_name }} email address was changed</h1>
        </div>
        <div class="content">
            <p>Hello {{ username }},</p>
            <p>The email address on your {{ app_name }} account was changed to {{ new_email_masked }} at {{ timestamp }} from IP address {{ ip_address }}.</p>
            <p>If you made this change, you do not need to do anything.</p>
            <p>If you did not, sign in with your password, change your password, and change your email address back. If you cannot sign in, contact your administrator.</p>
        </div>
    </div>
</body>
</html>
""",
        "text": """
Hello {{ username }},

The email address on your {{ app_name }} account was changed to {{ new_email_masked }} at {{ timestamp }} from IP address {{ ip_address }}.

If you made this change, you do not need to do anything.

If you did not, sign in with your password, change your password, and change your email address back. If you cannot sign in, contact your administrator.
"""
    }
}


SMTP_TIMEOUT_SECONDS = 15


def _mask_email(address: str) -> str:
    """Return ``a***@domain``: enough to recognise an address without logging or showing it."""
    local, _, domain = address.partition("@")
    return f"{local[:1] or '*'}***@{domain}"


#######################################################################################################################
#
# Email Service Class
#

class EmailDeliveryUnconfirmed(RuntimeError):
    """The transport lost its reply while submitting a message; acceptance is unknown."""


class EmailService:
    """
    Email service with support for multiple providers including mock for development
    """

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize email service"""
        self.settings = settings or get_settings()

        # Email configuration
        self.provider = os.getenv("EMAIL_PROVIDER", "mock")  # mock, smtp, sendgrid, etc.
        self.mock_output = os.getenv("EMAIL_MOCK_OUTPUT", "console")  # console, file, both
        # Anchor mock file path to project root when relative
        raw_mock = Path(os.getenv("EMAIL_MOCK_FILE_PATH", "./mock_emails"))
        try:
            if not raw_mock.is_absolute():
                from tldw_Server_API.app.core.Utils.Utils import get_project_root
                raw_mock = Path(get_project_root()) / raw_mock
        except Exception:
            # Fallback: anchor to package root to avoid CWD effects
            if not raw_mock.is_absolute():
                raw_mock = Path(__file__).resolve().parents[4] / raw_mock
        self.mock_file_path = raw_mock

        # SMTP configuration (if using SMTP)
        self.smtp_host = os.getenv("SMTP_HOST", "localhost")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_username = os.getenv("SMTP_USERNAME", "")
        self.smtp_password = os.getenv("SMTP_PASSWORD", "")
        self.smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"

        # Default sender
        self.default_sender = os.getenv("EMAIL_FROM", "noreply@example.com")
        self.app_name = os.getenv("APP_NAME", "TLDW Server")

        # Create mock email directory if needed
        if self.provider == "mock" and self.mock_output in ["file", "both"]:
            self.mock_file_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"EmailService initialized with provider: {self.provider}")

    def _read_setting_text(self, env_name: str, default: Optional[str] = None) -> Optional[str]:
        """Read a string setting from env first, then from the settings object."""
        env_value = os.getenv(env_name)
        if env_value is not None:
            stripped = env_value.strip()
            return stripped or default

        settings_value = getattr(self.settings, env_name, None)
        if isinstance(settings_value, str):
            stripped = settings_value.strip()
            return stripped or default

        return default

    def public_web_base_url(self) -> Optional[str]:
        """The configured PUBLIC_WEB_BASE_URL (environment first, then settings), or None."""
        return self._read_setting_text("PUBLIC_WEB_BASE_URL")

    @staticmethod
    def _normalize_public_path(path: str) -> str:
        normalized = str(path or "").strip() or "/"
        if not normalized.startswith("/"):
            normalized = f"/{normalized}"
        return normalized

    def _resolve_public_web_base_url(
        self,
        *,
        base_url: Optional[str],
        hosted_default_path: str,
        legacy_default_path: str,
        configured_public_path: Optional[str],
        token: str,
    ) -> str:
        if base_url is not None:
            resolved_base = base_url.rstrip("/")
            resolved_path = self._normalize_public_path(configured_public_path or legacy_default_path)
            return f"{resolved_base}{resolved_path}?token={token}"

        public_web_base_url = self.public_web_base_url()
        if public_web_base_url:
            resolved_path = self._normalize_public_path(
                configured_public_path or hosted_default_path
            )
            return f"{public_web_base_url.rstrip('/')}{resolved_path}?token={token}"

        fallback_base_url = self._read_setting_text("BASE_URL", "http://localhost:8000")
        resolved_path = self._normalize_public_path(legacy_default_path)
        return f"{str(fallback_base_url).rstrip('/')}{resolved_path}?token={token}"

    @staticmethod
    def _record_delivery(
        *,
        recipient: str,
        subject: str,
        template: Optional[str] = None,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        """Record an email delivery attempt to the system-ops store (fire-and-forget)."""
        try:
            from tldw_Server_API.app.services.admin_system_ops_service import (
                record_email_delivery,
            )

            record_email_delivery(
                recipient=recipient,
                subject=subject,
                template=template,
                status=status,
                error=error,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to record email delivery: {}", type(exc).__name__)

    async def send_email(
        self,
        to_email: str,
        subject: str,
        html_body: str,
        text_body: Optional[str] = None,
        from_email: Optional[str] = None,
        attachments: Optional[list[dict[str, Any]]] = None,
        *,
        redact_mock_tokens: bool = False,
        raise_on_uncertain_delivery: bool = False,
        _template: Optional[str] = None,
    ) -> bool:
        """
        Send an email

        Args:
            to_email: Recipient email address
            subject: Email subject
            html_body: HTML version of email
            text_body: Plain text version (optional)
            from_email: Sender email (uses default if not provided)
            attachments: List of attachments
            redact_mock_tokens: Whether mock transport should redact token-bearing content
            raise_on_uncertain_delivery: Raise EmailDeliveryUnconfirmed if SMTP acceptance cannot be determined.
            _template: Internal hint identifying the email template (for delivery tracking)

        Returns:
            True if email was sent successfully
        """
        from_email = from_email or self.default_sender

        if self.provider == "mock":
            try:
                result = await self._send_mock_email(
                    to_email,
                    subject,
                    html_body,
                    text_body,
                    from_email,
                    attachments,
                    redact_mock_tokens=redact_mock_tokens,
                )
            except Exception:
                # Local output errors may contain private mailbox paths or message content.
                self._record_delivery(
                    recipient=to_email,
                    subject=subject,
                    template=_template,
                    status="failed",
                    error="Mock email delivery failed",
                )
                raise
            self._record_delivery(
                recipient=to_email,
                subject=subject,
                template=_template,
                status="sent" if result else "failed",
            )
            return result
        elif self.provider == "smtp":
            try:
                result = await self._send_smtp_email(
                    to_email, subject, html_body, text_body, from_email, attachments
                )
            except EmailDeliveryUnconfirmed:
                self._record_delivery(
                    recipient=to_email, subject=subject, template=_template, status="unconfirmed",
                    error="SMTP acceptance could not be confirmed",
                )
                if raise_on_uncertain_delivery:
                    raise
                return False
            except Exception as exc:
                self._record_delivery(
                    recipient=to_email,
                    subject=subject,
                    template=_template,
                    status="failed",
                    error=str(exc),
                )
                raise
            self._record_delivery(
                recipient=to_email,
                subject=subject,
                template=_template,
                status="sent" if result else "failed",
                error=None if result else "SMTP send returned False",
            )
            return result
        else:
            logger.error(f"Unsupported email provider: {self.provider}")
            self._record_delivery(
                recipient=to_email,
                subject=subject,
                template=_template,
                status="skipped",
                error=f"Unsupported email provider: {self.provider}",
            )
            return False

    async def _send_mock_email(
        self,
        to_email: str,
        subject: str,
        html_body: str,
        text_body: Optional[str],
        from_email: str,
        attachments: Optional[list[dict[str, Any]]],
        *,
        redact_mock_tokens: bool = False,
    ) -> bool:
        """Send mock email for development/testing"""

        timestamp = datetime.now(timezone.utc).isoformat()
        email_id = self._safe_mock_email_file_id(timestamp, to_email)
        stored_html_body = self._redact_mock_email_body(html_body) if redact_mock_tokens else html_body
        stored_text_body = (
            self._redact_mock_email_body(text_body or "")
            if redact_mock_tokens
            else (text_body or "")
        )

        # Create email data structure
        email_data = {
            "id": email_id,
            "timestamp": timestamp,
            "from": from_email,
            "to": to_email,
            "subject": subject,
            "html_body": stored_html_body,
            "text_body": stored_text_body,
            "attachments": len(attachments) if attachments else 0,
            "provider": "mock"
        }

        # Output to console
        if self.mock_output in ["console", "both"]:
            logger.info("=" * 80)
            logger.info("📧 MOCK EMAIL SENT")
            logger.info("=" * 80)
            logger.info(f"From: {from_email}")
            logger.info("To: {}", _mask_email(to_email))
            logger.info(f"Subject: {subject}")
            logger.info("-" * 80)
            if stored_text_body:
                logger.info("Text Body:")
                logger.info(
                    stored_text_body[:500]
                    + ("..." if len(stored_text_body) > 500 else "")
                )
            logger.info("-" * 80)
            logger.info(f"HTML Body Length: {len(stored_html_body)} characters")
            if attachments:
                logger.info(f"Attachments: {len(attachments)}")
            logger.info("=" * 80)

        # Save to file
        if self.mock_output in ["file", "both"]:
            file_path = self._mock_email_path(email_id, ".json")
            with open(file_path, "w") as f:
                json.dump(email_data, f, indent=2)

            # Persist a stub HTML artifact instead of the rendered body so local
            # mock mailboxes do not store sensitive message content at rest.
            html_path = self._mock_email_path(email_id, ".html")
            with open(html_path, "w") as f:
                f.write(
                    "<!DOCTYPE html><html><body>"
                    "<p>Mock email body omitted from persisted mock output for security.</p>"
                    "</body></html>"
                )

            logger.debug(f"Mock email saved to: {file_path}")

        # Simulate small delay
        await asyncio.sleep(0.1)

        return True

    @staticmethod
    def _safe_mock_email_file_id(timestamp: str, to_email: str) -> str:
        """Return a mock-email file stem that is valid across supported platforms."""
        del to_email
        raw_id = f"{timestamp}_{secrets.token_hex(8)}"
        safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_id)
        safe_id = re.sub(r"_+", "_", safe_id).strip(" ._")
        return safe_id or "mock_email"

    def _mock_email_path(self, email_id: str, suffix: str) -> Path:
        """Resolve a mock-email artifact path under the configured mock directory."""
        file_name = f"{email_id}{suffix}"
        if Path(file_name).name != file_name:
            raise ValueError("invalid mock email file name")
        base = self.mock_file_path.resolve(strict=False)
        path = (base / file_name).resolve(strict=False)
        try:
            path.relative_to(base)
        except ValueError as exc:
            raise ValueError("invalid mock email path") from exc
        return path

    @staticmethod
    def _redact_mock_email_body(body: str) -> str:
        """Redact token-bearing content before mock transport persists it."""
        redacted = EmailService._redact_token_query_values(body)
        redacted = EmailService._redact_manual_token_lines(redacted)
        return EmailService._redact_code_box_divs(redacted)

    @staticmethod
    def _redact_token_query_values(body: str) -> str:
        output: list[str] = []
        index = 0
        while index < len(body):
            token_start = body.find("token=", index)
            if token_start == -1:
                output.append(body[index:])
                break
            if token_start == 0 or body[token_start - 1] not in "?&":
                output.append(body[index : token_start + len("token=")])
                index = token_start + len("token=")
                continue
            value_start = token_start + len("token=")
            value_end = value_start
            while (
                value_end < len(body)
                and body[value_end] not in "&\"'\t\r\n <"
            ):
                value_end += 1
            output.append(body[index:value_start])
            output.append("[REDACTED]")
            index = value_end
        return "".join(output)

    @staticmethod
    def _redact_manual_token_lines(body: str) -> str:
        redacted_lines: list[str] = []
        redact_next_token_line = False
        for line in body.splitlines(keepends=True):
            line_ending = ""
            content = line
            if line.endswith("\r\n"):
                content = line[:-2]
                line_ending = "\r\n"
            elif line.endswith("\n") or line.endswith("\r"):
                content = line[:-1]
                line_ending = line[-1]
            prefix, separator, suffix = content.partition(":")
            normalized_prefix = prefix.strip().lower()
            if redact_next_token_line:
                leading = content[: len(content) - len(content.lstrip())]
                redacted_lines.append(f"{leading}[REDACTED]{line_ending}")
                redact_next_token_line = False
                continue
            if separator and normalized_prefix in {
                "manual token",
                "copy this token",
                "copy this token into the extension",
                "or copy this token into the extension",
            }:
                leading = suffix[: len(suffix) - len(suffix.lstrip())]
                if suffix.strip():
                    redacted_lines.append(f"{prefix}:{leading}[REDACTED]{line_ending}")
                else:
                    redacted_lines.append(line)
                    redact_next_token_line = True
            else:
                redacted_lines.append(line)
        return "".join(redacted_lines)

    @staticmethod
    def _redact_code_box_divs(body: str) -> str:
        lowered = body.lower()
        output: list[str] = []
        index = 0
        while True:
            div_start = lowered.find("<div", index)
            if div_start == -1:
                output.append(body[index:])
                break
            tag_end = body.find(">", div_start)
            if tag_end == -1:
                output.append(body[index:])
                break
            opening_tag = body[div_start : tag_end + 1]
            if 'class="code-box"' not in opening_tag.lower() and "class='code-box'" not in opening_tag.lower():
                output.append(body[index : tag_end + 1])
                index = tag_end + 1
                continue
            closing_start = lowered.find("</div>", tag_end + 1)
            if closing_start == -1:
                output.append(body[index:])
                break
            output.append(body[index : tag_end + 1])
            output.append("[REDACTED]")
            output.append(body[closing_start : closing_start + len("</div>")])
            index = closing_start + len("</div>")
        return "".join(output)

    async def _send_smtp_email(
        self,
        to_email: str,
        subject: str,
        html_body: str,
        text_body: Optional[str],
        from_email: str,
        attachments: Optional[list[dict[str, Any]]]
    ) -> bool:
        """Send email via SMTP (offloaded to a background thread)."""
        try:
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = from_email
            msg['To'] = to_email

            if text_body:
                text_part = MIMEText(text_body, 'plain')
                msg.attach(text_part)

            html_part = MIMEText(html_body, 'html')
            msg.attach(html_part)

            if attachments:
                for attachment in attachments:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(attachment['content'])
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f'attachment; filename= {attachment["filename"]}'
                    )
                    msg.attach(part)

            await asyncio.to_thread(self._deliver_smtp_message, msg)
            logger.info("Email sent successfully to {}", _mask_email(to_email))
            return True

        except EmailDeliveryUnconfirmed:
            raise
        except Exception as e:
            smtp_code = getattr(e, "smtp_code", None)
            logger.error(
                "Failed to send email via SMTP to {}: {}{}",
                _mask_email(to_email),
                type(e).__name__,
                f" (SMTP code {smtp_code})" if smtp_code is not None else "",
            )
            return False

    def _deliver_smtp_message(self, message: MIMEMultipart) -> None:
        """Blocking SMTP delivery executed in a worker thread."""
        phase = "connecting"
        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=SMTP_TIMEOUT_SECONDS) as server:
                if self.smtp_use_tls:
                    server.starttls()
                if self.smtp_username and self.smtp_password:
                    server.login(self.smtp_username, self.smtp_password)

                phase = "submitting"
                try:
                    server.send_message(message)
                except (smtplib.SMTPRecipientsRefused, smtplib.SMTPResponseException, smtplib.SMTPNotSupportedError):
                    phase = "rejected"
                    raise
                phase = "accepted"
        except OSError:
            # SMTP acknowledged DATA before the context manager attempted QUIT.
            if phase == "accepted":
                return
            if phase == "submitting":
                raise EmailDeliveryUnconfirmed("SMTP acceptance could not be confirmed") from None
            raise

    async def send_password_reset_email(
        self,
        to_email: str,
        username: str,
        reset_token: str,
        ip_address: str = "Unknown",
        base_url: Optional[str] = None
    ) -> bool:
        """
        Send password reset email

        Args:
            to_email: Recipient email
            username: User's username
            reset_token: Password reset token
            ip_address: IP address of request
            base_url: Base URL for reset link

        Returns:
            True if sent successfully
        """
        reset_link = self._resolve_public_web_base_url(
            base_url=base_url,
            hosted_default_path="/auth/reset-password",
            legacy_default_path="/auth/reset-password",
            configured_public_path=self._read_setting_text("PUBLIC_PASSWORD_RESET_PATH"),
            token=reset_token,
        )

        template_data = {
            "app_name": self.app_name,
            "heading": "Reset your password",
            "description": "We received a request to change your password.",
            "action": "Choose a new password",
            "action_url": reset_link,
            "expires_in": "1 hour",
            "request_ip": ip_address,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

        # Render templates
        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["password_reset"]["html"])
        text_template = Template(EMAIL_TEMPLATES["password_reset"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["password_reset"]["subject"]).render(**template_data)

        return await self.send_email(
            to_email,
            subject,
            html_body,
            text_body,
            redact_mock_tokens=True,
            _template="password_reset",
        )

    async def send_verification_email(
        self,
        to_email: str,
        username: str,
        verification_token: str,
        base_url: Optional[str] = None
    ) -> bool:
        """Send email verification email"""
        verification_link = self._resolve_public_web_base_url(
            base_url=base_url,
            hosted_default_path="/auth/verify-email",
            legacy_default_path="/auth/verify-email",
            configured_public_path=self._read_setting_text("PUBLIC_EMAIL_VERIFICATION_PATH"),
            token=verification_token,
        )

        template_data = {
            "app_name": self.app_name,
            "username": username,
            "verification_link": verification_link,
            "expiry_hours": 24
        }

        # Render templates
        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["email_verification"]["html"])
        text_template = Template(EMAIL_TEMPLATES["email_verification"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["email_verification"]["subject"]).render(**template_data)

        return await self.send_email(
            to_email,
            subject,
            html_body,
            text_body,
            redact_mock_tokens=True,
            _template="email_verification",
        )

    def _magic_link_url(self, token: str, *, base_url: Optional[str] = None, link_path: Optional[str] = None) -> str:
        """The sign-in/unlock link for ``token``, built like every magic link (hosted path, then legacy)."""
        return self._resolve_public_web_base_url(
            base_url=base_url,
            hosted_default_path="/auth/magic-link",
            legacy_default_path="/magic-link",
            configured_public_path=link_path or self._read_setting_text("PUBLIC_MAGIC_LINK_PATH"),
            token=token,
        )

    async def send_magic_link_email(
        self,
        *,
        to_email: str,
        magic_token: str,
        expires_in_minutes: int,
        username: Optional[str] = None,
        base_url: Optional[str] = None,
        link_path: Optional[str] = None,
    ) -> bool:
        """Send magic link sign-in email."""
        magic_link = self._magic_link_url(magic_token, base_url=base_url, link_path=link_path)

        minutes = "minute" if expires_in_minutes == 1 else "minutes"
        template_data = {
            "app_name": self.app_name,
            "heading": f"Sign in to {self.app_name}",
            "description": "Use this link to sign in to your account without a password.",
            "action": "Sign in",
            "action_url": magic_link,
            "expires_in": f"{expires_in_minutes} {minutes}",
            "extension_token": magic_token,
        }

        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["magic_link"]["html"])
        text_template = Template(EMAIL_TEMPLATES["magic_link"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["magic_link"]["subject"]).render(**template_data)

        return await self.send_email(
            to_email,
            subject,
            html_body,
            text_body,
            redact_mock_tokens=True,
            _template="magic_link",
        )

    async def send_account_locked_email(
        self,
        *,
        to_email: str,
        username: Optional[str],
        magic_token: str,
        expires_in_minutes: int,
        locked_at: Optional[datetime],
        device: str,
        ip_address: Optional[str],
        restores_address: bool = False,
        base_url: Optional[str] = None,
    ) -> bool:
        """Send the account-locked mail with the unlock link; ``locked_at`` None (a re-sent link) omits when/where."""
        unlock_link = self._magic_link_url(magic_token, base_url=base_url)
        template_data = {
            "app_name": self.app_name,
            "user_label": f" {username}" if username else "",
            "unlock_link": unlock_link,
            "magic_token": magic_token,
            "expiry_minutes": expires_in_minutes,
            "locked_at": locked_at.strftime("%Y-%m-%d %H:%M UTC") if locked_at else None,
            "device": device,
            "ip_address": ip_address,
            "restores_address": restores_address,
        }
        template = EMAIL_TEMPLATES["account_locked"]
        return await self.send_email(
            to_email,
            Template(template["subject"]).render(**template_data),
            _HTML_TEMPLATE_ENV.from_string(template["html"]).render(**template_data),
            Template(template["text"]).render(**template_data),
            redact_mock_tokens=True,
            _template="account_locked",
        )

    async def send_admin_reauth_email(
        self,
        *,
        to_email: str,
        reauth_token: str,
        expires_in_minutes: int,
        username: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> bool:
        """Send a dedicated admin reauthentication email."""
        base_url = base_url or os.getenv("BASE_URL", "http://localhost:8000")
        reauth_link = f"{base_url.rstrip('/')}/admin/reauth?token={reauth_token}"

        user_label = f" {username}" if username else ""
        template_data = {
            "app_name": self.app_name,
            "user_label": user_label,
            "reauth_link": reauth_link,
            "reauth_token": reauth_token,
            "expiry_minutes": expires_in_minutes,
        }

        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["admin_reauth"]["html"])
        text_template = Template(EMAIL_TEMPLATES["admin_reauth"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["admin_reauth"]["subject"]).render(**template_data)

        return await self.send_email(
            to_email,
            subject,
            html_body,
            text_body,
            redact_mock_tokens=True,
            _template="admin_reauth",
        )

    async def send_user_invitation_email(
        self,
        *,
        to_email: str,
        invite_token: str,
        role: str = "user",
        expiry_days: int = 7,
        base_url: Optional[str] = None,
    ) -> bool:
        """Send a user invitation email with a registration link."""
        invite_url = self._resolve_public_web_base_url(
            base_url=base_url,
            hosted_default_path="/register",
            legacy_default_path="/register",
            configured_public_path=self._read_setting_text("PUBLIC_REGISTRATION_PATH"),
            token=invite_token,
        )

        template_data = {
            "app_name": self.app_name,
            "invite_url": invite_url,
            "role": role,
            "expiry_days": expiry_days,
        }

        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["user_invitation"]["html"])
        text_template = Template(EMAIL_TEMPLATES["user_invitation"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["user_invitation"]["subject"]).render(**template_data)

        return await self.send_email(
            to_email,
            subject,
            html_body,
            text_body,
            redact_mock_tokens=True,
            _template="user_invitation",
        )

    async def send_mfa_enabled_email(
        self,
        to_email: str,
        username: str,
        ip_address: str = "Unknown"
    ) -> bool:
        """Send the notice that MFA was turned on. It carries no backup codes: a mailbox is not a place to keep
        them, and they are shown once on the page that turned MFA on (TASK-15901)."""

        template_data = {
            "app_name": self.app_name,
            "username": username,
            "ip_address": ip_address,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        }

        # Render templates
        html_template = _HTML_TEMPLATE_ENV.from_string(EMAIL_TEMPLATES["mfa_enabled"]["html"])
        text_template = Template(EMAIL_TEMPLATES["mfa_enabled"]["text"])

        html_body = html_template.render(**template_data)
        text_body = text_template.render(**template_data)
        subject = Template(EMAIL_TEMPLATES["mfa_enabled"]["subject"]).render(**template_data)

        return await self.send_email(to_email, subject, html_body, text_body, _template="mfa_enabled")

    async def send_email_changed_email(
        self,
        *,
        to_email: str,
        username: str,
        new_email: str,
        ip_address: str = "Unknown",
    ) -> bool:
        """Tell the previous address that the account's email changed; the new address is masked."""
        template_data = {
            "app_name": self.app_name,
            "username": username,
            "new_email_masked": _mask_email(new_email),
            "ip_address": ip_address,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
        templates = EMAIL_TEMPLATES["email_changed"]
        html_body = _HTML_TEMPLATE_ENV.from_string(templates["html"]).render(**template_data)
        text_body = Template(templates["text"]).render(**template_data)
        subject = Template(templates["subject"]).render(**template_data)
        return await self.send_email(to_email, subject, html_body, text_body, _template="email_changed")


#######################################################################################################################
#
# Module Functions
#

# Global instance
_email_service: Optional[EmailService] = None


def get_email_service() -> EmailService:
    """Get email service singleton instance"""
    global _email_service
    if not _email_service:
        _email_service = EmailService()
    return _email_service


#
# End of email_service.py
#######################################################################################################################
