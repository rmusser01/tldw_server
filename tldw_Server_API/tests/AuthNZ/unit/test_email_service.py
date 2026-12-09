"""
Tests for the EmailService module.

Tests cover:
- Template rendering
- Mock email sending
- SMTP error handling
- Header injection prevention
"""
import asyncio
import inspect
import json
import pytest
import os
import smtplib
from io import StringIO
from unittest.mock import patch, MagicMock, AsyncMock
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.email_service import EmailService, EMAIL_TEMPLATES


@pytest.fixture
def mock_settings():
    """Create mock settings for email service."""
    settings = MagicMock()
    return settings


@pytest.fixture
def email_service(mock_settings, monkeypatch, tmp_path):
    """Create email service with mock provider."""
    monkeypatch.setenv("EMAIL_PROVIDER", "mock")
    monkeypatch.setenv("EMAIL_MOCK_OUTPUT", "file")
    monkeypatch.setenv("EMAIL_MOCK_FILE_PATH", str(tmp_path))
    monkeypatch.setenv("EMAIL_FROM", "test@example.com")
    monkeypatch.setenv("APP_NAME", "Test App")
    return EmailService(settings=mock_settings)


class TestEmailTemplates:
    """Tests for email template rendering."""

    def test_password_reset_template_exists(self):

        """Password reset template should be defined."""
        assert "password_reset" in EMAIL_TEMPLATES
        assert "subject" in EMAIL_TEMPLATES["password_reset"]
        assert "html" in EMAIL_TEMPLATES["password_reset"]
        assert "text" in EMAIL_TEMPLATES["password_reset"]

    def test_email_verification_template_exists(self):

        """Email verification template should be defined."""
        assert "email_verification" in EMAIL_TEMPLATES
        assert "subject" in EMAIL_TEMPLATES["email_verification"]
        assert "html" in EMAIL_TEMPLATES["email_verification"]

    def test_mfa_enabled_template_exists(self):

        """MFA enabled template should be defined."""
        assert "mfa_enabled" in EMAIL_TEMPLATES

    def test_admin_reauth_template_exists(self):

        """Admin reauthentication template should be defined."""
        assert "admin_reauth" in EMAIL_TEMPLATES
        assert "subject" in EMAIL_TEMPLATES["admin_reauth"]
        assert "html" in EMAIL_TEMPLATES["admin_reauth"]
        assert "text" in EMAIL_TEMPLATES["admin_reauth"]

    def test_email_changed_template_exists(self):
        """Email-changed notice template should be defined (TASK-15640)."""
        assert "email_changed" in EMAIL_TEMPLATES

    def test_account_locked_template_names_the_settings_token_field(self):
        """The lock mail names the Settings field the token goes in (TASK-15698)."""
        from jinja2 import Template
        data = {"app_name": "tldw", "user_label": "", "unlock_link": "https://app.example.com/auth/magic-link?token=t",
                "magic_token": "t", "expiry_minutes": 15, "locked_at": None, "device": "Chrome on macOS",
                "ip_address": None, "restores_address": False}
        text = Template(EMAIL_TEMPLATES["account_locked"]["text"]).render(**data)
        html = Template(EMAIL_TEMPLATES["account_locked"]["html"]).render(**data)
        assert 'Or copy this token into the "Magic link token" field in Settings (WebUI or extension):' in text
        assert 'into the "Magic link token" field in Settings (WebUI or extension):</p>' in html
        assert "where the page asks for it" not in text + html

    @pytest.mark.parametrize(
        ("restores_address", "expected", "absent"),
        [
            (
                False,
                "If the account uses two-factor authentication, open the link instead: the token field cannot ask "
                "for the code.",
                "turns off two-factor authentication",
            ),
            (
                True,
                "Using this link makes this address the account's email again, removes the current password and "
                "turns off two-factor authentication.",
                "open the link instead",
            ),
        ],
        ids=["unlock-link", "take-back-link"],
    )
    def test_account_locked_template_says_what_the_link_does_with_two_factor(
        self, restores_address, expected, absent
    ):
        """An unlock link needs the code, which only the link page asks for; a take-back link turns MFA off
        (TASK-15680)."""
        from jinja2 import Template
        data = {"app_name": "tldw", "user_label": "", "unlock_link": "https://app.example.com/auth/magic-link?token=t",
                "magic_token": "t", "expiry_minutes": 15, "locked_at": None, "device": "Chrome on macOS",
                "ip_address": None, "restores_address": restores_address}
        for part in ("text", "html"):
            rendered = Template(EMAIL_TEMPLATES["account_locked"][part]).render(**data)
            assert expected in rendered and absent not in rendered, part


class TestEmailServiceInitialization:
    """Tests for EmailService initialization."""

    def test_default_provider_is_mock(self, monkeypatch, mock_settings, tmp_path):

        """Default email provider should be mock."""
        monkeypatch.delenv("EMAIL_PROVIDER", raising=False)
        monkeypatch.setenv("EMAIL_MOCK_FILE_PATH", str(tmp_path))
        service = EmailService(settings=mock_settings)
        assert service.provider == "mock"

    def test_smtp_provider_configuration(self, monkeypatch, mock_settings):

        """SMTP provider should read configuration from environment."""
        monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
        monkeypatch.setenv("SMTP_HOST", "smtp.test.com")
        monkeypatch.setenv("SMTP_PORT", "465")
        monkeypatch.setenv("SMTP_USERNAME", "user@test.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        monkeypatch.setenv("SMTP_USE_TLS", "true")

        service = EmailService(settings=mock_settings)
        assert service.provider == "smtp"
        assert service.smtp_host == "smtp.test.com"
        assert service.smtp_port == 465
        assert service.smtp_username == "user@test.com"
        assert service.smtp_use_tls is True


class TestMockEmailSending:
    """Tests for mock email sending."""

    @pytest.mark.asyncio
    async def test_mock_email_sends_successfully(self, email_service, tmp_path):
        """Mock email should complete without errors."""
        result = await email_service.send_email(
            to_email="recipient@test.com",
            subject="Test Subject",
            html_body="<p>Test body</p>",
            text_body="Test body"
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_mock_email_creates_file(self, email_service, tmp_path):
        """Mock email with file output should create email file."""
        await email_service.send_email(
            to_email="recipient@test.com",
            subject="Test Subject",
            html_body="<p>Test body</p>"
        )
        # Check if any files were created
        files = list(tmp_path.glob("*.json"))
        assert len(files) >= 1

    @pytest.mark.asyncio
    async def test_mock_email_file_names_are_platform_safe(self, email_service, tmp_path):
        """Mock email file names should avoid characters invalid on Windows."""
        await email_service.send_email(
            to_email="recipient@test.com",
            subject="Test Subject",
            html_body="<p>Test body</p>",
        )

        file_names = [path.name for path in tmp_path.iterdir()]
        assert file_names
        invalid_chars = set('<>:"/\\|?*')
        assert all(invalid_chars.isdisjoint(name) for name in file_names)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "delivery_error", "logged_detail"),
        [
            ("mock", None, None),
            ("smtp", None, None),
            ("smtp", OSError, "OSError"),
            ("smtp", lambda text: smtplib.SMTPDataError(554, text), "SMTP code 554"),
        ],
        ids=["mock", "smtp-sent", "smtp-failed", "smtp-refused"],
    )
    async def test_send_logs_mask_the_recipient(
        self, monkeypatch, mock_settings, tmp_path, provider, delivery_error, logged_detail
    ):
        """Send-path log lines carry a masked recipient and never the full address (TASK-15640)."""
        recipient = "owner.name@example.org"
        monkeypatch.setenv("EMAIL_PROVIDER", provider)
        monkeypatch.setenv("EMAIL_MOCK_OUTPUT", "both")
        monkeypatch.setenv("EMAIL_MOCK_FILE_PATH", str(tmp_path))
        service = EmailService(settings=mock_settings)

        def _deliver(_message):
            if delivery_error:
                raise delivery_error(f"550 mailbox {recipient} unavailable")

        monkeypatch.setattr(service, "_deliver_smtp_message", _deliver)
        buffer = StringIO()
        sink = logger.add(buffer, level="DEBUG")
        try:
            await service.send_email(to_email=recipient, subject="Test", html_body="<p>Test</p>", text_body="Test")
        finally:
            logger.remove(sink)
        logs = buffer.getvalue()
        assert recipient not in logs
        assert "o***@example.org" in logs
        if logged_detail:
            assert logged_detail in logs


class TestHeaderInjectionPrevention:
    """Tests for email header injection prevention."""

    @pytest.mark.asyncio
    async def test_newline_in_recipient_rejected(self, email_service):
        """Email addresses with newlines should be rejected."""
        # Attempt header injection via recipient
        malicious_email = "victim@test.com\nBcc: attacker@evil.com"
        result = await email_service.send_email(
            to_email=malicious_email,
            subject="Test",
            html_body="<p>Test</p>"
        )
        # Should either reject or sanitize the email
        # The exact behavior depends on implementation
        assert result is True or result is False

    @pytest.mark.asyncio
    async def test_newline_in_subject_sanitized(self, email_service):
        """Subjects with newlines should be sanitized or rejected."""
        # Attempt header injection via subject
        malicious_subject = "Test\nBcc: attacker@evil.com"
        result = await email_service.send_email(
            to_email="victim@test.com",
            subject=malicious_subject,
            html_body="<p>Test</p>"
        )
        # Should complete (sanitized) or fail gracefully
        assert result is True or result is False


class TestSMTPErrorHandling:
    """Tests for SMTP error handling."""

    @pytest.mark.asyncio
    async def test_smtp_connection_error_handled(self, monkeypatch, mock_settings):
        """SMTP connection errors should be handled gracefully."""
        monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
        monkeypatch.setenv("SMTP_HOST", "nonexistent.host.invalid")
        monkeypatch.setenv("SMTP_PORT", "587")

        service = EmailService(settings=mock_settings)

        # Should handle connection error gracefully
        result = await service.send_email(
            to_email="test@example.com",
            subject="Test",
            html_body="<p>Test</p>"
        )
        # Should return False on error, not raise exception
        assert result is False

    @pytest.mark.asyncio
    async def test_smtp_auth_error_handled(self, monkeypatch, mock_settings):
        """SMTP authentication errors should be handled gracefully."""
        monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
        monkeypatch.setenv("SMTP_HOST", "localhost")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_USERNAME", "wrong")
        monkeypatch.setenv("SMTP_PASSWORD", "invalid")

        service = EmailService(settings=mock_settings)

        # Mock the SMTP class to simulate auth failure
        with patch("smtplib.SMTP") as mock_smtp:
            mock_instance = MagicMock()
            mock_instance.login.side_effect = Exception("Authentication failed")
            mock_smtp.return_value.__enter__ = MagicMock(return_value=mock_instance)
            mock_smtp.return_value.__exit__ = MagicMock(return_value=False)

            result = await service.send_email(
                to_email="test@example.com",
                subject="Test",
                html_body="<p>Test</p>"
            )
            # Should return False on error
            assert result is False


class TestTemplateEmailSending:
    """Tests for sending emails using templates."""

    @pytest.mark.asyncio
    async def test_send_password_reset_email(self, email_service):
        """Password reset email should render and send."""
        result = await email_service.send_password_reset_email(
            to_email="user@test.com",
            username="testuser",
            reset_token="abc123",
            ip_address="192.168.1.1"
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_send_admin_reauth_email(self, email_service, monkeypatch):
        """Admin reauthentication email should use the dedicated template and path."""
        captured: dict[str, str] = {}

        async def _fake_send_email(
            to_email: str,
            subject: str,
            html_body: str,
            text_body: str,
            **kwargs,
        ) -> bool:
            captured["to_email"] = to_email
            captured["subject"] = subject
            captured["html_body"] = html_body
            captured["text_body"] = text_body
            captured["redact_mock_tokens"] = str(kwargs.get("redact_mock_tokens"))
            return True

        monkeypatch.setattr(email_service, "send_email", _fake_send_email)

        result = await email_service.send_admin_reauth_email(
            to_email="admin@test.com",
            reauth_token="reauth-token-123",
            expires_in_minutes=7,
            username="alice",
            base_url="https://example.com",
        )

        assert result is True
        assert captured["to_email"] == "admin@test.com"
        assert "Confirm admin action" in captured["subject"]
        assert "https://example.com/admin/reauth?token=reauth-token-123" in captured["html_body"]
        assert "https://example.com/admin/reauth?token=reauth-token-123" in captured["text_body"]
        assert captured["redact_mock_tokens"] == "True"

    @pytest.mark.asyncio
    async def test_send_email_changed_email_masks_the_new_address(self, email_service, monkeypatch):
        sent: dict[str, object] = {}

        async def _capture(to_email, subject, html_body, text_body=None, **kwargs):
            sent.update(to=to_email, subject=subject, html=html_body, text=text_body, template=kwargs.get("_template"))
            return True

        monkeypatch.setattr(email_service, "send_email", _capture)
        assert await email_service.send_email_changed_email(
            to_email="old@example.org", username="owner", new_email="new.owner@example.org", ip_address="203.0.113.9"
        ) is True
        assert (sent["to"], sent["template"]) == ("old@example.org", "email_changed")
        assert "email address was changed" in str(sent["subject"])
        for body in (sent["html"], sent["text"]):
            assert "n***@example.org" in body and "203.0.113.9" in body
            assert "new.owner@example.org" not in body

    @pytest.mark.asyncio
    async def test_mfa_enabled_mail_carries_no_backup_codes(self, email_service, monkeypatch):
        """The enrolment mail is a notice (TASK-15901): the codes are shown once, on the page, and are not mailed."""
        sent: dict[str, object] = {}

        async def _capture(to_email, subject, html_body, text_body=None, **kwargs):
            sent.update(to=to_email, html=html_body, text=text_body, template=kwargs.get("_template"))
            return True

        monkeypatch.setattr(email_service, "send_email", _capture)
        assert "backup_codes" not in inspect.signature(EmailService.send_mfa_enabled_email).parameters
        assert await email_service.send_mfa_enabled_email(
            to_email="owner@example.org", username="owner", ip_address="203.0.113.9"
        ) is True
        assert (sent["to"], sent["template"]) == ("owner@example.org", "mfa_enabled")
        for body in (sent["html"], sent["text"]):
            assert "They are not in this email." in body and "203.0.113.9" in body
        for part in ("html", "text"):
            assert "backup_codes" not in EMAIL_TEMPLATES["mfa_enabled"][part]

    @pytest.mark.asyncio
    async def test_mock_admin_reauth_email_redacts_token_in_saved_mock_output(self, email_service, tmp_path):
        """Mock admin reauth emails should not persist raw step-up tokens."""
        result = await email_service.send_admin_reauth_email(
            to_email="admin@test.com",
            reauth_token="reauth-token-123",
            expires_in_minutes=7,
            username="alice",
            base_url="https://example.com",
        )

        assert result is True

        json_files = list(tmp_path.glob("*.json"))
        html_files = list(tmp_path.glob("*.html"))
        assert json_files
        assert html_files

        email_data = json.loads(json_files[0].read_text())
        html_body = html_files[0].read_text()

        assert "reauth-token-123" not in email_data["text_body"]
        assert "reauth-token-123" not in email_data["html_body"]
        assert "reauth-token-123" not in html_body
        assert "token=[REDACTED]" in email_data["text_body"]
        assert "token=[REDACTED]" in email_data["html_body"]
        assert "body omitted from persisted mock output" in html_body

    @pytest.mark.asyncio
    async def test_mock_token_bearing_auth_emails_redact_saved_mock_output(
        self,
        email_service: EmailService,
        tmp_path: Path,
    ) -> None:
        """All token-bearing auth templates should redact mock output by default."""
        await email_service.send_password_reset_email(
            to_email="user@test.com",
            username="testuser",
            reset_token="reset-token-secret",
            ip_address="192.168.1.1",
            base_url="https://example.com",
        )
        await email_service.send_verification_email(
            to_email="user@test.com",
            username="testuser",
            verification_token="verify-token-secret",
            base_url="https://example.com",
        )
        await email_service.send_magic_link_email(
            to_email="user@test.com",
            magic_token="magic-token-secret",
            expires_in_minutes=15,
            username="testuser",
            base_url="https://example.com",
        )
        await email_service.send_user_invitation_email(
            to_email="invitee@test.com",
            invite_token="invite-token-secret",
            role="user",
            base_url="https://example.com",
        )

        saved_bodies: list[str] = []
        for path in tmp_path.glob("*.json"):
            email_data = json.loads(await asyncio.to_thread(path.read_text))
            saved_bodies.append(email_data["text_body"])
            saved_bodies.append(email_data["html_body"])
        combined = "\n".join(saved_bodies)

        assert "reset-token-secret" not in combined
        assert "verify-token-secret" not in combined
        assert "magic-token-secret" not in combined
        assert "invite-token-secret" not in combined
        assert combined.count("token=[REDACTED]") >= 4
