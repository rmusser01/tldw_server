import json

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.main import app

pytestmark = pytest.mark.integration

@pytest.mark.integration
@pytest.mark.asyncio
async def test_forgot_password_sends_reset_token_by_email(tmp_path, monkeypatch):
    """forgot-password mints a reset token and mails it; it does not call /reset-password.

    Uses dependency overrides for the DB transaction and the JWT service to avoid needing full migrations.
    A stub email service writes the sent mail to a JSON file.
    """

    # Prepare output folder and patch email service to record sends
    out_dir = tmp_path / "mock_emails"
    out_dir.mkdir(parents=True, exist_ok=True)
    class _StubEmailSvc:
        async def send_password_reset_email(self, to_email: str, username: str, reset_token: str, ip_address: str = "Unknown", base_url: str | None = None) -> bool:
            payload = {"to": to_email, "username": username, "reset_token": reset_token}
            (out_dir / "last_password_reset.json").write_text(json.dumps(payload), encoding="utf-8")
            return True
    import tldw_Server_API.app.core.AuthNZ.email_service as email_service_mod
    def _get_email_service():
        return _StubEmailSvc()
    # monkeypatch throughout: stubs left in place broke later tests' MFA, reset and mail (TASK-15679).
    monkeypatch.setattr(email_service_mod, "get_email_service", _get_email_service)

    # forgot-password reaches the stubbed mail through email_service.get_email_service; it does not read
    # is_postgres_backend, and alice@example.com passes the real email validator.

    # Stub DB adapter used by endpoints
    class _StubDB:
        async def fetchrow(self, *args, **kwargs):
            # Simulate an active user lookup by email
            if "FROM users" in (args[0] if args else ""):
                return {"id": 123, "username": "alice", "email": "alice@example.com", "is_active": True}
            return None

        async def fetchval(self, *args, **kwargs):
            # No prior use of the token
            return None

        async def execute(self, *args, **kwargs):
            # Accept inserts/updates; return a dummy cursor-like object when needed
            class _C:
                async def fetchone(self):
                    return None
            return _C()

        async def commit(self):
            return True

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_db_transaction

    async def _override_db_tx():
        return _StubDB()

    app.dependency_overrides[get_db_transaction] = _override_db_tx

    # The route mints and hashes the reset token through the JWT service dep.
    class _StubJWT:
        def create_password_reset_token(self, user_id, email, expires_in_hours=1) -> str:
            return f"stub-reset-token-for-{user_id}-{email}"
        def hash_password_reset_token(self, token: str) -> str:
            return "htok"
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_jwt_service_dep
    app.dependency_overrides[get_jwt_service_dep] = lambda: _StubJWT()

    with TestClient(app) as client:
        # 1) Forgot-password: triggers mock email write
        r = client.post(
            "/api/v1/auth/forgot-password",
            json={"email": "alice@example.com"},
        )
        assert r.status_code == 200
        assert "reset link" in r.json().get("message", "").lower()

        # Read stubbed email payload to obtain reset token
        f = out_dir / "last_password_reset.json"
        assert f.exists(), "forgot-password did not send the mail through the stub"
        # The route mails the token it minted, to the user it looked up.
        assert json.loads(f.read_text()) == {
            "to": "alice@example.com",
            "username": "alice",
            "reset_token": "stub-reset-token-for-123-alice@example.com",
        }

    # Cleanup overrides
    app.dependency_overrides.clear()
