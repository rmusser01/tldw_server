"""
VectorStores integration test configuration.

Ensures each test uses an isolated ChromaDB base directory and test mode,
so PersistentClient initialization is stable and does not reuse prior state.
"""

import pytest


@pytest.fixture(autouse=True)
def vectorstores_isolated_env(monkeypatch, tmp_path_factory):
    """Use test mode, the stubbed Chroma client and a fresh user DB directory for one test.

    Function-scoped on purpose: a wider scope hands these to unrelated suites, and
    the root conftest drops the settings override after every test anyway.
    """
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import reset_media_db_cache
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.Embeddings.vector_store_batches_db import init_db

    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "true")
    monkeypatch.setitem(settings, "USER_DB_BASE_DIR", tmp_path_factory.mktemp("vs_chroma_base"))
    reset_media_db_cache()
    init_db(str(settings.get("SINGLE_USER_FIXED_ID", "1")))
    yield
    # Cached media DB factories still point at this test's directory.
    reset_media_db_cache()


# Local admin_user fixture (avoid importing other conftests that override pgvector_dsn)
@pytest.fixture
def admin_user():
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user, User
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
    from fastapi import Request

    async def _admin():
        return User(id=42, username="admin", email="a@x", is_active=True, is_admin=True)

    app.dependency_overrides[get_request_user] = _admin

    async def _principal_override(request: Request):
        principal = AuthPrincipal(
            kind="user",
            user_id=42,
            api_key_id=None,
            subject=None,
            token_type="access",
            jti=None,
            roles=["admin"],
            permissions=["*"],
            is_admin=True,
            org_ids=[],
            team_ids=[],
        )
        ip = request.client.host if getattr(request, "client", None) else None
        ua = request.headers.get("User-Agent") if getattr(request, "headers", None) else None
        request_id = request.headers.get("X-Request-ID") if getattr(request, "headers", None) else None
        request.state.auth = AuthContext(
            principal=principal,
            ip=ip,
            user_agent=ua,
            request_id=request_id,
        )
        return principal

    app.dependency_overrides[auth_deps.get_auth_principal] = _principal_override
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_request_user, None)
        app.dependency_overrides.pop(auth_deps.get_auth_principal, None)
