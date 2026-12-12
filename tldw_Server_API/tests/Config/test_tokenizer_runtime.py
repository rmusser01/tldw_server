"""Mounted runtime tokenizer settings share the active token estimator."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import config_info
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Utils.tokenizer import count_tokens

pytestmark = pytest.mark.integration
_URL = "/api/v1/config/tokenizer"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Restore both settings, including absence, after each mounted request sequence."""
    monkeypatch.setitem(config.settings, "TOKEN_ESTIMATOR_MODE", "whitespace")
    monkeypatch.setitem(config.settings, "TOKEN_CHAR_APPROX_DIVISOR", 4)
    app = FastAPI()
    app.include_router(config_info.router, prefix="/api/v1")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], is_admin=True
    )
    with TestClient(app) as mounted:
        yield mounted


def test_get_uses_runtime_settings(client: TestClient) -> None:
    response = client.get(_URL)
    assert response.status_code == 200
    assert response.json() == {"mode": "whitespace", "divisor": 4, "available_modes": ["whitespace", "char_approx"]}


def test_admin_update_changes_live_token_count(client: TestClient) -> None:
    assert count_tokens("abcde") == 1
    updated = client.put(_URL, json={"mode": "char_approx", "divisor": 2})
    assert updated.status_code == 200
    assert updated.json()["mode"] == "char_approx"
    assert updated.json()["divisor"] == 2
    assert client.get(_URL).json() == updated.json()
    assert count_tokens("abcde") == 3


@pytest.mark.parametrize(("mode", "divisor"), [("bytes", 2), ("char_approx", 0), ("whitespace", -1)])
def test_invalid_settings_are_rejected(client: TestClient, mode: str, divisor: int) -> None:
    assert client.put(_URL, json={"mode": mode, "divisor": divisor}).status_code == 422
    assert count_tokens("abcde") == 1
    assert config.settings["TOKEN_CHAR_APPROX_DIVISOR"] == 4


def test_non_admin_cannot_update_tokenizer(client: TestClient) -> None:
    client.app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=2, roles=["user"])
    assert client.put(_URL, json={"mode": "char_approx", "divisor": 2}).status_code == 403
    assert count_tokens("abcde") == 1


def test_estimator_follows_replaced_settings(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reload publishes a new settings object while the estimator stays imported."""
    monkeypatch.setattr(config, "settings", {})
    updated = client.put(_URL, json={"mode": "char_approx", "divisor": 2})
    assert updated.status_code == 200
    assert count_tokens("abcde") == 3
