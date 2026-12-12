"""Mounted documentation status follows runtime settings and never publishes credentials."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import config_info
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.AuthNZ import settings as auth_settings
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers
from tldw_Server_API.app.core.Provider_Credentials.byok_config import PROVIDER_RUNTIME_ENV_CONFIG_KEYS

pytestmark = pytest.mark.integration

_ENDPOINT = "/api/v1/config/docs-info"
_AUTH_VALUE = "synthetic-owner-for-documentation-tests"
_PROVIDER_VALUE = "synthetic-credential-for-provider-tests"


@pytest.fixture
def docs_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Give each mounted router an independent config and AuthNZ generation."""
    path = tmp_path / "config.txt"
    for key in ("AUTH_MODE", "SINGLE_USER_API_KEY", "API_KEY", "TLDW_CONFIG_FILE", "TLDW_CONFIG_DIR"):
        monkeypatch.delenv(key, raising=False)
    for fields in PROVIDER_RUNTIME_ENV_CONFIG_KEYS.values():
        for key in fields.get("api_key", ()):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(config, "_load_env_files_early", lambda: None)
    # The capabilities suite reloads config. AuthNZ keeps the earlier cached loader.
    config.clear_config_cache()
    auth_settings.load_comprehensive_config.cache_clear()
    auth_settings.reset_settings()
    yield path
    config.clear_config_cache()
    auth_settings.load_comprehensive_config.cache_clear()
    auth_settings.reset_settings()


@pytest.fixture
def client(docs_config: Path) -> Iterator[TestClient]:
    """Serve the real router with its ordinary headerless principal checks."""
    app = FastAPI()
    app.include_router(config_info.router, prefix="/api/v1")
    with TestClient(app) as mounted:
        yield mounted


@pytest.mark.parametrize(
    ("ini_mode", "env_mode", "expected_mode"),
    [
        ("multi_user", None, "multi_user"),
        ("single_user", "multi_user", "multi_user"),
        ("multi_user", "single_user", "single_user"),
        ("single_user", None, "single_user"),
    ],
)
def test_docs_follow_authnz_and_server_configuration(
    client: TestClient,
    docs_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    ini_mode: str,
    env_mode: str | None,
    expected_mode: str,
) -> None:
    docs_config.write_text(
        f"[AuthNZ]\nauth_mode = {ini_mode}\nsingle_user_api_key = {_AUTH_VALUE}\n"
        f"[Server]\nhost = 0.0.0.0\nport = 8077\n[API]\nanthropic_api_key = {_PROVIDER_VALUE}\n"
        "openai_api_key = YOUR_API_KEY_HERE\n",
        encoding="utf-8",
    )
    if env_mode:
        monkeypatch.setenv("AUTH_MODE", env_mode)
    effective_mode = auth_settings.get_settings().AUTH_MODE
    assert effective_mode == expected_mode
    response = client.get(_ENDPOINT)
    assert response.status_code == 200
    data = response.json()
    assert data["auth_mode"] == expected_mode
    assert data["api_key_configured"] is (expected_mode == "single_user")
    assert data["api_key"] == "YOUR_API_KEY"
    assert data["configured_providers"] == ["Anthropic"]
    assert data["base_url"] == "http://localhost:8077"
    assert response.headers["cache-control"] == "no-store"
    assert set(data["examples"]) == {"python", "curl", "javascript"}
    for sample in data["examples"].values():
        assert "YOUR_API_KEY" in sample and data["base_url"] in sample
    assert _AUTH_VALUE not in response.text
    assert _PROVIDER_VALUE not in response.text


@pytest.mark.parametrize("mode", ["single_user", "multi_user"])
@pytest.mark.parametrize(
    ("alias", "value", "providers"),
    [
        ("GEMINI_API_KEY", _PROVIDER_VALUE, ["Google"]),
        ("HF_TOKEN", _PROVIDER_VALUE, ["HuggingFace"]),
        ("OPENAI_API_KEY", "CHANGE_ME_TO_SECURE_API_KEY", []),
    ],
)
def test_environment_only_docs_read_aliases_without_requiring_an_ini(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    alias: str,
    value: str,
    providers: list[str],
) -> None:
    monkeypatch.setenv("AUTH_MODE", mode)
    monkeypatch.setenv("SINGLE_USER_API_KEY", _AUTH_VALUE)
    monkeypatch.setenv(alias, value)
    response = client.get(_ENDPOINT)
    assert response.status_code == 200
    data = response.json()
    assert data["configured"] is False
    assert data["auth_mode"] == mode
    assert data["configured_providers"] == providers
    assert data["api_key_configured"] is (mode == "single_user")
    assert data["api_key"] == "YOUR_API_KEY"
    assert data["base_url"] == "http://127.0.0.1:8000"
    assert data["capabilities"] == data["supported_features"]
    assert data["capabilities"]["hasReadingSnapshotPagesV1"] is True
    assert _AUTH_VALUE not in response.text
    assert _PROVIDER_VALUE not in response.text


def test_docs_read_one_filtered_server_snapshot_and_keep_the_effective_mode(
    client: TestClient,
    docs_config: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs_config.write_text("[AuthNZ]\nauth_mode = multi_user\n", encoding="utf-8")
    assert auth_settings.get_settings().AUTH_MODE == "multi_user"
    docs_config.write_text("[AuthNZ]\nauth_mode = single_user\n", encoding="utf-8")
    calls = 0

    def snapshot() -> dict:
        nonlocal calls
        calls += 1
        return {"api_keys": {"groq": _PROVIDER_VALUE}, "openai_api": {"api_key": "<YOUR_KEY>"}}

    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", snapshot)
    response = client.get(_ENDPOINT)
    assert response.status_code == 200
    assert response.json()["auth_mode"] == "multi_user"
    assert response.json()["configured_providers"] == ["Groq"]
    assert _PROVIDER_VALUE not in response.text
    assert calls == 1


def test_unavailable_runtime_settings_return_a_sanitized_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable():
        raise ValueError(_AUTH_VALUE)

    monkeypatch.setattr(auth_settings, "get_settings", unavailable)
    response = client.get(_ENDPOINT)
    assert response.status_code == 503
    assert response.json()["detail"] == "Documentation configuration unavailable"
    assert _AUTH_VALUE not in response.text


@pytest.mark.parametrize("legacy_key", [True, False])
def test_docs_keep_supported_legacy_keys_and_filter_placeholders(
    client: TestClient, docs_config: Path, monkeypatch: pytest.MonkeyPatch, legacy_key: bool
) -> None:
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", "test-api-key-12345")
    if legacy_key:
        monkeypatch.setenv("API_KEY", _AUTH_VALUE)
    docs_config.write_text(
        f"[API]\nnovita_api_key = {_PROVIDER_VALUE}\npoe_api_key = CHANGE_ME\ntogether_api_key = <demo>\n",
        encoding="utf-8",
    )
    response = client.get(_ENDPOINT)
    assert response.status_code == 200
    assert response.json()["configured_providers"] == ["Novita"]
    assert response.json()["api_key_configured"] is legacy_key
    assert _PROVIDER_VALUE not in response.text
    assert _AUTH_VALUE not in response.text


def test_invalid_server_value_does_not_echo_configuration(client: TestClient, docs_config: Path) -> None:
    docs_config.write_text(f"[Server]\nport = {_PROVIDER_VALUE}\n", encoding="utf-8")
    response = client.get(_ENDPOINT)
    assert response.status_code == 503
    assert response.json()["detail"] == "Documentation configuration unavailable"
    assert _PROVIDER_VALUE not in response.text
