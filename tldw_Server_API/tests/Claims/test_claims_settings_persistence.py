"""Exercise claims settings publication through the admin API and a real config file."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from pathlib import Path
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Setup import setup_manager

pytestmark = pytest.mark.integration
PATH = "/api/v1/claims/settings"


@pytest.fixture
def settings_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Path]]:
    config_path = tmp_path / "config.txt"
    config_path.write_text("[Claims]\nCLAIMS_LLM_MODEL = original\nCLAIMS_MAX_PER_CHUNK = 3\n", encoding="utf-8")
    monkeypatch.setattr(setup_manager, "get_config_file_path", lambda: config_path)
    monkeypatch.setitem(settings, "CLAIMS_LLM_MODEL", "original")
    monkeypatch.setitem(settings, "CLAIMS_MAX_PER_CHUNK", 3)

    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    admin = AuthPrincipal(kind="user", user_id=1, roles=["admin"], permissions=[SYSTEM_CONFIGURE], is_admin=True)
    app.dependency_overrides[get_auth_principal] = lambda: admin
    with TestClient(app) as client:
        yield client, config_path


def _persisted_values(config_path: Path) -> dict:
    config = ConfigParser()
    config.read(config_path, encoding="utf-8")
    return {
        "claims_llm_model": config["Claims"]["CLAIMS_LLM_MODEL"],
        "claims_max_per_chunk": config["Claims"].getint("CLAIMS_MAX_PER_CHUNK"),
    }


def test_failed_write_keeps_previous_claims_settings(settings_api, monkeypatch):
    client, config_path = settings_api
    previous = client.get(PATH).json()
    original_file = config_path.read_bytes()

    def fail_write(path, text):
        raise OSError("config write failed")

    monkeypatch.setattr(setup_manager, "_write_text_atomically", fail_write)
    response = client.put(PATH, json={"claims_llm_model": "replacement", "claims_max_per_chunk": 7, "persist": True})

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to update claims settings"
    assert config_path.read_bytes() == original_file
    assert client.get(PATH).json() == previous
    assert settings["CLAIMS_LLM_MODEL"] == "original"
    assert settings["CLAIMS_MAX_PER_CHUNK"] == 3


@pytest.mark.parametrize("persist", [False, True])
def test_claims_settings_write_scope(settings_api, persist):
    client, config_path = settings_api
    original_file = config_path.read_bytes()
    updates = {"claims_llm_model": "replacement", "claims_max_per_chunk": 7}
    response = client.put(PATH, json={**updates, "persist": persist})

    assert response.status_code == 200
    assert {key: response.json()[key] for key in updates} == updates
    assert client.get(PATH).json() == response.json()
    if persist:
        assert _persisted_values(config_path) == updates
    else:
        assert config_path.read_bytes() == original_file


def test_concurrent_persisted_updates_keep_disk_and_responses_in_order(settings_api, monkeypatch):
    client, config_path = settings_api
    first = {"claims_llm_model": "first", "claims_max_per_chunk": 4}
    second = {"claims_llm_model": "second", "claims_max_per_chunk": 5}
    first_written = Event()
    release_first = Event()
    second_started = Event()
    update_config = setup_manager.update_config

    def pause_after_first_write(updates, **kwargs):
        result = update_config(updates, **kwargs)
        if updates["Claims"]["CLAIMS_LLM_MODEL"] == "first":
            first_written.set()
            if not release_first.wait(timeout=10):
                raise TimeoutError("first settings request was never released")
        return result

    def send_second():
        second_started.set()
        return client.put(PATH, json={**second, "persist": True})

    monkeypatch.setattr(setup_manager, "update_config", pause_after_first_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_result = pool.submit(client.put, PATH, json={**first, "persist": True})
        try:
            assert first_written.wait(timeout=10)
            assert settings["CLAIMS_LLM_MODEL"] == "original"
            assert settings["CLAIMS_MAX_PER_CHUNK"] == 3
            second_result = pool.submit(send_second)
            assert second_started.wait(timeout=10)
            with pytest.raises(TimeoutError):
                second_result.result(timeout=0.25)
        finally:
            release_first.set()

    for result, expected in ((first_result, first), (second_result, second)):
        response = result.result()
        assert response.status_code == 200
        assert {key: response.json()[key] for key in expected} == expected
    assert _persisted_values(config_path) == second
    assert client.get(PATH).json() == second_result.result().json()
