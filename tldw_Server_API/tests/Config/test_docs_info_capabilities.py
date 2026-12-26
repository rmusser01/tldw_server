import asyncio
import configparser
import importlib
from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.endpoints import config_info
from tldw_Server_API.app.core import config as config_mod
from tldw_Server_API.app.core.AuthNZ import settings as auth_settings

pytestmark = pytest.mark.unit


def _write_minimal_config(path: Path, *, stable_only: bool = True) -> None:
    path.write_text(
        "\n".join(
            [
                "[AuthNZ]",
                "auth_mode = single_user",
                "single_user_api_key = test-key",
                "",
                "[Server]",
                "host = 127.0.0.1",
                "port = 8000",
                "",
                "[API-Routes]",
                f"stable_only = {'true' if stable_only else 'false'}",
            ]
        ),
        encoding="utf-8",
    )


def test_docs_info_persona_capability_enabled_by_default_even_when_stable_only_true(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "true")
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.setitem(config_mod.settings, "PERSONA_ENABLED", True)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["persona"] is True
    assert safe_config["supported_features"]["persona"] is True
    assert safe_config["capabilities"] == safe_config["supported_features"]


def test_docs_info_persona_capability_can_be_disabled_via_route_toggle(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "true")
    monkeypatch.setenv("ROUTES_DISABLE", "persona")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.setitem(config_mod.settings, "PERSONA_ENABLED", True)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["persona"] is False
    assert safe_config["supported_features"]["persona"] is False


def test_docs_info_persona_feature_flag_disables_capability_even_when_route_enabled(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "true")
    monkeypatch.setenv("ROUTES_ENABLE", "persona")
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.setitem(config_mod.settings, "PERSONA_ENABLED", False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["persona"] is False
    assert safe_config["supported_features"]["persona"] is False


def test_docs_info_persona_capability_enabled_by_default_when_stable_only_false(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path, stable_only=False)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "false")
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.setitem(config_mod.settings, "PERSONA_ENABLED", True)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["persona"] is True
    assert safe_config["supported_features"]["persona"] is True


def test_docs_info_never_exposes_real_api_key(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("SINGLE_USER_API_KEY", "docs-test-key-for-placeholder-checks")
    auth_settings.reset_settings()
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["api_key_for_docs"] == ""
    assert safe_config["api_key_configured"] is True


def test_docs_info_exposes_slides_and_presentation_studio_capabilities(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasSlides"] is True
    assert safe_config["supported_features"]["hasSlides"] is True
    assert safe_config["capabilities"]["hasPresentationStudio"] is True
    assert safe_config["supported_features"]["hasPresentationStudio"] is True
    assert safe_config["capabilities"]["hasPresentationRender"] is True
    assert safe_config["supported_features"]["hasPresentationRender"] is True


def test_docs_info_attests_reading_snapshot_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Docs-info attests that Reading totals and rows share one snapshot."""
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasReadingSnapshotPagesV1"] is True
    assert safe_config["supported_features"]["hasReadingSnapshotPagesV1"] is True

    response = asyncio.run(config_info.get_documentation_config())
    assert response["capabilities"]["hasReadingSnapshotPagesV1"] is True


def test_docs_info_disables_reading_snapshot_when_route_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Docs-info must not advertise a route that policy removed."""
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_DISABLE", "reading")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasReadingSnapshotPagesV1"] is False
    assert safe_config["supported_features"]["hasReadingSnapshotPagesV1"] is False


def test_docs_info_attests_reading_snapshot_without_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The shipped fallback remains available without readable config."""
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(tmp_path / "missing-config.txt"))

    safe_config = config_info.load_safe_config()
    response = asyncio.run(config_info.get_documentation_config())

    assert safe_config["capabilities"]["hasReadingSnapshotPagesV1"] is True
    assert safe_config["supported_features"]["hasReadingSnapshotPagesV1"] is True
    assert response["capabilities"]["hasReadingSnapshotPagesV1"] is True
    assert response["supported_features"]["hasReadingSnapshotPagesV1"] is True


def test_docs_info_retains_reading_snapshot_when_dynamic_capabilities_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Late dynamic failure publishes no partially derived capability map."""
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))

    def fail_late_route_lookup(route_key: str, **_kwargs: object) -> bool:
        """Fail after earlier dynamic capability values were calculated."""
        if route_key == "slides":
            raise RuntimeError("dynamic-capability-failure")
        return True

    monkeypatch.setattr(config_mod, "route_enabled", fail_late_route_lookup)

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"] == {"hasReadingSnapshotPagesV1": True}
    assert safe_config["supported_features"] == {"hasReadingSnapshotPagesV1": True}


def test_docs_info_exposes_audio_capabilities_from_audio_and_websocket_routes(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasAudio"] is True
    assert safe_config["capabilities"]["hasStt"] is True
    assert safe_config["capabilities"]["hasTts"] is True
    assert safe_config["capabilities"]["hasVoiceChat"] is True
    assert safe_config["capabilities"]["hasVoiceConversationTransport"] is True
    assert safe_config["supported_features"] == safe_config["capabilities"]


def test_docs_info_exposes_bulk_conference_ingest_capabilities(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.delenv("MEDIA_INGEST_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("MEDIA_INGEST_HEAVY_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("TLDW_WORKERS_SIDECAR_MODE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()
    caps = safe_config["capabilities"]

    assert caps["hasMediaPlaylistPreflight"] is True
    assert caps["hasMediaIngestJobs"] is True
    assert caps["hasMediaIngestJobEvents"] is True
    assert caps["hasMediaIngestWorker"] is True
    assert caps["hasDurableMediaCollections"] is True
    assert caps["hasKnowledgeQaMediaScope"] is True
    assert safe_config["supported_features"] == caps


def test_docs_info_media_ingest_worker_capability_respects_explicit_false(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MEDIA_INGEST_JOBS_WORKER_ENABLED", "false")
    monkeypatch.delenv("TLDW_WORKERS_SIDECAR_MODE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasMediaIngestWorker"] is False


def test_docs_info_media_ingest_worker_capability_follows_disabled_media_route(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_DISABLE", "media")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.delenv("MEDIA_INGEST_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("TLDW_WORKERS_SIDECAR_MODE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasMediaIngestWorker"] is False


def test_docs_info_media_ingest_worker_capability_stays_false_when_route_disabled_and_flag_true(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_DISABLE", "media")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_WORKER_ENABLED", "true")
    monkeypatch.delenv("TLDW_WORKERS_SIDECAR_MODE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()
    caps = safe_config["capabilities"]

    assert caps["hasMediaIngestJobs"] is False
    assert caps["hasMediaIngestJobEvents"] is False
    assert caps["hasMediaIngestWorker"] is False


def test_docs_info_media_ingest_worker_capability_is_false_in_sidecar_mode(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MEDIA_INGEST_JOBS_WORKER_ENABLED", "true")
    monkeypatch.setenv("TLDW_WORKERS_SIDECAR_MODE", "true")
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasMediaIngestWorker"] is False


def test_docs_info_disables_voice_transport_when_audio_websocket_route_disabled(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_DISABLE", "audio-websocket")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    config_mod._route_toggle_policy.cache_clear()

    safe_config = config_info.load_safe_config()

    assert safe_config["capabilities"]["hasAudio"] is True
    assert safe_config["capabilities"]["hasStt"] is True
    assert safe_config["capabilities"]["hasTts"] is True
    assert safe_config["capabilities"]["hasVoiceChat"] is True
    assert safe_config["capabilities"]["hasVoiceConversationTransport"] is False


def test_docs_info_endpoint_returns_placeholder_api_key(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("SINGLE_USER_API_KEY", "docs-test-key-for-placeholder-checks")
    auth_settings.reset_settings()
    config_mod._route_toggle_policy.cache_clear()

    payload = asyncio.run(config_info.get_documentation_config())

    assert payload["api_key"] == "YOUR_API_KEY"
    assert payload["api_key_configured"] is True
    assert "test-key" not in payload["examples"]["python"]
    assert "test-key" not in payload["examples"]["curl"]
    assert "test-key" not in payload["examples"]["javascript"]


def test_quickstart_redirect_reads_configured_ui_url(monkeypatch) -> None:
    parser = configparser.ConfigParser()
    parser.read_string("[UI]\nquickstart_url = /docs-static/Getting_Started/README.md\n")

    monkeypatch.delenv("QUICKSTART_URL", raising=False)
    monkeypatch.setattr(config_info.config_mod, "load_comprehensive_config", lambda: parser)

    response = asyncio.run(config_info.get_quickstart_redirect())

    assert response.status_code == 307
    assert response.headers["location"] == "/docs-static/Getting_Started/README.md"


def test_docs_info_persona_capability_stable_across_config_module_reload(
    monkeypatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.txt"
    _write_minimal_config(config_path)

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("ROUTES_STABLE_ONLY", "true")
    monkeypatch.setenv("ROUTES_DISABLE", "persona")
    monkeypatch.delenv("ROUTES_ENABLE", raising=False)
    monkeypatch.setitem(config_mod.settings, "PERSONA_ENABLED", True)
    config_mod._route_toggle_policy.cache_clear()

    disabled_caps = config_info.load_safe_config()["capabilities"]
    assert disabled_caps["persona"] is False

    monkeypatch.delenv("ROUTES_DISABLE", raising=False)
    reloaded_config_mod = importlib.reload(config_mod)
    monkeypatch.setitem(reloaded_config_mod.settings, "PERSONA_ENABLED", True)
    reloaded_config_mod._route_toggle_policy.cache_clear()

    enabled_caps = config_info.load_safe_config()["capabilities"]
    assert enabled_caps["persona"] is True


def _resume_docs_request():
    from fastapi import FastAPI, Request

    from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, character_messages
    from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

    app = FastAPI()
    app.include_router(character_messages.router, prefix="/api/v1")
    app.include_router(character_chat_sessions.router, prefix="/api/v1/chats")
    names = {getattr(route.endpoint, "__name__", None) for route in iter_served_routes(app.routes)}
    assert {"append_roleplay_resume_input", "character_chat_completion"} <= names
    return Request({"type": "http", "headers": [], "app": app})


@pytest.mark.parametrize("kind,owner", [("service", None), ("anonymous", None), ("api_key", None)])
def test_docs_info_never_attests_resume_without_an_owner(monkeypatch, kind, owner):
    from fastapi import Response

    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    async def principal(_request):
        return AuthPrincipal(kind=kind, user_id=owner)

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", principal)
    request = _resume_docs_request()
    response = asyncio.run(config_info.get_documentation_config(request=request, response=Response()))
    assert "roleplay_resume_contract_version" not in response["capabilities"]


@pytest.mark.parametrize("status_code", [403, 503])
def test_docs_info_preserves_canonical_auth_failures(monkeypatch, status_code):
    from fastapi import HTTPException, Response

    async def principal(_request):
        raise HTTPException(status_code=status_code, detail="canonical-auth-failure")

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", principal)
    request = _resume_docs_request()
    with pytest.raises(HTTPException) as failure:
        asyncio.run(config_info.get_documentation_config(request=request, response=Response()))
    assert failure.value.status_code == status_code


def test_docs_info_does_not_swallow_unexpected_auth_errors(monkeypatch):
    from fastapi import Response

    async def principal(_request):
        raise RuntimeError("unexpected-auth-failure")

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", principal)
    request = _resume_docs_request()
    with pytest.raises(RuntimeError, match="unexpected-auth-failure"):
        asyncio.run(config_info.get_documentation_config(request=request, response=Response()))


def test_docs_info_attests_headerless_authenticated_owner(monkeypatch):
    from fastapi import Response

    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    async def principal(_request):
        return AuthPrincipal(kind="user", user_id=1)

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", principal)
    response = Response()
    payload = asyncio.run(config_info.get_documentation_config(request=_resume_docs_request(), response=response))
    assert payload["capabilities"]["roleplay_resume_contract_version"] == 1
    assert response.headers["cache-control"] == "no-store"
