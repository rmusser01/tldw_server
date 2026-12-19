"""Integration tests for manuscript AI analysis endpoints (mocked LLM)."""
from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


pytestmark = pytest.mark.integration

PREFIX = "/api/v1/writing/manuscripts"

# Module path for patching the LLM call
_LLM_MODULE = "tldw_Server_API.app.core.Chat.chat_service"


def _mock_llm_response(content: str):
    return {"choices": [{"message": {"content": content}}]}


def _pacing_json(**overrides):
    data = {"pacing": 0.6, "tension": 0.4, "atmosphere": 0.5,
            "engagement": 0.7, "assessment": "Well-paced", "beats": ["intro", "climax"]}
    data.update(overrides)
    return json.dumps(data)


def _plot_holes_json():
    return json.dumps({
        "plot_holes": [{"title": "Gap", "description": "Missing info", "severity": "high", "location_hint": "ch1"}],
        "inconsistencies": ["Name changes"],
    })


def _consistency_json():
    return json.dumps({
        "character_issues": [], "world_issues": [],
        "timeline_issues": [], "overall_score": 0.92,
    })


@pytest.fixture()
def client(tmp_path, monkeypatch, request):
    db_path = tmp_path / "analysis_integration.db"
    backend = None
    if getattr(request, "param", "sqlite") == "postgresql":
        from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(db_path), client_id="analysis_test_user", backend=backend)

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    class _NoopRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return True, {}

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    def override_db():
        return db

    monkeypatch.setenv("MINIMAL_TEST_APP", "1")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_DISABLE", "media,audio")
    monkeypatch.setenv("SKIP_AUDIO_ROUTERS_IN_TESTS", "1")

    if hasattr(request, "param"):
        # Native backend matrix exercises the real routes without unrelated startup workers.
        from fastapi import FastAPI

        from tldw_Server_API.app.api.v1.endpoints.writing_manuscripts import router

        fastapi_app = FastAPI()
        fastapi_app.include_router(router, prefix=PREFIX)
    else:
        from tldw_Server_API.app import main as app_main

        importlib.reload(app_main)
        fastapi_app = app_main.app

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db
    fastapi_app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()

    with TestClient(fastapi_app) as c:
        yield c

    fastapi_app.dependency_overrides.clear()
    db.close_connection()
    if backend is not None:
        backend.get_pool().close_all()


def _create_project_chapter_scene(client: TestClient) -> tuple[str, str, str]:
    """Helper to create a project, chapter, and scene. Returns (project_id, chapter_id, scene_id)."""
    resp = client.post(f"{PREFIX}/projects", json={"title": "Analysis Novel"})
    assert resp.status_code == 201, resp.text
    project_id = resp.json()["id"]

    resp = client.post(
        f"{PREFIX}/projects/{project_id}/chapters",
        json={"title": "Chapter One"},
    )
    assert resp.status_code == 201, resp.text
    chapter_id = resp.json()["id"]

    resp = client.post(
        f"{PREFIX}/chapters/{chapter_id}/scenes",
        json={
            "title": "Opening Scene",
            "content_plain": "The rain poured down. Alice stepped into the dark alley.",
        },
    )
    assert resp.status_code == 201, resp.text
    scene_id = resp.json()["id"]

    return project_id, chapter_id, scene_id


def _seed_project_and_chapter_analyses(client: TestClient, project_id: str, chapter_id: str) -> None:
    """Create chapter and project analyses so later scene mutations can stale-mark them."""
    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        resp = client.post(f"{PREFIX}/chapters/{chapter_id}/analyze", json={"analysis_types": ["pacing"]})
    assert resp.status_code == 200, resp.text

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_consistency_json()),
    ):
        resp = client.post(f"{PREFIX}/projects/{project_id}/analyze/consistency", json={})
    assert resp.status_code == 200, resp.text


def _seed_scene_analysis(client: TestClient, scene_id: str) -> None:
    """Create a scene analysis so delete flows can stale-mark it."""
    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        resp = client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["pacing"]})
    assert resp.status_code == 200, resp.text


def _assert_project_and_chapter_analyses_stale(
    client: TestClient,
    project_id: str,
    *,
    expected_scopes: set[str] | None = None,
) -> None:
    """Assert the cached analyses for a project are marked stale."""
    expected_scopes = expected_scopes or {"chapter", "project"}
    resp = client.get(
        f"{PREFIX}/projects/{project_id}/analyses",
        params={"include_stale": True},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["total"] == len(expected_scopes)
    assert {analysis["scope_type"] for analysis in data["analyses"]} == expected_scopes
    assert all(analysis["stale"] is True for analysis in data["analyses"])


def test_analyze_scene(client: TestClient):
    """Create a scene, run pacing analysis, verify response structure and cached in DB."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        resp = client.post(
            f"{PREFIX}/scenes/{scene_id}/analyze",
            json={"analysis_types": ["pacing"]},
        )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data) == 1
    analysis = data[0]
    assert analysis["analysis_type"] == "pacing"
    assert analysis["scope_type"] == "scene"
    assert analysis["scope_id"] == scene_id
    assert analysis["result"]["pacing"] == 0.6
    assert analysis["score"] == 0.6
    assert analysis["stale"] is False
    assert "id" in analysis
    assert "created_at" in analysis

    # Verify cached in DB via list endpoint
    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200
    list_data = resp.json()
    assert list_data["total"] == 1
    assert list_data["analyses"][0]["id"] == analysis["id"]


def test_analyze_chapter(client: TestClient):
    """Create chapter with 2 scenes, analyze chapter, verify."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    # Add a second scene
    resp = client.post(
        f"{PREFIX}/chapters/{chapter_id}/scenes",
        json={
            "title": "Second Scene",
            "content_plain": "The sun rose. Bob stretched and yawned.",
            "sort_order": 2.0,
        },
    )
    assert resp.status_code == 201

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json(pacing=0.8)),
    ):
        resp = client.post(
            f"{PREFIX}/chapters/{chapter_id}/analyze",
            json={"analysis_types": ["pacing"]},
        )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data) == 1
    assert data[0]["scope_type"] == "chapter"
    assert data[0]["scope_id"] == chapter_id
    assert data[0]["score"] == 0.8


def test_analyze_scene_not_found(client: TestClient):
    """Analyze a non-existent scene returns 404."""
    resp = client.post(
        f"{PREFIX}/scenes/nonexistent-id/analyze",
        json={"analysis_types": ["pacing"]},
    )
    assert resp.status_code == 404


@pytest.mark.parametrize(
    ("payload", "expected_fragment"),
    [
        ({"analysis_types": []}, "analysis_types"),
        ({"analysis_types": ["invalid"]}, "analysis_types"),
    ],
)
def test_analyze_scene_rejects_invalid_analysis_types(
    client: TestClient,
    payload: dict[str, object],
    expected_fragment: str,
):
    """Invalid or empty analysis types should fail request validation."""
    _, _, scene_id = _create_project_chapter_scene(client)

    resp = client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json=payload)

    assert resp.status_code == 422, resp.text
    assert expected_fragment in resp.text


@pytest.mark.parametrize("scope", ["scene", "chapter"])
def test_analysis_endpoints_enforce_runtime_rate_limit(client: TestClient, scope: str):
    """Scene/chapter analysis endpoints should surface 429 when runtime limits deny the call."""
    _project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    class _RejectingRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return False, {"retry_after": 13}

    client.app.dependency_overrides[get_rate_limiter_dep] = lambda: _RejectingRateLimiter()
    target_id = scene_id if scope == "scene" else chapter_id
    resp = client.post(
        f"{PREFIX}/{scope}s/{target_id}/analyze",
        json={"analysis_types": ["pacing"]},
    )

    assert resp.status_code == 429, resp.text
    assert resp.headers["Retry-After"] == "13"


def test_list_analyses(client: TestClient):
    """Create multiple analyses, list them, verify count."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["pacing"]})

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_consistency_json()),
    ):
        client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["consistency"]})

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    types = {a["analysis_type"] for a in data["analyses"]}
    assert types == {"pacing", "consistency"}


def test_list_analyses_filter_by_type(client: TestClient):
    """Filter analyses by analysis_type."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["pacing"]})

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_consistency_json()),
    ):
        client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["consistency"]})

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses", params={"analysis_type": "pacing"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert data["analyses"][0]["analysis_type"] == "pacing"


def test_deleted_project_suppresses_cached_analyses(client: TestClient):
    """Deleted projects should hide all cached analyses from the project list route."""
    project_id, _chapter_id, _scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_consistency_json()),
    ):
        resp = client.post(f"{PREFIX}/projects/{project_id}/analyze/consistency", json={})
    assert resp.status_code == 200, resp.text

    project_resp = client.get(f"{PREFIX}/projects/{project_id}")
    assert project_resp.status_code == 200, project_resp.text
    project_version = project_resp.json()["version"]

    resp = client.delete(
        f"{PREFIX}/projects/{project_id}",
        headers={"expected-version": str(project_version)},
    )
    assert resp.status_code == 204, resp.text

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["total"] == 0
    assert data["analyses"] == []


def test_deleted_scene_scope_analysis_is_suppressed_from_project_lists(client: TestClient):
    """Deleted scene analyses should not appear in project analysis listings."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_pacing_json()),
    ):
        resp = client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["pacing"]})
    assert resp.status_code == 200, resp.text

    scene_resp = client.get(f"{PREFIX}/scenes/{scene_id}")
    assert scene_resp.status_code == 200, scene_resp.text
    scene_version = scene_resp.json()["version"]

    resp = client.delete(
        f"{PREFIX}/scenes/{scene_id}",
        headers={"expected-version": str(scene_version)},
    )
    assert resp.status_code == 204, resp.text

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["total"] == 0
    assert data["analyses"] == []


def test_scene_reorder_stales_chapter_and_project_analyses(client: TestClient):
    """Scene reorder should stale cached chapter and project analyses."""
    project_id, chapter_id, _scene_id = _create_project_chapter_scene(client)
    second_scene_resp = client.post(
        f"{PREFIX}/chapters/{chapter_id}/scenes",
        json={
            "title": "Second Scene",
            "content_plain": "Another scene changes the order.",
            "sort_order": 2,
        },
    )
    assert second_scene_resp.status_code == 201, second_scene_resp.text
    second_scene_id = second_scene_resp.json()["id"]

    _seed_project_and_chapter_analyses(client, project_id, chapter_id)

    resp = client.post(
        f"{PREFIX}/projects/{project_id}/reorder",
        json={
            "entity_type": "scenes",
            "items": [
                {"id": second_scene_id, "sort_order": 1, "version": 1},
                {"id": _scene_id, "sort_order": 2, "version": 1},
            ],
        },
    )
    assert resp.status_code == 204, resp.text

    _assert_project_and_chapter_analyses_stale(client, project_id)


def test_stale_after_scene_create(client: TestClient):
    """Creating a new scene should stale chapter and project analyses."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)
    _seed_project_and_chapter_analyses(client, project_id, chapter_id)

    resp = client.post(
        f"{PREFIX}/chapters/{chapter_id}/scenes",
        json={
            "title": "Inserted Scene",
            "content_plain": "A new scene arrives and changes the chapter.",
        },
    )
    assert resp.status_code == 201, resp.text

    _assert_project_and_chapter_analyses_stale(client, project_id)


def test_stale_after_scene_update(client: TestClient):
    """Updating scene body content should stale chapter and project analyses."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)
    _seed_project_and_chapter_analyses(client, project_id, chapter_id)

    # Get scene version for optimistic locking
    resp = client.get(f"{PREFIX}/scenes/{scene_id}")
    assert resp.status_code == 200
    scene_version = resp.json()["version"]

    # Update the scene content (this should mark analyses stale)
    resp = client.patch(
        f"{PREFIX}/scenes/{scene_id}",
        json={"content_plain": "Updated scene content with changes."},
        headers={"expected-version": str(scene_version)},
    )
    assert resp.status_code == 200, resp.text

    _assert_project_and_chapter_analyses_stale(client, project_id)

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0


def test_stale_after_scene_delete(client: TestClient):
    """Deleting a scene should stale chapter and project analyses."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)
    _seed_project_and_chapter_analyses(client, project_id, chapter_id)
    _seed_scene_analysis(client, scene_id)

    resp = client.get(f"{PREFIX}/scenes/{scene_id}")
    assert resp.status_code == 200
    scene_version = resp.json()["version"]

    resp = client.delete(
        f"{PREFIX}/scenes/{scene_id}",
        headers={"expected-version": str(scene_version)},
    )
    assert resp.status_code == 204, resp.text

    _assert_project_and_chapter_analyses_stale(
        client,
        project_id,
        expected_scopes={"chapter", "project"},
    )

    resp = client.get(f"{PREFIX}/projects/{project_id}/analyses")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0


def test_analyze_scene_rejects_unknown_analysis_type(client: TestClient):
    """Invalid analysis types should be rejected at request validation time."""
    _project_id, _chapter_id, scene_id = _create_project_chapter_scene(client)
    resp = client.post(
        f"{PREFIX}/scenes/{scene_id}/analyze",
        json={"analysis_types": ["made_up_analysis"]},
    )

    assert resp.status_code == 422, resp.text


def test_analyze_scene_rejects_unknown_provider_override(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Provider overrides must be validated against the configured allowlist."""
    _project_id, _chapter_id, scene_id = _create_project_chapter_scene(client)
    import tldw_Server_API.app.api.v1.endpoints.writing_manuscripts as writing_endpoint

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager",
        lambda: SimpleNamespace(providers=["openai"], primary_provider="openai"),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.is_model_known_for_provider", lambda *_args, **_kwargs: True)

    resp = client.post(
        f"{PREFIX}/scenes/{scene_id}/analyze",
        json={"analysis_types": ["pacing"], "provider": "totally-invalid", "model": "gpt-4o-mini"},
    )

    assert resp.status_code == 400, resp.text
    assert "provider" in resp.json()["detail"].lower()


def test_analyze_scene_rejects_unknown_model_override(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Model overrides must be validated for the chosen provider."""
    _project_id, _chapter_id, scene_id = _create_project_chapter_scene(client)
    import tldw_Server_API.app.api.v1.endpoints.writing_manuscripts as writing_endpoint

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager",
        lambda: SimpleNamespace(providers=["openai"], primary_provider="openai"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.is_model_known_for_provider",
        lambda provider, model: False if provider == "openai" and model == "bad-model" else True,
    )

    resp = client.post(
        f"{PREFIX}/scenes/{scene_id}/analyze",
        json={"analysis_types": ["pacing"], "provider": "openai", "model": "bad-model"},
    )

    assert resp.status_code == 400, resp.text
    assert "model" in resp.json()["detail"].lower()


@pytest.mark.parametrize("analysis_route", ["plot-holes", "consistency"])
def test_project_analysis_enforces_runtime_rate_limit(client: TestClient, analysis_route: str):
    """Project analysis endpoints should surface 429 when runtime limits deny the call."""
    project_id, _chapter_id, _scene_id = _create_project_chapter_scene(client)

    class _RejectingRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return False, {"retry_after": 13}

    client.app.dependency_overrides[get_rate_limiter_dep] = lambda: _RejectingRateLimiter()
    resp = client.post(
        f"{PREFIX}/projects/{project_id}/analyze/{analysis_route}",
        json={},
    )

    assert resp.status_code == 429, resp.text
    assert resp.headers["Retry-After"] == "13"


@pytest.mark.parametrize("analysis_route", ["plot-holes", "consistency"])
def test_project_analysis_rejects_unknown_provider_override(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    analysis_route: str,
):
    """Project analysis overrides must be validated against the configured allowlist."""
    project_id, _chapter_id, _scene_id = _create_project_chapter_scene(client)
    import tldw_Server_API.app.api.v1.endpoints.writing_manuscripts as writing_endpoint

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager",
        lambda: SimpleNamespace(providers=["openai"], primary_provider="openai"),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.is_model_known_for_provider", lambda *_args, **_kwargs: True)

    resp = client.post(
        f"{PREFIX}/projects/{project_id}/analyze/{analysis_route}",
        json={"provider": "totally-invalid", "model": "gpt-4o-mini"},
    )

    assert resp.status_code == 400, resp.text
    assert "provider" in resp.json()["detail"].lower()


@pytest.mark.parametrize("analysis_route", ["plot-holes", "consistency"])
def test_project_analysis_rejects_unknown_model_override(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    analysis_route: str,
):
    """Project analysis overrides must validate the selected provider/model pair."""
    project_id, _chapter_id, _scene_id = _create_project_chapter_scene(client)
    import tldw_Server_API.app.api.v1.endpoints.writing_manuscripts as writing_endpoint

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager",
        lambda: SimpleNamespace(providers=["openai"], primary_provider="openai"),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.is_model_known_for_provider",
        lambda provider, model: False if provider == "openai" and model == "bad-model" else True,
    )

    resp = client.post(
        f"{PREFIX}/projects/{project_id}/analyze/{analysis_route}",
        json={"provider": "openai", "model": "bad-model"},
    )

    assert resp.status_code == 400, resp.text
    assert "model" in resp.json()["detail"].lower()


def test_analyze_plot_holes_project(client: TestClient):
    """Run project-level plot hole analysis."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_plot_holes_json()),
    ):
        resp = client.post(
            f"{PREFIX}/projects/{project_id}/analyze/plot-holes",
            json={},
        )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data) == 1
    assert data[0]["analysis_type"] == "plot_holes"
    assert data[0]["scope_type"] == "project"
    assert len(data[0]["result"]["plot_holes"]) == 1


def test_analyze_consistency_project(client: TestClient):
    """Run project-level consistency analysis."""
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)

    with patch(
        f"{_LLM_MODULE}.perform_chat_api_call_async",
        new_callable=AsyncMock,
        return_value=_mock_llm_response(_consistency_json()),
    ):
        resp = client.post(
            f"{PREFIX}/projects/{project_id}/analyze/consistency",
            json={},
        )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data) == 1
    assert data[0]["analysis_type"] == "consistency"
    assert data[0]["result"]["overall_score"] == 0.92
    assert data[0]["score"] == 0.92


@pytest.mark.parametrize("client", ["sqlite", "postgresql"], indirect=True)
@pytest.mark.parametrize("scope", ["scene", "chapter"])
def test_analysis_runs_each_distinct_type_in_encounter_order(client, scope):
    project_id, chapter_id, scene_id = _create_project_chapter_scene(client)
    requested = ["consistency", "pacing", "consistency", "plot_holes", "pacing"]
    outputs = [_consistency_json(), _pacing_json(), _plot_holes_json()]
    run = AsyncMock(side_effect=[_mock_llm_response(text) for text in outputs])
    url = f"{PREFIX}/scenes/{scene_id}/analyze" if scope == "scene" else f"{PREFIX}/chapters/{chapter_id}/analyze"
    with patch(f"{_LLM_MODULE}.perform_chat_api_call_async", run):
        resp = client.post(url, json={"analysis_types": requested})
    assert resp.status_code == 200, resp.text
    assert [row["analysis_type"] for row in resp.json()] == ["consistency", "pacing", "plot_holes"]
    assert [row["score"] for row in resp.json()] == [0.92, 0.6, None]
    assert run.await_count == client.get(f"{PREFIX}/projects/{project_id}/analyses").json()["total"] == 3


@pytest.mark.parametrize("client", ["sqlite"], indirect=True)
@pytest.mark.parametrize(
    ("response", "expected_status"),
    [("[]", 502), ("null", 502), ('"unusable"', 502), ("invalid private provider text", 502),
     ('{"error":"private provider error"}', 502), ('{}', 502), ('{"pacing": true}', 502),
     ('{"pacing": NaN}', 502), (RuntimeError("private transport error"), 503)],
)
def test_failed_provider_result_cannot_publish_a_partial_batch(client, response, expected_status):
    project_id, _chapter, scene_id = _create_project_chapter_scene(client)
    failed = response if isinstance(response, Exception) else _mock_llm_response(response)
    run = AsyncMock(side_effect=[_mock_llm_response(_consistency_json()), failed])
    with patch(f"{_LLM_MODULE}.perform_chat_api_call_async", run):
        resp = client.post(f"{PREFIX}/scenes/{scene_id}/analyze", json={"analysis_types": ["consistency", "pacing"]})
    assert resp.status_code == expected_status, resp.text
    assert "private" not in resp.text
    assert client.get(f"{PREFIX}/projects/{project_id}/analyses?include_stale=true").json()["total"] == 0


@pytest.mark.parametrize("client", ["sqlite", "postgresql"], indirect=True)
@pytest.mark.parametrize("mutation", ["scene", "chapter-order", "character", "world"])
def test_concurrent_manuscript_mutation_discards_obsolete_analysis(client, mutation):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    from threading import Event

    project_id, chapter, scene = _create_project_chapter_scene(client)
    start, resume = Event(), Event()
    result = _pacing_json()
    if mutation == "scene":
        url = f"{PREFIX}/scenes/{scene}/analyze"
        edit = partial(client.patch, f"{PREFIX}/scenes/{scene}", json={"content_plain": "Changed text"},
                                    headers={"expected-version": "1"})
    elif mutation == "chapter-order":
        other = client.post(
            f"{PREFIX}/chapters/{chapter}/scenes",
            json={"title": "Later", "content_plain": "Ending.", "sort_order": 1},
        )
        assert other.status_code == 201
        url = f"{PREFIX}/chapters/{chapter}/analyze"
        edit = partial(client.post, f"{PREFIX}/projects/{project_id}/reorder", json={
            "entity_type": "scenes",
            "items": [{"id": scene, "sort_order": 2}, {"id": other.json()["id"], "sort_order": 1}],
        })
    else:
        entity = "characters" if mutation == "character" else "world-info"
        fields = {"name": "Old", "role": "protagonist"} if mutation == "character" else {"name": "Old", "kind": "location"}
        added = client.post(f"{PREFIX}/projects/{project_id}/{entity}", json=fields)
        assert added.status_code == 201, added.text
        url = f"{PREFIX}/projects/{project_id}/analyze/consistency"
        result = _consistency_json()
        edit = partial(client.patch, f"{PREFIX}/{entity}/{added.json()['id']}", json={"name": "Changed"},
                                    headers={"expected-version": "1"})

    async def provider(**_kwargs):
        start.set()
        assert await asyncio.to_thread(resume.wait, 20)
        return _mock_llm_response(result)

    with patch(f"{_LLM_MODULE}.perform_chat_api_call_async", provider), ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(client.post, url, json={})
        try:
            assert start.wait(20)
            changed = edit()
            assert changed.status_code in (200, 204), changed.text
        finally:
            resume.set()
        response = request.result(timeout=20)
    assert response.status_code == 409, response.text
    assert client.get(f"{PREFIX}/projects/{project_id}/analyses").json()["total"] == 0


@pytest.mark.parametrize("client", ["sqlite", "postgresql"], indirect=True)
def test_partial_analysis_records_exact_coverage_per_prompt(client):
    project, chapter, _ = _create_project_chapter_scene(client)
    for index, text in enumerate(["A" * 9000, "BETWEEN", "B" * 4000, "HIDDEN_ENDING"], 1):
        response = client.post(
            f"{PREFIX}/chapters/{chapter}/scenes",
            json={"title": str(index), "sort_order": index, "content_plain": text},
        )
        assert response.status_code == 201, response.text
    provider = AsyncMock(
        side_effect=[
            _mock_llm_response(_pacing_json()),
            _mock_llm_response(_plot_holes_json()),
            _mock_llm_response(_consistency_json()),
        ]
    )
    with patch(f"{_LLM_MODULE}.perform_chat_api_call_async", provider):
        mixed = client.post(f"{PREFIX}/chapters/{chapter}/analyze", json={"analysis_types": ["pacing", "plot_holes"]})
        whole = client.post(f"{PREFIX}/projects/{project}/analyze/consistency", json={})
    assert mixed.status_code == whole.status_code == 200, (mixed.text, whole.text)
    prompts = [call.kwargs["messages"][0]["content"] for call in provider.await_args_list]
    assert ["BETWEEN" in prompt for prompt in prompts] == [False, True, True]
    assert all("HIDDEN_ENDING" not in prompt for prompt in prompts)
    saved = client.get(f"{PREFIX}/projects/{project}/analyses").json()["analyses"]
    assert len(saved) == 3
    for row in mixed.json() + whole.json() + saved:
        expected = 8000 if row["analysis_type"] == "pacing" else 12000
        assert row["result"]["coverage"] == {"partial": True, "text_prefix_chars": expected}
