from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context, set_scope
from tldw_Server_API.app.core.TTS.gateway_config import normalize_gateway_specs


@dataclass
class PresetClient:
    client: TestClient
    db: MediaDatabase
    current_user_id: list[int]

    def as_user(self, user_id: int) -> None:
        self.current_user_id[0] = user_id


@pytest.fixture
def preset_client(monkeypatch, tmp_path: Path, request):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-1234567890")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", "1")

    backend = None
    if getattr(request, "param", None) == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
    db = MediaDatabase(
        db_path=str(tmp_path / "Media_DB_v2.db"),
        client_id="audio-preset-tests",
        backend=backend,
    )
    current_user_id = [1]

    async def _user():
        user_id = current_user_id[0]
        set_scope(user_id=user_id)  # as real authentication does; PostgreSQL presets are owner-only
        return User(id=user_id, username=f"user-{user_id}", email=None, is_active=True)

    app = FastAPI()
    app.include_router(audio_router, prefix="/api/v1/audio")
    app.dependency_overrides[get_media_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = _user

    with TestClient(app) as client:
        yield PresetClient(client=client, db=db, current_user_id=current_user_id)

    db.close_connection()


def _tts_payload(**overrides):
    payload = {
        "kind": "tts",
        "name": "OpenAI Alloy MP3",
        "description": "Fast OpenAI smoke-test voice",
        "favorite": True,
        "is_default": True,
        "config": {
            "provider": "openai",
            "model": "tts-1",
            "voice": "alloy",
            "response_format": "mp3",
            "speed": 1.0,
        },
        "capability_assumptions": {
            "provider": "openai",
            "model": "tts-1",
            "availability": {"value": "ready", "source": "health"},
        },
    }
    payload.update(overrides)
    return payload


@pytest.mark.unit
def test_audio_presets_crud_default_and_soft_delete(preset_client: PresetClient):
    client = preset_client.client

    created = client.post("/api/v1/audio/presets", json=_tts_payload())
    assert created.status_code == 201
    first = created.json()
    first_id = first["id"]
    assert first["owner_user_id"] == "1"
    assert first["kind"] == "tts"
    assert first["name"] == "OpenAI Alloy MP3"
    assert first["favorite"] is True
    assert first["is_default"] is True
    assert first["config"]["voice"] == "alloy"

    second = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(
            name="OpenAI Nova WAV",
            config={
                "provider": "openai",
                "model": "tts-1",
                "voice": "nova",
                "response_format": "wav",
            },
        ),
    )
    assert second.status_code == 201
    second_id = second.json()["id"]

    listed = client.get("/api/v1/audio/presets?kind=tts")
    assert listed.status_code == 200
    items = listed.json()["items"]
    by_id = {item["id"]: item for item in items}
    assert list(by_id) == [second_id, first_id]
    assert by_id[second_id]["is_default"] is True
    assert by_id[first_id]["is_default"] is False

    updated = client.patch(
        f"/api/v1/audio/presets/{first_id}",
        json={
            "name": "OpenAI Alloy Fast",
            "favorite": False,
            "config": {
                "provider": "openai",
                "model": "tts-1",
                "voice": "alloy",
                "response_format": "mp3",
                "speed": 1.15,
            },
        },
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "OpenAI Alloy Fast"
    assert updated.json()["favorite"] is False
    assert updated.json()["config"]["speed"] == 1.15

    validation = client.post(f"/api/v1/audio/presets/{first_id}/validate")
    assert validation.status_code == 200
    assert validation.json()["valid"] is True
    assert validation.json()["warnings"] == []
    assert validation.json()["preset"]["id"] == first_id

    deleted = client.delete(f"/api/v1/audio/presets/{first_id}")
    assert deleted.status_code == 204

    after_delete = client.get("/api/v1/audio/presets?kind=tts")
    assert after_delete.status_code == 200
    assert [item["id"] for item in after_delete.json()["items"]] == [second_id]


@pytest.mark.unit
def test_audio_presets_reject_duplicate_and_null_names(preset_client: PresetClient):
    client = preset_client.client

    created = client.post("/api/v1/audio/presets", json=_tts_payload(name="Shared name"))
    assert created.status_code == 201

    duplicate = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(name="shared NAME", is_default=False),
    )
    assert duplicate.status_code == 409

    null_name = client.patch(
        f"/api/v1/audio/presets/{created.json()['id']}",
        json={"name": None},
    )
    assert null_name.status_code == 400


@pytest.mark.integration
@pytest.mark.parametrize(
    "preset_client", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True
)
def test_audio_presets_reserve_the_last_owner_slot(monkeypatch, preset_client: PresetClient):
    db, client = preset_client.db, preset_client.client
    url = "/api/v1/audio/presets"
    with scoped_context(user_id=1), db.transaction():
        default = db.create_audio_preset(user_id="1", kind="tts", name="Default", is_default=True)
        for index in range(198):
            db.create_audio_preset(user_id="1", kind="stt", name=f"Saved {index}")

    # Both HTTP requests arrive at the write transaction while the owner has 199 rows.
    ready = Barrier(2)
    transaction = db.transaction
    connections = []

    @contextmanager
    def paired_transactions():
        ready.wait(timeout=15)
        with transaction() as connection:
            connections.append(connection)
            # PostgreSQL can open both transactions before either starts admission.
            if db.backend_type == BackendType.POSTGRESQL:
                ready.wait(timeout=15)
            yield connection

    def create(name):
        return client.post(url, json=_tts_payload(name=name, is_default=False))

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(db, "transaction", paired_transactions)
        responses = list(pool.map(create, ["Left", "Right"]))

    assert sorted(response.status_code for response in responses) == [201, 409]
    assert len(connections) == 2 and connections[0] is not connections[1]
    winner = next(response.json() for response in responses if response.status_code == 201)
    loser = next(response.json() for response in responses if response.status_code == 409)
    assert "200 per user" in loser["detail"]
    assert client.get(url, params={"limit": 1}).json()["total"] == 200
    with scoped_context(user_id=1):
        with pytest.raises(ConflictError, match="limit reached"):
            db.create_audio_preset(user_id="1", kind="tts", name="Rejected default", is_default=True)
        assert db.get_audio_preset(user_id="1", preset_id=default["id"])["is_default"]

    preset_client.as_user(2)
    assert create("Independent owner").status_code == 201
    preset_client.as_user(1)
    assert client.delete(f"{url}/{winner['id']}").status_code == 204
    assert create("Reused slot").status_code == 201
    with scoped_context(user_id=1):
        assert db.count_audio_presets(user_id="1") == 200


@pytest.mark.unit
def test_audio_presets_are_owner_scoped(preset_client: PresetClient):
    client = preset_client.client

    created = client.post("/api/v1/audio/presets", json=_tts_payload(name="User 1 preset"))
    assert created.status_code == 201
    preset_id = created.json()["id"]

    preset_client.as_user(2)

    listed = client.get("/api/v1/audio/presets?kind=tts")
    assert listed.status_code == 200
    assert listed.json()["items"] == []

    update = client.patch(f"/api/v1/audio/presets/{preset_id}", json={"name": "Stolen"})
    assert update.status_code == 404

    delete = client.delete(f"/api/v1/audio/presets/{preset_id}")
    assert delete.status_code == 404

    preset_client.as_user(1)
    owner_list = client.get("/api/v1/audio/presets?kind=tts")
    assert [item["id"] for item in owner_list.json()["items"]] == [preset_id]


@pytest.mark.unit
def test_browser_tts_preset_is_marked_non_portable_and_requires_revalidation(
    preset_client: PresetClient,
):
    client = preset_client.client

    response = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(
            name="Browser fallback",
            config={
                "provider": "browser",
                "voice": "System Default",
                "rate": 1,
            },
        ),
    )
    assert response.status_code == 201
    preset = response.json()
    assert preset["config"]["browser_local"] is True
    assert preset["config"]["requires_browser_revalidation"] is True

    validation = client.post(f"/api/v1/audio/presets/{preset['id']}/validate")
    assert validation.status_code == 200
    payload = validation.json()
    assert payload["valid"] is True
    assert payload["warnings"] == [
        {
            "code": "browser_tts_revalidation_required",
            "message": "Browser TTS presets depend on the current browser and must be revalidated before use.",
            "field": "config.provider",
        }
    ]


@pytest.mark.unit
def test_audio_presets_reject_unknown_kind_and_secret_config_keys(
    preset_client: PresetClient,
):
    client = preset_client.client

    bad_kind = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(kind="voice"),
    )
    assert bad_kind.status_code == 422

    secret_config = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(config={"provider": "openai", "model": "tts-1", "api_key": "sk-test"}),
    )
    assert secret_config.status_code == 422

    secret_aliases = client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(
            config={
                "provider": "openai",
                "model": "tts-1",
                "nested": {"api-key": "sk-test", "Auth Token": "secret"},
            }
        ),
    )
    assert secret_aliases.status_code == 422


@pytest.mark.integration
@pytest.mark.parametrize("field", ["config", "capability_assumptions"])
@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_preset_rejects_nested_credentials_before_write(
    preset_client: PresetClient, field: str, method: str
) -> None:
    client, db = preset_client.client, preset_client.db
    url = "/api/v1/audio/presets"
    existing = db.create_audio_preset(user_id="1", kind="tts", name="Existing")
    metadata = {field: {"backends": [{"hints": [{"Client-Secret": "synthetic-value"}]}]}}

    if method == "PATCH":
        response = client.patch(f"{url}/{existing['id']}", json={"name": "Changed", **metadata})
    else:
        response = client.post(url, json=_tts_payload(**metadata))

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    assert "synthetic-value" not in response.text
    assert db.list_audio_presets(user_id="1") == [existing]


@pytest.mark.integration
def test_preset_missing_field_error_never_echoes_nested_metadata(preset_client: PresetClient) -> None:
    response = preset_client.client.post(
        "/api/v1/audio/presets",
        json={"kind": "tts", "capability_assumptions": {"apiKey": "synthetic-value"}},
    )
    assert response.status_code == 422
    assert "synthetic-value" not in response.text


@pytest.mark.integration
def test_preset_capability_hints_round_trip_on_create_and_patch(preset_client: PresetClient) -> None:
    client = preset_client.client
    url = "/api/v1/audio/presets"
    hints = {"backends": [{"formats": ["mp3"], "max_tokens": 200, "requires_api_key": True}]}
    response = client.post(url, json=_tts_payload(capability_assumptions=hints))
    assert response.status_code == 201
    assert response.json()["capability_assumptions"] == hints
    updated = {"providers": [{"stream": True, "voice_count": 4}]}
    response = client.patch(f"{url}/{response.json()['id']}", json={"capability_assumptions": updated})
    assert response.status_code == 200
    assert client.get(url).json()["items"][0]["capability_assumptions"] == updated


@pytest.mark.integration
def test_legacy_preset_filters_credentials_until_explicit_cleanup(preset_client: PresetClient) -> None:
    client, db = preset_client.client, preset_client.db
    url = "/api/v1/audio/presets"
    row = db.create_audio_preset(
        user_id="1",
        kind="tts",
        name="Legacy",
        config={"provider": "local", "Auth Token": "synthetic-value"},
        capability_assumptions={"models": [{"name": "voice", "apiKey": {"value": "synthetic-value"}}]},
    )
    path = f"{url}/{row['id']}"
    listed = client.get(url).json()["items"][0]
    validated = client.post(f"{path}/validate").json()["preset"]
    renamed = client.patch(path, json={"name": "Renamed"}).json()
    for preset in (listed, validated, renamed):
        assert preset["config"] == {"provider": "local"}
        assert preset["capability_assumptions"] == {"models": [{"name": "voice"}]}

    original = db.get_audio_preset(user_id="1", preset_id=row["id"])
    assert original["config"] == row["config"]
    assert original["capability_assumptions"] == row["capability_assumptions"]
    clean = {key: listed[key] for key in ("config", "capability_assumptions")}
    assert client.patch(path, json=clean).status_code == 200
    stored = db.get_audio_preset(user_id="1", preset_id=row["id"])
    assert {key: stored[key] for key in clean} == clean


@pytest.mark.unit
def test_gateway_tts_preset_round_trips_config_resolved_identity(
    preset_client: PresetClient,
    monkeypatch,
):
    specs = normalize_gateway_specs(
        {},
        {
            "company": {
                "enabled": True,
                "allow_user_api_key": True,
                "base_url": "https://speech.example.test/v1",
                "speech_path": "audio/speech",
                "default_model": "Vendor/Exact-TTS",
                "default_voice": "narrator",
                "allowed_models": ["Vendor/Exact-TTS"],
                "capability_defaults": {"formats": ["mp3"]},
            }
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_config.get_tts_config_manager",
        lambda: type("Manager", (), {"get_gateway_specs": lambda self: specs})(),
    )

    response = preset_client.client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(
            name="Company narrator",
            config={
                "backend": "company",
                "provider": "openai",
                "model": "Vendor/Exact-TTS",
                "response_format": "mp3",
                "allow_fallback": True,
                "streaming": False,
                "response_splitting": "sentence",
                "normalization_options": {"normalize_unicode": True},
                "emotion": "warm",
            },
        ),
    )

    assert response.status_code == 201
    assert response.json()["config"] == {
        "backend": "gateway:company",
        "provider": "openai",
        "model": "Vendor/Exact-TTS",
        "voice": "narrator",
        "response_format": "mp3",
        "allow_fallback": False,
        "streaming": False,
        "response_splitting": "sentence",
        "normalization_options": {"normalize_unicode": True},
        "emotion": "warm",
    }


@pytest.mark.unit
def test_gateway_tts_preset_rejects_route_authority_fields(
    preset_client: PresetClient,
    monkeypatch,
):
    specs = normalize_gateway_specs(
        {},
        {
            "company": {
                "enabled": True,
                "allow_user_api_key": True,
                "base_url": "https://speech.example.test/v1",
                "speech_path": "audio/speech",
                "default_model": "Vendor/Exact-TTS",
                "default_voice": "narrator",
                "allowed_models": ["Vendor/Exact-TTS"],
            }
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_config.get_tts_config_manager",
        lambda: type("Manager", (), {"get_gateway_specs": lambda self: specs})(),
    )

    response = preset_client.client.post(
        "/api/v1/audio/presets",
        json=_tts_payload(
            name="Unsafe gateway preset",
            config={
                "backend": "company",
                "model": "Vendor/Exact-TTS",
                "base_url": "https://attacker.invalid/v1",
            },
        ),
    )

    assert response.status_code == 422


MIX = {
    "kind": "voice_mix",
    "name": "Grace",
    "config": {
        "provider": "kokoro",
        "voices": [{"id": "af_nicole", "weight": 1}, {"id": "af_aoede", "weight": 0.2}],
        "speed": 0.9,
    },
}


def test_voice_mix_preset_round_trips(preset_client):
    r = preset_client.client.post("/api/v1/audio/presets", json=MIX)
    assert r.status_code == 201, r.text
    assert r.json()["config"]["voices"][1] == {"id": "af_aoede", "weight": 0.2}
    listed = preset_client.client.get("/api/v1/audio/presets", params={"kind": "voice_mix"}).json()
    assert [p["name"] for p in listed["items"]] == ["Grace"]


@pytest.mark.parametrize(
    "voices",
    [
        [],
        [{"id": "jf_alpha", "weight": 1}],
        [{"id": "af_bella", "weight": 0}],
        [{"id": "af_bella", "weight": 101}],
        [{"id": "af_bella(0.5)+af_nicole", "weight": 1}],
        [{"weight": 1}],
        [{"id": 7, "weight": 1}],
        [{"id": "af_bella", "weight": 1}] * 2,
    ],
)
def test_voice_mix_rejects_bad_voices(preset_client, voices):
    body = {**MIX, "config": {**MIX["config"], "voices": voices}}
    assert preset_client.client.post("/api/v1/audio/presets", json=body).status_code == 422


@pytest.mark.parametrize("speed", [0.4, 2.5, "fast"])
def test_voice_mix_rejects_bad_speed(preset_client, speed):
    body = {**MIX, "config": {**MIX["config"], "speed": speed}}
    assert preset_client.client.post("/api/v1/audio/presets", json=body).status_code == 422


def test_voice_mix_drops_unknown_keys_and_defaults_speed(preset_client):
    cfg = {"voices": MIX["config"]["voices"], "junk": 1}
    r = preset_client.client.post("/api/v1/audio/presets", json={**MIX, "config": cfg})
    assert r.status_code == 201, r.text
    assert r.json()["config"] == {
        "provider": "kokoro",
        "voices": [{"id": "af_nicole", "weight": 1.0}, {"id": "af_aoede", "weight": 0.2}],
        "speed": 1.0,
    }


def test_voice_mix_cannot_be_default(preset_client):
    assert preset_client.client.post("/api/v1/audio/presets", json={**MIX, "is_default": True}).status_code == 422


def test_voice_mix_cannot_be_made_default_by_patch(preset_client):
    c = preset_client.client
    made = c.post("/api/v1/audio/presets", json=MIX).json()
    assert c.patch(f"/api/v1/audio/presets/{made['id']}", json={"is_default": True}).status_code == 422


def test_voice_mix_patch_config_is_validated(preset_client):
    c = preset_client.client
    made = c.post("/api/v1/audio/presets", json=MIX).json()
    r = c.patch(f"/api/v1/audio/presets/{made['id']}", json={"config": {"voices": []}})
    assert r.status_code == 422


def test_voice_mix_rename_to_existing_name_conflicts(preset_client):
    c = preset_client.client
    c.post("/api/v1/audio/presets", json=MIX)
    other = c.post("/api/v1/audio/presets", json={**MIX, "name": "Kate"}).json()
    assert c.patch(f"/api/v1/audio/presets/{other['id']}", json={"name": "Grace"}).status_code == 409
