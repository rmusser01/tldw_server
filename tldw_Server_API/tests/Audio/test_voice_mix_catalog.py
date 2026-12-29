from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.endpoints.audio import audio_tts
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.TTS import kokoro_starter_mixes
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2

_VOICES = {"kokoro": [{"id": "af_nicole"}, {"id": "af_aoede"}], "openai": [{"id": "alloy"}]}
_MIX_CONFIG = {"provider": "kokoro", "voices": [{"id": "af_nicole", "weight": 1.0}], "speed": 1.0}


@dataclass
class MixClient:
    client: TestClient
    db: MediaDatabase
    current_user_id: list[int]

    def as_user(self, user_id: int) -> None:
        self.current_user_id[0] = user_id

    def get(self, *args, **kwargs):
        return self.client.get(*args, **kwargs)


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-1234567890")
    db_path = tmp_path / "Media_DB_v2.db"
    db = MediaDatabase(db_path=str(db_path), client_id="voice-mix-catalog-tests")
    db.create_audio_preset(user_id="1", kind="voice_mix", name="Grace", config=_MIX_CONFIG)
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", staticmethod(lambda _uid: db_path))

    async def _capabilities(self):
        return {k: {"voices": list(v)} for k, v in _VOICES.items()}

    monkeypatch.setattr(TTSServiceV2, "get_capabilities", _capabilities)
    current = [1]

    async def _user():
        return User(id=current[0], username=f"user-{current[0]}", email=None, is_active=True)

    app = FastAPI()
    app.include_router(audio_router, prefix="/api/v1/audio")
    app.dependency_overrides[get_request_user] = _user
    with TestClient(app) as tc:
        yield MixClient(client=tc, db=db, current_user_id=current)
    db.close_connection()


def _user_mixes(voices):
    return [v for v in voices if v.get("kind") == "mix" and not v["starter"]]


def test_catalog_lists_starters_and_only_own_mixes(client):
    kokoro = client.get("/api/v1/audio/voices/catalog?provider=kokoro").json()["kokoro"]
    assert "mix:starter-grace" in [v["id"] for v in kokoro]
    assert [v["name"] for v in _user_mixes(kokoro)] == ["Grace"]
    client.as_user(2)
    other = client.get("/api/v1/audio/voices/catalog?provider=kokoro").json()["kokoro"]
    assert not _user_mixes(other)


def test_openai_format_includes_mixes(client):
    data = client.get("/api/v1/audio/voices/catalog?provider=kokoro&format=openai").json()
    assert "mix:starter-grace" in str(data)


def test_providers_response_includes_mixes_in_kokoro_voices(client):
    voices = client.get("/api/v1/audio/providers").json()["voices"]
    assert any(v["id"] == "mix:starter-kate" for v in voices["kokoro"])
    assert voices["openai"] == [{"id": "alloy"}]


def test_no_kokoro_means_no_mix_entries(client, monkeypatch):
    async def _only_openai(self):
        return {"openai": [{"id": "alloy"}]}

    monkeypatch.setattr(TTSServiceV2, "list_voices", _only_openai)
    data = client.get("/api/v1/audio/voices/catalog").json()
    assert "kokoro" not in data
    assert not any(str(v.get("id", "")).startswith("mix:") for vs in data.values() for v in vs)


def test_user_mix_lookup_failure_falls_back_to_starters(client, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    real = kokoro_starter_mixes.mix_catalog_entries

    def _boom(user_id, ids):
        if user_id is not None:
            raise DatabaseError("no such table: audio_presets")
        return real(None, ids)

    monkeypatch.setattr(kokoro_starter_mixes, "mix_catalog_entries", _boom)
    kokoro = client.get("/api/v1/audio/voices/catalog?provider=kokoro").json()["kokoro"]
    assert "mix:starter-grace" in [v["id"] for v in kokoro]
    assert not _user_mixes(kokoro)


@pytest.mark.asyncio
async def test_with_kokoro_mixes_does_not_mutate_input():
    original = {"kokoro": [{"id": "af_nicole"}], "openai": []}
    out = await audio_tts._with_kokoro_mixes(original, None)
    assert original == {"kokoro": [{"id": "af_nicole"}], "openai": []}
    assert out is not original


def test_catalog_falls_back_to_starters_when_user_db_is_unreadable(client, monkeypatch):
    import sqlite3

    real = kokoro_starter_mixes.mix_catalog_entries

    def _boom(user_id, ids):
        if user_id is not None:
            raise sqlite3.DatabaseError("file is not a database")
        return real(user_id, ids)

    monkeypatch.setattr(kokoro_starter_mixes, "mix_catalog_entries", _boom)
    resp = client.get("/api/v1/audio/voices/catalog?provider=kokoro")
    assert resp.status_code == 200
    kokoro = resp.json()["kokoro"]
    assert "mix:starter-grace" in [v["id"] for v in kokoro] and not _user_mixes(kokoro)
