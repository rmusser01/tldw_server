import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.TTS.kokoro_starter_mixes import (
    STARTER_MIXES,
    mix_catalog_entries,
    resolve_mix_voice,
)
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSVoiceNotFoundError

RECIPE = "af_nicole+af_aoede(0.2)"
CONFIG = {
    "provider": "kokoro",
    "voices": [{"id": "af_nicole", "weight": 1}, {"id": "af_aoede", "weight": 0.2}],
    "speed": 0.9,
}


@pytest.fixture
def db_with_mix(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    db = create_media_database("t", db_path=str(path))
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", classmethod(lambda cls, uid: path))
    preset = db.create_audio_preset(
        user_id="1", kind="voice_mix", name="Grace", config=CONFIG, capability_assumptions={}
    )
    yield db, preset["id"]
    db.close_connection()


def test_starter_data():
    assert [s.slug for s in STARTER_MIXES] == [
        "grace", "kate", "emily", "james", "matthew", "ben", "santa"
    ]


async def test_starter_mix_resolves_without_user():
    assert await resolve_mix_voice("mix:starter-grace", None) == RECIPE


async def test_single_voice_starter_resolves_with_explicit_weight():
    # A bare id would pass non-Kokoro voice validation; an explicit weight keeps it a recipe.
    assert await resolve_mix_voice("mix:starter-ben", None) == "am_echo(1)"
    assert await resolve_mix_voice("mix:starter-santa", None) == "am_santa(1)"


async def test_missing_audio_presets_table_is_uniform_not_found(tmp_path, monkeypatch):
    import sqlite3

    path = tmp_path / "stale.db"
    sqlite3.connect(path).execute("CREATE TABLE t (x)").connection.commit()
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", classmethod(lambda cls, uid: path))
    with pytest.raises(TTSVoiceNotFoundError, match="Voice mix not found"):
        await resolve_mix_voice("mix:abc", 5)


async def test_user_mix_resolves_for_owner(db_with_mix):
    _, preset_id = db_with_mix
    assert await resolve_mix_voice(f"mix:{preset_id}", 1) == RECIPE


async def test_soft_deleted_mix_still_resolves(db_with_mix):
    db, preset_id = db_with_mix
    db.soft_delete_audio_preset(user_id="1", preset_id=preset_id)
    assert await resolve_mix_voice(f"mix:{preset_id}", 1) == RECIPE


async def test_non_voice_mix_preset_is_not_found(db_with_mix):
    db, _ = db_with_mix
    other = db.create_audio_preset(user_id="1", kind="tts", name="T", config={})
    with pytest.raises(TTSVoiceNotFoundError, match="Voice mix not found"):
        await resolve_mix_voice(f"mix:{other['id']}", 1)


@pytest.mark.parametrize(
    "voice,user",
    [("mix:../x", 1), ("mix:starter-nope", 1), ("mix:{pid}", None), ("mix:{pid}", 2), ("mix:does-not-exist", 1)],
)
async def test_unresolvable_mix_is_same_400(db_with_mix, voice, user):
    _, pid = db_with_mix
    with pytest.raises(TTSVoiceNotFoundError, match="Voice mix not found"):
        await resolve_mix_voice(voice.format(pid=pid), user)


def test_catalog_entries_filter_starters_by_available_voices(db_with_mix):
    entries = mix_catalog_entries(1, {"af_nicole", "af_aoede"})
    ids = {e["id"] for e in entries}
    assert {"mix:starter-grace", "mix:starter-kate"} <= ids and "mix:starter-james" not in ids
    assert any(not e["starter"] and e["name"] == "Grace" for e in entries)
    user = next(e for e in entries if not e["starter"])
    assert user["recipe"] == RECIPE and user["language"] == "en-us"
    assert user["description"] == "Mix of Nicole, Aoede"
    assert next(e for e in entries if e["id"] == "mix:starter-kate")["name"] == "Kate · starter"


def test_catalog_skips_deleted_user_mixes(db_with_mix):
    db, preset_id = db_with_mix
    db.soft_delete_audio_preset(user_id="1", preset_id=preset_id)
    assert all(e["starter"] for e in mix_catalog_entries(1, {"af_nicole", "af_aoede"}))


def test_catalog_without_user_is_starters_only():
    assert all(e["starter"] for e in mix_catalog_entries(None, {"af_nicole", "af_aoede"}))


async def test_missing_user_db_is_uniform_not_found_and_starters_only(tmp_path, monkeypatch):
    path = tmp_path / "absent.db"
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", classmethod(lambda cls, uid: path))
    with pytest.raises(TTSVoiceNotFoundError, match="Voice mix not found"):
        await resolve_mix_voice("mix:abc", 5)
    assert all(e["starter"] for e in mix_catalog_entries(5, {"af_nicole", "af_aoede"}))
    assert not path.exists()


async def test_resolved_single_voice_preserves_small_weight(db_with_mix) -> None:
    """Saved single-voice recipes must still match the decimal recipe grammar."""
    db, _ = db_with_mix
    preset = db.create_audio_preset(
        user_id="1", kind="voice_mix", name="Quiet",
        config={"voices": [{"id": "af_nicole", "weight": 0.00001}]},
        capability_assumptions={},
    )
    assert await resolve_mix_voice(f"mix:{preset['id']}", 1) == "af_nicole(0.00001)"
