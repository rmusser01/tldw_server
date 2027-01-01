"""Unit tests for persistent voice registry storage."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Voice_Registry_DB import VoiceRegistryDB
from tldw_Server_API.app.core.TTS.voice_manager import VoiceManager


def _voice_record(voice_id: str, *, name: str | None = None, file_path: str | None = None) -> dict[str, object]:
    return {
        "voice_id": voice_id,
        "name": name or voice_id,
        "description": f"description-{voice_id}",
        "file_path": file_path or f"processed/{voice_id}.wav",
        "format": "wav",
        "duration": 3.5,
        "sample_rate": 22050,
        "size_bytes": 1024,
        "provider": "vibevoice",
        "created_at": datetime.utcnow().isoformat(),
        "file_hash": f"hash-{voice_id}",
    }


def test_voice_registry_db_crud_and_replace(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_db_base_dir",
        lambda *args, **kwargs: tmp_path,
        raising=True,
    )
    db = VoiceRegistryDB(tmp_path / "voice_registry.db")

    db.upsert_voice(1, _voice_record("voice-a", name="Alpha"))
    db.upsert_voice(1, _voice_record("voice-b", name="Bravo"))

    rows = db.list_voices(1)
    ids = {row["voice_id"] for row in rows}
    assert ids == {"voice-a", "voice-b"}

    fetched = db.get_voice(1, "voice-a")
    assert fetched is not None
    assert fetched["name"] == "Alpha"

    db.replace_user_voices(
        1,
        [
            _voice_record("voice-b", name="Bravo-updated"),
            _voice_record("voice-c", name="Charlie"),
        ],
    )
    replaced_ids = {row["voice_id"] for row in db.list_voices(1)}
    assert replaced_ids == {"voice-b", "voice-c"}
    assert db.get_voice(1, "voice-a") is None
    assert db.get_voice(1, "voice-b")["name"] == "Bravo-updated"

    assert db.delete_voice(1, "voice-c") is True
    assert db.delete_voice(1, "voice-c") is False
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT datetime(updated_at) IS NOT NULL FROM voice_registry").fetchall() == [(1,)]


@pytest.fixture
def legacy_registry_path(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_db_base_dir",
        lambda *args, **kwargs: tmp_path,
        raising=True,
    )
    db_path = DatabasePaths.get_user_voice_registry_db_path(17)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE voice_registry (
                user_id INTEGER NOT NULL,
                voice_id TEXT NOT NULL,
                name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                format TEXT NOT NULL,
                duration REAL NOT NULL DEFAULT 0,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                provider TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, voice_id)
            )
            """
        )
    return db_path


def test_voice_registry_db_migrates_legacy_schema(legacy_registry_path):
    db = VoiceRegistryDB(legacy_registry_path)
    db.upsert_voice(2, _voice_record("legacy-voice", name="Legacy"))
    row = db.get_voice(2, "legacy-voice")
    assert row is not None
    assert row["description"] == "description-legacy-voice"
    assert row["file_hash"] == "hash-legacy-voice"


@pytest.fixture
def populated_registry(legacy_registry_path) -> Path:
    with sqlite3.connect(legacy_registry_path) as conn:
        conn.executemany(
            "INSERT INTO voice_registry "
            "(user_id, voice_id, name, file_path, format, duration, size_bytes, provider, created_at) "
            "VALUES (?, 'shared', ?, ?, 'wav', 2.5, 640, 'chatterbox', ?)",
            [
                (17, "Archive", "processed/shared.wav", "2003-01-02T03:04:05.123456+00:00"),
                (23, "Other voice", "processed/other.wav", "2004-02-03 04:05:06"),
            ],
        )
    return legacy_registry_path


@pytest.mark.parametrize("existing_metadata", [False, True], ids=["original", "partial"])
def test_populated_upgrade_preserves_voices_and_timestamps_on_reopen(populated_registry, existing_metadata):
    if existing_metadata:
        with sqlite3.connect(populated_registry) as conn:
            conn.execute("ALTER TABLE voice_registry ADD COLUMN description TEXT")
            conn.execute("ALTER TABLE voice_registry ADD COLUMN sample_rate INTEGER")
            conn.execute("ALTER TABLE voice_registry ADD COLUMN file_hash TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "UPDATE voice_registry SET description = 'Historical notes', sample_rate = 16000, "
                "file_hash = 'archive-hash' WHERE user_id = 17"
            )

    expected = {
        "voice_id": "shared",
        "name": "Archive",
        "description": "Historical notes" if existing_metadata else None,
        "file_path": "processed/shared.wav",
        "format": "wav",
        "duration": 2.5,
        "sample_rate": 16000 if existing_metadata else None,
        "size_bytes": 640,
        "provider": "chatterbox",
        "created_at": "2003-01-02T03:04:05.123456+00:00",
        "file_hash": "archive-hash" if existing_metadata else "",
    }
    registry = VoiceRegistryDB(populated_registry)
    assert registry.list_voices(17) == [expected]
    with sqlite3.connect(populated_registry) as conn:
        assert conn.execute("SELECT user_id, updated_at FROM voice_registry ORDER BY user_id").fetchall() == [
            (17, expected["created_at"]),
            (23, "2004-02-03 04:05:06"),
        ]
        conn.execute("UPDATE voice_registry SET updated_at = '2011-07-18 09:10:11' WHERE user_id = 23")
        before_upsert = conn.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]

    updated = {**expected, "name": "Restored", "sample_rate": 24000, "file_hash": "restored-hash"}
    registry.upsert_voice(17, updated)
    registry.upsert_voice(17, _voice_record("new-voice"))
    reopened = VoiceRegistryDB(populated_registry)
    assert reopened.get_voice(17, "shared") == updated
    assert reopened.get_voice(23, "shared")["name"] == "Other voice"
    with sqlite3.connect(populated_registry) as conn:
        assert conn.execute(
            "SELECT voice_id FROM voice_registry WHERE user_id = 17 "
            "AND updated_at BETWEEN ? AND CURRENT_TIMESTAMP ORDER BY voice_id",
            (before_upsert,),
        ).fetchall() == [("new-voice",), ("shared",)]
        assert conn.execute("SELECT updated_at FROM voice_registry WHERE user_id = 23").fetchone() == (
            "2011-07-18 09:10:11",
        )


def test_missing_historical_time_uses_database_time_for_backfill(populated_registry):
    with sqlite3.connect(populated_registry) as conn:
        conn.execute("UPDATE voice_registry SET created_at = '' WHERE user_id = 17")
        before_upgrade = conn.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]
    VoiceRegistryDB(populated_registry)
    with sqlite3.connect(populated_registry) as conn:
        assert conn.execute(
            "SELECT created_at, updated_at BETWEEN ? AND CURRENT_TIMESTAMP FROM voice_registry WHERE user_id = 17",
            (before_upgrade,),
        ).fetchone() == ("", 1)


@pytest.fixture(params=[False, True], ids=["unversioned", "version-1"])
def upgrade_candidate(populated_registry, request) -> Path:
    if request.param:
        with sqlite3.connect(populated_registry) as conn:
            conn.execute(
                "CREATE TABLE voice_registry_schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)"
            )
            conn.execute("INSERT INTO voice_registry_schema_version VALUES (1, 1)")
    return populated_registry


def test_independent_constructors_upgrade_one_populated_registry(upgrade_candidate):
    start = Barrier(4)

    def initialize():
        start.wait(timeout=10)
        return VoiceRegistryDB(upgrade_candidate).get_voice(17, "shared")["name"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        workers = [pool.submit(initialize) for _ in range(4)]
        assert [worker.result(timeout=15) for worker in workers] == ["Archive"] * 4


def test_current_registry_opens_for_read_while_another_connection_writes(populated_registry):
    VoiceRegistryDB(populated_registry)
    with sqlite3.connect(populated_registry) as writer:
        writer.execute("UPDATE voice_registry SET name = 'Pending' WHERE user_id = 17")
        reader = VoiceRegistryDB(populated_registry)
        assert reader.get_voice(17, "shared")["name"] == "Archive"
    assert reader.get_voice(17, "shared")["name"] == "Pending"


def test_failed_backfill_rolls_back_compat_columns_and_can_retry(upgrade_candidate):
    schema_query = "SELECT name, sql FROM sqlite_master ORDER BY name"
    with sqlite3.connect(upgrade_candidate) as conn:
        original_schema = conn.execute(schema_query).fetchall()
        conn.execute(
            "CREATE TRIGGER interrupt_backfill BEFORE UPDATE ON voice_registry "
            "BEGIN SELECT RAISE(ABORT, 'interrupted backfill'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="interrupted backfill"):
        VoiceRegistryDB(upgrade_candidate)
    with sqlite3.connect(upgrade_candidate) as conn:
        conn.execute("DROP TRIGGER interrupt_backfill")
        assert conn.execute(schema_query).fetchall() == original_schema
    assert VoiceRegistryDB(upgrade_candidate).get_voice(17, "shared")["name"] == "Archive"


@pytest.mark.asyncio
async def test_voice_manager_keeps_persisted_metadata_on_first_legacy_read(populated_registry, monkeypatch):
    monkeypatch.setenv("TTS_VOICE_REGISTRY_ENABLED", "1")
    manager = VoiceManager()
    (populated_registry.parent / "processed" / "shared.wav").write_bytes(b"sample")
    monkeypatch.setattr(manager, "_get_audio_duration", AsyncMock(return_value=2.5))

    voice = await manager.get_voice(17, "shared")
    assert voice is not None
    assert (voice.name, voice.provider, voice.created_at.isoformat()) == (
        "Archive",
        "chatterbox",
        "2003-01-02T03:04:05.123456+00:00",
    )
