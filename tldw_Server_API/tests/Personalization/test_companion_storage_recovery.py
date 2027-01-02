"""Exercise historical and current companion stores through real adapters."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import get_personalization_db_for_user
from tldw_Server_API.app.api.v1.endpoints import companion, personalization
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB, SemanticMemory
from tldw_Server_API.app.core.Personalization.companion_activity import record_companion_activity
from tldw_Server_API.app.core.Personalization.companion_context import load_companion_context
from tldw_Server_API.app.core.Personalization.companion_reflection_jobs import (
    COMPANION_REBUILD_JOB_TYPE,
    COMPANION_REFLECTION_JOB_TYPE,
    handle_companion_reflection_job,
)
from tldw_Server_API.app.core.Personalization.companion_user_ids import resolve_companion_storage_user_id

OWNER = "user@example.com"
HMAC32 = "1451295306"
SHA32 = "1671893078"
USER = User(id=OWNER, username="tester")


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(settings, "PERSONALIZATION_ENABLED", True, raising=False)


def _activity(source: str) -> dict:
    return {
        "user_id": OWNER,
        "event_type": "reading_item_saved",
        "source_type": "reading_item",
        "source_id": source,
        "surface": "api.reading",
        "dedupe_key": f"reading.save:{source}",
        "tags": ["research", "project-alpha"],
        "provenance": {"capture_mode": "explicit"},
        "metadata": {"title": f"Research {source}"},
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_text_owner_api_capture_rebuild_and_reflection() -> None:
    app = FastAPI()
    app.include_router(personalization.router, prefix="/personalization")
    app.include_router(companion.router, prefix="/companion")
    app.dependency_overrides[get_request_user] = lambda: USER

    with TestClient(app) as client:
        response = client.post("/personalization/opt-in", json={"enabled": True})
        assert response.status_code == 200, response.text  # nosec B101
        ids = {record_companion_activity(**_activity(source)) for source in ("one", "two")}
        assert None not in ids  # nosec B101
        assert set(load_companion_context(user_id=OWNER, query="research")["activity_ids"]) == ids  # nosec B101

        job = {"owner_user_id": OWNER, "payload": {"user_id": OWNER}}
        rebuild = await handle_companion_reflection_job(dict(job, job_type=COMPANION_REBUILD_JOB_TYPE))
        assert rebuild["rebuilt_counts"]["knowledge"] > 0  # nosec B101
        assert client.get("/companion/knowledge").json()["items"]  # nosec B101
        reflection = await handle_companion_reflection_job(dict(job, job_type=COMPANION_REFLECTION_JOB_TYPE))
        assert reflection["status"] == "completed"  # nosec B101
        detail = client.get(f"/companion/reflections/{reflection['reflection_id']}")
        assert detail.status_code == 200, detail.text  # nosec B101
        assert {row["id"] for row in detail.json()["activity_events"]} == ids  # nosec B101
        purged = client.post("/companion/purge", json={"scope": "reflections"})
        assert purged.status_code == 200, purged.text  # nosec B101
        assert purged.json()["deleted_counts"]["reflections"] >= 1  # nosec B101
        assert purged.json()["deleted_counts"]["notifications"] >= 1  # nosec B101


@pytest.mark.parametrize("preferred_exists", [False, True])
def test_split_legacy_files_recover_only_owner_and_never_replay_after_purge(preferred_exists: bool) -> None:
    hmac = PersonalizationDB.for_user(HMAC32)
    sha = PersonalizationDB.for_user(SHA32)
    for db in (hmac, sha):
        db.update_profile(OWNER, enabled=1)
    sha.update_profile(SHA32, enabled=1)
    sha.add_semantic_memory(SemanticMemory(user_id=SHA32, content="another owner"))
    sha.add_semantic_memory(SemanticMemory(user_id=OWNER, content="API memory"))
    event_id = hmac.insert_companion_activity_event(**_activity("worker"))
    if preferred_exists:
        PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))

    db = get_personalization_db_for_user(USER)
    assert db.get_or_create_profile(OWNER)["enabled"] == 1  # nosec B101
    assert db.get_companion_activity_event(OWNER, event_id) is not None  # nosec B101
    assert db.memory_counts(OWNER) == 1  # nosec B101
    assert db.list_profile_user_ids() == [OWNER]  # nosec B101
    assert db.memory_counts(SHA32) == 0  # nosec B101
    assert PersonalizationDB.for_user(SHA32).memory_counts(SHA32) == 1  # nosec B101

    db.purge_user(OWNER)
    db.update_profile(OWNER, enabled=1)
    reopened = get_personalization_db_for_user(USER)
    assert reopened.memory_counts(OWNER) == 0  # nosec B101
    assert reopened.get_companion_activity_event(OWNER, event_id) is None  # nosec B101


def test_preferred_opt_out_and_prior_purge_take_precedence_over_legacy() -> None:
    preferred = PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    preferred.update_profile(OWNER, enabled=1)
    preferred.purge_user(OWNER)
    legacy = PersonalizationDB.for_user(SHA32)
    legacy.update_profile(OWNER, enabled=1)
    legacy.add_semantic_memory(SemanticMemory(user_id=OWNER, content="deleted"))

    db = get_personalization_db_for_user(USER)
    assert db.get_or_create_profile(OWNER)["enabled"] == 0  # nosec B101
    db.update_profile(OWNER, enabled=1)
    assert get_personalization_db_for_user(USER).memory_counts(OWNER) == 0  # nosec B101


def test_consolidation_sees_only_one_target_for_split_owner() -> None:
    from tldw_Server_API.app.services.personalization_consolidation import PersonalizationConsolidationService

    for storage_id in (SHA32, HMAC32):
        db = PersonalizationDB.for_user(storage_id)
        db.update_profile(OWNER, enabled=1)
        db.insert_companion_activity_event(**_activity(storage_id))
    service = PersonalizationConsolidationService()
    assert [target.logical_user_id for target in service._enumerate_user_targets()] == [OWNER]  # nosec B101
    service._consolidate_user(OWNER)
    assert PersonalizationDB.for_user(HMAC32).list_companion_activity_events(OWNER)[1] == 2  # nosec B101


def test_reflection_rebuild_uses_same_collections_file_as_worker() -> None:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Personalization.companion_lifecycle import rebuild_companion_scope

    db = PersonalizationDB.for_user(SHA32)
    db.update_profile(OWNER, enabled=1)
    for source in ("one", "two"):
        db.insert_companion_activity_event(**_activity(source))
    result = rebuild_companion_scope(user_id=OWNER, scope="reflections")
    assert result["rebuilt_counts"]["reflections"] == 2  # nosec B101
    assert CollectionsDatabase.for_user(SHA32).list_user_notifications()  # nosec B101


def test_scheduler_reads_current_consent_when_legacy_directory_is_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_Server_API.app.services.companion_reflection_scheduler import _CompanionReflectionScheduler

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    preferred = resolve_companion_storage_user_id(OWNER)
    PersonalizationDB.for_user(SHA32).update_profile(OWNER, enabled=1)
    PersonalizationDB.for_user(preferred).update_profile(OWNER, enabled=0)
    original = Path.iterdir
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda base: iter((base / SHA32, base / preferred)) if base == tmp_path else original(base),
    )

    profiles = _CompanionReflectionScheduler()._iter_user_profiles()
    assert [(owner, profile["enabled"]) for owner, profile in profiles] == [(OWNER, 0)]  # nosec B101


def test_migration_failure_rolls_back_receipt_and_retries() -> None:
    import sqlite3

    legacy = PersonalizationDB.for_user(SHA32)
    legacy.update_profile(OWNER, enabled=1)
    legacy.add_semantic_memory(SemanticMemory(user_id=OWNER, content="recover me"))
    target = PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    with target.transaction() as conn:
        conn.execute("""CREATE TRIGGER reject_memory BEFORE INSERT ON semantic_memories
                        BEGIN SELECT RAISE(ABORT, 'interrupted import'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted import"):
        get_personalization_db_for_user(USER)
    assert target.list_profile_user_ids() == []  # nosec B101
    with target.transaction() as conn:
        conn.execute("DROP TRIGGER reject_memory")
    assert get_personalization_db_for_user(USER).memory_counts(OWNER) == 1  # nosec B101


def test_preferred_store_respects_deletions_after_an_earlier_legacy_import() -> None:
    sha = PersonalizationDB.for_user(SHA32)
    sha.update_profile(OWNER, enabled=1)
    memory_id = sha.add_semantic_memory(SemanticMemory(user_id=OWNER, content="removed"))
    PersonalizationDB.for_user(HMAC32).update_profile(OWNER, enabled=1)
    db = get_personalization_db_for_user(USER)
    assert db.delete_memory(memory_id, OWNER)  # nosec B101

    PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    assert get_personalization_db_for_user(USER).memory_counts(OWNER) == 0  # nosec B101


def test_numeric_account_keeps_its_directory_even_when_shared_with_a_legacy_text_owner(tmp_path: Path) -> None:
    legacy = PersonalizationDB.for_user(SHA32)
    legacy.update_profile(OWNER, enabled=1)
    legacy.add_semantic_memory(SemanticMemory(user_id=OWNER, content="text owner memory"))

    numeric = get_personalization_db_for_user(User(id=int(SHA32), username="numeric"))
    assert Path(numeric.db_path).parent == tmp_path / SHA32  # nosec B101
    assert numeric.memory_counts(SHA32) == 0  # nosec B101
    assert numeric.get_or_create_profile(SHA32)["enabled"] == 0  # nosec B101
    assert get_personalization_db_for_user(USER).memory_counts(OWNER) == 1  # nosec B101


@pytest.mark.parametrize("legacy_id", [HMAC32, SHA32])
def test_purge_blocks_recovery_from_offline_store_after_opt_in(legacy_id: str, tmp_path: Path) -> None:
    """A late legacy file must not undo a purge or replace fresh memories."""
    current = PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    current.update_profile(OWNER, enabled=1)
    legacy = PersonalizationDB.for_user(legacy_id)
    legacy.update_profile(OWNER, enabled=1)
    legacy.add_semantic_memory(SemanticMemory(user_id=OWNER, content="before purge"))
    folder = tmp_path / legacy_id
    offline = folder.rename(tmp_path / "offline")

    get_personalization_db_for_user(USER).purge_user(OWNER)
    reopened = get_personalization_db_for_user(USER)
    reopened.update_profile(OWNER, enabled=1)
    fresh_id = reopened.add_semantic_memory(SemanticMemory(user_id=OWNER, content="after opt-in"))
    offline.rename(folder)

    recovered = get_personalization_db_for_user(USER)
    assert recovered.get_memory(fresh_id, OWNER) is not None  # nosec B101
    assert recovered.memory_counts(OWNER) == 1  # nosec B101
    assert recovered.get_or_create_profile(OWNER)["enabled"] == 1  # nosec B101


@pytest.mark.parametrize(("purged_id", "offline_id"), [(HMAC32, SHA32), (SHA32, HMAC32)])
def test_imported_pre_upgrade_purge_survives_opt_in_and_late_recovery(
    purged_id: str, offline_id: str, tmp_path: Path
) -> None:
    """Old profiles recorded a purge only in purged_at, which opt-in clears."""
    stale = PersonalizationDB.for_user(offline_id)
    stale.add_semantic_memory(SemanticMemory(user_id=OWNER, content="before purge"))
    folder = tmp_path / offline_id
    offline = folder.rename(tmp_path / "offline")

    legacy = PersonalizationDB.for_user(purged_id)
    legacy.update_profile(OWNER, enabled=1)
    legacy.purge_user(OWNER)
    with legacy.transaction() as conn:
        conn.execute("DROP TABLE personalization_legacy_imports")
        conn.execute("DROP TABLE personalization_schema_migrations")

    preferred = PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    recovered = get_personalization_db_for_user(USER)
    assert recovered.db_path == preferred.db_path  # nosec B101  # pytest assertion
    assert recovered.get_or_create_profile(OWNER)["purged_at"]  # nosec B101  # pytest assertion
    recovered.update_profile(OWNER, enabled=1)
    fresh = recovered.add_semantic_memory(SemanticMemory(user_id=OWNER, content="after opt-in"))

    offline.rename(folder)
    reopened = get_personalization_db_for_user(USER)
    assert reopened.get_memory(fresh, OWNER) is not None  # nosec B101  # pytest assertion
    assert reopened.memory_counts(OWNER) == 1  # nosec B101  # pytest assertion


@pytest.mark.parametrize(("purged_id", "stale_id"), [(HMAC32, SHA32), (SHA32, HMAC32)])
@pytest.mark.parametrize("preferred_exists", [False, True])
def test_online_split_legacy_purge_never_resurrects_pre_purge_data(
    purged_id: str, stale_id: str, preferred_exists: bool
) -> None:
    """Simultaneous online legacy stores must honor a purge in either legacy location."""
    stale = PersonalizationDB.for_user(stale_id)
    stale.update_profile(OWNER, enabled=1)
    stale.add_semantic_memory(SemanticMemory(user_id=OWNER, content="before purge"))

    purged = PersonalizationDB.for_user(purged_id)
    purged.update_profile(OWNER, enabled=1)
    purged.purge_user(OWNER)
    with purged.transaction() as conn:
        conn.execute("DROP TABLE personalization_legacy_imports")
        conn.execute("DROP TABLE personalization_schema_migrations")

    if preferred_exists:
        PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))

    recovered = get_personalization_db_for_user(USER)
    profile = recovered.get_or_create_profile(OWNER)
    assert profile["purged_at"]  # nosec B101 -- pytest assertion
    assert profile["enabled"] == 0  # nosec B101 -- pytest assertion
    assert recovered.memory_counts(OWNER) == 0  # nosec B101 -- pytest assertion

    recovered.update_profile(OWNER, enabled=1)
    reopened = get_personalization_db_for_user(USER)
    assert reopened.memory_counts(OWNER) == 0  # nosec B101 -- pytest assertion


def test_post_purge_reoptin_on_sha32_never_resurrects_online_hmac32_into_preferred() -> None:
    """A SHA32 purge receipt survives re-opt-in and blocks stale HMAC32 rows when preferred opens."""
    stale = PersonalizationDB.for_user(HMAC32)
    stale.update_profile(OWNER, enabled=1)
    stale.add_semantic_memory(SemanticMemory(user_id=OWNER, content="before purge"))

    sha = PersonalizationDB.for_user(SHA32)
    sha.update_profile(OWNER, enabled=1)
    sha.purge_user(OWNER)
    sha.update_profile(OWNER, enabled=1)
    fresh_id = sha.add_semantic_memory(SemanticMemory(user_id=OWNER, content="after opt-in"))

    PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))
    recovered = get_personalization_db_for_user(USER)
    assert recovered.get_or_create_profile(OWNER)["enabled"] == 1  # nosec B101 -- pytest assertion
    assert recovered.get_memory(fresh_id, OWNER) is not None  # nosec B101 -- pytest assertion
    assert recovered.memory_counts(OWNER) == 1  # nosec B101 -- pytest assertion


@pytest.mark.parametrize("preferred_exists", [False, True])
def test_worker_stub_in_hmac32_does_not_overwrite_api_opt_in_in_sha32(preferred_exists: bool) -> None:
    """An empty default enabled=0 stub created by background workers must not clobber API opt-in."""
    hmac_db = PersonalizationDB.for_user(HMAC32)
    hmac_db.get_or_create_profile(OWNER)

    sha_db = PersonalizationDB.for_user(SHA32)
    sha_db.update_profile(OWNER, enabled=1, response_style="concise")
    sha_db.add_semantic_memory(SemanticMemory(user_id=OWNER, content="api preference memory"))

    if preferred_exists:
        PersonalizationDB.for_user(resolve_companion_storage_user_id(OWNER))

    recovered = get_personalization_db_for_user(USER)
    profile = recovered.get_or_create_profile(OWNER)
    assert profile["enabled"] == 1  # nosec B101 -- pytest assertion
    assert profile["response_style"] == "concise"  # nosec B101 -- pytest assertion
    assert recovered.memory_counts(OWNER) == 1  # nosec B101 -- pytest assertion
