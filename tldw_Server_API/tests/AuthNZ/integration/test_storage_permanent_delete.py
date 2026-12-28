"""Permanent storage deletion through mounted routes, a real database and real files."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal, get_request_user
from tldw_Server_API.app.api.v1.endpoints import storage, storage_trash, storage_user_files
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import RETENTION_POLICY_PURGE_PENDING
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.services import storage_cleanup_service
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
ROOT = "/api/v1/storage"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def purge_pool(request, tmp_path):
    if request.param == "postgres":
        return request.getfixturevalue("test_db_pool")
    return DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))


@pytest.fixture
async def files(purge_pool, tmp_path, monkeypatch):
    """Register bytes and exercise the real service with an authenticated owner."""
    pool = purge_pool
    sqlite = pool.pool is None
    if sqlite:
        await pool.initialize()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    service = StorageQuotaService(pool)
    owner = await new_quota_user(pool)
    other = await new_quota_user(pool)
    orgs = AuthnzOrgsTeamsRepo(pool)
    org = await orgs.create_organization(name="output owner")
    team = await orgs.create_team(org_id=org["id"], name="output team")
    quotas = await service.get_storage_quotas_repo()
    await quotas.upsert_org_quota(org["id"], quota_mb=100)
    await quotas.upsert_team_quota(team["id"], quota_mb=100)
    app = FastAPI()
    app.include_router(storage.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=owner)
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=owner)
    app.dependency_overrides[storage_user_files._get_storage_service] = lambda: service
    app.dependency_overrides[storage_trash._get_storage_service] = lambda: service
    history = []
    monkeypatch.setattr(
        storage_cleanup_service, "_mark_tts_history_artifact_deleted", lambda user, fid: history.append((user, fid))
    )

    async def register(path, category="image", *, user=owner, voice=False):
        root = DatabasePaths.get_user_voices_dir(user) if voice else DatabasePaths.get_user_outputs_dir(user)
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"data")
        record = await service.register_generated_file(
            user_id=user,
            filename=target.name,
            storage_path=path,
            file_category=category,
            source_feature="image_gen",
            org_id=org["id"],
            team_id=team["id"],
            file_size_bytes=4,
            check_quota=False,
        )
        return record["id"], target

    async def balances():
        user = await pool.fetchval("SELECT storage_used_mb FROM users WHERE id = ?", owner)
        org_usage = await quotas.get_org_quota(org["id"])
        team_usage = await quotas.get_team_quota(team["id"])
        return tuple(amount * 1048576 for amount in (user, org_usage["used_mb"], team_usage["used_mb"]))

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield SimpleNamespace(
                client=client,
                service=service,
                register=register,
                balances=balances,
                history=history,
                owner=owner,
                other=other,
                repo=await service.get_generated_files_repo(),
            )
    finally:
        if sqlite:
            await pool.close()


async def test_soft_restore_and_trash_purge(files):
    fid, path = await files.register("audio/render.wav", "tts_audio")
    assert (await files.client.delete(f"{ROOT}/trash/{fid}")).status_code == 400
    assert (await files.client.delete(f"{ROOT}/files/{fid}")).status_code == 200
    assert path.read_bytes() == b"data" and not files.history
    assert await files.balances() == (0, 0, 0)
    assert (await files.client.post(f"{ROOT}/trash/restore/{fid}")).status_code == 200
    assert await files.balances() == (4, 4, 4)
    assert (await files.client.delete(f"{ROOT}/files/{fid}")).status_code == 200
    await files.register("keep.png")
    response = await files.client.delete(f"{ROOT}/trash/{fid}")
    assert response.json() == {"success": True, "file_id": fid}
    assert not path.exists() and await files.repo.get_file_by_id(fid) is None
    assert await files.balances() == (4, 4, 4)
    assert files.history == [(files.owner, fid)]


async def test_hard_delete_owner_preflight_and_byte_roots(files):
    fid, image = await files.register("images/sample.png")
    foreign, private = await files.register("images/sample.png", user=files.other)
    bulk = f"{ROOT}/files/bulk-delete"
    assert (await files.client.delete(f"{ROOT}/files/{foreign}?hard_delete=true")).status_code == 403
    assert (await files.client.delete(f"{ROOT}/trash/{foreign}")).status_code == 403
    response = await files.client.post(bulk, json={"file_ids": [fid, foreign], "hard_delete": True})
    assert response.status_code == 403 and image.exists() and private.exists()
    assert (await files.client.delete(f"{ROOT}/files/{fid}?hard_delete=true")).status_code == 200
    assert not image.exists() and private.read_bytes() == b"data"

    voice, recording = await files.register("processed/voice.wav", "voice_clone", voice=True)
    clone, sample = await files.register("voice_clones/example.wav", "voice_clone")
    sheet, workbook = await files.register("sheets/data.xlsx", "spreadsheet")
    shadow = DatabasePaths.get_user_voices_dir(files.owner) / "voice_clones/example.wav"
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_bytes(b"keep")
    assert (await files.client.delete(f"{ROOT}/files/{sheet}")).status_code == 200
    response = await files.client.post(bulk, json={"file_ids": [voice, clone, sheet, sheet], "hard_delete": True})
    assert response.json()["deleted_count"] == 3
    assert not any(path.exists() for path in (recording, sample, workbook))
    assert shadow.read_bytes() == b"keep"
    assert await files.balances() == (0, 4, 4)


async def test_temporary_unlink_error_retains_tombstone_and_retries_once(files, monkeypatch):
    fid, target = await files.register("audio/failure.wav", "tts_audio")
    original = Path.unlink

    def deny(path, *args, **kwargs):
        if path == target:
            raise PermissionError("private path")
        return original(path, *args, **kwargs)

    url = f"{ROOT}/files/{fid}?hard_delete=true"
    with monkeypatch.context() as denial:
        denial.setattr(Path, "unlink", deny)
        response = await files.client.delete(url)
    assert response.status_code == 500 and "private path" not in response.text
    assert await files.repo.get_file_by_id(fid) and target.exists()
    assert await files.balances() == (0, 0, 0) and not files.history
    assert (await files.client.delete(url)).status_code == 200
    assert not target.exists() and await files.balances() == (0, 0, 0)
    assert (await files.client.delete(url)).status_code == 404
    assert files.history == [(files.owner, fid)]


async def test_hard_delete_rejects_redirected_file(files):
    fid, target = await files.register("images/link.png")
    _, outside = await files.register("images/outside.png", user=files.other)
    target.unlink()
    target.symlink_to(outside)
    url = f"{ROOT}/files/{fid}?hard_delete=true"
    assert (await files.client.delete(url)).status_code == 500
    assert await files.repo.get_file_by_id(fid) and outside.read_bytes() == b"data"
    target.unlink()
    assert (await files.client.delete(url)).status_code == 200
    assert await files.balances() == (0, 4, 4)


@pytest.mark.parametrize("first_path,second_path,trash", [
    ("images/shared.png", "images/shared.png", False),
    ("images/shared.png", "images/./shared.png", False),
    ("images/shared.png", "images//shared.png", True),
    ("./images/shared.png", "images/shared.png", False),
])
async def test_permanent_delete_preserves_equivalent_path(files, first_path: str, second_path: str, trash: bool) -> None:
    """Both live and restorable registrations retain bytes until the last alias is purged."""
    first, target = await files.register(first_path)
    second, same = await files.register(second_path)
    assert first != second and target == same
    if trash:
        assert (await files.client.delete(f"{ROOT}/files/{second}")).status_code == 200
    assert (await files.client.delete(f"{ROOT}/files/{first}?hard_delete=true")).status_code == 200
    assert target.read_bytes() == b"data"
    last = f"{ROOT}/trash/{second}" if trash else f"{ROOT}/files/{second}?hard_delete=true"
    assert (await files.client.delete(last)).status_code == 200
    assert not target.exists()


@pytest.mark.parametrize("first_path,second_path", [
    ("images/sample.png", "IMAGES/SAMPLE.png"),
    ("images/café.png", "images/café.png"),
])
async def test_purge_honors_filesystem_name_rules(files, first_path: str, second_path: str) -> None:
    """Protect case and composition aliases on folded filesystems, but unlink distinct files on case-sensitive ones."""
    first, target = await files.register(first_path)
    second, remaining = await files.register(second_path)
    aliases = target.samefile(remaining)
    assert (await files.client.delete(f"{ROOT}/files/{first}?hard_delete=true")).status_code == 200
    assert remaining.read_bytes() == b"data"
    assert target.exists() == aliases
    assert (await files.client.delete(f"{ROOT}/files/{second}?hard_delete=true")).status_code == 200
    assert not remaining.exists()


async def test_purge_keeps_equal_names_in_distinct_storage_roots_independent(files) -> None:
    """The same relative path in voices and outputs describes two different files."""
    first, output = await files.register("processed/sample.wav", "tts_audio")
    _, voice = await files.register("processed/./sample.wav", "voice_clone", voice=True)
    assert (await files.client.delete(f"{ROOT}/files/{first}?hard_delete=true")).status_code == 200
    assert not output.exists()
    assert voice.read_bytes() == b"data"


async def _expire(files, file_id: int, hours: int = -1) -> None:
    """Move one registration's deadline through the repository's own date handling."""
    await files.repo.update_file(
        file_id, user_id=files.owner, expires_at=datetime.now(timezone.utc) + timedelta(hours=hours)
    )


@pytest.mark.parametrize("trash", [False, True], ids=["active", "restorable"])
async def test_expiry_keeps_bytes_another_registration_uses(files, trash: bool) -> None:
    """Automatic expiry retires only its own record while the file is still referenced."""
    expired, target = await files.register("images/shared.png")
    kept, _ = await files.register("images/./shared.png")
    if trash:
        assert (await files.client.delete(f"{ROOT}/files/{kept}")).status_code == 200
    await _expire(files, expired)
    assert await storage_cleanup_service.cleanup_expired_files(files.service, files.repo) == 1
    assert await files.repo.get_file_by_id(expired) is None
    assert target.read_bytes() == b"data"
    assert await files.balances() == ((0, 0, 0) if trash else (4, 4, 4))
    if trash:
        assert (await files.client.post(f"{ROOT}/trash/restore/{kept}")).status_code == 200
    await _expire(files, kept)
    assert await storage_cleanup_service.cleanup_expired_files(files.service, files.repo) == 1
    assert not target.exists() and await files.balances() == (0, 0, 0)


async def test_failed_expiry_waits_in_trash_without_stopping_the_others(files, monkeypatch) -> None:
    """A file that can't be removed is charged back once and doesn't hold up the next one."""
    stuck, target = await files.register("audio/stuck.wav", "tts_audio")
    other, removed = await files.register("audio/other.wav", "tts_audio")
    await _expire(files, stuck, hours=-2)
    await _expire(files, other)
    original = Path.unlink

    def deny(path, *args, **kwargs):
        """Refuse only the first file."""
        if path == target:
            raise PermissionError("private path")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as denial:
        denial.setattr(Path, "unlink", deny)
        assert await storage_cleanup_service.cleanup_expired_files(files.service, files.repo) == 1
    record = await files.repo.get_file_by_id(stuck)
    assert record["is_deleted"] and record["retention_policy"] == RETENTION_POLICY_PURGE_PENDING
    assert target.exists() and not removed.exists() and files.history == [(files.owner, other)]
    assert await files.balances() == (0, 0, 0)
    assert (await files.client.delete(f"{ROOT}/trash/{stuck}")).status_code == 200
    assert not target.exists() and await files.balances() == (0, 0, 0)


@pytest.mark.parametrize("change", ["extended", "trashed"])
async def test_expiry_rechecks_the_file_it_selected(files, monkeypatch, change: str) -> None:
    """A file its owner keeps or trashes after the scan is no longer due for removal."""
    fid, target = await files.register("audio/late.wav", "tts_audio")
    await _expire(files, fid)
    scan = files.repo.get_expired_files

    async def scan_then_change(limit: int = 100):
        """Change the selected file between the scan and its removal."""
        selected = await scan(limit=limit)
        if change == "extended":
            await _expire(files, fid, hours=48)
        else:
            await files.service.unregister_generated_file(fid)
        return selected

    monkeypatch.setattr(files.repo, "get_expired_files", scan_then_change)
    assert await storage_cleanup_service.cleanup_expired_files(files.service, files.repo) == 0
    assert target.read_bytes() == b"data" and not files.history
    record = await files.repo.get_file_by_id(fid)
    assert bool(record["is_deleted"]) is (change == "trashed")
    assert record["retention_policy"] != RETENTION_POLICY_PURGE_PENDING


async def test_shared_path_survives_until_final_delete(files):
    first, target = await files.register("images/shared.png")
    second, _ = await files.register("images/shared.png")
    assert (await files.client.delete(f"{ROOT}/files/{second}")).status_code == 200
    assert (await files.client.delete(f"{ROOT}/files/{first}?hard_delete=true")).status_code == 200
    assert target.read_bytes() == b"data"
    assert (await files.client.delete(f"{ROOT}/trash/{second}")).status_code == 200
    assert not target.exists()


@pytest.mark.parametrize("cancel", [False, True], ids=["commit-error", "cancel"])
async def test_rollback_after_unlink_cannot_resurrect_missing_bytes(files, monkeypatch, cancel):
    fid, path = await files.register("audio/deferred.wav", "tts_audio")
    transaction = files.repo.db_pool.transaction

    @asynccontextmanager
    async def interrupt_commit(*args, **kwargs):
        async with transaction(*args, **kwargs) as conn:
            yield conn
            if not path.exists():
                if cancel:
                    raise asyncio.CancelledError
                raise OSError("late database failure")

    with monkeypatch.context() as failure:
        failure.setattr(files.repo.db_pool, "transaction", interrupt_commit)
        if cancel:
            selected = await files.repo.get_file_by_id(fid)
            with pytest.raises(asyncio.CancelledError):
                await files.service.purge_generated_files([selected])
        else:
            response = await files.client.delete(f"{ROOT}/files/{fid}?hard_delete=true")
            assert response.status_code == 500
    assert not path.exists()
    pending = await files.repo.get_file_by_id(fid)
    assert pending["is_deleted"] and pending["retention_policy"] == "purge_pending"
    assert not files.history
    assert await files.balances() == (0, 0, 0)
    patch = await files.client.patch(f"{ROOT}/files/{fid}", json={"retention_policy": "permanent"})
    assert patch.status_code == 409
    await files.repo.update_file(fid, user_id=files.owner, retention_policy="permanent")
    assert not await files.repo.restore_file(fid)
    assert (await files.client.post(f"{ROOT}/trash/restore/{fid}")).status_code == 409
    assert (await files.client.delete(f"{ROOT}/trash/{fid}")).status_code == 200
    assert files.history == [(files.owner, fid)] and await files.balances() == (0, 0, 0)


async def test_bulk_retry_does_not_repeat_tts_or_accounting(files, monkeypatch):
    first, audio = await files.register("audio/done.wav", "tts_audio")
    second, image = await files.register("images/later.png")
    original = Path.unlink

    def fail_second(path, *args, **kwargs):
        if path == image:
            raise PermissionError("temporary failure")
        return original(path, *args, **kwargs)

    url = f"{ROOT}/files/bulk-delete"
    request = {"file_ids": [first, second], "hard_delete": True}
    with monkeypatch.context() as failure:
        failure.setattr(Path, "unlink", fail_second)
        assert (await files.client.post(url, json=request)).status_code == 500
    assert not audio.exists() and image.exists()
    assert await files.balances() == (0, 0, 0)
    response = await files.client.post(url, json=request)
    assert response.json()["deleted_count"] == 1
    assert not image.exists() and files.history == [(files.owner, first)]
    assert await files.balances() == (0, 0, 0)
