from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.exceptions import StorageError as AuthNZStorageError
from tldw_Server_API.app.core.Storage import generated_file_helpers


@pytest.mark.asyncio
async def test_vn_import_reuses_path_after_bytes_are_written_before_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker restart can find bytes written before the AuthNZ commit."""
    paths: list[str] = []

    class InterruptedStorageService:
        async def get_vn_generated_file(self, **_kwargs: Any) -> None:
            return None

        async def register_generated_file(self, **kwargs: Any) -> dict[str, Any]:
            await kwargs["prepare_vn_import_bytes"]()
            paths.append(kwargs["storage_path"])
            if len(paths) == 1:
                raise RuntimeError("worker stopped after writing bytes")
            return {"id": 17, "storage_path": paths[-1]}

    async def get_service() -> InterruptedStorageService:
        return InterruptedStorageService()

    async def no_process_cleanup(*_args: Any, **_kwargs: Any) -> None:
        pass

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", get_service)
    monkeypatch.setattr(generated_file_helpers, "_cleanup_unregistered_vn_file", no_process_cleanup)
    monkeypatch.setattr(generated_file_helpers.DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _: tmp_path))
    request = {
        "user_id": 5, "pack_id": 1, "item_id": 4, "asset_type": "sprite", "image_bytes": b"backup", "import_id": 23,
    }
    with pytest.raises(RuntimeError, match="stopped after writing bytes"):
        await generated_file_helpers.save_and_register_vn_asset_image(**request)
    (tmp_path / paths[0]).with_name(".vn_asset_4.png.abandoned.part").write_bytes(b"part")

    result = await generated_file_helpers.save_and_register_vn_asset_image(**request)

    assert paths == ["vn_assets/imports/23/vn_asset_4.png"] * 2
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == [tmp_path / paths[0]]
    assert (tmp_path / paths[0]).read_bytes() == b"backup"
    assert result["id"] == 17


@pytest.mark.asyncio
@pytest.mark.unit
async def test_vn_helper_resolves_replay_before_quota_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An existing replay bypasses quota admission without writing replacement bytes."""
    outputs_dir = tmp_path / "outputs"
    winning = outputs_dir / "vn_assets" / "winner.png"
    winning.parent.mkdir(parents=True)
    winning.write_bytes(b"winner")

    class FullStorageService:
        """Resolve committed bytes even when no additional quota is available."""

        async def get_vn_generated_file(self, *, user_id: int, source_ref: str) -> dict[str, Any]:
            """Return the winner before quota admission."""
            assert (user_id, source_ref) == (5, "vn_asset_item:4")
            return {"id": 17, "storage_path": "vn_assets/winner.png"}

        async def check_combined_quota(self, *_args: Any, **_kwargs: Any) -> None:
            """Reject new bytes in the full-quota scenario."""
            raise RuntimeError("quota denied")

    async def get_service() -> FullStorageService:
        """Return the replay-only fake storage service."""
        return FullStorageService()

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", get_service)
    monkeypatch.setattr(
        generated_file_helpers.DatabasePaths, "get_user_outputs_dir",
        staticmethod(lambda _user_id: outputs_dir),
    )
    record = await generated_file_helpers.save_and_register_vn_asset_image(
        user_id=5, pack_id=1, item_id=4, asset_type="sprite", image_bytes=b"replacement",
    )

    assert record["id"] == 17
    assert list(outputs_dir.rglob("*.png")) == [winning]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_vn_registration_collision_removes_losing_file_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove an unregistered losing attempt while retaining the winner's bytes."""
    outputs_dir = tmp_path / "outputs"
    winning = outputs_dir / "vn_assets" / "winner.png"
    winning.parent.mkdir(parents=True)
    winning.write_bytes(b"winner")

    class ExistingStorageService:
        """Return another writer's committed registration."""

        async def get_vn_generated_file(self, **_kwargs: Any) -> None:
            """Simulate no replay before a racing registration."""
            return None

        async def get_generated_files_repo(self) -> "ExistingStorageService":
            """Expose the lookup methods on this fake."""
            return self

        async def get_live_file_by_storage_path(self, **_kwargs: Any) -> None:
            """The losing path has no committed reference."""
            return None

        async def check_combined_quota(self, *_args: Any, **_kwargs: Any) -> tuple[bool, dict[str, Any]]:
            """Permit a new attempt before registration races."""
            return True, {}

        async def register_generated_file(self, **_kwargs: Any) -> dict[str, Any]:
            """Return the concurrent winner instead of the losing path."""
            return {"id": 17, "storage_path": "vn_assets/winner.png"}

    async def get_service() -> ExistingStorageService:
        """Return the racing storage double."""
        return ExistingStorageService()

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", get_service)
    monkeypatch.setattr(
        generated_file_helpers.DatabasePaths, "get_user_outputs_dir",
        staticmethod(lambda _user_id: outputs_dir),
    )
    record = await generated_file_helpers.save_and_register_vn_asset_image(
        user_id=5, pack_id=1, item_id=4, asset_type="sprite", image_bytes=b"loser",
    )

    assert record["id"] == 17
    assert list(outputs_dir.rglob("*.png")) == [winning]


def test_generate_filename_sanitizes_prefix_and_extension():
    filename = generated_file_helpers._generate_filename("voice/evil name..", "mp3../")
    assert "/" not in filename
    assert "\\" not in filename
    assert " " not in filename
    assert filename.endswith(".mp3")


def test_generated_file_size_guard_uses_authnz_storage_error():
    with pytest.raises(AuthNZStorageError, match="exceeds maximum allowed size"):
        generated_file_helpers._validate_generated_file_size(
            generated_file_helpers.MAX_GENERATED_FILE_SIZE_BYTES + 1
        )


@pytest.mark.asyncio
async def test_save_and_register_image_preflights_quota_before_writing(
    tmp_path,
    monkeypatch,
):
    outputs_dir = tmp_path / "outputs"

    class RejectingStorageService:
        def __init__(self):
            self.preflight_called = False
            self.register_called = False

        async def check_combined_quota(self, user_id, new_bytes, **kwargs):
            self.preflight_called = True
            assert user_id == 42
            assert new_bytes == len(b"image-bytes")
            raise RuntimeError("quota denied")

        async def register_generated_file(self, **kwargs):
            self.register_called = True
            raise AssertionError("registration should not run when quota preflight fails")

    service = RejectingStorageService()

    monkeypatch.setattr(
        generated_file_helpers.DatabasePaths,
        "get_user_outputs_dir",
        staticmethod(lambda _user_id: outputs_dir),
    )

    async def fake_get_storage_service():
        return service

    monkeypatch.setattr(
        generated_file_helpers,
        "get_storage_service",
        fake_get_storage_service,
    )

    with pytest.raises(RuntimeError, match="quota denied"):
        await generated_file_helpers.save_and_register_image(
            user_id=42,
            image_bytes=b"image-bytes",
            check_quota=True,
        )

    assert service.preflight_called is True
    assert service.register_called is False
    assert not outputs_dir.exists()


@pytest.mark.asyncio
async def test_save_and_register_image_uses_resolved_outputs_root_for_storage_path(
    tmp_path,
    monkeypatch,
):
    real_outputs_dir = tmp_path / "real_outputs"
    linked_outputs_dir = tmp_path / "linked_outputs"
    real_outputs_dir.mkdir()
    try:
        linked_outputs_dir.symlink_to(real_outputs_dir, target_is_directory=True)
    except OSError:
        pytest.skip("filesystem does not support directory symlinks")

    class RecordingStorageService:
        def __init__(self):
            self.kwargs = None

        async def check_combined_quota(self, user_id, new_bytes, **kwargs):
            _ = (user_id, new_bytes, kwargs)

        async def register_generated_file(self, **kwargs):
            self.kwargs = dict(kwargs)
            return {"storage_path": kwargs["storage_path"]}

    service = RecordingStorageService()

    monkeypatch.setattr(
        generated_file_helpers.DatabasePaths,
        "get_user_outputs_dir",
        staticmethod(lambda _user_id: linked_outputs_dir),
    )

    async def fake_get_storage_service():
        return service

    monkeypatch.setattr(
        generated_file_helpers,
        "get_storage_service",
        fake_get_storage_service,
    )

    record = await generated_file_helpers.save_and_register_image(
        user_id=42,
        image_bytes=b"image-bytes",
        check_quota=True,
    )

    assert service.kwargs is not None
    assert record["storage_path"] == service.kwargs["storage_path"]
    assert not record["storage_path"].startswith(str(tmp_path))
    assert (real_outputs_dir / record["storage_path"]).is_file()


@pytest.fixture
async def real_sqlite_storage_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Provision a real SQLite-backed StorageQuotaService for VN import lifecycle tests."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import (
        bootstrap_single_user_profile,
        setup_database,
    )
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
    from tldw_Server_API.app.services import storage_quota_service as sqs_module
    from tldw_Server_API.app.services.storage_quota_service import (
        StorageQuotaService,
        reset_storage_service,
    )

    owner_id = 1
    outputs_dir = tmp_path / "outputs"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", str(owner_id))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(
        generated_file_helpers.DatabasePaths,
        "get_user_outputs_dir",
        staticmethod(lambda _uid: outputs_dir),
    )
    monkeypatch.setattr(
        sqs_module.DatabasePaths,
        "get_user_outputs_dir",
        staticmethod(lambda _uid: outputs_dir),
    )
    reset_settings()
    await reset_storage_service()
    await reset_users_db()
    await reset_db_pool()
    try:
        assert await setup_database()
        await bootstrap_single_user_profile()
        pool = await get_db_pool()
        service = StorageQuotaService(pool)
        await service.initialize()
        owner_id = get_settings().SINGLE_USER_FIXED_ID

        async def _get_service() -> StorageQuotaService:
            return service

        monkeypatch.setattr(generated_file_helpers, "get_storage_service", _get_service)
        yield service, owner_id, outputs_dir
    finally:
        await reset_storage_service()
        await reset_users_db()
        await reset_db_pool()
        reset_settings()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_real_storage_register_vn_import_aborts_on_guard_and_quota_without_unregistered_bytes(
    real_sqlite_storage_service: tuple[Any, int, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real SQLite StorageQuotaService aborts before/after write on guard or quota failure."""
    from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, TransactionError
    from tldw_Server_API.app.services import storage_quota_service as sqs_module

    service, owner_id, outputs_dir = real_sqlite_storage_service
    repo = await service.get_generated_files_repo()

    # 1) publication_guard fails BEFORE prepare_vn_import_bytes: bytes are never written.
    prepared_before = []

    async def prepare_before() -> None:
        prepared_before.append(True)
        path = outputs_dir / "vn_assets/imports/10/vn_asset_101.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"should-not-exist")

    def fail_before() -> None:
        raise ValueError("import_journal_not_processing")

    with pytest.raises((ValueError, TransactionError)):
        await service.register_generated_file(
            user_id=owner_id,
            filename="vn_asset_101.png",
            storage_path="vn_assets/imports/10/vn_asset_101.png",
            file_category="image",
            source_feature="vn_assets",
            file_size_bytes=16,
            source_ref="vn_asset_item:101",
            check_quota=False,
            publication_guard=fail_before,
            prepare_vn_import_bytes=prepare_before,
        )

    assert prepared_before == []
    assert not (outputs_dir / "vn_assets/imports/10/vn_asset_101.png").exists()
    assert await repo.get_file_by_source_ref(
        user_id=owner_id, source_feature="vn_assets", source_ref="vn_asset_item:101",
    ) is None

    # 2) publication_guard fails AFTER prepare_vn_import_bytes: DB registration rolls back.
    guard_calls = 0

    def fail_after() -> None:
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls == 2:
            raise ValueError("import_journal_not_processing")

    with pytest.raises((ValueError, TransactionError)):
        await generated_file_helpers.save_and_register_vn_asset_image(
            user_id=owner_id,
            image_bytes=b"after-guard-bytes",
            pack_id=1,
            item_id=102,
            asset_type="sprite",
            import_id=10,
            publication_guard=fail_after,
            check_quota=False,
        )

    assert guard_calls == 2
    assert await repo.get_file_by_source_ref(
        user_id=owner_id, source_feature="vn_assets", source_ref="vn_asset_item:102",
    ) is None
    usage_after_guard = await service._get_user_storage_info(owner_id)
    assert float(usage_after_guard["storage_used_mb"]) == 0.0

    # 3) Quota exceeded: check_combined_quota rejects BEFORE prepare_vn_import_bytes writes bytes.
    monkeypatch.setattr(sqs_module, "usage_quotas_enabled", lambda: True)
    await service.set_user_quota(owner_id, 100)
    await service.update_usage(owner_id, 100 * 1024 * 1024, operation="add")
    quota_prepare_called = []

    async def prepare_on_quota() -> None:
        quota_prepare_called.append(True)
        path = outputs_dir / "vn_assets/imports/10/vn_asset_103.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"quota-exceeded")

    with pytest.raises(QuotaExceededError):
        await service.register_generated_file(
            user_id=owner_id,
            filename="vn_asset_103.png",
            storage_path="vn_assets/imports/10/vn_asset_103.png",
            file_category="image",
            source_feature="vn_assets",
            file_size_bytes=1024,
            source_ref="vn_asset_item:103",
            check_quota=True,
            prepare_vn_import_bytes=prepare_on_quota,
        )

    assert quota_prepare_called == []
    assert not (outputs_dir / "vn_assets/imports/10/vn_asset_103.png").exists()
    assert await repo.get_file_by_source_ref(
        user_id=owner_id, source_feature="vn_assets", source_ref="vn_asset_item:103",
    ) is None


@pytest.mark.asyncio
@pytest.mark.integration
async def test_real_storage_discard_vn_import_file_locks_quota_decrements_usage_and_guards_refs(
    real_sqlite_storage_service: tuple[Any, int, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real SQLite discard_vn_import_file locks quota scopes, removes row/usage/bytes, and rejects bad refs."""
    import threading

    from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo

    service, owner_id, outputs_dir = real_sqlite_storage_service
    repo = await service.get_generated_files_repo()

    payload = b"x" * (2 * 1024 * 1024)  # 2 MiB for clear MB usage verification
    record = await generated_file_helpers.save_and_register_vn_asset_image(
        user_id=owner_id,
        image_bytes=payload,
        pack_id=1,
        item_id=201,
        asset_type="sprite",
        import_id=77,
        check_quota=False,
    )
    storage_path = record["storage_path"]
    file_path = outputs_dir / storage_path
    assert file_path.is_file()
    usage_before = float((await service._get_user_storage_info(owner_id))["storage_used_mb"])
    assert usage_before == pytest.approx(2.0, abs=0.01)

    # Mismatched storage_path must be rejected without touching DB or disk bytes.
    with pytest.raises(AuthNZStorageError, match="VN import file registration changed"):
        await service.discard_vn_import_file(
            user_id=owner_id,
            source_ref="vn_asset_item:201",
            storage_path="vn_assets/imports/77/vn_asset_999.png",
            require_owned_file=lambda _rec: None,
            remove_bytes=lambda: file_path.unlink(missing_ok=True),
        )
    assert file_path.is_file()
    assert await repo.get_file_by_id(int(record["id"])) is not None

    # Spy on lock_quota_scopes + hard_delete_file order, and verify remove_bytes runs off event-loop thread.
    events: list[str] = []
    orig_lock = AuthnzGeneratedFilesRepo.lock_quota_scopes
    orig_hard_delete = AuthnzGeneratedFilesRepo.hard_delete_file
    loop_thread_id = threading.get_ident()
    remove_thread_ids: list[int] = []

    async def tracked_lock(self: AuthnzGeneratedFilesRepo, **kwargs: Any) -> None:
        events.append(f"lock:{kwargs['user_id']}")
        await orig_lock(self, **kwargs)

    async def tracked_hard_delete(self: AuthnzGeneratedFilesRepo, file_id: int) -> bool:
        events.append(f"delete:{file_id}")
        return await orig_hard_delete(self, file_id)

    monkeypatch.setattr(AuthnzGeneratedFilesRepo, "lock_quota_scopes", tracked_lock)
    monkeypatch.setattr(AuthnzGeneratedFilesRepo, "hard_delete_file", tracked_hard_delete)

    def remove_bytes() -> None:
        remove_thread_ids.append(threading.get_ident())
        file_path.unlink(missing_ok=True)

    async def require_owned_file(locked_record: dict[str, Any]) -> None:
        events.append(f"verified:{locked_record['id']}")

    discarded_id = await service.discard_vn_import_file(
        user_id=owner_id,
        source_ref="vn_asset_item:201",
        storage_path=storage_path,
        require_owned_file=require_owned_file,
        remove_bytes=remove_bytes,
    )

    assert discarded_id == int(record["id"])
    assert events == [f"lock:{owner_id}", f"verified:{record['id']}", f"delete:{record['id']}"]
    assert remove_thread_ids and remove_thread_ids[0] != loop_thread_id
    assert not file_path.exists()
    assert await repo.get_file_by_id(int(record["id"])) is None
    usage_after = float((await service._get_user_storage_info(owner_id))["storage_used_mb"])
    assert usage_after == pytest.approx(0.0, abs=0.01)

    # Still-referenced storage_path (another live file points at the same path) must reject and preserve bytes.
    shared_path = "vn_assets/imports/77/vn_asset_202.png"
    shared_file = outputs_dir / shared_path
    shared_file.parent.mkdir(parents=True, exist_ok=True)
    shared_file.write_bytes(b"shared-live-bytes")
    await repo.create_file(
        user_id=owner_id,
        filename="vn_asset_202.png",
        storage_path=shared_path,
        file_category="image",
        source_feature="image_gen",
        file_size_bytes=len(b"shared-live-bytes"),
        source_ref="other_ref:202",
    )

    with pytest.raises(AuthNZStorageError, match="VN import file storage is still referenced"):
        await service.discard_vn_import_file(
            user_id=owner_id,
            source_ref="vn_asset_item:202",
            storage_path=shared_path,
            require_owned_file=lambda _rec: None,
            remove_bytes=lambda: shared_file.unlink(missing_ok=True),
        )
    assert shared_file.is_file()
