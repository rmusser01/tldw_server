"""Check owner conditions against both AuthNZ backends."""

from pathlib import Path

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime
from tldw_Server_API.tests.AuthNZ.integration.test_vn_generated_file_idempotency import _vn_runtime_env

SCRIPT = r"""
import asyncio
import json

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database, bootstrap_single_user_profile
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings


async def main():
    try:
        assert await setup_database()
        await bootstrap_single_user_profile()
        repo = AuthnzGeneratedFilesRepo(await get_db_pool())
        owner = int(get_settings().SINGLE_USER_FIXED_ID)
        entry = await repo.create_file(
            user_id=owner, filename="photo.png", storage_path="vn_assets/photo.png",
            file_category="image", source_feature="vn_assets", source_ref="vn_asset_item:98",
            file_size_bytes=3,
        )
        fid = entry["id"]
        assert await repo.bulk_move_to_folder([fid], "other", user_id=owner+1) == 0
        assert await repo.update_file(fid, user_id=owner+1, folder_tag="other") is None
        assert await repo.update_file(fid, user_id=owner+1) is None
        assert not (await repo.get_file_by_id(fid))["folder_tag"]
        assert await repo.bulk_move_to_folder([fid], "owner", user_id=owner) == 1
        assert (await repo.update_file(fid, user_id=owner))["folder_tag"] == "owner"
        assert (await repo.update_file(fid, user_id=owner, folder_tag="ok"))["folder_tag"] == "ok"
        print("RUNTIME_RESULT=" + json.dumps({"isolated": True}))
    finally:
        await reset_db_pool()


asyncio.run(main())
"""


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_generated_file_mutations_are_owner_bound(tmp_path: Path, request: pytest.FixtureRequest, backend: str):
    env = _vn_runtime_env(tmp_path, request, backend)
    assert _run_runtime(tmp_path, env, SCRIPT) == {"isolated": True}
