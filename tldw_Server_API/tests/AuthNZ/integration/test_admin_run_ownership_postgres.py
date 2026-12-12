"""Check scoped history and delivery ownership on postgres."""

import pytest

from tldw_Server_API.tests.helpers.admin_run_contract import check_attempts, check_history, check_replay, check_upgrade

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_exact_domain_history_postgres(test_db_pool) -> None:
    await check_history(test_db_pool)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_completed_run_replay_postgres(test_db_pool, kind, monkeypatch) -> None:
    await check_replay(test_db_pool, kind, monkeypatch)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_run_attempt_ownership_postgres(test_db_pool, kind, tmp_path, monkeypatch) -> None:
    await check_attempts(test_db_pool, kind, tmp_path, monkeypatch)


async def test_ensure_upgrades_existing_runs_postgres(test_db_pool) -> None:
    await check_upgrade(test_db_pool)
