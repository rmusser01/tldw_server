"""Entitlement behavior across processes and repository ownership."""

import ast
import re
import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_repo import (
    RateLimitConfigRepository,
    StoredRateLimitConfig,
)
from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter, UserTier

pytestmark = pytest.mark.unit


async def test_other_limiter_invalidates_applied_generation(tmp_path):
    path = str(tmp_path / "db")
    reader = UserRateLimiter(path)
    writer = UserRateLimiter(path)
    assert (await reader._get_user_config("7")).tier is UserTier.FREE
    assert await writer.upgrade_user_tier("7", UserTier.PREMIUM)
    assert (await reader._get_user_config("7")).tier is UserTier.PREMIUM


async def test_between_reserve_and_apply(tmp_path):
    path = str(tmp_path / "db")
    reader = UserRateLimiter(path)
    repo = RateLimitConfigRepository(path)
    await reader._get_user_config("7")
    n = repo.reserve("7")
    assert (await reader._get_user_config("7")).tier is UserTier.FREE
    repo.apply("7", n, StoredRateLimitConfig("premium", 1, 2, 3, 4, 5, None))
    assert (await reader._get_user_config("7")).tier is UserTier.PREMIUM
    Path(path).unlink()
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        await reader._get_user_config("7")


def test_all_config_dml_is_owned_by_repository():
    root = Path(__file__).resolve().parents[3] / "app"
    writers = set()
    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf8")
        if "user_rate_limits" not in source.lower():
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.strip() != "EXPLAIN UPDATE user_rate_limits SET tier = tier WHERE 0"
                and re.search(
                    r"(?i)\b(?:insert(?:\s+or\s+\w+)?\s+into|replace\s+into|update|delete\s+from)\s+[`\"]?user_rate_limits\b",
                    node.value,
                )
            ):
                writers.add(path.relative_to(root).as_posix())
    assert writers == {"core/DB_Management/evaluation_rate_limit_config_repo.py"}


async def test_abandoned_reservation_recovers_in_same_read(tmp_path, monkeypatch):
    path = str(tmp_path / "db")
    limiter = UserRateLimiter(path)
    repo = RateLimitConfigRepository(path)
    repo.reserve("7")
    ensure = limiter._gateway.ensure

    async def expire_after_first_check(*args):
        result = await ensure(*args)
        with sqlite3.connect(path) as c:
            c.execute("UPDATE user_rate_limit_config_generations SET reserved_until=0")
        return result

    monkeypatch.setattr(limiter._gateway, "ensure", expire_after_first_check)
    assert (await limiter._get_user_config("7")).tier is UserTier.FREE
