"""Live writers, schema lifecycle, conditional intent and independent caches."""

import ast
import asyncio
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Evaluations import rate_limit_config_models as models
from tldw_Server_API.app.core.Evaluations.user_rate_limiter import RateLimitConfig, UserRateLimiter, UserTier

pytestmark = pytest.mark.unit


async def test_independent_cached_limiter_reloads_tightened_config(tmp_path):
    path = str(tmp_path / "limits.db")
    one, two = UserRateLimiter(path), UserRateLimiter(path)
    assert await one.upgrade_user_tier("user", UserTier.PREMIUM)
    assert (await two._get_user_config("user")).tier is UserTier.PREMIUM
    assert await one.upgrade_user_tier("user", UserTier.CUSTOM, custom_limits={"evaluations_per_day": 2})
    assert (await two._get_user_config("user")).evaluations_per_day == 2


async def test_cached_expiry_full_reset_persists_across_cold_reload(tmp_path):
    path = str(tmp_path / "limits.db")
    limiter = UserRateLimiter(path)
    expired = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert await limiter.upgrade_user_tier(
        "user", UserTier.PREMIUM, expires_at=expired, custom_limits={"burst_size": 888}
    )
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE user_rate_limits SET notes='preserve', max_cost_per_day=77")
    reset = await limiter._get_user_config("user")
    assert asdict(reset) == asdict(RateLimitConfig.for_tier(UserTier.FREE))
    cold = await UserRateLimiter(path)._get_user_config("user")
    assert cold == reset
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT expires_at, notes, max_cost_per_day FROM user_rate_limits").fetchone() == (
            None,
            "preserve",
            77,
        )
        assert conn.execute(
            "SELECT reserved_generation,applied_generation FROM user_rate_limit_config_generations"
        ).fetchone() == (2, 2)


async def test_cache_generation_read_failure_never_serves_stale_limits(tmp_path):
    path = str(tmp_path / "limits.db")
    limiter = UserRateLimiter(path)
    await limiter._get_user_config("user")
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE user_rate_limit_config_generations")
    with pytest.raises(models.ConfigStoreError):
        await limiter._get_user_config("user")
    assert "config_user" not in limiter._cache


async def test_success_evicts_local_cache_before_reporting(tmp_path):
    limiter = UserRateLimiter(str(tmp_path / "limits.db"))
    await limiter._get_user_config("user")
    assert "config_user" in limiter._cache
    result = await limiter.set_evaluation_limits(
        "user",
        (
            models.EvaluationLimitChange(field="evaluations_per_day", value=5),
            models.EvaluationLimitChange(field="evaluations_per_day", value=2),
        ),
    )
    assert result.generation == 2
    assert "config_user" not in limiter._cache
    assert (await limiter._get_user_config("user")).evaluations_per_day == 2


def test_runtime_operations_never_provision_missing_schema_or_file(tmp_path):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository

    missing = tmp_path / "missing.db"
    repo = RateLimitConfigRepository(str(missing))
    for operation in (repo.verify_ready, lambda: repo.read("user"), lambda: repo.reserve("user", ())):
        with pytest.raises(models.ConfigStoreError):
            operation()
    assert not missing.exists()
    with sqlite3.connect(missing) as conn:
        conn.execute("CREATE TABLE marker(value TEXT)")
    for operation in (repo.verify_ready, lambda: repo.read("user"), lambda: repo.reserve("user", ())):
        with pytest.raises(models.ConfigStoreError):
            operation()
    with sqlite3.connect(missing) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("marker",)]


def test_readonly_database_can_read_but_cannot_reserve(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import rate_limit_config_repo as module

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    repo = module.RateLimitConfigRepository(path)
    original = module.sqlite3.connect

    def readonly(database, **kwargs):
        return original(database.replace("mode=rw", "mode=ro"), **kwargs)

    monkeypatch.setattr(module.sqlite3, "connect", readonly)
    assert repo.read("user").config is None
    with pytest.raises(models.ConfigStoreError):
        repo.reserve("user", ())


def test_config_dml_only_lives_in_fenced_repository():
    root = Path(__file__).resolve().parents[3] / "app"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "rate_limit_config_repo.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            words = node.value.lower().split()
            if not words:
                continue
            target = None
            if words[0] == "update" and len(words) > 1:
                target = words[1]
            elif words[0] in {"insert", "replace"} and "into" in words[:-1]:
                target = words[words.index("into") + 1]
            elif words[0] == "delete" and "from" in words[:-1]:
                target = words[words.index("from") + 1]
            if target and target.split("(")[0].strip('"`[]') == "user_rate_limits":
                offenders.append(str(path.relative_to(root)))
    assert offenders == []


@pytest.mark.parametrize("expired", [False, True])
async def test_actual_automatic_read_race_preserves_newer_upgrade(tmp_path, monkeypatch, expired):
    path = str(tmp_path / "limits.db")
    automatic, admin = UserRateLimiter(path), UserRateLimiter(path)
    if expired:
        assert await admin.upgrade_user_tier(
            "user", UserTier.PREMIUM, expires_at=datetime.now(timezone.utc) - timedelta(days=1)
        )
    read = automatic._config_gateway.read
    raced = False

    async def read_then_upgrade(user_id):
        nonlocal raced
        state = await read(user_id)
        if not raced:
            raced = True
            assert await admin.upgrade_user_tier("user", UserTier.ENTERPRISE)
        return state

    monkeypatch.setattr(automatic._config_gateway, "read", read_then_upgrade)
    result = await automatic._get_user_config("user")
    assert result.tier is UserTier.ENTERPRISE
    assert result == await admin._get_user_config("user")


async def test_cached_config_expires_without_any_generation_change(tmp_path):
    limiter = UserRateLimiter(str(tmp_path / "limits.db"))
    expiry = datetime.now(timezone.utc) + timedelta(seconds=0.5)
    assert await limiter.upgrade_user_tier("user", UserTier.PREMIUM, expires_at=expiry)
    assert (await limiter._get_user_config("user")).tier is UserTier.PREMIUM
    async with asyncio.timeout(2):
        while datetime.now(timezone.utc) <= expiry:
            await asyncio.sleep(0.01)
    assert (await limiter._get_user_config("user")).tier is UserTier.FREE


async def test_concurrent_first_requests_converge_on_persisted_default(tmp_path):
    path = str(tmp_path / "limits.db")
    one, two = UserRateLimiter(path), UserRateLimiter(path)
    results = await asyncio.gather(one._get_user_config("new"), two._get_user_config("new"))
    assert results[0] == results[1]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM user_rate_limits").fetchone()[0] == 1


def test_fresh_and_legacy_evaluations_store_bootstrap_converge(tmp_path):
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.DB_Management.migrations_v5_unified_evaluations import migrate_to_unified_evaluations
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository

    for legacy in (False, True):
        path = str(tmp_path / ("legacy.db" if legacy else "fresh.db"))
        if legacy:
            assert migrate_to_unified_evaluations(path)
            with sqlite3.connect(path) as conn:
                conn.execute("INSERT INTO user_rate_limits(user_id, tier) VALUES('old','premium')")
        EvaluationsDatabase(path)
        repo = RateLimitConfigRepository(path)
        repo.verify_ready()
        if legacy:
            state = repo.read("old")
            assert (state.reserved_generation, state.applied_generation, state.config.tier) == (0, 0, UserTier.PREMIUM)
        else:
            assert repo.read("new").config is None


def test_runtime_callbacks_never_attempt_ddl(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import rate_limit_config_repo as module

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    original = module.sqlite3.connect
    ddl = []
    forbidden = {
        sqlite3.SQLITE_CREATE_TABLE,
        sqlite3.SQLITE_ALTER_TABLE,
        sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_CREATE_INDEX,
    }

    def authorize(action, *args):
        if action in forbidden:
            ddl.append(action)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def connect(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_authorizer(authorize)
        return conn

    monkeypatch.setattr(module.sqlite3, "connect", connect)
    repo = module.RateLimitConfigRepository(path)
    repo.verify_ready()
    token = repo.reserve("user", ())
    repo.apply(token, intent="default", config=RateLimitConfig.for_tier(UserTier.FREE))
    assert repo.read("user").applied_generation == 1
    assert ddl == []


async def test_unknown_custom_keys_and_failures_do_not_log_user_payload(tmp_path):
    from loguru import logger

    messages = []
    sink = logger.add(lambda message: messages.append(str(message)))
    try:
        limiter = UserRateLimiter(str(tmp_path / "limits.db"))
        assert await limiter.upgrade_user_tier(
            "private-user-marker", UserTier.CUSTOM, custom_limits={"private-config-marker": 7}
        )
    finally:
        logger.remove(sink)
    assert not any("private-user-marker" in message or "private-config-marker" in message for message in messages)


async def test_default_stale_reader_converges_when_winning_apply_was_still_pending(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigWriteGateway

    path = str(tmp_path / "limits.db")
    limiter = UserRateLimiter(path)
    gateway = limiter._config_gateway
    rival = ConfigWriteGateway(path, evict=lambda _uid: None)
    original_write, original_read = gateway.write, gateway.read
    winning = None
    reads = 0

    async def competing_write(user_id, **kwargs):
        nonlocal winning
        if winning is not None:
            return await original_write(user_id, **kwargs)
        older = await gateway.reserve(user_id, ())
        winning = await rival.reserve(user_id, ())
        return await gateway.apply(older, intent="default", config=RateLimitConfig.for_tier(UserTier.FREE))

    async def winning_apply_after_missing_read(user_id):
        nonlocal reads
        reads += 1
        state = await original_read(user_id)
        if reads == 2:
            assert state.config is None
            await rival.apply(winning, intent="default", config=RateLimitConfig.for_tier(UserTier.FREE))
        return state

    monkeypatch.setattr(gateway, "write", competing_write)
    monkeypatch.setattr(gateway, "read", winning_apply_after_missing_read)
    assert (await limiter._get_user_config("new")).tier is UserTier.FREE


async def test_custom_limits_cannot_change_explicit_tier_argument(tmp_path):
    limiter = UserRateLimiter(str(tmp_path / "limits.db"))
    assert await limiter.upgrade_user_tier("user", UserTier.BASIC, custom_limits={"tier": UserTier.PREMIUM})
    assert (await limiter._get_user_config("user")).tier is UserTier.BASIC
