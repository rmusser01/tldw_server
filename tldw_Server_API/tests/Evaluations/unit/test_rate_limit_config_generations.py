"""Configuration tokens and complete state are one atomic storage boundary."""

import sqlite3
from dataclasses import FrozenInstanceError

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Evaluations import rate_limit_config_models as models

pytestmark = pytest.mark.unit


def test_canonical_config_is_immutable_and_compat_import_is_identical():
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import RateLimitConfig, UserTier

    assert RateLimitConfig is models.RateLimitConfig
    assert UserTier is models.UserTier
    config = RateLimitConfig.for_tier(UserTier.FREE)
    with pytest.raises(FrozenInstanceError):
        config.burst_size = 900


def test_applied_result_cannot_retain_mutable_config():
    config = models.RateLimitConfig.for_tier(models.UserTier.FREE)
    result = models.AppliedConfigWrite(generation=1, config=config)
    with pytest.raises(FrozenInstanceError):
        result.config.evaluations_per_day = 900


@pytest.fixture
def repo(tmp_path):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    return RateLimitConfigRepository(path)


def test_migration_backfills_existing_config_once_without_touching_values(tmp_path):
    from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import provision_config_generations
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE user_rate_limits(user_id TEXT PRIMARY KEY, tier TEXT)")
        conn.execute("INSERT INTO user_rate_limits VALUES('old','premium')")
        provision_config_generations(conn)
        assert conn.execute("SELECT * FROM user_rate_limit_config_generations").fetchall() == [("old", 0, 0)]
        conn.execute("UPDATE user_rate_limit_config_generations SET reserved_generation=9, applied_generation=7")
        provision_config_generations(conn)
        assert conn.execute("SELECT * FROM user_rate_limit_config_generations").fetchall() == [("old", 9, 7)]
        assert conn.execute("SELECT * FROM user_rate_limits").fetchall() == [("old", "premium")]
    with pytest.raises(models.ConfigStoreError):
        RateLimitConfigRepository(str(path)).verify_ready()


def test_startup_migration_leaves_absent_root_absent(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import (
        migrate_existing_config_generations,
    )

    base = tmp_path / "absent-users"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    migrate_existing_config_generations()
    assert not base.exists()


def test_startup_migration_rolls_back_incomplete_existing_store(tmp_path, monkeypatch):
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import (
        migrate_existing_config_generations,
    )

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "42" / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(sqlite3.OperationalError):
        migrate_existing_config_generations()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []


@pytest.mark.parametrize("linked", ["user", "store_directory", "store_file"])
def test_startup_migration_rejects_linked_store_before_any_external_write(tmp_path, monkeypatch, linked):
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import (
        migrate_existing_config_generations,
    )

    base, outside = tmp_path / "users", tmp_path / "outside"
    external_store = outside / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
    external_store.parent.mkdir(parents=True)
    with closing(sqlite3.connect(external_store)) as conn, conn:
        conn.execute("CREATE TABLE user_rate_limits(user_id TEXT PRIMARY KEY, tier TEXT)")
        conn.execute("INSERT INTO user_rate_limits VALUES ('42', 'premium')")
    before = external_store.read_bytes()
    base.mkdir()
    user = base / "42"
    if linked == "user":
        user.symlink_to(outside, target_is_directory=True)
    elif linked == "store_directory":
        user.mkdir()
        (user / DatabasePaths.EVALUATIONS_SUBDIR).symlink_to(external_store.parent, target_is_directory=True)
    else:
        (user / DatabasePaths.EVALUATIONS_SUBDIR).mkdir(parents=True)
        (user / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME).symlink_to(external_store)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    with pytest.raises(ValueError):
        migrate_existing_config_generations()
    assert external_store.read_bytes() == before


def test_startup_migration_never_resets_reserved_or_applied_generations(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import (
        migrate_existing_config_generations,
    )
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "42" / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
    path.parent.mkdir(parents=True)
    UserRateLimiter(str(path))
    store = RateLimitConfigRepository(str(path))
    config = models.RateLimitConfig.for_tier(models.UserTier.PREMIUM)
    store.apply(store.reserve("42", ()), intent="tier", config=config)
    store.reserve("42", ())
    before = store.read("42")
    assert (before.reserved_generation, before.applied_generation) == (2, 1)
    migrate_existing_config_generations()
    assert store.read("42") == before


def test_reservation_never_creates_phantom_config_and_increases_monotonically(repo):
    one = repo.reserve("new", ())
    two = repo.reserve("new", ())
    assert (one.generation, two.generation) == (1, 2)
    state = repo.read("new")
    assert state.config is None
    assert (state.reserved_generation, state.applied_generation) == (2, 0)


def test_ordered_changes_share_one_token_and_complete_atomic_write(repo):
    changes = (
        models.EvaluationLimitChange(field="evaluations_per_day", value=7),
        models.EvaluationLimitChange(field="total_tokens_per_day", value=99),
        models.EvaluationLimitChange(field="evaluations_per_day", value=3),
    )
    token = repo.reserve("user", changes)
    result = repo.apply(token, intent="limits", config=models.RateLimitConfig.for_tier(models.UserTier.FREE))
    assert result.generation == 1
    assert (result.config.evaluations_per_day, result.config.total_tokens_per_day) == (3, 99)
    state = repo.read("user")
    assert (state.reserved_generation, state.applied_generation) == (1, 1)
    assert state.config == result.config


def test_stale_or_replayed_token_is_not_success(repo):
    one = repo.reserve("user", ())
    two = repo.reserve("user", ())
    free = models.RateLimitConfig.for_tier(models.UserTier.FREE)
    with pytest.raises(models.StaleConfigWriteError):
        repo.apply(one, intent="tier", config=free)
    assert repo.read("user").config is None
    repo.apply(two, intent="tier", config=free)
    with pytest.raises(models.StaleConfigWriteError):
        repo.apply(two, intent="tier", config=free)


def test_apply_reloads_current_state_after_reservation(repo):
    initial = repo.reserve("user", ())
    repo.apply(initial, intent="tier", config=models.RateLimitConfig.for_tier(models.UserTier.PREMIUM))
    token = repo.reserve("user", (models.EvaluationLimitChange(field="burst_size", value=1),))
    state = repo.read("user")
    assert (state.reserved_generation, state.applied_generation) == (2, 1)
    assert state.config.tier is models.UserTier.PREMIUM
    result = repo.apply(token, intent="limits", config=models.RateLimitConfig.for_tier(models.UserTier.FREE))
    assert (result.config.tier, result.config.burst_size) == (models.UserTier.PREMIUM, 1)


def test_applied_advance_failure_rolls_back_complete_config(repo):
    token = repo.reserve("user", ())
    with sqlite3.connect(repo.db_path) as conn:
        conn.execute("""CREATE TRIGGER reject_applied BEFORE UPDATE OF applied_generation
            ON user_rate_limit_config_generations BEGIN SELECT RAISE(ABORT, 'private failure'); END""")
    with pytest.raises(models.ConfigStoreError) as caught:
        repo.apply(token, intent="tier", config=models.RateLimitConfig.for_tier(models.UserTier.PREMIUM))
    assert "private failure" not in str(caught.value)
    state = repo.read("user")
    assert state.config is None
    assert (state.reserved_generation, state.applied_generation) == (1, 0)


@pytest.mark.parametrize("intent", ["default", "expiry"])
def test_obsolete_automatic_observation_cannot_downgrade_upgrade(repo, intent):
    # Both automatic callers observed missing/expired before the upgrade reserved.
    tier = repo.reserve("user", ())
    repo.apply(tier, intent="tier", config=models.RateLimitConfig.for_tier(models.UserTier.PREMIUM))
    automatic = repo.reserve("user", ())
    repo.apply(automatic, intent=intent, config=models.RateLimitConfig.for_tier(models.UserTier.FREE))
    state = repo.read("user")
    assert state.config.tier is models.UserTier.PREMIUM
    assert state.applied_generation == 1


def test_metadata_constraints_reject_invalid_counter_states(repo):
    repo.reserve("user", ())
    with sqlite3.connect(repo.db_path) as conn:
        for reserved, applied in [(-1, 0), (1, -1), (1, 2)]:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "UPDATE user_rate_limit_config_generations SET reserved_generation=?, applied_generation=?",
                    (reserved, applied),
                )


def test_config_snapshot_and_generation_are_read_in_one_transaction(repo, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import rate_limit_config_repo as module

    token = repo.reserve("user", ())
    repo.apply(token, intent="tier", config=models.RateLimitConfig.for_tier(models.UserTier.FREE))
    original = module.sqlite3.connect
    upgraded = False

    class RacingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            nonlocal upgraded
            result = super().execute(sql, *args, **kwargs)
            if "SELECT" in sql and "user_rate_limit_config_generations" in sql and not upgraded:
                upgraded = True
                with original(repo.db_path) as writer:
                    writer.execute("UPDATE user_rate_limits SET tier='premium'")
                    writer.execute(
                        "UPDATE user_rate_limit_config_generations SET reserved_generation=2, applied_generation=2"
                    )
            return result

    def connect(*args, **kwargs):
        return original(*args, **kwargs, factory=RacingConnection)

    monkeypatch.setattr(module.sqlite3, "connect", connect)
    state = repo.read("user")
    assert (state.applied_generation, state.config.tier) in [(1, models.UserTier.FREE), (2, models.UserTier.PREMIUM)]


def test_exhausted_generation_fails_closed_instead_of_becoming_float(repo):
    repo.reserve("user", ())
    with sqlite3.connect(repo.db_path) as conn:
        conn.execute("UPDATE user_rate_limit_config_generations SET reserved_generation=9223372036854775807")
    with pytest.raises(models.ConfigStoreError):
        repo.reserve("user", ())
    assert repo.read("user").reserved_generation == 9223372036854775807


def test_reserved_changes_cannot_retain_mutable_container():
    changes = [models.EvaluationLimitChange(field="burst_size", value=3)]
    result = models.ReservedConfigWrite("user", 1, changes)
    changes.clear()
    assert len(result.changes) == 1
    assert isinstance(result.changes, tuple)


def test_config_rejects_mutable_numeric_values():
    with pytest.raises(ValueError):
        models.RateLimitConfig(models.UserTier.FREE, 10, 2, [], 1000, 5)


@pytest.mark.parametrize(
    "config,reserved,applied,expiry",
    [
        ({}, 1, 1, None),
        (None, -1, 0, None),
        (None, 1, 2, None),
        (None, 1.0, 1, None),
        (None, 1, 1, []),
    ],
)
def test_paired_snapshot_rejects_mutable_or_invalid_state(config, reserved, applied, expiry):
    with pytest.raises(ValueError):
        models.ConfigSnapshot(config, reserved, applied, expiry)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    st.lists(
        st.tuples(
            st.sampled_from(
                [
                    "evaluations_per_minute",
                    "batch_evaluations_per_minute",
                    "evaluations_per_day",
                    "total_tokens_per_day",
                    "burst_size",
                ]
            ),
            st.integers(min_value=0, max_value=100_000),
        ),
        max_size=20,
    )
)
def test_ordered_limit_batches_fold_last_wins_without_changing_other_fields(repo, updates):
    baseline = models.RateLimitConfig(models.UserTier.BASIC, 30, 5, 1000, 1_000_000, 10)
    initial = repo.reserve("property-user", ())
    repo.apply(initial, intent="tier", config=baseline)
    expected = {
        "evaluations_per_minute": 30,
        "batch_evaluations_per_minute": 5,
        "evaluations_per_day": 1000,
        "total_tokens_per_day": 1_000_000,
        "burst_size": 10,
    }
    changes = []
    for name, value in updates:
        changes.append(models.EvaluationLimitChange(field=name, value=value))
        expected[name] = value
    token = repo.reserve("property-user", tuple(changes))
    result = repo.apply(token, intent="limits", config=baseline)
    assert result.config.tier is models.UserTier.BASIC
    assert {name: getattr(result.config, name) for name in expected} == expected
    assert result.generation == initial.generation + 1
