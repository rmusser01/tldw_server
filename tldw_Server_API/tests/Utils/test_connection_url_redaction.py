"""Database and Redis passwords stay out of the log. Every password here is made up."""

import asyncio
import logging
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.AuthNZ import database, startup_integrity
from tldw_Server_API.app.core.AuthNZ import settings as authnz_settings
from tldw_Server_API.app.core.AuthNZ.db_config import AuthDatabaseConfig
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthDatabaseError
from tldw_Server_API.app.core.AuthNZ.session_manager import SessionManager
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.token_blacklist import TokenBlacklist
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import (
    PostgreSQLBackend,
    PostgreSQLConnectionPool,
)
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import _enroll_from_cli, require_owner_notes_reads
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable
from tldw_Server_API.app.core.DB_Management.sync_storage_target import parse_sync_storage_target
from tldw_Server_API.app.core.DB_Management.UserDatabase_v2 import UserDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.Infrastructure import redis_factory
from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError, acquire_migration_lock
from tldw_Server_API.app.core.Jobs import pg_migrations, pg_util
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter
from tldw_Server_API.app.core.Resource_Governance import governor_factory, governor_redis
from tldw_Server_API.app.core.Sandbox import store as sandbox_store
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.migrations import migrate
from tldw_Server_API.app.core.security_utils import check_pg_conninfo, redact_connection_url
from tldw_Server_API.app.core.startup_preflight import check_database_connectivity
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreConfigurationError, SyncStoreError
from tldw_Server_API.app.services import startup_core_initialization, startup_resource_governor

pytestmark = pytest.mark.unit

# Both halves of each password are checked, so a mask that stops at a special character fails.
SPECIALS = ["", "@", ":", "/", "?", "#", "%40", "@?", "/@", "://"]
PG_URLS = [f"postgresql://app:FAKEone{c}FAKEtwo@db.example:5432/app" for c in SPECIALS] + [
    "postgresql://app:123/FAKEtwo@db.example:5432/app",
    "postgresql://db.example:5432/app?user=app&password=FAKEone",
    "postgresql://db.example:5432/app?password=FAKEone@FAKEtwo",
    "postgresql:///app?host=/var/run&password=FAKEone@FAKEtwo",
]
# Mistyped URLs do not connect, so they are the ones that reach a failure log.
MISTYPED_URLS = [
    "redis://:FAKEone",
    "redis://default:FAKEone",
    "postgresql://app:FAKEone%40db.example/app",
    "postgresql://app:FAKEone%40db.example:5432/app",
    "postgresql:///app:FAKEone@db.example/app",
    "postgresql://db.example/app&password=FAKEone",
    "postgresql://db.example/app;password=FAKEone",
    "postgresql://db.example:5432/app password=FAKEone",
    "postgresql://app@db.example/app,password=FAKEone",
    "postgresql://db.example/app%3FPassword%3DFAKEone",
    "postgresql:///app:FAKEone",
    "redis://cache.example:6379,password=FAKEone,ssl=True",
    "redis:FAKEone",
    # The password has an "@", so its first half looks like the userinfo.
    *(f"redis://cache.example:6379{c}password=FAKEone@FAKEtwo" for c in ",; &"),
    "postgresql://db.example/app;password=FAKEone@FAKEtwo",
    "postgresql://db.example/app%3FPassword%3DFAKEone@FAKEtwo",
    "postgresql://db.example/app password = FAKEone@FAKEtwo",
    "sqlite+pysqlcipher://:FAKEone@/users.db",
]
# Without a usable scheme these would be read as a SQLite path.
MANGLED_URLS = [
    '"postgresql://app:FAKEone@db.example/app"',
    "'postgresql://db.example/app?password=FAKEone'",
    "host=db.example password=FAKEone dbname=app",
    "app_user:FAKEone@db.example/app",
    "app:FAKEone@db.example/app",
    ":FAKEone@db.example/app",
    "//app:FAKEone@db.example/app",
    "postgresql//app:FAKEone@db.example/app",
    "postgresql;//app:FAKEone@db.example/app",
]
# urlparse raises for these, and quotes part of the URL.
UNPARSEABLE_URLS = [
    "postgresql://app:FAKEone\uff1fFAKEtwo@db.example/app",
    "postgresql://app:p@[FAKEone]@db.example/app",
]
REDIS_URLS = [url.replace("postgresql://app:", "redis://:") for url in PG_URLS[:-3]] + [
    "redis://FAKEone@cache.example:6379/0",
    "redis://cache.example:6379/0?password=FAKEone",
]
URL = PG_URLS[1]
REDIS_URL = REDIS_URLS[1]


@pytest.fixture
def log():
    """Collect everything Loguru writes, tracebacks included."""
    lines = []
    sink = logger.add(lines.append, level="TRACE", format="{message}\n{exception}", diagnose=False)
    yield lines
    logger.remove(sink)


def assert_hidden(text, expected=""):
    assert expected in text
    # A driver lowercases what it takes for the host name.
    assert "fakeone" not in text.lower()
    assert "faketwo" not in text.lower()


@pytest.mark.parametrize("url", PG_URLS)
def test_database_url_password_is_masked(url):
    assert_hidden(redact_connection_url(url), "postgresql://")


@pytest.mark.parametrize("url", REDIS_URLS)
def test_redis_factory_masks_password(url):
    assert_hidden(redis_factory._redact_redis_url(url), "redis")


@pytest.mark.parametrize("url", MISTYPED_URLS)
def test_mistyped_url_is_masked(url):
    assert_hidden(redact_connection_url(url), "***")


@pytest.mark.parametrize("mask", [redact_connection_url, redis_factory._redact_redis_url])
@pytest.mark.parametrize("dsn", ["host=db.example password=FAKEone dbname=app", "host=db password=FAKEone://FAKEtwo"])
def test_keyword_dsn_is_masked(mask, dsn):
    assert_hidden(mask(dsn), "***")


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:////data/me@home/R&D/scheduler.db",
        "SQLite:////data/me@home/users.db",
        "file:///data/me@home/users.db",
        "file:/data/users.db",
        "sqlite://",
        "memory://",
        ":memory:",
        "postgresql://db.example:5432/app",
        "postgresql://one.example:5432,two.example/app",
        "postgresql://[::1]:5432/app",
    ],
)
def test_url_without_credentials_is_unchanged(url):
    assert redact_connection_url(url) == url


@pytest.mark.parametrize("url", ["redis://default:12345678", "redis://:12345678"])
def test_digits_too_long_for_a_port_are_masked(url):
    assert redact_connection_url(url) == "redis://***"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [migrate.migrate_up, migrate.migrate_down])
async def test_migration_command_hides_password(action, tmp_path, monkeypatch, log):
    def stop(_config):
        raise RuntimeError("stop before connecting")

    monkeypatch.setattr(migrate, "create_backend", stop)
    config = SchedulerConfig(database_url=URL, base_path=tmp_path)
    log.clear()
    with pytest.raises(RuntimeError, match="stop before connecting"):
        await action(config)
    assert_hidden("".join(log), " postgresql\n")


@pytest.mark.parametrize("url", REDIS_URLS)
def test_governor_hides_password_when_redis_is_unreachable(url, monkeypatch, log):
    real_from_url = governor_factory_redis().from_url

    def from_url(value, **kwargs):
        client = real_from_url(value, **kwargs)  # a malformed URL raises here, with part of it in the message
        monkeypatch.setattr(client, "ping", lambda: (_ for _ in ()).throw(ConnectionError("Error 8 connecting to fakeone:6379")))
        return client

    monkeypatch.setattr(governor_factory_redis(), "from_url", from_url)
    governor_factory.create_governor(redis_url=url)
    assert_hidden("".join(log), "falling back to in-memory backend")


def test_governor_hides_password_when_redis_is_used(monkeypatch, log):
    monkeypatch.setattr(
        governor_factory_redis(), "from_url", lambda *_a, **_k: SimpleNamespace(ping=lambda: True, close=lambda: None)
    )
    monkeypatch.setattr(governor_redis, "RedisResourceGovernor", lambda **_k: object())
    governor_factory.create_governor(redis_url=REDIS_URL)
    assert_hidden("".join(log), "db.example:5432/app")


def governor_factory_redis():
    """The redis package that create_governor imports when it is called."""
    return pytest.importorskip("redis")


@pytest.mark.asyncio
@pytest.mark.parametrize("url", REDIS_URLS)
async def test_redis_factory_warning_hides_password(url, monkeypatch, log):
    real_from_url = redis_factory.aioredis.from_url

    def from_url(value, **kwargs):
        client = real_from_url(value, **kwargs)

        async def ping():
            raise OSError("Error 8 connecting to fakeone:6379")

        monkeypatch.setattr(client, "ping", ping)
        return client

    monkeypatch.setattr(redis_factory.aioredis, "from_url", from_url)
    await redis_factory.create_async_redis_client(preferred_url=url, fallback_to_fake=True, context="redaction")
    assert_hidden("".join(log), "using in-memory stub")


def test_unsupported_workflows_url_warning_hides_password(tmp_path, monkeypatch, log):
    monkeypatch.setenv("DATABASE_URL_WORKFLOWS", URL)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.Workflows_DB.DEFAULT_DB_PATH", tmp_path / "workflows.db"
    )
    WorkflowsDatabase().close()
    assert_hidden("".join(log), "is not a supported SQLite URI")


def test_authnz_database_config_hides_password(monkeypatch, log):
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:123/FAKEtwo@db.example:5432/app")
    config = object.__new__(AuthDatabaseConfig)
    config.settings = SimpleNamespace(DATABASE_URL="")
    config._get_postgresql_config()
    assert_hidden("".join(log), "PostgreSQL config")


def test_authnz_sqlite_config_hides_password_of_another_database(log):
    config = object.__new__(AuthDatabaseConfig)
    config.backend_type = "sqlite"
    config.settings = SimpleNamespace(
        DATABASE_URL="mysql://app:FAKEone@db.example/app",
        AUTH_MODE="single_user",
        ENABLE_REGISTRATION=False,
        REQUIRE_REGISTRATION_CODE=False,
    )
    assert config._get_sqlite_config().sqlite_path == config.settings.DATABASE_URL
    assert_hidden("".join(log), "SQLite config")
    assert_hidden(config.get_info()["database_path"], "mysql://")


def test_authnz_sqlite_config_still_logs_the_file_path(log):
    config = object.__new__(AuthDatabaseConfig)
    config.settings = SimpleNamespace(DATABASE_URL="sqlite:////data/me@home/users.db", AUTH_MODE="single_user")
    config._get_sqlite_config()
    assert "path=/data/me@home/users.db" in "".join(log)


# A leading "//" would be a path at the root of the disk, outside the test directory.
@pytest.mark.parametrize(
    "url", ["mysql://app:FAKEone@db.example/app", *(url for url in MANGLED_URLS if not url.startswith("//"))]
)
def test_authnz_database_setup_hides_password_in_every_line(url, tmp_path, monkeypatch, log):
    monkeypatch.chdir(tmp_path)  # The URL becomes a file name here.
    config = object.__new__(AuthDatabaseConfig)
    config.settings = SimpleNamespace(DATABASE_URL=url, AUTH_MODE="multi_user")
    UserDatabase(config=config._get_sqlite_config())
    assert_hidden("".join(log), "UserDatabase initialized backend=sqlite")


def test_user_database_still_logs_the_file_path(tmp_path, log):
    path = tmp_path / "me@home" / "users.db"
    path.parent.mkdir()
    UserDatabase(config=DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    assert f"target={path.resolve()}" in "".join(log)


@pytest.mark.parametrize("mode", ["single_user", "multi_user"])
@pytest.mark.parametrize("url", MANGLED_URLS + UNPARSEABLE_URLS)
def test_settings_refuse_a_mangled_database_url(url, mode):
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE=mode, DATABASE_URL=url)
    assert_traceback_hidden(error, "DATABASE_URL is malformed")


# "p" looks like a Windows drive.
@pytest.mark.parametrize("scheme", ["postgresq", "postgressql", "sqlite3", "files", "mysql", "p"])
def test_multi_user_settings_refuse_an_unknown_scheme(scheme):
    url = f"{scheme}://app:FAKEone@db.example/app"  # Not in the call: a traceback quotes that line.
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE="multi_user", DATABASE_URL=url)
    assert_traceback_hidden(error, "DATABASE_URL must be a PostgreSQL or SQLite URL")


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "POSTGRESQL", "postgresql+asyncpg", "sqlite+aiosqlite"])
def test_multi_user_settings_accept_every_supported_scheme(scheme):
    url = f"{scheme}://app:FAKEone@db.example/app"
    assert Settings(AUTH_MODE="multi_user", DATABASE_URL=url).DATABASE_URL


@pytest.mark.parametrize("path", ["C:/data/users.db", "C://data/users.db", "C:\\data\\users.db", "data/me@home/users.db", ":memory:"])
def test_multi_user_settings_accept_a_plain_path(path):
    assert Settings(AUTH_MODE="multi_user", DATABASE_URL=path).DATABASE_URL == path


@pytest.mark.parametrize(
    ("mode", "url", "kept_accounts"),
    [
        ("single_user", MANGLED_URLS[0], True),
        ("multi_user", MANGLED_URLS[0], True),
        ("multi_user", "mysql://app:FAKEone@db.example/app", True),
        # The pool only compared the start of these, so the accounts were never in a file named after the URL.
        ("multi_user", "sqlite3:///app:FAKEone/users.db", False),
        ("multi_user", "postgresq://app:FAKEone@db.example/app", False),
        # Single-user mode already kept the accounts in Databases/users.db here.
        ("single_user", "app:FAKEone@db.example/app", False),
    ],
)
def test_settings_refusal_points_to_existing_accounts(mode, url, kept_accounts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old_file = tmp_path / url
    old_file.parent.mkdir(parents=True)
    old_file.touch()
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE=mode, DATABASE_URL=url)
    assert_traceback_hidden(error, "DATABASE_URL")
    assert ("holds the existing accounts" in str(error.value)) == kept_accounts


@pytest.mark.parametrize("production", [True, False])
def test_settings_refusal_gives_advice_that_works(production, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("tldw_production", str(production).lower())
    old_file = tmp_path / MANGLED_URLS[0]
    old_file.parent.mkdir(parents=True)
    old_file.touch()
    url = MANGLED_URLS[0]
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE="multi_user", DATABASE_URL=url)
    message = str(error.value)
    # A production multi-user server refuses SQLite, so it must not be told to use it.
    assert ("sqlite:///./Databases/recovered_users.db" in message) != production
    assert ("needs PostgreSQL" in message) == production
    assert ("-wal" in message) != production


def test_workflows_scheduler_hides_password_in_a_file_name(tmp_path, monkeypatch, log):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", MANGLED_URLS[0])
    WorkflowsSchedulerDB(user_id=1)
    assert_hidden("".join(log), "WorkflowsSchedulerDB using SQLite path: ***")


def test_workflows_scheduler_directory_error_hides_password(tmp_path, monkeypatch, log):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    (tmp_path / "file").touch()
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "file" / MANGLED_URLS[0]))
    with pytest.raises(OSError):
        WorkflowsSchedulerDB(user_id=1)
    assert_hidden("".join(log), "failed to create directory ***")


@pytest.mark.parametrize("from_config_file", [True, False])
def test_refused_start_hides_password_when_tracebacks_show_values(from_config_file, monkeypatch):
    """Loguru sinks print the value of each variable in a traceback unless told not to."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", "FAKEtwo" * 6)
    monkeypatch.setenv("DATABASE_URL", MANGLED_URLS[0])
    overrides = {"DATABASE_URL": MANGLED_URLS[0]} if from_config_file else {}
    monkeypatch.setattr(authnz_settings, "_load_overrides_from_config", lambda: dict(overrides))
    monkeypatch.setattr(authnz_settings, "_settings", None)
    lines = []
    sink = logger.add(lines.append, format="{message}\n{exception}", backtrace=False, diagnose=True)
    try:
        authnz_settings.get_settings()
        pytest.fail("the URL was accepted")
    except ValueError:
        logger.exception("startup failed")
    finally:
        logger.remove(sink)
    assert_hidden("".join(lines), "DATABASE_URL is malformed")


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["postgresql", "postgres", "postgresql+asyncpg", " POSTGRESQL+psycopg"])
async def test_startup_integrity_check_skips_postgresql(scheme, log):
    url = f"{scheme}://app:FAKEone@db.example/app"
    await startup_integrity.verify_authnz_sqlite_startup_integrity(database_url=url, auth_mode="multi_user")
    assert_hidden("".join(log), "skipped (non-SQLite or in-memory)")


def test_settings_refusal_survives_a_url_too_long_for_a_file_name():
    url = f"app:FAKEone{'x' * 5000}@db.example/app"
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE="multi_user", DATABASE_URL=url)
    assert_traceback_hidden(error, "DATABASE_URL is malformed")
    assert "existing accounts" not in str(error.value)


def test_multi_user_settings_refuse_an_unsupported_database():
    # It would become a directory name, which the startup check and the migrations print.
    url = "mysql://app:FAKEone@db.example/app"
    with pytest.raises(ValueError) as error:
        Settings(AUTH_MODE="multi_user", DATABASE_URL=url)
    assert_traceback_hidden(error, "DATABASE_URL must be a PostgreSQL or SQLite URL")


@pytest.mark.parametrize(
    "url",
    [
        ":memory:",
        "users.db",
        "/data/me@home/users.db",
        "/data/a:b/me@home/users.db",
        "C:\\data\\me@home\\users.db",
        "file:/data/me@home/users.db",
        "SQLite:////data/me@home/users.db",
        "sqlite+aiosqlite:///users.db",
        "postgresql+asyncpg://app:FAKEone@db.example/app",
        " postgres://app:FAKEone@db.example/app",
    ],
)
@pytest.mark.parametrize("mode", ["single_user", "multi_user"])
def test_settings_accept_valid_database_urls(url, mode):
    assert Settings(AUTH_MODE=mode, DATABASE_URL=url).DATABASE_URL.strip() == url.strip()


def test_single_user_mode_uses_the_pool_file_instead_of_another_database(monkeypatch):
    # Outside tests, both halves of AuthNZ ignore the URL. Its password must not become a file name.
    monkeypatch.setattr(database, "is_test_mode", lambda: False)
    monkeypatch.setattr(database, "is_explicit_pytest_runtime", lambda: False)
    url = "mysql://app:FAKEone@db.example/app"
    config = object.__new__(AuthDatabaseConfig)
    config.settings = SimpleNamespace(DATABASE_URL=url, AUTH_MODE="single_user")
    pool_path = database.DatabasePool._resolve_sqlite_paths(
        database._apply_single_user_fallback(url, auth_mode="single_user")
    )[2]
    assert config._get_sqlite_config().sqlite_path == str(Path(pool_path).resolve())


def test_single_user_settings_still_accept_another_database():
    # Single-user mode ignores such a URL and uses its own SQLite file.
    url = "mysql://app:FAKEone@db.example/app"
    settings = Settings(AUTH_MODE="single_user", DATABASE_URL=url)
    assert url == settings.DATABASE_URL


@pytest.mark.parametrize("url", MANGLED_URLS + UNPARSEABLE_URLS)
def test_workflows_scheduler_refuses_a_mangled_database_url(url, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", url)
    with pytest.raises(ValueError) as error:
        WorkflowsSchedulerDB.resolve_config(1)
    assert_traceback_hidden(error, "WORKFLOWS_SCHEDULER_DATABASE_URL is malformed")


def test_embeddings_abtest_warning_hides_password(monkeypatch, log):
    def fail(_url):
        raise RuntimeError(f"Could not parse {URL}")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.embeddings_abtest_repository.get_embeddings_abtest_store", fail
    )
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "sqlalchemy")
    backend = SimpleNamespace(backend_type=BackendType.POSTGRESQL, config=SimpleNamespace(connection_string=URL))
    monkeypatch.setattr(EvaluationsDatabase, "backend", backend)
    object.__new__(EvaluationsDatabase)._init_abtest_store()
    assert_hidden("".join(log), "Falling back to legacy embeddings A/B persistence (RuntimeError)")


@pytest.mark.parametrize("url", REDIS_URLS)
def test_sync_redis_factory_warning_hides_password(url, monkeypatch, log):
    real_from_url = redis_factory.redis.from_url

    def from_url(value, **kwargs):
        client = real_from_url(value, **kwargs)
        monkeypatch.setattr(client, "ping", lambda: (_ for _ in ()).throw(OSError("Error 8 connecting to fakeone:6379")))
        return client

    monkeypatch.setattr(redis_factory.redis, "from_url", from_url)
    redis_factory.create_sync_redis_client(preferred_url=url, fallback_to_fake=True, context="redaction")
    assert_hidden("".join(log), "using in-memory stub")


def assert_traceback_hidden(error, expected):
    assert_hidden("".join(traceback.format_exception(error.value)), expected)


@pytest.mark.asyncio
async def test_redis_factory_error_hides_password_without_fallback():
    # The startup check for a fail-closed resource governor logs this error with its traceback.
    url = "redis://:FAKEone/FAKEtwo@cache.example:6379/0"
    with pytest.raises(ValueError) as error:
        await redis_factory.create_async_redis_client(preferred_url=url, fallback_to_fake=False)
    assert_traceback_hidden(error, "Invalid Redis URL")
    with pytest.raises(ValueError) as error:
        redis_factory.create_sync_redis_client(preferred_url=url, fallback_to_fake=False)
    assert_traceback_hidden(error, "Invalid Redis URL")


def test_settings_error_hides_redis_password():
    with pytest.raises(ValueError) as error:
        Settings(REDIS_URL="unix://:FAKEone@/tmp/redis.sock")
    assert_hidden(str(error.value), "REDIS_URL must start with")


@pytest.mark.asyncio
async def test_token_blacklist_warning_hides_redis_password(monkeypatch, log):
    async def nothing(_self):
        return None

    monkeypatch.setattr(TokenBlacklist, "_ensure_db_pool", nothing)
    monkeypatch.setattr(TokenBlacklist, "_create_tables", nothing)
    blacklist = TokenBlacklist(settings=SimpleNamespace(REDIS_URL="redis://:FAKEone/FAKEtwo@cache.example:6379/0"))
    await blacklist.initialize()
    assert_hidden("".join(log), "Redis unavailable for token blacklist")


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["redis://:FAKEone/FAKEtwo@cache.example:6379/0", "redis://:123?FAKEtwo=x@cache.example:6379/0"])
async def test_session_manager_error_hides_redis_password(url, monkeypatch):
    async def nothing(_self):
        return None

    monkeypatch.setattr(SessionManager, "_ensure_db_pool", nothing)
    manager = object.__new__(SessionManager)
    manager._initialized = False
    manager.settings = SimpleNamespace(REDIS_URL=url, REDIS_MAX_CONNECTIONS=1)
    with pytest.raises(ValueError) as error:
        await manager.initialize()
    assert_traceback_hidden(error, "Invalid REDIS_URL")


@pytest.mark.parametrize("error", [RuntimeError, KeyError])
def test_sandbox_startup_warning_hides_password(error, monkeypatch, log):
    def fail(**_kwargs):
        raise error("failed to resolve host 'FAKEtwo@db.example'")

    monkeypatch.setattr("tldw_Server_API.app.core.Sandbox.service.SandboxService", fail)
    assert (
        startup_core_initialization._build_startup_sandbox_orchestrator(
            logger=logger, startup_guard_exceptions=(RuntimeError,)
        )
        is None
    )
    assert_hidden("".join(log), f"sandbox warnings ({error.__name__})")


@pytest.mark.parametrize("special", ["%zz", "/", "?", "@"])
def test_jobs_schema_error_hides_password(special):
    pytest.importorskip("psycopg")
    url = f"postgresql://app:FAKEone{special}FAKEtwo@127.0.0.1:1/app"
    with pytest.raises(RuntimeError) as error:
        ensure_jobs_tables_pg(url)
    assert_traceback_hidden(error, "Failed to ensure Jobs schema")


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://app:FAKEone@one.example,two.example/app",
        "postgresql://app:FAKEone@one.example:5432,two.example:5433/app",
        "postgresql://app:FAKEone@[::1]:5432/app",
        "postgresql://app:FAKEone@%2Ftmp%2Fme%40home/app",
        "postgresql://app:FAKEone%40FAKEtwo@db.example/app",
    ],
)
def test_jobs_schema_accepts_valid_urls(url, monkeypatch):
    pytest.importorskip("psycopg")
    installed = []
    monkeypatch.setattr(pg_util, "negotiate_pg_dsn", lambda dsn: dsn)
    monkeypatch.setattr(pg_migrations, "_install_jobs_schema_pg", installed.append)
    ensure_jobs_tables_pg(url)
    assert installed == [url]


@pytest.mark.parametrize("reachable", [True, False])
def test_preflight_message_hides_password_taken_for_the_host(reachable, monkeypatch):
    def connect(*_args, **_kwargs):
        if not reachable:
            raise OSError("refused")
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr("socket.create_connection", connect)
    monkeypatch.setenv("DATABASE_URL", "postgresql://FAKEone/FAKEtwo@db.example:5432/app")
    result = check_database_connectivity()
    assert result["status"] == ("ok" if reachable else "fail")
    assert_hidden(result["message"], "db.example:5432")


def test_preflight_message_hides_password(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:FAKEone/FAKEtwo@db.example:5432/app")
    assert_hidden(check_database_connectivity()["message"], "Could not parse DATABASE_URL")


# TASK-18264: a driver quotes what it takes for the host name, so a misread URL must not reach the driver.
MISREAD_PG_URLS = [
    f"postgresql://app:{password}@127.0.0.1:1/app"
    for password in ["FAKEone@FAKEtwo", "FAKEone/FAKEtwo", "FAKEone%zzFAKEtwo", "123/FAKEtwo", "FAKEone@/FAKEtwo"]
] + [
    # An escape further on must not hide the misread part.
    "postgresql://app:FAKEone@FAKEtwo/x@%2Ftmp%2Fnone/app",
    "postgresql://app:FAKEone@FAKEtwo/x@127.0.0.1:1/my%20db",
    "postgresql://app:FAKEone@FAKEtwo/x%21y@127.0.0.1:1/app",
    "postgresql://app:123/FAKEtwo%21@127.0.0.1:1/app",
    # The rest of the password can look like a socket directory or an abstract socket.
    "postgresql://app:FAKEone@%2FFAKEtwo@127.0.0.1:1/app",
    "postgresql://app:FAKEone@FAKEtwo,@127.0.0.1:1/app",
    # urlparse ends a URL at "#", libpq does not.
    "postgresql://app:FAKEone@FAKEtwo#x@127.0.0.1:1/app",
    "postgresql://app:123/FAKEtwo#x@127.0.0.1:1/app",
    # A port, but no user: the password was cut at the "/".
    "postgresql://app:123/FAKEtwo@127.0.0.1",
    "postgresql://app:/FAKEtwo@127.0.0.1",
]
VALID_PG_DSNS = [
    "postgresql://app:FAKEone@one.example,two.example/app",
    "postgresql://app:FAKEone@one.example:5432,two.example/app",
    "postgresql://app:FAKEone@[::1]:5432/app",
    "postgresql://app:FAKEone@%2Ftmp%2Fme%40home/app",
    "postgresql:///app?host=/tmp/me@home",
    "postgresql:///app?host=@abstract",
    "postgresql://app:FAKEone%40%2F%25FAKEtwo@db.example/app",
    "postgresql://app:FAKEone?#FAKEtwo@db.example/app",
    "postgresql://db.example/app?password=FAKEone@FAKEtwo:/",
    "postgresql://db.example?application_name=a/b@c:d",
    "postgresql://app:FAKEone@db.example/my@db",
    "postgresql://app@db.example:5432/my@db",
    "postgresql://db.example:5432/my@db?user=app",
    "postgresql://db.example/my@db",
    "postgresql://[::1]/my@db",
    "postgresql:///my@db",
    "postgresql://db.example:5432/my%40db",
    "postgresql://app:FAKEone@db.example/my%40db%2Fold",
    "postgresql://",
    "postgresql://app:FAKEone@@abstract/app",
    "postgresql://db.example:%205432/app",
    "host=db.example port=' 5432 ' password=FAKEone",
    "host=db.example port=+5432 password=FAKEone",
    "host=db.example port=5432 dbname=app user=app password=FAKEone@/%zzFAKEtwo",
    "host=/tmp/me@home dbname='a@b/c'",
]
REFUSED = "postgresql://app:FAKEone@127.0.0.1:1/app?connect_timeout=2"


@pytest.fixture
def pool_log(caplog, monkeypatch):
    """psycopg_pool logs through the standard library, not Loguru."""
    pytest.importorskip("psycopg_pool")
    caplog.set_level("DEBUG", logger="psycopg.pool")
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(handler.format(record))
    # Set directly: once a test has imported app.main, addHandler drops handlers and caplog stays empty.
    monkeypatch.setattr(logging.getLogger("psycopg.pool"), "handlers", [handler])
    return lines


def wait_for_pool_warning(pool_log):
    deadline = time.monotonic() + 10
    while "error connecting" not in "".join(pool_log) and time.monotonic() < deadline:
        time.sleep(0.02)
    return "".join(pool_log)


@pytest.mark.parametrize("url", MISREAD_PG_URLS + ["postgresql+psycopg://app:FAKEone@db/app", "password=FAKEone FAKEtwo"])
def test_misread_database_url_is_refused(url):
    pytest.importorskip("psycopg")
    with pytest.raises(ValueError) as error:
        check_pg_conninfo(url)
    assert_traceback_hidden(error, "malformed")


@pytest.mark.parametrize("dsn", VALID_PG_DSNS)
def test_valid_database_url_is_accepted(dsn):
    pytest.importorskip("psycopg")
    check_pg_conninfo(dsn)


@pytest.mark.parametrize("password", ["FAKEone FAKEtwo", "FAKEone@FAKEtwo", "FAKEone/'\\FAKEtwo", ""])
def test_separate_password_setting_is_accepted(password):
    """DatabaseConfig quotes separate settings, so no password in them can be misread."""
    conninfo = pytest.importorskip("psycopg.conninfo")
    dsn = DatabaseConfig(backend_type=BackendType.POSTGRESQL, pg_password=password).postgres_connection_string()
    check_pg_conninfo(dsn)
    info = conninfo.conninfo_to_dict(dsn)
    assert (info["password"], info["sslmode"]) == (password, "prefer")


@pytest.mark.parametrize(
    ("dsn", "advice"),
    [
        ("password=FAKEone FAKEtwo", "single quotes"),
        (URL, "percent-encode"),
        ("postgresql:/app:FAKEone@db.example/app", "percent-encode"),
        (" postgresql://app:FAKEone@db.example/app", "percent-encode"),
    ],
)
def test_refusal_gives_advice_that_fits_the_format(dsn, advice):
    pytest.importorskip("psycopg")
    with pytest.raises(ValueError, match=advice):
        check_pg_conninfo(dsn)


def test_database_config_error_hides_password(monkeypatch):
    # urlparse quotes the whole password when it holds a full-width "?".
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:FAKEone\uff1fFAKEtwo@127.0.0.1:1/app")
    with pytest.raises(ValueError) as error:
        DatabaseConfig.from_env()
    assert_traceback_hidden(error, "DATABASE_URL is malformed")


@pytest.mark.parametrize("url", MISREAD_PG_URLS)
def test_content_backend_does_not_log_password(url, pool_log):
    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=url, pool_timeout=0.2)
    errors = []
    try:
        pool = PostgreSQLConnectionPool(config)
        wait_for_pool_warning(pool_log)
        pool.close_all()
    except DatabaseError as error:
        errors.append("".join(traceback.format_exception(error)))
    try:
        PostgreSQLBackend(config).connect()
    except Exception as error:  # noqa: BLE001 - any driver error may quote the password
        errors.append("".join(traceback.format_exception(error)))
    assert_hidden("".join(pool_log))
    assert_hidden("".join(errors), "malformed")


def test_content_backend_still_logs_why_a_valid_url_failed(pool_log):
    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=REFUSED, pool_timeout=0.2)
    pool = PostgreSQLConnectionPool(config)
    try:
        assert_hidden(wait_for_pool_warning(pool_log), "refused")
    finally:
        pool.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("url", MISREAD_PG_URLS)
async def test_pgvector_does_not_log_password(url, pool_log, log, monkeypatch):
    pools = track_pools(monkeypatch)
    adapter = PGVectorAdapter(vector_config(url))
    await adapter.initialize()
    if pools:
        wait_for_pool_warning(pool_log)
        pools[0].close()
    assert_hidden("".join(pool_log))
    assert_hidden("".join(log), "malformed")


@pytest.mark.asyncio
async def test_pgvector_still_logs_why_a_valid_url_failed(pool_log, monkeypatch):
    pools = track_pools(monkeypatch)
    adapter = PGVectorAdapter(vector_config(REFUSED))
    await adapter.initialize()
    try:
        assert_hidden(wait_for_pool_warning(pool_log), "refused")
    finally:
        pools[0].close()


def vector_config(dsn):
    return VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR, connection_params={"dsn": dsn}, embedding_dim=3, user_id="1"
    )


def track_pools(monkeypatch):
    """Let the adapter open its real pool, but do not wait 30 seconds for a connection."""
    import psycopg_pool

    pools = []

    class Pool(psycopg_pool.ConnectionPool):
        def __init__(self, **kwargs):
            super().__init__(**kwargs, timeout=0.2)
            pools.append(self)

    monkeypatch.setattr(psycopg_pool, "ConnectionPool", Pool)
    return pools


@pytest.mark.parametrize("url", MISREAD_PG_URLS)
def test_jobs_connect_error_hides_password_without_schema_init(url, monkeypatch):
    pytest.importorskip("psycopg")
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "1")
    # Not a ValueError, which the admin endpoints answer with a 400.
    with pytest.raises(RuntimeError) as error:
        JobManager(backend="postgres", db_url=url)._connect()
    assert_traceback_hidden(error, "malformed")


@pytest.mark.parametrize("url", MISREAD_PG_URLS)
def test_jobs_schema_setup_refuses_a_misread_url(url):
    pytest.importorskip("psycopg")
    with pytest.raises(RuntimeError) as error:
        ensure_jobs_tables_pg(url)
    assert_traceback_hidden(error, "malformed")


@pytest.mark.parametrize("url", UNPARSEABLE_URLS)
def test_jobs_url_error_hides_password_that_urlparse_quotes(url):
    with pytest.raises(ValueError) as error:
        pg_util.negotiate_pg_dsn(url)
    assert_traceback_hidden(error, "malformed")


def test_jobs_url_keeps_a_password_with_a_hash():
    conninfo = pytest.importorskip("psycopg.conninfo")
    url = pg_util.normalize_pg_dsn("postgresql://app:FAKE#x@db.example/app?application_name=a#b")
    info = conninfo.conninfo_to_dict(url)
    assert (info["password"], info["host"], info["application_name"]) == ("FAKE#x", "db.example", "a#b")


def test_jobs_url_keeps_a_plus_in_the_query():
    conninfo = pytest.importorskip("psycopg.conninfo")
    url = pg_util.normalize_pg_dsn("postgresql://db.example/app?password=FAKE+one&options=-c+search_path%3Da%2Bb")
    info = conninfo.conninfo_to_dict(url)
    # Jobs has always read a "+" in the options as a space.
    assert (info["password"], info["options"]) == ("FAKE+one", "-c search_path=a+b")


def test_jobs_connect_error_still_names_the_cause(monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "1")
    with pytest.raises(psycopg.OperationalError) as error:
        JobManager(backend="postgres", db_url=REFUSED)._connect()
    assert_hidden(str(error.value), "refused")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "expected"), [*((url, "malformed") for url in MISREAD_PG_URLS), (REFUSED, "refused")]
)
async def test_acp_rollback_log_hides_password_but_names_the_cause(url, expected, monkeypatch, log):
    pytest.importorskip("psycopg")
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp

    async def authorized(*_args, **_kwargs):
        return None

    monkeypatch.setattr(acp, "_acp_enforce_control_rate_limit", lambda **_kwargs: None)
    monkeypatch.setattr(acp, "_authorized_runner", authorized)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sandbox.service.SandboxService", lambda: sandbox_store.PostgresStore(url)
    )
    with pytest.raises(HTTPException):
        await acp.acp_session_rollback(
            "session", SimpleNamespace(to_sequence=None, to_snapshot_id="snapshot"), SimpleNamespace(id=1)
        )
    line = next(line for line in log if "Rollback failed for session" in line)
    assert_hidden(line, expected)


MISREAD_REDIS_URLS = [
    "redis://:123/FAKEtwo@127.0.0.1:1/0",
    "redis://FAKEone/FAKEtwo@127.0.0.1:1/0",
    "redis://FAKEone?FAKEtwo@127.0.0.1:1/0",
    "redis://FAKEone#FAKEtwo@127.0.0.1:1/0",
    "redis://:x@FAKEone/FAKEtwo@127.0.0.1:1/0",
    "redis://:1?FAKEone=FAKEtwo@127.0.0.1:1/0",
    "unix://:FAKEone/FAKEtwo@/tmp/missing.sock",
    "unix://:FAKEone@/FAKEtwo@/tmp/missing.sock",
    "unix://:FAKEone@/FAKEtwo@localhost/tmp/missing.sock",
]


async def redis_errors(url):
    """The error that each factory raises without a fallback."""
    with pytest.raises(Exception) as async_error:  # noqa: B017 - any driver error may quote the password
        await redis_factory.create_async_redis_client(preferred_url=url, fallback_to_fake=False)
    with pytest.raises(Exception) as sync_error:  # noqa: B017 - any driver error may quote the password
        redis_factory.create_sync_redis_client(preferred_url=url, fallback_to_fake=False)
    return async_error, sync_error


@pytest.mark.asyncio
@pytest.mark.parametrize("url", MISREAD_REDIS_URLS)
async def test_redis_error_hides_password_of_a_misread_url(url):
    for error in await redis_errors(url):
        assert_traceback_hidden(error, "Invalid Redis URL")
        assert "123" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("redis://:FAKEone@FAKEtwo@127.0.0.1:1/0", "127.0.0.1:1"),
        ("redis://:FAKEone%zz@127.0.0.1:1/0", "127.0.0.1:1"),
        ("redis://127.0.0.1:1/0?password=FAKEone@FAKEtwo", "127.0.0.1:1"),
        ("redis://127.0.0.1:1/0?client_name=me@home", "127.0.0.1:1"),
        ("unix:///tmp/me@home/missing.sock", "/tmp/me@home/missing.sock"),
        ("unix:///tmp/me@/missing.sock", "/tmp/me@/missing.sock"),
        ("unix://localhost/tmp/me@home/missing.sock", "/tmp/me@home/missing.sock"),
        ("unix://app:FAKEone@/tmp/me@home/missing.sock?db=1", "/tmp/me@home/missing.sock"),
    ],
)
async def test_redis_error_still_names_the_cause_for_a_valid_url(url, expected):
    for error in await redis_errors(url):
        assert isinstance(error.value, redis_factory.redis.ConnectionError)
        assert_hidden(str(error.value), expected)


@pytest.mark.parametrize("url", MISREAD_REDIS_URLS + ["redis://:FAKEone/FAKEtwo@127.0.0.1:1/0"])
def test_migration_lock_error_hides_password_of_a_misread_url(url, tmp_path):
    # The app logs this error with its traceback when a user database needs a migration.
    with pytest.raises(LockAcquisitionError) as error, acquire_migration_lock(lock_dir=tmp_path, redis_url=url):
        pass
    assert_traceback_hidden(error, "Invalid Redis URL")
    assert "Invalid Redis URL" in str(error.value)
    # The frames of the cause hold the whole URL, and the server's log can print their variables.
    assert error.value.__cause__ is None


@pytest.mark.asyncio
async def test_authnz_pool_error_says_how_to_fix_a_misread_url(log):
    # asyncpg looks up "FAKEtwo@127.0.0.1" as a host.
    url = "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app"
    pool = database.DatabasePool(SimpleNamespace(DATABASE_URL=url, AUTH_MODE="multi_user"))
    with pytest.raises(AuthDatabaseError) as error:
        await pool.initialize()
    assert_traceback_hidden(error, "Database initialization failed")
    assert_hidden("".join(log), "percent-encode special characters")


@pytest.mark.parametrize("url", [*UNPARSEABLE_URLS, *(url for url in MANGLED_URLS if not url.startswith("app:"))])
def test_sync_storage_error_hides_password(url, tmp_path):
    with pytest.raises(SyncStoreConfigurationError) as error:
        parse_sync_storage_target(url, "", tmp_path / "sync.db")
    assert_traceback_hidden(error, "SYNC_V2_DATABASE_URL is malformed")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("app_user:FAKEone@db.example/app", "SYNC_V2_DATABASE_URL is malformed"),
        # Everything before the first ":" counts as the scheme.
        ("FAKEone:5432/app", "Unsupported SYNC_V2_DATABASE_URL scheme"),
        *[(url, "SYNC_V2_DATABASE_URL cannot be used") for url in MISREAD_PG_URLS],
    ],
)
def test_notes_paused_by_a_refused_sync_url_name_the_setting(url, expected, monkeypatch, log):
    # The answer to the client only says that Notes are paused. Multi-user mode refuses every PostgreSQL Sync URL.
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.is_single_user_mode", lambda: True)
    monkeypatch.setenv("SYNC_V2_DATABASE_URL", url)
    with pytest.raises(LedgerUnavailable):
        require_owner_notes_reads("1")
    assert_hidden("".join(log), expected)


def test_sync_storage_port_error_hides_password(tmp_path):
    # urlparse accepts this URL; reading its port fails and quotes "FAKEone". Only the connection is refused, as a
    # DatabaseError: a SyncStoreConfigurationError would keep chats saved meanwhile out of Sync for good.
    target = parse_sync_storage_target("postgresql://app:FAKEone/FAKEtwo@db.invalid/app", "", tmp_path / "sync.db")
    with pytest.raises(DatabaseError) as error:
        target.open_backend().connect()
    assert_traceback_hidden(error, "malformed")


def test_unsupported_sync_scheme_still_lets_chats_reach_sync_later(tmp_path):
    # A SyncStoreConfigurationError would keep chats saved meanwhile out of Sync for good.
    url = "mysql://app:FAKEone@db.example/app"
    with pytest.raises(SyncStoreError) as error:
        parse_sync_storage_target(url, "", tmp_path / "sync.db")
    assert not isinstance(error.value, SyncStoreConfigurationError)
    assert_traceback_hidden(error, "Unsupported")


@pytest.mark.parametrize(
    "url",
    [
        "app_user:FAKEone@db.example/app",
        "mysql://app:FAKEone@db.example/app",
        "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app",
    ],
)
def test_notes_enrollment_names_a_refused_sync_setting(url, monkeypatch, capsys):
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.is_single_user_mode", lambda: True)
    monkeypatch.setenv("SYNC_V2_DATABASE_URL", url)
    monkeypatch.setattr("sys.argv", ["enroll", "enroll", "--owner-id", "1", "--dataset-id", "made-up"])
    with pytest.raises(SystemExit) as stop:
        _enroll_from_cli()
    assert stop.value.code == 1
    message = capsys.readouterr().err
    assert_hidden(message, "Enrollment refused.")
    assert "SYNC_V2_DATABASE_URL" in message


def test_sync_storage_accepts_two_hosts(tmp_path):
    url = "postgresql://app:FAKEone@one.invalid:5432,two.invalid:5433/app"
    config = parse_sync_storage_target(url, "", tmp_path / "sync.db").database_config()
    assert (config.connection_string, config.pg_port) == (url, 5432)


def content_connection(url):
    PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=url)).connect()


def content_pool(url):
    PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=url))


def jobs_manager(url):
    JobManager(backend="postgres", db_url=url)


def sandbox_store_from_settings(url):
    sandbox_store.get_store()


def sync_redis(url):
    redis_factory.create_sync_redis_client(preferred_url=url, fallback_to_fake=False)


def async_redis(url):
    asyncio.run(redis_factory.create_async_redis_client(preferred_url=url, fallback_to_fake=False))


@pytest.mark.parametrize(
    ("connect", "url"),
    [
        (content_connection, "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app"),
        (content_pool, "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app"),
        (jobs_manager, "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app"),
        (sandbox_store_from_settings, "postgresql://app:FAKEone@FAKEtwo@127.0.0.1:1/app"),
        (sync_redis, "redis://FAKEone/FAKEtwo@127.0.0.1:1/0"),
        (async_redis, "redis://FAKEone/FAKEtwo@127.0.0.1:1/0"),
    ],
)
def test_refusal_hides_password_when_tracebacks_show_values(connect, url, monkeypatch):
    """A log sink with Loguru's defaults prints the value of each variable in a traceback."""
    pytest.importorskip("psycopg")
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "cluster")
    monkeypatch.setattr(sandbox_store, "_resolve_pg_dsn", lambda: url)
    with pytest.raises(Exception) as error:  # noqa: B017 -- each path has its own type
        connect(url)
    tb = error.value.__traceback__
    while tb and Path(tb.tb_frame.f_code.co_filename) == Path(__file__):
        tb = tb.tb_next  # this file's own frames hold the URL
    lines = []
    sink = logger.add(lines.append, format="{message}\n{exception}", backtrace=False, diagnose=True)
    try:
        logger.opt(exception=(type(error.value), error.value, tb)).error("refused")
    finally:
        logger.remove(sink)
    text = "".join(lines)
    assert_hidden(text)
    assert "malformed" in text or "Invalid Redis URL" in text


def test_authnz_pool_error_on_sqlite_does_not_blame_the_ignored_url(monkeypatch, log):
    # Outside tests, single-user mode ignores this URL and uses a SQLite file.
    url = "postgresql://app:FAKEone@db.example/app"

    def fail(*_args, **_kwargs):
        raise OSError("no directory")

    monkeypatch.setattr(database, "_apply_single_user_fallback", fail)
    pool = database.DatabasePool(SimpleNamespace(DATABASE_URL=url, AUTH_MODE="single_user"))
    monkeypatch.setattr(pool, "_should_use_postgres", lambda: False)
    with pytest.raises(AuthDatabaseError):
        asyncio.run(pool.initialize())
    assert_hidden("".join(log), "Failed to initialize database pool")
    assert "percent-encode" not in "".join(log)


def test_migration_lock_error_still_names_the_cause_for_a_valid_url(tmp_path):
    url = "redis://:FAKEone@127.0.0.1:1/0"
    with pytest.raises(LockAcquisitionError) as error, acquire_migration_lock(lock_dir=tmp_path, redis_url=url):
        pass
    assert_traceback_hidden(error, "127.0.0.1:1")


@pytest.mark.asyncio
async def test_redis_error_hints_at_an_unknown_option():
    for error in await redis_errors("redis://127.0.0.1:1/0?FAKEone=1"):
        assert_traceback_hidden(error, "unknown option")


@pytest.mark.asyncio
@pytest.mark.parametrize("url", MISREAD_REDIS_URLS)
async def test_resource_governor_boot_check_hides_redis_password(url, monkeypatch, log):
    monkeypatch.setattr("tldw_Server_API.app.core.config.rg_redis_fail_mode", lambda: "fail_closed")
    monkeypatch.setattr(redis_factory, "_resolve_url", lambda _preferred=None: url)
    # The error stops the startup, so its traceback is logged too.
    with pytest.raises((RuntimeError, redis_factory.redis.ConnectionError)) as error:
        await startup_resource_governor._ensure_redis_boot_health_if_required()
    assert_traceback_hidden(error, "Invalid Redis URL")
    assert_hidden("".join(log))
