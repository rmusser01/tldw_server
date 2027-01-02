"""Exercise AuthNZ selection without pytest's in-process PostgreSQL exemption."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
RESULT_PREFIX = b"RUNTIME_RESULT="


def _runtime_env(tmp_path, database_url, *, backend=None, mode="single_user"):
    """Use a private runtime without inherited test flags or operator config."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    env_file = config_dir / ".env"
    env_file.write_text("", encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(
            str(path) for path in (
                REPO_ROOT, REPO_ROOT / "packages/tldw_profile_core/src", REPO_ROOT / "apps/mcp-unified/src",
            )
        ),
        "TLDW_CONFIG_DIR": str(config_dir),
        "TLDW_ENV_FILE": str(env_file),
        "TLDW_ENV_FILE_EXCLUSIVE": "1",
        "AUTH_MODE": mode,
        "DATABASE_URL": database_url,
        "SINGLE_USER_API_KEY": "runtime-selection-fixture-primary-key",
        "JWT_SECRET_KEY": "runtime-selection-fixture-jwt-secret-at-least-32-bytes",
        "API_KEY_HMAC_SECRET": "runtime-selection-fixture-hmac-secret-at-least-32-bytes",
        "DATABASE_POOL_MIN_SIZE": "1",
        "DATABASE_POOL_MAX_SIZE": "5",
    }
    system_root = os.environ.get("SystemRoot")
    if system_root and Path(system_root).is_dir():
        env["SystemRoot"] = system_root
    if backend is not None:
        env["TLDW_USER_DB_BACKEND"] = backend
    return env


def _run_runtime(tmp_path, env, script):
    # Keep script size off the Windows command line and diagnostic bytes undecoded.
    result = subprocess.run(
        [sys.executable, "-"],
        input=script.encode("utf-8"),
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    # Never include raw subprocess output: startup diagnostics may contain DSNs.
    returncode = result.returncode
    assert returncode == 0, "Runtime subprocess failed (diagnostics withheld)"
    records = [line.removeprefix(RESULT_PREFIX) for line in result.stdout.splitlines()
               if line.startswith(RESULT_PREFIX)]
    assert len(records) == 1, "Runtime subprocess did not return its safe result"
    return json.loads(records[0])


@pytest.mark.integration
def test_runtime_script_can_exceed_windows_command_line_limit(tmp_path, monkeypatch):
    run = subprocess.run

    def run_with_windows_command_line_limit(args, **kwargs):
        command_line = subprocess.list2cmdline(args)
        if len(command_line.encode("utf-16-le")) // 2 + 1 > 32_767:
            raise OSError(206, "Fixture exceeds the Windows command-line limit")
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_with_windows_command_line_limit)
    env = _runtime_env(tmp_path, "sqlite:///:memory:")
    script = "#" + "x" * 32_767
    script += "\nimport json\nprint('RUNTIME_RESULT=' + json.dumps({'value': 'caf\u00e9'}))\n"

    assert _run_runtime(tmp_path, env, script) == {"value": "caf\u00e9"}


SELECTION_SCRIPT = """
import json
from pathlib import Path
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _apply_single_user_fallback
from tldw_Server_API.app.core.AuthNZ.db_config import get_auth_db_config
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.testing import is_test_mode, is_explicit_pytest_runtime
settings = get_settings()
assert not is_test_mode() and not is_explicit_pytest_runtime()
pool = DatabasePool(settings)
pool_url = _apply_single_user_fallback(settings.DATABASE_URL, settings.AUTH_MODE)
auth_config = get_auth_db_config()
config = auth_config.get_config()
if pool.backend_type == 'postgres':
    same_target = config.connection_string == pool_url
else:
    pool_path = pool._resolve_sqlite_paths(pool_url)[2]
    same_target = config.sqlite_path == (pool_path if pool_path == ':memory:' else str(Path(pool_path).resolve()))
    # The ignored URL may hold a password, so the printed information must not repeat it.
    same_target = same_target and auth_config.get_info()['database_path'] == config.sqlite_path
print('RUNTIME_RESULT=' + json.dumps({
    'backend': pool.backend_type,
    'fallback': pool_url != settings.DATABASE_URL,
    'user_database': config.backend_type.value,
    'same_target': same_target,
}))
"""


@pytest.mark.unit
@pytest.mark.parametrize("output_encoding", ["utf-8", "cp1252"])
def test_runtime_accepts_large_unicode_script_without_long_command_line(
    tmp_path, monkeypatch, output_encoding
):
    run = subprocess.run

    def windows_length_limited_run(args, **kwargs):
        command = subprocess.list2cmdline(args)
        assert len(command.encode("utf-16-le")) // 2 < 32767
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", windows_length_limited_run)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "must-not-reach-child")
    env = _runtime_env(tmp_path, "sqlite:///:memory:")
    env["PYTHONIOENCODING"] = output_encoding
    script = "#" + "x" * 40000 + "\n" + """
import json
import os
import sys
assert 'PYTEST_CURRENT_TEST' not in os.environ
assert os.getcwd() == os.environ['HOME']
sys.stderr.buffer.write(b'non-UTF8 diagnostic: \\xe9')
print('RUNTIME_RESULT=' + json.dumps({'value': '\u00e9\U0001f600'}))
"""

    assert _run_runtime(tmp_path, env, script) == {"value": "\u00e9\U0001f600"}


@pytest.mark.unit
def test_runtime_failure_withholds_subprocess_diagnostics(tmp_path):
    env = _runtime_env(tmp_path, "sqlite:///:memory:")
    script = "import sys; print('private-dsn'); sys.exit(1)"

    with pytest.raises(AssertionError) as failure:
        _run_runtime(tmp_path, env, script)

    assert "Runtime subprocess failed (diagnostics withheld)" in str(failure.value)
    assert "private-dsn" not in str(failure.value)


@pytest.mark.parametrize("root_exists", [True, False])
def test_runtime_env_preserves_only_valid_system_root(tmp_path, monkeypatch, root_exists):
    candidate = tmp_path / "system-root"
    if root_exists:
        candidate.mkdir()
    monkeypatch.setenv("SystemRoot", str(candidate))
    private = tmp_path / "private"
    private.mkdir()

    env = _runtime_env(private, "sqlite:///:memory:")

    assert env.get("SystemRoot") == (str(candidate) if root_exists else None)


@pytest.mark.parametrize(
    "mode,backend,url,expected,fallback",
    [
        ("single_user", "postgresql", "postgresql://unused.invalid/auth", "postgres", False),
        ("single_user", "postgres", "postgresql://unused.invalid/auth", "postgres", False),
        ("single_user", None, "postgresql://unused.invalid/auth", "sqlite", True),
        ("single_user", "sqlite", "postgresql://unused.invalid/auth", "sqlite", True),
        ("single_user", "invalid", "postgresql://unused.invalid/auth", "sqlite", True),
        ("single_user", "postgresql", "sqlite:///:memory:", "sqlite", False),
        ("single_user", None, "sqlite:///:memory:", "sqlite", False),
        ("single_user", "postgresql", "mysql://unused.invalid/auth", "sqlite", True),
        ("single_user", None, "file:///private/auth.db", "sqlite", False),
        ("single_user", None, "file:auth.db?mode=rwc", "sqlite", False),
        ("multi_user", None, "postgresql://unused.invalid/auth", "postgres", False),
        ("multi_user", "sqlite", "postgresql://unused.invalid/auth", "postgres", False),
        ("multi_user", "postgresql", "sqlite:///./auth.db", "sqlite", False),
    ],
)
def test_normal_runtime_backend_selection(tmp_path, mode, backend, url, expected, fallback):
    env = _runtime_env(tmp_path, url, backend=backend, mode=mode)
    assert _run_runtime(tmp_path, env, SELECTION_SCRIPT) == {
        "backend": expected,
        "fallback": fallback,
        "user_database": "postgresql" if expected == "postgres" else "sqlite",
        "same_target": True,
    }


BOOTSTRAP_SCRIPT = """
import asyncio
import json
from urllib.parse import urlparse
from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.db_config import get_configured_user_database
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database, bootstrap_single_user_profile
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.testing import is_test_mode, is_explicit_pytest_runtime

async def main():
    assert not is_test_mode() and not is_explicit_pytest_runtime()
    result = {'setup': await setup_database()}
    try:
        if result['setup']:
            result['bootstrap'] = [await bootstrap_single_user_profile(), await bootstrap_single_user_profile()]
            pool = await get_db_pool()
            result['backend'] = pool.backend_type
            settings = get_settings()
            if pool.backend_type == 'postgres':
                actual_database = await pool.fetchval('SELECT current_database()')
                assert actual_database == urlparse(settings.DATABASE_URL).path.lstrip('/'), 'Wrong PostgreSQL database selected'
            rows = await pool.fetch('SELECT id, role, is_active, is_verified FROM users WHERE id = ?', settings.SINGLE_USER_FIXED_ID)
            result['admin'] = len(rows) == 1 and rows[0]['role'] == 'admin' and bool(rows[0]['is_active']) and bool(rows[0]['is_verified'])
            rows = await pool.fetch("SELECT key_hash, scope, status, is_virtual FROM api_keys WHERE user_id = ?", settings.SINGLE_USER_FIXED_ID)
            result['primary_key'] = len(rows) == 1 and rows[0]['scope'] == 'admin' and rows[0]['status'] == 'active' and not bool(rows[0]['is_virtual']) and rows[0]['key_hash'] == APIKeyManager().hash_api_key(settings.SINGLE_USER_API_KEY)
            result['rbac_admin'] = 'admin' in get_configured_user_database().get_user_roles(settings.SINGLE_USER_FIXED_ID)
    finally:
        await reset_db_pool()
    print('RUNTIME_RESULT=' + json.dumps(result))

asyncio.run(main())
"""


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["postgresql", "postgres"])
def test_explicit_postgres_bootstraps_in_normal_runtime(pg_temp_db, tmp_path, backend):
    env = _runtime_env(tmp_path, str(pg_temp_db["dsn"]), backend=backend)
    result = _run_runtime(tmp_path, env, BOOTSTRAP_SCRIPT)
    assert result == {
        "setup": True,
        "bootstrap": [True, True],
        "backend": "postgres",
        "admin": True,
        "primary_key": True,
        "rbac_admin": True,
    }
    assert not (tmp_path / "Databases" / "users.db").exists()


@pytest.mark.integration
def test_sqlite_bootstraps_in_normal_runtime(tmp_path):
    env = _runtime_env(tmp_path, f"sqlite:///{tmp_path / 'auth.db'}", backend="sqlite")
    assert _run_runtime(tmp_path, env, BOOTSTRAP_SCRIPT) == {
        "setup": True,
        "bootstrap": [True, True],
        "backend": "sqlite",
        "admin": True,
        "primary_key": True,
        "rbac_admin": True,
    }


@pytest.mark.integration
def test_sqlite_bootstrap_accepts_cp1252_output(tmp_path):
    env = _runtime_env(tmp_path, f"sqlite:///{tmp_path / 'auth.db'}", backend="sqlite")
    env["PYTHONIOENCODING"] = "cp1252"
    assert _run_runtime(tmp_path, env, BOOTSTRAP_SCRIPT) == {
        "setup": True,
        "bootstrap": [True, True],
        "backend": "sqlite",
        "admin": True,
        "primary_key": True,
        "rbac_admin": True,
    }


@pytest.mark.integration
def test_ignored_postgres_url_bootstraps_the_sqlite_database_in_normal_runtime(tmp_path):
    env = _runtime_env(tmp_path, "postgresql://unused.invalid/auth")
    assert _run_runtime(tmp_path, env, BOOTSTRAP_SCRIPT) == {
        "setup": True,
        "bootstrap": [True, True],
        "backend": "sqlite",
        "admin": True,
        "primary_key": True,
        "rbac_admin": True,
    }
    assert (tmp_path / "Databases" / "users.db").exists()


MAINTENANCE_SCRIPT = """
import contextlib
import io
import json
import sys
from pathlib import Path
from tldw_Server_API.app.core.AuthNZ import run_migrations
from tldw_Server_API.app.core.testing import is_test_mode, is_explicit_pytest_runtime
from tldw_Server_API.app.services.admin_data_ops_service import _resolve_dataset_db_path
assert not is_test_mode() and not is_explicit_pytest_runtime()
output = io.StringIO()
sys.argv = ['run_migrations', '--status']
try:
    with contextlib.redirect_stdout(output):
        run_migrations.main()
except SystemExit as exc:
    migrations_exit = exc.code
print('RUNTIME_RESULT=' + json.dumps({
    'migrations_exit': migrations_exit,
    'migrations_file': 'Databases/users.db' in output.getvalue().replace(chr(92), '/'),
    'backup_file': Path(_resolve_dataset_db_path('authnz', None)[0]).resolve() == Path('Databases/users.db').resolve(),
}))
"""


@pytest.mark.integration
def test_maintenance_commands_use_the_sqlite_database_when_postgres_url_is_ignored(tmp_path):
    env = _runtime_env(tmp_path, "postgresql://unused.invalid/auth")
    assert _run_runtime(tmp_path, env, MAINTENANCE_SCRIPT) == {
        "migrations_exit": 0,
        "migrations_file": True,
        "backup_file": True,
    }
