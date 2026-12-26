"""Exercise Docker first-run BYOK protection using only temporary AuthNZ stores."""

from __future__ import annotations

import base64
import os
import shutil
import sqlite3
import subprocess  # nosec B404
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name != "posix", reason="Docker first-run uses a POSIX shell and file modes"),
]

ROOT = Path(__file__).resolve().parents[3]
ENTRYPOINT = ROOT / "Dockerfiles/entrypoints/tldw-app-first-run.sh"
DEFAULT = "sqlite:///./Databases/users.db"
PLACEHOLDER = "BYOK_ENCRYPTION_KEY=CHANGE_ME_TO_SECURE_BYOK_KEY\n"


def _start(root: Path, url: str = DEFAULT, *command: str, **extra: str) -> subprocess.CompletedProcess[str]:
    """Run the actual container shell from a synthetic application working directory."""
    env = {
        "PATH": os.defpath,
        "HOME": str(root),
        "TMPDIR": str(root),
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TLDW_ENV_FILE": str(root / "app.env"),
        "TLDW_AUTH_MARKER_DIR": str(root / "Databases"),
        "TLDW_RUN_AUTH_INIT_ON_START": "0",
        "DATABASE_URL": url,
        **extra,
    }
    return subprocess.run(  # nosec B603
        [shutil.which("sh"), str(ENTRYPOINT), *(command or ("true",))],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )


def _create_payload(path: Path, owner: str) -> None:
    """Leave the other optional provider table absent."""
    statements = {
        "user": "CREATE TABLE user_provider_secrets (payload TEXT); INSERT INTO user_provider_secrets VALUES ('fixture');",
        "org": "CREATE TABLE org_provider_secrets (payload TEXT); INSERT INTO org_provider_secrets VALUES ('fixture');",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(statements[owner])


@pytest.mark.parametrize("owner", ["user", "org"])
@pytest.mark.parametrize("kind", ["default", "absolute", "escaped", "file_uri"])
def test_existing_payload_refused_before_config_changes(tmp_path, owner, kind):
    path = tmp_path / "Databases" / ("users.db" if kind == "default" else "users #1.db")
    _create_payload(path, owner)
    marker = path.parent / ".authnz_initialized_single_user"
    marker.touch()
    url = {
        "default": DEFAULT,
        "absolute": "sqlite:///" + quote(str(path)),
        "escaped": "sqlite:///./Databases/" + quote(path.name),
        "file_uri": path.as_uri() + "?mode=rw",
    }[kind]
    _, _, filename = DatabasePool._resolve_sqlite_paths(url)
    assert (tmp_path / filename).samefile(path)
    config = tmp_path / "app.env"
    config.write_text("# untouched\n" + PLACEHOLDER)
    config.chmod(0o640)
    original = config.read_bytes(), config.stat().st_mode
    data = path.read_bytes()
    result = _start(tmp_path, url)
    assert result.returncode != 0
    assert "encrypted BYOK payload" in result.stderr
    assert (config.read_bytes(), config.stat().st_mode) == original
    assert marker.exists() and path.read_bytes() == data


@pytest.mark.parametrize("broken", ["corrupt", "directory", "broken_view", "missing_with_marker"])
def test_uninspectable_storage_never_counts_as_empty(tmp_path, broken):
    directory = tmp_path / "Databases"
    directory.mkdir()
    db = directory / "users.db"
    if broken == "corrupt":
        db.write_bytes(b"unreadable fixture data" * 24)
    elif broken == "directory":
        db.mkdir()
    elif broken == "broken_view":
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE VIEW org_provider_secrets AS SELECT * FROM missing_source")
    else:
        (directory / ".authnz_initialized_multi_user").touch()
    result = _start(tmp_path, "sqlite:///" + str(db))
    assert result.returncode != 0
    assert "BYOK_ENCRYPTION_KEY" in result.stderr
    assert "unreadable fixture data" not in result.stderr
    assert not (tmp_path / "app.env").exists()


@pytest.mark.parametrize("kind", ["absent", "empty", "other_tables", "empty_secrets"])
def test_fresh_storage_gets_one_key_without_creating_auth_db(tmp_path, kind):
    db = tmp_path / "Databases" / "users.db"
    db.parent.mkdir()
    if kind != "absent":
        with closing(sqlite3.connect(db)) as conn:
            if kind == "other_tables":
                conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            elif kind == "empty_secrets":
                conn.execute("CREATE TABLE user_provider_secrets (payload TEXT)")
    config = tmp_path / "app.env"
    result = _start(tmp_path)
    assert result.returncode == 0, result.stderr
    assert db.exists() == (kind != "absent")
    saved = config.read_text()
    value = next(line.split("=", 1)[1] for line in saved.splitlines() if line.startswith("BYOK_ENCRYPTION_KEY="))
    assert len(base64.b64decode(value, validate=True)) == 32
    assert value not in result.stdout + result.stderr
    assert _start(tmp_path).returncode == 0
    assert config.read_text() == saved


@pytest.mark.parametrize("source", ["file", "process", "process_placeholder", "file_and_process"])
def test_explicit_primary_and_rotation_key_are_preserved(tmp_path, source):
    db = tmp_path / "Databases" / "users.db"
    _create_payload(db, "org")
    config = tmp_path / "app.env"
    primary = base64.b64encode(b"a" * 32).decode()
    secondary = base64.b64encode(b"b" * 32).decode()
    keys = {"BYOK_ENCRYPTION_KEY": primary, "BYOK_SECONDARY_ENCRYPTION_KEY": secondary}
    config.write_text("".join(f"{k}={v}\n" for k, v in keys.items()) if source != "process" else PLACEHOLDER)
    env = {
        "file": {},
        "process": keys,
        "process_placeholder": dict.fromkeys(keys, "CHANGE_ME"),
        "file_and_process": dict.fromkeys(keys, base64.b64encode(b"c" * 32).decode()),
    }[source]
    check = (
        "import base64,os,sys; "
        "a = base64.b64decode(os.environ['BYOK_ENCRYPTION_KEY']); "
        "b = base64.b64decode(os.environ['BYOK_SECONDARY_ENCRYPTION_KEY']); "
        "sys.exit(0 if a == b'a' * 32 and b == b'b' * 32 else 1)"
    )
    result = _start(tmp_path, DEFAULT, sys.executable, "-c", check, **env)
    assert result.returncode == 0, result.stderr
    assert "Generated BYOK_ENCRYPTION_KEY" not in result.stdout
    assert all(value not in result.stdout + result.stderr for value in keys.values())
    if source != "process":
        assert all(f"{k}={v}" in config.read_text() for k, v in keys.items())


def test_uri_fragment_cannot_redirect_inspection_to_missing_file(tmp_path):
    # The pooled URI decodes %23 into a fragment before SQLite opens it.
    url = "sqlite:///./Databases/users%23suffix.db?mode=rw"
    db = tmp_path / "Databases" / "users"
    _create_payload(db, "user")
    result = _start(tmp_path, url)
    assert result.returncode != 0
    assert not (tmp_path / "app.env").exists()


def test_single_user_incidental_postgres_url_checks_default_sqlite(tmp_path):
    _create_payload(tmp_path / "Databases" / "users.db", "org")
    result = _start(tmp_path, "postgresql://unused.invalid/auth")
    assert result.returncode != 0
    assert "encrypted BYOK payload" in result.stderr
    assert not (tmp_path / "app.env").exists()


def test_multi_user_override_checks_postgres_before_writing_config(tmp_path, pg_temp_db):
    """Exercise the same preflight against a fixture-owned PostgreSQL database."""
    import psycopg

    url = str(pg_temp_db["dsn"])
    with psycopg.connect(url) as conn:
        conn.execute("CREATE TABLE org_provider_secrets (payload TEXT)")
        conn.execute("INSERT INTO org_provider_secrets VALUES ('fixture')")
    result = _start(tmp_path, "", AUTH_MODE="multi_user", TLDW_DATABASE_URL_OVERRIDE=url)
    assert result.returncode != 0
    assert "encrypted BYOK payload" in result.stderr
    assert url not in result.stdout + result.stderr
    assert not (tmp_path / "app.env").exists()


@pytest.mark.parametrize("missing", ["table", "count", "absent_tables"])
def test_postgres_inspection_distinguishes_missing_rows_from_absent_tables(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """A missing result row cannot establish that the store is empty."""
    from unittest.mock import MagicMock

    import psycopg

    from tldw_Server_API.app.core.DB_Management.byok_preflight import count_existing_payloads

    connection = MagicMock()
    cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.fetchone.side_effect = {
        "table": [None],
        "count": [("present",), None],
        "absent_tables": [(None,), (None,)],
    }[missing]
    monkeypatch.setattr(psycopg, "connect", lambda url: connection)

    url = "postgresql://localhost/synthetic"
    if missing == "absent_tables":
        assert count_existing_payloads(url, "multi_user", "postgres", False) == 0  # nosec B101
    else:
        with pytest.raises(RuntimeError, match="PostgreSQL inspection returned no row"):
            count_existing_payloads(url, "multi_user", "postgres", False)
